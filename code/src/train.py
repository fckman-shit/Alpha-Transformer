# -*- coding: utf-8 -*-
"""
训练主流程（v2.1 全方位升级版）
- 特征工程：全市场一次性执行（时序因子 + 真正的截面中性化/排名）
- 时间切分：训练 / 验证 / 回测三段互不重叠（val_start_date / test_start_date）
- 标准化：RobustScaler（对因子离群值稳健），仅在训练段 fit
- 排序学习：ListNet 损失，目标为未来 4 日收益
- 内存友好数据集：只存每股特征矩阵，按"日截面"切片（v2.0 全量窗口数组约 19GB，
  会触发换页拖慢训练；v2.1 降为 <0.5GB）
"""
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import RobustScaler
from tqdm import tqdm
from config import config
from model import StockTransformer
from featurework import engineer_features_champion
import joblib
import os
import multiprocessing as mp
import random


def set_seed(seed=42):
    """固定全局随机种子，确保模型权重初始化与训练过程的可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class CrossSectionalRankingLoss(nn.Module):
    """ListNet 排序损失：用 KL 散度最小化预测排序与目标排序分布的差异。"""

    def __init__(self, temperature=0.5):
        super().__init__()
        self.temp = temperature

    def forward(self, pred, target):
        return F.kl_div(
            F.log_softmax(pred / self.temp, dim=1),
            F.softmax(target / self.temp, dim=1),
            reduction='batchmean'
        )


def _preprocess_common(df, stockid2idx, desc, is_train=True):
    """特征工程 + 标签构建（v2：全市场一次处理）"""
    df = df.copy().sort_values(['股票代码', '日期']).reset_index(drop=True)
    processed = engineer_features_champion(df, config)
    processed['instrument'] = processed['股票代码'].map(stockid2idx)
    processed = processed.dropna(subset=['instrument']).copy()

    # 标签：未来 4 日收益（T+1 至 T+5）
    processed['label'] = processed.groupby('股票代码')['收盘'].shift(-5) / (processed.groupby('股票代码')['收盘'].shift(-1) + 1e-12) - 1
    processed = processed.dropna(subset=['label'])

    if is_train:
        processed = processed[np.abs(processed['label']) < 0.2]
    return processed


def calculate_metrics(y_pred, y_true, masks, k=5):
    """Top K 股票相对市场均值的归一化超额收益得分"""
    res = {'final_score': []}
    for i in range(y_pred.size(0)):
        v = masks[i].nonzero().squeeze()
        if v.numel() < k:
            continue
        vp, vt = y_pred[i][v], y_true[i][v]
        _, pi = torch.topk(vp, k)
        ps = vt[pi].sum().item()
        _, ti = torch.topk(vt, k)
        ms = vt[ti].sum().item()
        rs = k * vt.mean().item()
        score = (ps - rs) / (ms - rs + 1e-12) if (ms - rs) > 1e-6 else 0.0
        res['final_score'].append(score)
    return {k: np.mean(v) for k, v in res.items() if v}


class DayCrossSectionDataset(torch.utils.data.Dataset):
    """
    按日截面构建样本（内存友好版）：
    - 只保存每股的 (行数 x 特征数) float32 特征矩阵（全市场约 300MB）
    - 每个样本 = 某交易日的全部股票截面 (n, seq, f)，窗口按需切片
    - 替代 v2.0 全量窗口数组（约 19GB）的构建方式
    """

    def __init__(self, data, features, sequence_length, min_window_end_date=None, min_stocks=10):
        data = data.copy().sort_values(['instrument', '日期'])
        self.seq = sequence_length
        self.features = list(features)
        self.min_stocks = min_stocks

        self.mats = {}
        self.dates = {}
        self.labels = {}
        for inst, g in data.groupby('instrument'):
            if len(g) < sequence_length:
                continue
            self.mats[inst] = g[self.features].values.astype(np.float32)
            self.dates[inst] = g['日期'].values
            self.labels[inst] = g['label'].values.astype(np.float32)

        from collections import defaultdict
        day_items = defaultdict(list)
        for inst, dates in self.dates.items():
            n = len(dates)
            for e in range(sequence_length - 1, n):
                d = dates[e]
                if min_window_end_date is not None and d < np.datetime64(min_window_end_date):
                    continue
                day_items[d].append((inst, e))

        self.days = sorted(d for d, items in day_items.items() if len(items) >= min_stocks)
        self.day_items = [day_items[d] for d in self.days]

    def __len__(self):
        return len(self.days)

    def __getitem__(self, i):
        items = self.day_items[i]
        n = len(items)
        s = np.empty((n, self.seq, len(self.features)), dtype=np.float32)
        t = np.empty(n, dtype=np.float32)
        for j, (inst, e) in enumerate(items):
            mat = self.mats[inst]
            s[j] = mat[e - self.seq + 1:e + 1]
            t[j] = self.labels[inst][e]
        return {'s': torch.from_numpy(s), 't': torch.from_numpy(t)}


def collate_fn(batch):
    """对齐逻辑：通过 Padding 确保同一 Batch 内不同截面的张量对齐"""
    ss, ts = [x['s'] for x in batch], [x['t'] for x in batch]
    max_n = max(x.size(0) for x in ss)
    ps, pt, pm = [], [], []
    for s, t in zip(ss, ts):
        n = s.size(0)
        ps.append(torch.cat([s, torch.zeros(max_n - n, s.size(1), s.size(2))]))
        pt.append(torch.cat([t, torch.zeros(max_n - n)]))
        m = torch.zeros(max_n)
        m[:n] = 1
        pm.append(m)
    return {'s': torch.stack(ps), 't': torch.stack(pt), 'm': torch.stack(pm)}


def run_epoch(model, loader, criterion, optimizer, device, desc):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, steps, metrics_acc = 0, 0, {}

    for b in tqdm(loader, desc=desc):
        s, t, m = b['s'].to(device), b['t'].to(device), b['m'].to(device)
        out = model(s)
        loss = sum(criterion(out[i][m[i].nonzero().squeeze()].unsqueeze(0),
                             t[i][m[i].nonzero().squeeze()].unsqueeze(0)) for i in range(s.size(0))) / s.size(0)

        if is_train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get('max_grad_norm', 0.5))
            optimizer.step()

        total_loss += loss.item()
        met = calculate_metrics(out, t, m)
        for k, v in met.items():
            metrics_acc[k] = metrics_acc.get(k, 0) + v
        steps += 1
    return total_loss / len(loader), {k: v / steps for k, v in metrics_acc.items()}


def main():
    set_seed(config.get('seed', 17))

    # --- 1. 环境与路径解析 ---
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(current_dir, "../../"))
    data_path = os.path.join(root_dir, config['data_path'].replace('./', ''))
    out_dir = os.path.join(root_dir, config['output_dir'].replace('./', ''))
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Log: Project Root -> {root_dir}")
    print(f"Log: Training on Device -> {device}")

    # --- 2. 数据加载与严格时间切分（训练/验证/回测不重叠） ---
    train_file = os.path.join(data_path, 'train.csv')
    df = pd.read_csv(train_file)
    df['日期'] = pd.to_datetime(df['日期'])

    val_start = pd.to_datetime(config.get('val_start_date', '2024-01-01'))
    test_start = pd.to_datetime(config.get('test_start_date', '2025-01-01'))
    train_df = df[df['日期'] < val_start].copy()
    val_df = df[(df['日期'] >= (val_start - pd.tseries.offsets.BDay(config['sequence_length'])))
                & (df['日期'] < test_start)].copy()
    test_df = df[df['日期'] >= test_start].copy()

    print(f"Log: Train period -> {train_df['日期'].min().date()} ~ {train_df['日期'].max().date()}")
    print(f"Log: Val   period -> {val_df['日期'].min().date()} ~ {val_df['日期'].max().date()}")
    print(f"Log: Test(backtest) period -> {test_df['日期'].min().date()} ~ {test_df['日期'].max().date()} "
          f"(excluded from train/val)")

    sid2idx = {s: i for i, s in enumerate(sorted(df['股票代码'].unique()))}

    tr_data = _preprocess_common(train_df, sid2idx, "Train Preprocess", is_train=True)
    v_data = _preprocess_common(val_df, sid2idx, "Val Preprocess", is_train=False)

    exclude = ['股票代码', '日期', 'label', 'instrument', 'datetime', 'day_idx', 'stock_day_idx']
    feats = sorted([c for c in tr_data.columns if c not in exclude])
    print(f"Log: Feature dim -> {len(feats)} (config.feature_num={config.get('feature_num')})")

    # --- 3. 特征标准化（RobustScaler，仅在训练段 fit） ---
    scaler = RobustScaler()
    tr_data[feats] = scaler.fit_transform(tr_data[feats].fillna(0))
    v_data[feats] = scaler.transform(v_data[feats].fillna(0))

    scaler_save_path = os.path.join(out_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_save_path)
    print(f"Info: Scaler parameters serialized to {scaler_save_path}")

    # --- 4. 构建按日截面的排序数据集（内存友好） ---
    t_ds = DayCrossSectionDataset(tr_data, feats, config['sequence_length'])
    v_ds = DayCrossSectionDataset(v_data, feats, config['sequence_length'],
                                  min_window_end_date=val_start.strftime('%Y-%m-%d'))
    print(f"Log: Train days = {len(t_ds)}, Val days = {len(v_ds)}")

    nw = config.get('dataloader_workers', 0)
    t_loader = DataLoader(t_ds, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn,
                          num_workers=nw, persistent_workers=nw > 0)
    v_loader = DataLoader(v_ds, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn,
                          num_workers=nw, persistent_workers=nw > 0)

    # --- 5. 模型初始化与训练循环 ---
    model = StockTransformer(len(feats), config, len(sid2idx)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config.get('weight_decay', 2e-2))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    criterion = CrossSectionalRankingLoss(temperature=config.get('temperature', 0.5))

    best_score = -1e9
    for epoch in range(config['num_epochs']):
        print(f"\n--- Running Epoch {epoch + 1}/{config['num_epochs']} ---")
        tr_l, _ = run_epoch(model, t_loader, criterion, optimizer, device, "Train")
        ev_l, ev_m = run_epoch(model, v_loader, criterion, None, device, "Eval")

        print(f"Loss(T/V): {tr_l:.4f}/{ev_l:.4f} | Metric(Score): {ev_m['final_score']:.4f}")
        scheduler.step()

        if ev_m['final_score'] > best_score:
            best_score = ev_m['final_score']
            model_save_path = os.path.join(out_dir, config.get('model_file', 'best_model.pth'))
            torch.save(model.state_dict(), model_save_path)
            print(f"Info: Validation score improved ({best_score:.4f}). Model checkpoint saved.")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()