import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from config import config
from model import StockTransformer
from featurework import engineer_features_champion, create_ranking_dataset_vectorized
import joblib
import os
import multiprocessing as mp
import random
from functools import partial

def set_seed(seed=42):
    """
    固定全局随机种子，确保模型权重初始化与训练过程的可复现性。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

class CrossSectionalRankingLoss(nn.Module):
    """
    ListNet 排序损失函数：利用 KL 散度最小化预测排序与目标排名分布的差异。
    旨在优化截面上的 Top 股票选取准确度。
    """
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temp = temperature
        
    def forward(self, pred, target):
        # 映射预测分与目标收益率为概率分布，衡量分布间的距离
        return F.kl_div(
            F.log_softmax(pred / self.temp, dim=1), 
            F.softmax(target / self.temp, dim=1), 
            reduction='batchmean'
        )

def _preprocess_common(df, stockid2idx, desc, is_train=True):
    """
    特征处理中枢：集成特征工程与标签构建，支持多进程并行加速。
    """
    df = df.copy().sort_values(['股票代码', '日期']).reset_index(drop=True)
    worker_func = partial(engineer_features_champion, config=config)
    groups = [group for _, group in df.groupby('股票代码', sort=False)]
    
    # 适配多核处理器，提高截面特征计算效率
    num_procs = min(6, mp.cpu_count())
    with mp.Pool(processes=num_procs) as pool:
        processed_list = list(tqdm(pool.imap(worker_func, groups), total=len(groups), desc=desc))
    
    processed = pd.concat(processed_list).reset_index(drop=True)
    processed['instrument'] = processed['股票代码'].map(stockid2idx)
    processed = processed.dropna(subset=['instrument']).copy()
    
    # 标签构建：计算 T+1 至 T+5 期的前向累计超额收益
    processed['label'] = processed.groupby('股票代码')['收盘'].shift(-5) / (processed.groupby('股票代码')['收盘'].shift(-1) + 1e-12) - 1
    processed = processed.dropna(subset=['label'])
    
    if is_train:
        # 数据清洗：剔除极端离群值以稳定训练梯度
        processed = processed[np.abs(processed['label']) < 0.2]
        
    return processed

def calculate_metrics(y_pred, y_true, masks, k=5):
    """
    指标评估：计算 Top K 股票相对于市场均值的归一化超额收益得分。
    """
    res = {'final_score': []}
    for i in range(y_pred.size(0)):
        v = masks[i].nonzero().squeeze()
        if v.numel() < k: continue
        vp, vt = y_pred[i][v], y_true[i][v]
        _, pi = torch.topk(vp, k)
        ps = vt[pi].sum().item()
        _, ti = torch.topk(vt, k)
        ms = vt[ti].sum().item()
        rs = k * vt.mean().item()
        # 归一化得分逻辑
        score = (ps - rs) / (ms - rs + 1e-12) if (ms - rs) > 1e-6 else 0.0
        res['final_score'].append(score)
    return {k: np.mean(v) for k, v in res.items() if v}

class RankingDataset(torch.utils.data.Dataset):
    def __init__(self, s, t): self.s, self.t = s, t
    def __len__(self): return len(self.s)
    def __getitem__(self, i): return {'s': torch.FloatTensor(self.s[i]), 't': torch.FloatTensor(self.t[i])}

def collate_fn(batch):
    """对齐逻辑：通过 Padding 确保同一 Batch 内不同截面长度的张量对齐"""
    ss, ts = [x['s'] for x in batch], [x['t'] for x in batch]
    max_n = max(x.size(0) for x in ss)
    ps, pt, pm = [], [], []
    for s, t in zip(ss, ts):
        n = s.size(0)
        ps.append(torch.cat([s, torch.zeros(max_n-n, s.size(1), s.size(2))]))
        pt.append(torch.cat([t, torch.zeros(max_n-n)]))
        m = torch.zeros(max_n); m[:n] = 1; pm.append(m)
    return {'s': torch.stack(ps), 't': torch.stack(pt), 'm': torch.stack(pm)}

def run_epoch(model, loader, criterion, optimizer, device, desc):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, steps, metrics_acc = 0, 0, {}
    
    for b in tqdm(loader, desc=desc):
        s, t, m = b['s'].to(device), b['t'].to(device), b['m'].to(device)
        out = model(s)
        
        # 逐样本计算截面排序损失
        loss = sum(criterion(out[i][m[i].nonzero().squeeze()].unsqueeze(0), 
                             t[i][m[i].nonzero().squeeze()].unsqueeze(0)) for i in range(s.size(0))) / s.size(0)
        
        if is_train:
            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪：缓解序列模型中的梯度爆炸问题
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get('max_grad_norm', 0.5))
            optimizer.step()
        
        total_loss += loss.item()
        met = calculate_metrics(out, t, m)
        for k, v in met.items(): metrics_acc[k] = metrics_acc.get(k, 0) + v
        steps += 1
    return total_loss / len(loader), {k: v/steps for k, v in metrics_acc.items()}

def main():
    # 执行种子初始化
    set_seed(config.get('seed', 17))
    
    # --- 1. 环境与路径解析 (Path Alignment) ---
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(current_dir, "../../"))
    data_path = os.path.join(root_dir, config['data_path'].replace('./', ''))
    out_dir = os.path.join(root_dir, config['output_dir'].replace('./', ''))
    os.makedirs(out_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Log: Project Root -> {root_dir}")
    print(f"Log: Training on Device -> {device}")

    # --- 2. 数据加载与样本划分 ---
    train_file = os.path.join(data_path, 'train.csv')
    df = pd.read_csv(train_file)
    df['日期'] = pd.to_datetime(df['日期'])
    
    # 验证集切分策略：保留最后 2 个月的样本作为样本外评估
    v_start = (df['日期'].max() - pd.DateOffset(months=2)).normalize()
    train_df = df[df['日期'] < v_start].copy()
    val_df = df[df['日期'] >= (v_start - pd.tseries.offsets.BDay(config['sequence_length']))].copy()
    
    sid2idx = {s: i for i, s in enumerate(sorted(df['股票代码'].unique()))}
    
    # 预处理流水线
    tr_data = _preprocess_common(train_df, sid2idx, "Train Preprocess", is_train=True)
    v_data = _preprocess_common(val_df, sid2idx, "Val Preprocess", is_train=False)

    # 动态特征字段识别
    exclude = ['股票代码','日期','label','instrument','datetime','day_idx','stock_day_idx']
    feats = [c for c in tr_data.columns if c not in exclude]
    
    # --- 3. 特征工程与标准化器导出 ---
    scaler = StandardScaler()
    tr_data[feats] = scaler.fit_transform(tr_data[feats].fillna(0))
    v_data[feats] = scaler.transform(v_data[feats].fillna(0))
    
    # 保存推理阶段所需的特征统计信息
    scaler_save_path = os.path.join(out_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_save_path)
    print(f"Info: Scaler parameters serialized to {scaler_save_path}")

    # --- 4. 构造排序数据集对象 ---
    t_s, t_t, _, _ = create_ranking_dataset_vectorized(tr_data, feats, config['sequence_length'])
    v_s, v_t, _, _ = create_ranking_dataset_vectorized(v_data, feats, config['sequence_length'], min_window_end_date=v_start.strftime('%Y-%m-%d'))
    
    t_loader = DataLoader(RankingDataset(t_s, t_t), batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn)
    v_loader = DataLoader(RankingDataset(v_s, v_t), batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn)
    
    # --- 5. 模型初始化与训练闭环 ---
    model = StockTransformer(len(feats), config, len(sid2idx)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config.get('weight_decay', 2e-2))
    # 余弦退火策略优化收敛路径
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    criterion = CrossSectionalRankingLoss(temperature=config.get('temperature', 0.5))

    best_score = -1e9
    for epoch in range(config['num_epochs']):
        print(f"\n--- Running Epoch {epoch+1}/{config['num_epochs']} ---")
        tr_l, _ = run_epoch(model, t_loader, criterion, optimizer, device, "Train")
        ev_l, ev_m = run_epoch(model, v_loader, criterion, None, device, "Eval")
        
        print(f"Loss(T/V): {tr_l:.4f}/{ev_l:.4f} | Metric(Score): {ev_m['final_score']:.4f}")
        scheduler.step()
        
        # 基于验证集得分保存最佳持久化权重
        if ev_m['final_score'] > best_score:
            best_score = ev_m['final_score']
            model_save_path = os.path.join(out_dir, 'best_model.pth')
            torch.save(model.state_dict(), model_save_path)
            print(f"Info: Validation score improved. Model checkpoint saved.")

if __name__ == "__main__":
    # 使用 Spawn 模式以兼容 CUDA 多进程环境
    mp.set_start_method('spawn', force=True)
    main()