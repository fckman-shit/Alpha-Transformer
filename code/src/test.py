# -*- coding: utf-8 -*-
"""
推理主流程（v2 全方位升级版）
- 逐周滚动推理：对回测期内的每个交易周，用"截至该周最后交易日"的历史数据
  为全市场每只股票生成预测分数，输出 scores_weekly.csv（每周全市场分数）。
- 修复 v1 泄漏：v1 只用最后 60 天推理一次，check.py 却拿这个固定分数回测全期。
- 特征列严格按训练 scaler 的 feature_names_in_ 对齐，避免训练/推理维度错位。
"""
import pandas as pd
import numpy as np
import torch
import joblib
import os
from config import config
from model import StockTransformer
from featurework import engineer_features_champion


def _resolve_paths():
    if os.path.exists('/app/data'):
        BASE_DATA_DIR = '/app/data'
        BASE_MODEL_DIR = '/app/model'
        BASE_OUTPUT_DIR = '/app/output'
    else:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        BASE_DATA_DIR = os.path.abspath(os.path.join(current_dir, "../../data"))
        BASE_MODEL_DIR = os.path.abspath(os.path.join(current_dir, "../../model"))
        BASE_OUTPUT_DIR = os.path.abspath(os.path.join(current_dir, "../../output"))
    return BASE_DATA_DIR, BASE_MODEL_DIR, BASE_OUTPUT_DIR


def ensemble_predict():
    BASE_DATA_DIR, BASE_MODEL_DIR, BASE_OUTPUT_DIR = _resolve_paths()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    scaler_path = os.path.join(BASE_MODEL_DIR, "scaler.pkl")
    model_path = os.path.join(BASE_MODEL_DIR, config.get('model_file', 'best_model.pth'))
    if not os.path.exists(scaler_path) or not os.path.exists(model_path):
        print(f"Error: Missing scaler/model. Need {scaler_path} and {model_path}. Run train.py first.")
        return

    print(f"Info: Loading scaler and model ...")
    scaler = joblib.load(scaler_path)

    data_path = os.path.join(BASE_DATA_DIR, "train.csv")
    if not os.path.exists(data_path):
        print(f"Error: Data source not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    df['日期'] = pd.to_datetime(df['日期'])

    print("Log: Feature engineering (full market, v2 cross-sectional) ...")
    processed = engineer_features_champion(df, config)

    # 特征列与训练严格对齐
    feats = list(scaler.feature_names_in_)
    processed[feats] = scaler.transform(processed[feats].fillna(0))

    seq = config['sequence_length']
    test_start = pd.to_datetime(config.get('test_start_date', '2025-01-01'))

    # 按股票分组缓存 (日期数组, 特征矩阵)，加速逐周窗口切片
    groups = {}
    for sid, sub in processed.groupby('股票代码', sort=True):
        # 统一转天数 int64，规避 numpy 2.x 下 datetime64 与 Timestamp 的 searchsorted 崩溃
        day_int = pd.to_datetime(sub['日期']).values.astype('datetime64[D]').astype('int64')
        groups[sid] = (day_int, sub[feats].values.astype(np.float32))
    sid_list = sorted(groups.keys())
    print(f"Log: {len(sid_list)} instruments cached.")

    model = StockTransformer(len(feats), config, 300).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 回测期的交易周（从 test_start 前一周开始，保证每个交易周都有上一周分数可用）
    df['week'] = df['日期'].dt.strftime('%Y-%W')
    weeks = sorted(df[df['日期'] >= (test_start - pd.tseries.offsets.BDay(7))]['week'].unique())
    print(f"Log: Rolling inference over {len(weeks)} weeks ...")

    records = []
    with torch.no_grad():
        for wk in weeks:
            week_days = sorted(df[df['week'] == wk]['日期'].unique())
            pred_day = week_days[-1]

            X_list, valid_sids = [], []
            for sid in sid_list:
                dates, mat = groups[sid]
                pred_int = int(np.datetime64(pred_day, 'D').astype('int64'))
                pos = np.searchsorted(dates, pred_int, side='right')  # <= pred_day 的最后一个位置
                if pos >= seq:
                    X_list.append(mat[pos - seq:pos])
                    valid_sids.append(sid)

            if len(X_list) == 0:
                continue
            tensor = torch.FloatTensor(np.stack(X_list)).unsqueeze(0).to(device)
            scores = model(tensor).squeeze(0).cpu().numpy()

            for sid, sc in zip(valid_sids, scores):
                records.append({'week': wk, 'date': pred_day, 'stock_id': sid, 'score': float(sc)})

    res = pd.DataFrame(records)
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(BASE_OUTPUT_DIR, "scores_weekly.csv")
    res.to_csv(save_path, index=False)
    print(f"\nSuccess: Weekly inference completed for {len(weeks)} weeks, {len(res)} score records.")
    print(f"Output saved to: {save_path}")
    print(res.head(10).to_string(index=False))


if __name__ == "__main__":
    import multiprocessing as mp
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    ensemble_predict()
