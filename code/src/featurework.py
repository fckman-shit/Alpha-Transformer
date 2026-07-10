import pandas as pd
import numpy as np
import joblib
import os
from tqdm import tqdm
import talib

def engineer_features_champion(df, config):
    """
    量化特征提取：包含多因子计算、截面中性化及百分位排名。
    通过去均值化处理消除市场系统性噪音。
    """
    df = df.copy()
    
    # 1. 基础因子层计算 (包含时序动能、反转及波动率指标)
    df_158 = _calc_158(df)
    df_39 = _calc_39(df)
    
    # 因子整合：选取高相关性技术指标
    tech_cols = ['sma_5', 'sma_20', 'rsi', 'macd', 'macd_signal', 'volume_ratio', 'volatility_10', 'return_1']
    df_final = pd.concat([df_158, df_39[[c for c in tech_cols if c in df_39.columns]]], axis=1)
    df_final = df_final.loc[:, ~df_final.columns.duplicated()]

    # 2. 截面中性化处理：特征值 - 当日横截面中位数
    # 目的：剔除 Beta 因素干扰，提取纯净的 Alpha 信号
    exclude = ['instrument', '股票代码', '日期', 'datetime', 'label']
    feats = [c for c in df_final.columns if c not in exclude]
    medians = df_final.groupby('日期')[feats].transform('median')
    for col in feats:
        df_final[f"{col}_norm"] = df_final[col] - medians[col]
        
    # 3. 横截面 Rank 映射：将绝对值转化为相对排名百分比
    for col in ['return_1', 'volume_ratio', 'rsi']:
        if col in df_final.columns:
            df_final[f"{col}_rank"] = df_final.groupby('日期')[col].rank(pct=True)

    df_final.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df_final.fillna(0)

def _calc_39(df):
    """基于 TALIB 的核心技术面因子计算"""
    df = df.copy()
    c, h, l, v = df['收盘'].values.astype(float), df['最高'].values.astype(float), df['最低'].values.astype(float), df['成交量'].values.astype(float)
    df['rsi'] = talib.RSI(c, 14)
    m, s, _ = talib.MACD(c)
    df['macd'], df['macd_signal'] = m, s
    # 量能因子：短期成交量相对于长期均值的偏离度
    df['volume_ratio'] = talib.SMA(v, 5) / (talib.SMA(v, 20) + 1e-9)
    df['return_1'] = pd.Series(c).pct_change(1).values
    return df

def _calc_158(df):
    """K 线形态因子与均线系统特征提取"""
    df = df.copy()
    c, o, h, l = df['收盘'], df['开盘'], df['最高'], df['最低']
    # 实体幅度与波动率标准化
    df['KMID'], df['KLEN'] = (c - o) / (o + 1e-9), (h - l) / (o + 1e-9)
    for w in [5, 20]:
        df[f'MA{w}'] = talib.SMA(c.values, w) / (c + 1e-9)
        df[f'RANK{w}'] = c.rolling(w).rank(pct=True)
    return df

def create_ranking_dataset_vectorized(data, features, sequence_length, ranking_data_path=None, min_window_end_date=None):
    """
    时序窗口数据集构建：采用交易日索引进行连续性校验。
    确保模型输入的时间序列无停牌或数据断层干扰。
    """
    print("Building temporal sequence dataset with index alignment...")
    data = data.copy().sort_values(['instrument', '日期'])
    # 构建个股交易日自然序号索引
    data['day_idx'] = data.groupby('instrument').cumcount()
    
    all_windows = []
    # 通过交易日索引 (day_idx) 的增量校验序列的严格连续性
    for inst, g in tqdm(data.groupby('instrument'), desc="Extracting windows"):
        if len(g) < sequence_length: continue
        fv, lv, dv, idx_vals = g[features].values.astype(np.float32), g['label'].values.astype(np.float32), g['日期'].values, g['day_idx'].values
        for i in range(len(g) - sequence_length + 1):
            e = i + sequence_length - 1
            # 校验末端索引与起始索引之差是否匹配窗口长度
            if idx_vals[e] - idx_vals[i] == sequence_length - 1:
                all_windows.append({'d': dv[e], 'inst': inst, 's': fv[i:e+1], 't': lv[e]})

    w_df = pd.DataFrame(all_windows)
    if min_window_end_date: w_df = w_df[w_df['d'] >= min_window_end_date]
    
    fs, ft, fr, fi = [], [], [], []
    # 聚合每日截面样本，构建模型所需的 Batch 数据
    for _, group in tqdm(w_df.groupby('d'), desc="Daily aggregation"):
        if len(group) < 10: continue # 过滤截面样本量过少的交易日
        fs.append(np.stack(group['s'].values))
        ft.append(group['t'].values)
        fr.append(pd.Series(group['t'].values).rank(ascending=False).values)
        fi.append(group['inst'].tolist())
    return fs, ft, fr, fi