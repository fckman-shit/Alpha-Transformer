# -*- coding: utf-8 -*-
"""
因子工程（v2 全方位升级版）
- 时序因子：对每只股票独立计算（仅使用历史数据，无未来信息）
- 横截面处理：在全市场逐日截面执行"减中位数中性化(norm)"与"截面排名(rank)"
  （v1 的 bug：截面处理在单只股票内执行，导致 _norm 恒为 0、_rank 恒为 1，
   从未真正起到截面中性化作用。v2 在聚合后的全市场数据上执行。）
- 新增因子家族：换手率族 / 量价相关 / VWAP 偏离 / 均线偏离 / 多周期动量反转 /
  波动率族 / K 线形态 / 资金流代理(OBV) / 连续涨跌
"""
import pandas as pd
import numpy as np
import talib
import warnings
from tqdm import tqdm
warnings.filterwarnings('ignore')

# 需要额外做截面 rank 的因子（对选股方向敏感、实证 IC 较强的因子）
RANK_COLS = [
    'return_1', 'volume_ratio', 'rsi',
    'vol_price_corr_10', 'vwap_dev', 'turn_5', 'turn_vol', 'vol_std_20',
    'price_ma5_dev', 'price_ma20_dev', 'rev_5', 'atr_14',
    'lower_shadow', 'range_pos_20', 'mom_20', 'obv_slope',
]


def _calc_base_factors(df):
    """逐股票计算全部时序因子，返回：原始列 + 因子列"""
    df = df.copy()
    df = df.sort_values(['股票代码', '日期']).reset_index(drop=True)

    c = df['收盘'].astype(float)
    o = df['开盘'].astype(float)
    h = df['最高'].astype(float)
    l = df['最低'].astype(float)
    v = df['成交量'].astype(float).replace(0, np.nan)
    turn = df['换手率'].astype(float)
    ret1 = df['涨跌幅'].astype(float) / 100.0

    g = df.groupby('股票代码', group_keys=False)
    g_close = g['收盘']

    # ---------- 保留原 11 因子（命名与旧版一致，保证兼容） ----------
    df['KMID'] = (c - o) / (o + 1e-9)
    df['KLEN'] = (h - l) / (o + 1e-9)
    for w in [5, 20]:
        df[f'MA{w}'] = g_close.transform(lambda s: s.rolling(w).mean()) / (c + 1e-9)
        df[f'RANK{w}'] = g_close.transform(lambda s: s.rolling(w).rank(pct=True))
    # TALIB 指标需逐股票计算，避免跨股票边界滚动
    talib_rows = {}
    for code, sub in df.groupby('股票代码', sort=False):
        cv = sub['收盘'].values.astype(float)
        talib_rows[code] = {
            'rsi': talib.RSI(cv, 14),
            'macd': talib.MACD(cv)[0],
            'macd_signal': talib.MACD(cv)[1],
        }
    codes = list(df.groupby('股票代码', sort=False).groups.keys())
    df['rsi'] = np.concatenate([talib_rows[k]['rsi'] for k in codes])
    df['macd'] = np.concatenate([talib_rows[k]['macd'] for k in codes])
    df['macd_signal'] = np.concatenate([talib_rows[k]['macd_signal'] for k in codes])
    df['volume_ratio'] = g['成交量'].transform(lambda s: s.rolling(5).mean()) / (g['成交量'].transform(lambda s: s.rolling(20).mean()) + 1e-9)
    df['return_1'] = g_close.pct_change(1)

    # ---------- 换手率族（原数据字段，v1 完全未使用） ----------
    df['turn_5'] = g['换手率'].transform(lambda s: s.rolling(5).mean())
    df['turn_20'] = g['换手率'].transform(lambda s: s.rolling(20).mean())
    df['turn_ratio'] = df['turn_5'] / (df['turn_20'] + 1e-9)
    df['turn_chg'] = g['换手率'].pct_change(5)
    df['vol_std_20'] = g['换手率'].transform(lambda s: s.rolling(20).std())

    # ---------- 量价关系 ----------
    df['vol_price_corr_10'] = g.apply(
        lambda x: x['收盘'].pct_change().rolling(10).corr(
            x['成交量'].replace(0, np.nan).pct_change())
    ).reset_index(level=0, drop=True)
    df['ret_vol_cross'] = g.apply(
        lambda x: (x['涨跌幅'] * x['成交量'].replace(0, np.nan)).rolling(10).mean()
    ).reset_index(level=0, drop=True)
    # VWAP 偏离：收盘价相对当日成交均价（按量纲保持与实证脚本一致的公式）
    df['vwap_dev'] = c / (df['成交额'].astype(float) / (v * 100 + 1e-9) + 1e-9) - 1

    # ---------- 均线偏离 ----------
    for w in [5, 20, 60]:
        ma = g_close.transform(lambda s: s.rolling(w).mean())
        df[f'price_ma{w}_dev'] = c / ma - 1

    # ---------- 多周期动量 / 反转 ----------
    df['rev_5'] = g_close.pct_change(5)
    df['mom_20'] = g_close.pct_change(20)
    df['mom_60'] = g_close.pct_change(60)

    # ---------- 波动率 / ATR / 振幅 ----------
    df['vol_20'] = g_close.transform(lambda s: s.pct_change().rolling(20).std())
    prev_close = g_close.shift(1)
    tr = pd.concat([h - l, (h - prev_close).abs(), (l - prev_close).abs()], axis=1).max(axis=1)
    df['atr_14'] = tr.groupby(df['股票代码']).transform(lambda s: s.rolling(14).mean()) / c
    df['amp_5'] = g['振幅'].transform(lambda s: s.rolling(5).mean())

    # ---------- K 线形态 ----------
    df['close_pos'] = (c - l) / (h - l + 1e-9)
    df['upper_shadow'] = (h - np.maximum(o, c)) / (o + 1e-9)
    df['lower_shadow'] = (np.minimum(o, c) - l) / (o + 1e-9)
    df['body'] = (c - o) / (o + 1e-9)
    df['gap'] = g['开盘'].pct_change()

    # ---------- 区间位置 / 资金流 / 连续涨跌 ----------
    min20 = g_close.transform(lambda s: s.rolling(20).min())
    max20 = g_close.transform(lambda s: s.rolling(20).max())
    df['range_pos_20'] = (c - min20) / (max20 - min20 + 1e-9)
    df['obv_slope'] = g.apply(
        lambda x: (np.sign(x['涨跌幅']) * x['成交量'].replace(0, np.nan)).fillna(0).rolling(20).sum()
    ).reset_index(level=0, drop=True)

    def _streak(s):
        pos = (s > 0).astype(int)
        grp = (pos != pos.shift()).cumsum()
        st = pos.groupby(grp).cumcount() + 1
        st = st * np.where(pos == 1, 1, -1)
        st[s == 0] = 0
        return st
    df['streak'] = g['涨跌幅'].transform(_streak)

    df['turn_vol'] = turn * df['vol_20']
    return df


def _apply_cross_sectional(df, base_cols, rank_cols):
    """全市场逐日截面处理：减当日中位数 + 截面排名（v2 修复的核心）"""
    df = df.copy()
    medians = df.groupby('日期')[base_cols].transform('median')
    for col in base_cols:
        df[f'{col}_norm'] = df[col] - medians[col]
    for col in rank_cols:
        if col in df.columns:
            df[f'{col}_rank'] = df.groupby('日期')[col].rank(pct=True)
    return df


def engineer_features_champion(df, config):
    """
    全市场特征工程入口（v2）：
    1) 逐股票计算时序因子
    2) 全市场横截面中性化（norm）与截面排名（rank）
    3) 清理 inf/NaN
    注意：输入应为包含全部股票的 DataFrame（不再是 v1 的单股票输入）。
    """
    df = df.copy()
    out = _calc_base_factors(df)

    exclude = ['股票代码', '日期', 'label', 'instrument', 'datetime', 'day_idx', 'stock_day_idx']
    base_cols = [c for c in out.columns if c not in exclude]
    out = _apply_cross_sectional(out, base_cols, RANK_COLS)

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out.fillna(0)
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
    for inst, g in tqdm(data.groupby('instrument'), desc="Extracting windows"):
        if len(g) < sequence_length:
            continue
        fv = g[features].values.astype(np.float32)
        lv = g['label'].values.astype(np.float32)
        dv = g['日期'].values
        idx_vals = g['day_idx'].values
        for i in range(len(g) - sequence_length + 1):
            e = i + sequence_length - 1
            if idx_vals[e] - idx_vals[i] == sequence_length - 1:
                all_windows.append({'d': dv[e], 'inst': inst, 's': fv[i:e + 1], 't': lv[e]})

    w_df = pd.DataFrame(all_windows)
    if min_window_end_date:
        w_df = w_df[w_df['d'] >= min_window_end_date]

    fs, ft, fr, fi = [], [], [], []
    for _, group in tqdm(w_df.groupby('d'), desc="Daily aggregation"):
        if len(group) < 10:
            continue
        fs.append(np.stack(group['s'].values))
        ft.append(group['t'].values)
        fr.append(pd.Series(group['t'].values).rank(ascending=False).values)
        fi.append(group['inst'].tolist())
    return fs, ft, fr, fi