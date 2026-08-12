# -*- coding: utf-8 -*-
"""
回测引擎（v2 全方位升级版）
- 逐周动态选股：每周使用"上一周"模型预测分数选 Top K，周一开盘买入、周五开盘卖出。
  修复 v1 泄漏：v1 全期复用固定的 head(5) 分数（用未来信息回测历史）。
- 成本模型：佣金万 2.5（最低 5 元）+ 印花税万 5（仅卖出）。
- 输出：周度 NAV / 收益率、夏普、最大回撤、分年收益、资金曲线图。
"""
import pandas as pd
import numpy as np
import os
from config import config


def calculate_trading_fee(trade_amount, is_sell=False):
    """交易成本: 佣金万 2.5(最低 5 元) + 印花税万 5(仅卖出)"""
    commission = max(trade_amount * 0.00025, 5.0)
    stamp_duty = trade_amount * 0.0005 if is_sell else 0.0
    return commission + stamp_duty


def calculate_metrics(result_df):
    """夏普比率（周频年化）和最大回撤"""
    returns = result_df['周收益率'].astype(float)
    sharpe = (returns.mean() / returns.std()) * np.sqrt(52) if returns.std() != 0 else 0
    nav = result_df['累计净值']
    drawdown = (nav - nav.cummax()) / nav.cummax()
    max_dd = drawdown.min()
    return sharpe, max_dd


def calc_annual_return(year_df):
    """按年度内周净值计算年化收益率"""
    if len(year_df) == 0:
        return np.nan, np.nan
    nav_start = year_df.iloc[0]['累计净值']
    nav_end = year_df.iloc[-1]['累计净值']
    period_return = (nav_end / nav_start) - 1
    weeks_count = len(year_df)
    if weeks_count > 0:
        annualized = (1 + period_return) ** (52 / weeks_count) - 1
    else:
        annualized = np.nan
    return period_return, annualized


def run_backtest_with_scores(data_path, scores_path, initial_capital=None, top_k=None, start_date=None,
                             save_path=None, plot_path=None):
    if initial_capital is None:
        initial_capital = config.get('initial_capital', 200000.0)
    if top_k is None:
        top_k = config.get('top_k', 5)
    if start_date is None:
        start_date = config.get('test_start_date', '2025-01-01')
    start_date = pd.to_datetime(start_date)

    print(f"正在加载数据: {data_path} ...")
    df = pd.read_csv(data_path)
    df['日期'] = pd.to_datetime(df['日期'])
    df['week'] = df['日期'].dt.strftime('%Y-%W')
    df['年份'] = df['日期'].dt.year
    df = df[df['日期'] >= start_date].copy()

    print(f"正在加载每周预测分数: {scores_path} ...")
    scores = pd.read_csv(scores_path)
    scores['date'] = pd.to_datetime(scores['date'])
    scores['week'] = scores['date'].dt.strftime('%Y-%W')
    score_by_week = {wk: g for wk, g in scores.groupby('week')}
    print(f"已加载 {len(scores)} 条预测记录，覆盖 {len(score_by_week)} 周。")

    capital = initial_capital
    weekly_records = []
    weeks = sorted(df['week'].unique())
    prev_week = None
    n_traded_weeks = 0

    print(f"回测区间：{df['日期'].min().date()} ~ {df['日期'].max().date()}，Top {top_k}，每周期权等权\n")

    for wk in weeks:
        week_data = df[df['week'] == wk]
        trading_days = sorted(week_data['日期'].unique())
        if len(trading_days) < 2:
            prev_week = wk
            continue

        # 核心修复：使用"上一周"的预测分数选股，避免未来信息
        if prev_week is None or prev_week not in score_by_week:
            prev_week = wk
            continue
        week_scores = score_by_week[prev_week].sort_values('score', ascending=False)
        top_codes = week_scores.head(top_k)['stock_id'].tolist()

        start_capital = capital
        positions = {}
        first_day, last_day = trading_days[0], trading_days[-1]

        # 周一开盘买入（等权，整手 100 股）
        prices_start = week_data[week_data['日期'] == first_day].set_index('股票代码')['开盘']
        budget = capital / top_k
        for code in top_codes:
            if code not in prices_start.index:
                continue
            buy_price = prices_start[code]
            volume = int(budget / buy_price // 100 * 100)
            if volume <= 0:
                continue
            trade_amt = volume * buy_price
            total_cost = trade_amt + calculate_trading_fee(trade_amt, False)
            if total_cost > capital:
                continue
            capital -= total_cost
            positions[code] = volume

        # 周五开盘卖出
        prices_end = week_data[week_data['日期'] == last_day].set_index('股票代码')['开盘']
        for code, volume in positions.items():
            sell_price = prices_end.get(code, prices_start.get(code))
            trade_amt = volume * sell_price
            capital += (trade_amt - calculate_trading_fee(trade_amt, True))

        weekly_return = (capital - start_capital) / start_capital if start_capital else 0.0
        n_traded_weeks += 1
        weekly_records.append({
            '周份': wk,
            '年份': first_day.year,
            '累计净值': capital / initial_capital,
            '周收益率': f"{weekly_return * 100:.2f}%",
        })
        prev_week = wk

    if len(weekly_records) == 0:
        print("警告：没有生成任何周度交易记录（检查 scores_weekly.csv 与回测起始日期）！")
        return

    res_df = pd.DataFrame(weekly_records)
    res_df['周收益率'] = res_df['周收益率'].str.replace('%', '').astype(float) / 100

    sharpe, mdd = calculate_metrics(res_df)
    total_return = res_df['累计净值'].iloc[-1] - 1
    n_weeks = len(res_df)
    annualized = (1 + total_return) ** (52 / n_weeks) - 1 if n_weeks > 0 else 0
    win_rate = (res_df['周收益率'] > 0).mean()

    print("===== 全部周度明细 =====")
    print(res_df.to_string(index=False))

    print("\n===== 分年度收益统计 =====")
    annual_result_list = []
    for year, group in res_df.groupby('年份'):
        group = group.sort_values('周份')
        period_ret, ann_ret = calc_annual_return(group)
        annual_result_list.append({
            '年份': year,
            '交易周数': len(group),
            '年度区间收益率': f"{period_ret * 100:.2f}%",
            '年化收益率': f"{ann_ret * 100:.2f}%",
        })
    annual_df = pd.DataFrame(annual_result_list)
    print(annual_df.to_string(index=False))

    print("\n===== 全区间总体指标 =====")
    print(f"初始资金={initial_capital:.0f}, TopK={top_k}, 交易周数={n_weeks}/{n_traded_weeks}")
    print(f"累计收益率={total_return * 100:.2f}%, 年化收益率={annualized * 100:.2f}%")
    print(f"夏普比率={sharpe:.2f}, 最大回撤={mdd:.2%}, 周胜率={win_rate:.1%}")

    # 保存明细与资金曲线
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        res_df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"周度明细已保存: {save_path}")
    if plot_path:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 5))
            plot_dates = pd.to_datetime(res_df['周份'].astype(str) + '-1', format='%Y-%W-%w')
            plt.plot(plot_dates, res_df['累计净值'], linewidth=1.2)
            plt.title(f"Equity Curve (Top{top_k}, fee-inclusive)")
            plt.ylabel("NAV")
            plt.grid(alpha=0.3)
            os.makedirs(os.path.dirname(plot_path), exist_ok=True)
            plt.savefig(plot_path, dpi=130, bbox_inches='tight')
            plt.close()
            print(f"资金曲线已保存: {plot_path}")
        except Exception as e:
            print(f"画图跳过（matplotlib 不可用）: {e}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.normpath(os.path.join(base_dir, '../../data/train.csv'))
    scores_path = os.path.normpath(os.path.join(base_dir, '../../output/scores_weekly.csv'))
    save_path = os.path.normpath(os.path.join(base_dir, '../../output/backtest_weekly.csv'))
    plot_path = os.path.normpath(os.path.join(base_dir, '../../output/equity_curve.png'))

    if os.path.exists(data_path) and os.path.exists(scores_path):
        run_backtest_with_scores(data_path, scores_path, save_path=save_path, plot_path=plot_path)
    else:
        print(f"错误: 文件不存在！\n数据路径: {data_path}\n分数路径: {scores_path}")