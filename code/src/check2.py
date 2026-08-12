# -*- coding: utf-8 -*-
"""
check2.py（v2）：最近区间快速回测入口
复用 check.py 的回测引擎，默认只回测 2026 年以来（最新一段），便于快速验证新分数。
"""
import os
from check import run_backtest_with_scores


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.normpath(os.path.join(base_dir, '../../data/train.csv'))
    scores_path = os.path.normpath(os.path.join(base_dir, '../../output/scores_weekly.csv'))

    if os.path.exists(data_path) and os.path.exists(scores_path):
        run_backtest_with_scores(data_path, scores_path, start_date='2026-01-01')
    else:
        print(f"错误: 文件不存在！\n数据路径: {data_path}\n分数路径: {scores_path}")