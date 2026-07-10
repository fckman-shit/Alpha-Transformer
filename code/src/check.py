import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

def calculate_trading_fee(trade_amount, is_sell=False):
    """
    计算交易成本 (严格执行单笔最低 5 元限制)
    佣金: 万分之2.5 (最低5元)
    印花税: 万分之5 (仅卖出收取)
    """
    commission = max(trade_amount * 0.00025, 5.0)
    stamp_duty = trade_amount * 0.0005 if is_sell else 0.0
    return commission + stamp_duty

def run_weekly_backtest(csv_path, initial_capital=100000.0):
    print(f"正在加载数据: {csv_path} ...")
    df = pd.read_csv(csv_path, usecols=['股票代码', '日期', '开盘', '收盘'])
    df['日期'] = pd.to_datetime(df['日期'])
    
    # 按照 "年份-第几周" 对数据进行自然周划分 (周一到周日为一周)
    df['年份-周'] = df['日期'].dt.strftime('%Y-%W')
    weeks = sorted(df['年份-周'].unique())
    
    capital = initial_capital
    weekly_records = []
    
    print("开始执行【周一开盘买, 周五开盘卖】回测逻辑...\n")
    
    for week in weeks:
        week_data = df[df['年份-周'] == week]
        trading_days = sorted(week_data['日期'].unique())
        
        # 如果这一周只有一个交易日，无法完成买卖闭环，则跳过
        if len(trading_days) < 2:
            continue
            
        # 智能识别：本周的第一个交易日(通常是周一) 和 最后一个交易日(通常是周五)
        first_day = trading_days[0]
        last_day = trading_days[-1]
        
        # --- 1. 获取本周模型选股信号 ---
        # TODO: 实际应用时，这里应替换为您模型周末跑出来的预测结果
        # 此处模拟：随机选出本周初有行情的 5 只股票，等权均分资金
        available_stocks = week_data[week_data['日期'] == first_day]['股票代码'].tolist()
        if len(available_stocks) < 5:
            continue
        top_5_stocks = np.random.choice(available_stocks, 5, replace=False)
        
        start_capital = capital
        target_amount_per_stock = capital * 0.2  # 1/N 策略，每只分配 20%
        
        # --- 2. 交易日 1：【开盘买入】 ---
        first_day_prices = week_data[week_data['日期'] == first_day].set_index('股票代码')['开盘'].to_dict()
        positions = {}
        
        for code in top_5_stocks:
            if code in first_day_prices:
                buy_price = first_day_prices[code]
                # 计算可买股数（按 100 的整数倍，即整手买入）
                volume = int(target_amount_per_stock / buy_price // 100 * 100)
                
                if volume > 0:
                    trade_amount = volume * buy_price
                    fee = calculate_trading_fee(trade_amount, is_sell=False)
                    capital -= (trade_amount + fee)
                    positions[code] = volume
                    
        # --- 3. 交易日 5：【开盘卖出】 ---
        last_day_prices = week_data[week_data['日期'] == last_day].set_index('股票代码')['开盘'].to_dict()
        
        for code, volume in positions.items():
            # 正常情况下按周五开盘价卖出
            if code in last_day_prices and not pd.isna(last_day_prices[code]):
                sell_price = last_day_prices[code]
            else:
                # 异常处理：万一周五停牌没数据，暂时按周四收盘价或原价强平计算
                sell_price = first_day_prices[code] 
            
            trade_amount = volume * sell_price
            fee = calculate_trading_fee(trade_amount, is_sell=True)
            capital += (trade_amount - fee)
            
        # --- 4. 统计本周战绩 ---
        weekly_return = (capital - start_capital) / start_capital
        
        weekly_records.append({
            '周份': week,
            '买入日 (周初)': first_day.strftime('%Y-%m-%d'),
            '卖出日 (周末)': last_day.strftime('%Y-%m-%d'),
            '期初资金': round(start_capital, 2),
            '期末资金': round(capital, 2),
            '本周盈利率': f"{weekly_return * 100:.2f}%",
            '累计净值': round(capital / initial_capital, 4)
        })

    # 生成最终报表
    result_df = pd.DataFrame(weekly_records)
    
    # 打印最后 10 周的战绩明细供快速预览
    print("-" * 80)
    print("📋 最近 10 周战绩明细:")
    print("-" * 80)
    print(result_df.tail(10).to_string(index=False))
    print("-" * 80)
    
    # 计算整体汇总指标
    total_weeks = len(result_df)
    win_weeks = len(result_df[result_df['本周盈利率'].str.replace('%', '').astype(float) > 0])
    win_rate = win_weeks / total_weeks if total_weeks > 0 else 0
    final_net_value = result_df['累计净值'].iloc[-1]
    
    print("\n📊 策略全局指标:")
    print(f"回测总周数: {total_weeks} 周")
    print(f"按周胜率:   {win_rate * 100:.2f}% ({win_weeks}胜 / {total_weeks-win_weeks}负)")
    print(f"最终净值:   {final_net_value:.4f}")
    print(f"总盈利率:   {(final_net_value - 1) * 100:.2f}%")
    
    # 保存完整的周战绩 CSV 到 src 目录下
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_csv = os.path.join(current_dir, 'weekly_report.csv')
    result_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"\n✅ 完整的逐周资金账单已保存至: {output_csv}")

if __name__ == "__main__":
    # 动态获取 app/data/train.csv 路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.abspath(os.path.join(current_dir, '../../data/train.csv'))
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到数据文件，请检查路径: {csv_path}")
        
    run_weekly_backtest(csv_path, initial_capital=200000.0)