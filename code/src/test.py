import pandas as pd
import numpy as np
import torch
import joblib
import os
from config import config
from model import StockTransformer
from featurework import engineer_features_champion

def ensemble_predict():
    """
    多模型集成推理：结合时序 Transformer 与横截面特征中性化。
    支持 Docker 容器化环境的自动化路径对齐。
    """
    # --- 1. 运行环境配置 
    if os.path.exists('/app/data'):
        # 生产环境/Docker 容器路径规范
        BASE_DATA_DIR = '/app/data'
        BASE_MODEL_DIR = '/app/model'
        BASE_OUTPUT_DIR = '/app/output'
    else:
        # 开发调试环境路径映射
        current_dir = os.path.dirname(os.path.abspath(__file__))
        BASE_DATA_DIR = os.path.abspath(os.path.join(current_dir, "../../data"))
        BASE_MODEL_DIR = os.path.abspath(os.path.join(current_dir, "../../model"))
        BASE_OUTPUT_DIR = os.path.abspath(os.path.join(current_dir, "../../output"))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 权重加载清单：采用多种子集成策略以平滑预测方差
    scaler_path = os.path.join(BASE_MODEL_DIR, "scaler.pkl")
    model_files = ["best_model17.pth", "best_model42.pth", "best_model1024.pth"]
    
    # 自动校验环境完整性
    for f in model_files:
        if not os.path.exists(os.path.join(BASE_MODEL_DIR, f)):
            print(f"Error: Missing weight file {f} in {BASE_MODEL_DIR}")
            return

    print(f"Info: Loading robust scaler and {len(model_files)} ensemble models...")
    scaler = joblib.load(scaler_path)
    
    # --- 2. 数据准备与特征工程 (Data Pipeline) ---
    # 推理时读取最新的行情数据挂载点
    data_path = os.path.join(BASE_DATA_DIR, "train.csv")
    if not os.path.exists(data_path):
        print(f"Error: Data source not found at {data_path}")
        return
        
    df = pd.read_csv(data_path)
    df['日期'] = pd.to_datetime(df['日期'])
    
    # 提取最近一个完整的回顾窗口数据
    test_df = df.groupby('股票代码').tail(config['sequence_length'] + 20).reset_index(drop=True)
    all_stocks = sorted(test_df['股票代码'].unique())
    
    print("Log: Executing cross-sectional neutralization and feature engineering...")
    processed = engineer_features_champion(test_df, config)
    
    # 因子选取与数据标准化
    exclude = ['股票代码','日期','label','instrument','datetime','day_idx','stock_day_idx']
    feats = [c for c in processed.columns if c not in exclude]
    
    # 严格遵循训练集的特征分布进行变换
    processed[feats] = scaler.transform(processed[feats].fillna(0))
    
    # 构造 Transformer 输入张量 (Batch, Stocks, Seq, Feats)
    input_list, valid_stocks = [], []
    for sid in all_stocks:
        stock_data = processed[processed['股票代码'] == sid].sort_values('日期').tail(config['sequence_length'])
        if len(stock_data) == config['sequence_length']:
            input_list.append(stock_data[feats].values)
            valid_stocks.append(sid)
            
    input_tensor = torch.FloatTensor(np.array(input_list)).unsqueeze(0).to(device)
    
    # --- 3. 集成推理逻辑 (Model Ensemble) ---
    print(f"Log: Running ensemble inference for {len(valid_stocks)} instruments...")
    all_model_scores = []
    # 初始化模型架构
    base_model = StockTransformer(len(feats), config, 300).to(device)
    
    for m_file in model_files:
        path = os.path.join(BASE_MODEL_DIR, m_file)
        print(f" -> Loading model state: {m_file}")
        base_model.load_state_dict(torch.load(path, map_location=device))
        base_model.eval()
        
        with torch.no_grad():
            # 获取个股的排序概率得分
            scores = base_model(input_tensor).squeeze(0).cpu().numpy()
            all_model_scores.append(scores)
            
    # 计算集成平均得分，增强结果稳健性
    final_scores = np.mean(all_model_scores, axis=0)
    
    # --- 4. 生成提交文件 (Output Generation) ---
    results = pd.DataFrame({'stock_id': valid_stocks, 'score': final_scores})
    results = results.sort_values('score', ascending=False).reset_index(drop=True)
    
    # 选取得分最高的 Top 5 股票，进行 1/N 均衡配置
    top5 = results.head(5).copy()
    top5['weight'] = 0.2 
    
    # 输出结果
    final_save_path = os.path.join(BASE_OUTPUT_DIR, "result.csv")
    
    # 最终保存核心字段
    save_cols = ['stock_id', 'weight']
    top5[save_cols].to_csv(final_save_path, index=False)
    
    print(f"\nSuccess: Inference completed.")
    print(top5[save_cols])
    print(f"Output saved to: {final_save_path}")

if __name__ == "__main__":
    import multiprocessing as mp
    try: mp.set_start_method('spawn', force=True)
    except RuntimeError: pass
    ensemble_predict()