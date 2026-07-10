config = {
    # 基础路径配置
    'data_path': '/app/data',
    'output_dir': '/app/model', 

    # 样本窗口：回顾 60 个交易日的历史量价序列
    'sequence_length': 60,
    'feature_num': 197,  # 因子特征维数 (基础量价 + 衍生技术指标)

    # Transformer 架构超参：采用 2 层 Pre-LN 结构以稳定 Alpha 信号提取
    'd_model': 128,
    'nhead': 4,
    'num_layers': 2, 
    'dim_feedforward': 512,
    'dropout': 0.5,      # 针对 A 股截面高噪声环境设置的高 Dropout

    # 训练策略参数
    'batch_size': 4,     
    'num_epochs': 60,
    'learning_rate': 2e-5,
    'max_grad_norm': 0.5, # 梯度裁剪，防止 ListNet 损失函数计算中的梯度爆炸问题
    'weight_decay': 2e-2,

    # 排序模型细节
    'temperature': 0.5,  # ListNet 概率映射的温度系数
    'seed': 17,          # 选用的特定随机种子，确保实验结果的确定性与可复现性
}