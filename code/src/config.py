# -*- coding: utf-8 -*-
config = {
    # 基础路径配置
    'data_path': './data',
    'output_dir': './model',

    # 样本窗口：回溯 60 个交易日的历史量价序列
    'sequence_length': 60,
    # v2 实际特征维度（动态核正：10 原始量价 + 37 时序因子 + 47 截面norm + 16 截面rank = 110）
    'feature_num': 110,

    # Transformer 架构超参：2 层 Pre-LN 结构
    'd_model': 128,
    'nhead': 4,
    'num_layers': 2,
    'dim_feedforward': 512,
    'dropout': 0.5,

    # 训练策略参数
    'batch_size': 16,   # v2.1: 提高 batch 以降低每 epoch 梯度步数（原 4 → 18万步/epoch 过慢）
    'num_epochs': 40,   # v2.1: 配合早停，控制总训练时长
    'learning_rate': 2e-5,
    'max_grad_norm': 0.5,
    'weight_decay': 2e-2,

    # 排序模型细节
    'temperature': 0.5,
    'seed': 17,

    # v2：严格时间切分（训练 / 验证 / 回测互不重叠）
    'val_start_date': '2024-01-01',    # 验证集开始日期
    'test_start_date': '2025-01-01',   # 回测期开始日期（该日期之后的数据不参与训练与验证）

    # v2：回测引擎配置
    'top_k': 5,                         # 每周持仓股票数
    'initial_capital': 200000.0,        # 初始资金
    'model_file': 'best_model.pth',     # 推理模型文件名（v2 起使用单模型）
    'dataloader_workers': 0,
}