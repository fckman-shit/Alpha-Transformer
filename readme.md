Alpha-Transformer: A-Share Quant Backtest Engine
基于 Pre-LN Transformer 与 ListNet 排序学习 (Learning to Rank) 的 A 股量化截面选股与高频回测系统。

本项目从零构建了完整的端到端量化研究流水线：包含自动化数据管道、197 维量价特征工程（截面中性化）、自研门控时序网络（GRN + Transformer）、多模型集成推理，以及内建严苛真实费率约束的向量化回测引擎。

核心架构与技术亮点
1. 深度时序网络架构 (model.py)
Pre-LN Transformer：针对 A 股极高噪声的横截面环境，采用 2 层 Pre-LN 结构的 Transformer 编码器，结合高 Dropout (0.5)，有效防止梯度消失与过拟合。

门控残差网络 (GRN & GLU)：创新性地在特征输入层与输出头引入 Gated Linear Unit 控制门机制，实现时序特征的选择性通过，抑制无效噪音的传播。

正交初始化 (Orthogonal Initialization)：对线性层权重执行严格的正交初始化，优化深度网络在复杂非凸损失曲面上的收敛路径。

2. Learning to Rank 截面选股 (train.py)
ListNet 损失函数：摒弃传统的 MSE 绝对收益回归，自定义 CrossSectionalRankingLoss。通过计算预测打分与真实收益率分布的 KL 散度 (KL Divergence)，直接优化个股在每日截面上的相对排序能力。

动态余弦退火：集成 CosineAnnealingWarmRestarts 学习率调度策略，增强模型跳出局部最优的能力。

3. 健壮的特征工程 (featurework.py)
197 维因子体系：集成基础量价动能、反转因子及 39 维高阶 TA-Lib 技术指标（MACD, RSI, Volatility 等）。

截面中性化处理 (Cross-sectional Neutralization)：每日特征值减去当日横截面中位数，强制剥离大盘系统性 Beta 波动，提取纯粹的 Alpha 信号。

严格的时序对齐：通过 day_idx 增量校验机制，杜绝由股票停牌、退市导致的序列断层与前视偏差（Look-ahead bias）。

4. 工业级真实回测引擎 (check.py)
精细化摩擦成本：打破“理想回测”幻觉，引擎严格计入万 2.5 交易佣金、万 5 印花税，并强制执行单笔最低 5 元的真实世界交易卡点。

Weekly 动能轮动：实现自动化的“周初开盘买入，周末开盘卖出”策略流水线，规避周末效应。

多维度绩效评估：自动生成资金净值曲线，计算包含最大回撤、夏普比率、年化收益率在内的核心指标矩阵。

1. 环境依赖配置
请确保本地已安装 Python 3.10+，并执行以下命令安装依赖：
pip install torch pandas numpy scikit-learn baostock matplotlib tqdm

2. 拉取行情数据
本项目默认针对沪深 300 标的池进行回测。执行数据爬虫脚本，获取数据（时间跨度自由调节）：
python get_stock_data.py
(注：数据将自动清洗并校验连续性，最终合并保存为 data/stock_data.csv)

3.处理训练数据
python data/change.py
生成train.csv文件

4. 模型训练
启动训练循环，模型将基于自定义配置自动执行早停策略并保存最优权重至 model/ 目录：
python train.py

5. 集成推理与全景回测
生成预测组合并直接进行扣除手续费后的真实资金曲线回测：
# 1. 运行推理，输出测试期交易信号
python test.py

# 2. 载入信号，生成回测账单及 equity_curve.png
python check.py

策略基准与提示
关于回测结果：由于本项目回测引擎强制计入“单笔最低 5 元”的佣金阈值，对于小资金配比（如等权拆分后的 1/N 小额交易）会产生极大的摩擦损耗，导致长周期绝对收益被压制。该现象符合 A 股真实量化实盘规律。

调优建议：在 check.py 中提升 initial_capital 本金以稀释固定手续费，或在 test.py 中加入大盘趋势过滤模块，夏普比率与净值曲线将得到显著改善。
Disclaimer: 本项目代码与模型结构仅供量化研究与学术探讨，不构成任何投资建议。实盘交易存在风险，后果自负。