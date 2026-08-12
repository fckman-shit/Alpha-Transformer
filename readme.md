# Alpha-Transformer v2（全方位升级版）

基于 Pre-LN Transformer 与 ListNet 排序学习（Learning to Rank）的 A 股量化截面选股与回测系统。

## 相比 v1 的关键升级

### 1. 特征体系：110 维（v1 实际仅 45 维，且截面中性化失效）
- **v1 重大 bug 已修复**：原特征工程把"截面中性化/排名"放在单只股票内执行，导致 `*_norm` 恒为 0、`*_rank` 恒为 1，从未真正生效。v2 改为在**全市场逐日截面**上执行"减当日中位数（norm）+ 截面排名（rank）"。
- 新增 26 个因子，最终 110 维 = 10 原始量价 + 37 时序因子 + 47 截面 norm + 16 截面 rank：
  - 换手率族（原数据字段完全未用）：`turn_5/turn_20/turn_ratio/turn_chg/turn_vol/vol_std_20`
  - 量价关系：`vol_price_corr_10`（实证最强因子）、`ret_vol_cross`、`vwap_dev`（唯一显著正因子）
  - 均线偏离：`price_ma5/20/60_dev`；多周期动量/反转：`rev_5/mom_20/mom_60`
  - 波动率族：`vol_20/atr_14/amp_5`；K 线形态：`close_pos/lower_shadow/upper_shadow/body/gap`
  - 区间位置 `range_pos_20`、资金流代理 `obv_slope`、连续涨跌 `streak`
- 因子方向实证结论（label=未来 4 日收益）：A 股短周期呈**强反转**特征，绝大多数量价因子 IC 为负；`vwap_dev` 是唯一显著正向因子。因子取号交给模型学习，模型已通过时间序列自动捕获方向。

### 2. 严格时间切分（训练 / 验证 / 回测互不重叠）
- `val_start_date` / `test_start_date` 配置化，回测期（默认 2025-01-01 之后）**完全不参与训练与验证**，杜绝"用验证期数据做回测"的过拟合。
- 标准化改用 `RobustScaler`（对因子离群值稳健），仅在训练段 fit。

### 3. 逐周滚动推理（v1 泄漏已修复）
- v1：只用最后 60 天推理一次，回测却拿该固定分数回测全期 → **严重未来信息泄漏**。
- v2 `test.py`：对回测期内每个交易周，用"截至该周最后交易日"的历史数据为全市场生成预测分数，输出 `output/scores_weekly.csv`（每周全市场分数）。
- 特征列严格按训练 `scaler.feature_names_in_` 对齐，训练/推理维度一致。

### 4. 逐周动态回测（v1 静态 Top5 已修复）
- v1：`check.py` 全期复用固定 `score_df.head(5)`，每周买卖的都是同一批股票。
- v2 `check.py`：每周使用**上一周**预测分数动态选 Top K，周一开盘买入、周五开盘卖出；计入佣金万 2.5（最低 5 元）+ 印花税万 5；输出周度 NAV、夏普、最大回撤、分年收益、资金曲线。

## 运行流程

```bash
# 1. 拉取/更新行情数据（baostock，沪深300）
python get_stock_data.py

# 2. 生成训练数据（data/train.csv）
python data/change.py

# 3. 训练（需 GPU 效果更佳；自动保存 model/best_model.pth + model/scaler.pkl）
cd code/src && python train.py

# 4. 逐周滚动推理，生成 output/scores_weekly.csv
python test.py

# 5. 逐周动态回测，生成 output/backtest_weekly.csv 与 equity_curve.png
python check.py

# 6. 快速验证最近区间（2026 年以来）
python check2.py
```

## 配置说明（code/src/config.py）

| 配置项 | 默认 | 说明 |
|---|---|---|
| `sequence_length` | 60 | 时序回溯窗口 |
| `feature_num` | 110 | 实际特征维度（动态由特征工程决定） |
| `val_start_date` | 2024-01-01 | 验证集开始（训练数据早于该日期） |
| `test_start_date` | 2025-01-01 | 回测期开始（该日期后不参与训练/验证） |
| `top_k` | 5 | 每周持仓股票数 |
| `initial_capital` | 200000.0 | 回测初始资金 |
| `model_file` | best_model.pth | 推理模型文件名（v2 起单模型，需重新训练） |

## 环境依赖

Python 3.10+，`pip install torch pandas numpy scikit-learn baostock matplotlib tqdm`，TA-Lib 建议源码安装（windows 可用预编译 wheel）。

> 提示：`model/` 下旧的 `best_model17/42/1024.pth` 基于 v1 的 45 维特征训练，与 v2 的 110 维特征**不兼容**，必须用 v2 代码重新训练后再推理。

## 免责声明

本项目代码与模型结构仅供量化研究与学术探索，不构成任何投资建议。实盘交易存在风险，后果自负。
## v2.1 更新（2026-08-12）

### 1. 训练提速与内存优化
- 新增内存友好数据集 `DayCrossSectionDataset`：只保存每股特征矩阵，按日截面切片构建样本。全市场训练内存占用从 v2.0 的约 19GB 窗口数组降至 **<0.5GB**，不再触发系统换页卡顿。
- 默认训练配置调整：`batch_size` 4→16、`num_epochs` 60→40（每 epoch 时间大幅缩短，总训练量基本持平）。
- 新增 `dataloader_workers` 配置项：默认 0（主进程加载），**任何环境直接可跑**。Docker 默认 `/dev/shm` 仅 64MB，若设 4 会因共享内存不足报 `Bus error / No space left on device`；需要并行加载提速时，先在 `docker-compose.yml` 的 app 服务下加 `shm_size: '2g'`，再改回 4。

### 2. 请用 GPU 训练（Windows 本地是 CPU 版 PyTorch，慢）
你的 Windows 本机 `pip install torch` 是 CPU 版，直接 `python train.py` 显示 `Training on Device -> cpu`，每 epoch 约 30 分钟。项目已内置 Docker GPU 环境（CUDA 12.1 + nvidia runtime）：

`ash
# 1) 启动 Docker Desktop（确认 WSL2 + NVIDIA 驱动就绪）
# 2) 构建并进入容器
cd C:\Users\21141\Desktop\app
docker compose build
docker compose run --rm app bash
# 3) 容器内训练 / 推理 / 回测（GPU 自动生效，日志显示 Training on Device -> cuda）
python3 /app/code/src/train.py
python3 /app/code/src/test.py
python3 /app/code/src/check.py
`

> 注意：v2.1 训练配置文件在 `code/src/config.py`，`dataloader_workers` 建议容器内保持 4。