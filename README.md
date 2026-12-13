# FactorGPT 2.0

**可审计、无隐性未来函数、成本可解释的 A 股多因子研究与训练平台。**

FactorGPT 2.0 是一次破坏性重构：旧版静态股票池、静态市值中性化、同日/滚动标签混用、无成本主指标、未训练随机 Transformer 和静默模板兜底均已移除。新版先保证研究证据可信，再增加模型复杂度。

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/ZXTLQQ/FactorGPT/actions/workflows/ci.yml/badge.svg)](https://github.com/ZXTLQQ/FactorGPT/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 核心能力

| 层 | 已实现 | 明确边界 |
|---|---|---|
| 数据 | 严格行情契约、显式单位/复权声明、PIT 财报与历史成分区间、四季 TTM、数据指纹 | 不附带被静态成分污染的“真实”历史数据；用户需接入有授权的数据 |
| 因子 | 因果量价/质量因子、逐日 MAD、z-score、行业与逐日市值中性化、注册表 | 未来数据扰动有回归测试；不使用当前行业/市值快照回填历史 |
| 标签 | 唯一前向收益入口，支持任意持有期与执行滞后；逐日截面 rank 标签 | 收盘信号禁止同一收盘成交 |
| 切分 | walk-forward、validation、`purge=lag+horizon`、embargo、独立 confirmation | 样本不足直接失败，不回退到全样本训练测试 |
| 模型 | Ridge、HistGradientBoosting；PyTorch 因果窗口 GRU、AdamW、early stopping、存档恢复 | 未训练模型不能推理；没有随机网络伪 alpha |
| 组合 | 多头 top-k、权重/行业上限、持仓漂移、现金、部分成交、参与率、停牌和涨跌停约束 | 不做空；日频收盘模型；允许碎股，未模拟整手 |
| 成本 | 双边佣金、最低佣金、卖方印花税、双边过户费、双边滑点；gross/net | 不声称覆盖所有市场冲击与实盘撮合细节 |
| 统计 | IC/RankIC/ICIR、收益风险指标、Newey–West、BH-FDR、DSR、CSCV/PBO | 闸门不是盈利保证；单模型无法产生有意义的 PBO 分布 |
| LLM | OpenAI-compatible 客户端、严格 JSON、字段/算子白名单、强制引用、时间上下文隔离、哈希审计 | 仅生成研究假设；不执行代码、不下单、不接触评估集；失败不模板兜底 |

## 信息时钟

所有模块共享同一约定：信号在交易日 \(t\) 收盘后形成，在 \(t+lag\) 收盘入场，持有 \(h\) 个交易观测后退出：

\[
R_{t,lag,h}=\frac{P_{t+lag+h}}{P_{t+lag}}-1,\qquad lag\ge 1.
\]

组合权重的日期是**实际执行日**，不是信号日。任何模块都不再自行定义另一套“未来收益”。

## 快速开始

```bash
git clone https://github.com/ZXTLQQ/FactorGPT.git
cd FactorGPT
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -U pip
pip install -e ".[dev]"
pytest -q
factorgpt demo --config config.yaml --output runs
```

无需网络、API key 或外部数据。演示使用**明确标记的合成数据**，输出不能解释为真实市场业绩。

查看因子目录或检查自己的行情文件：

```bash
factorgpt factors
factorgpt validate-data --bars /path/bars.parquet \
  --volume-unit shares --amount-unit CNY --price-adjustment none
```

单位不会根据数值大小猜测。`volume` 统一为股，`amount` 统一为人民币元。

## 实验产物

每次运行生成一个独立目录：

```text
runs/<experiment_id>/
├── config.json                 # 完整配置
├── manifest.json               # 数据指纹、配置哈希、模型元数据、产物 SHA-256
├── folds.json                  # 每个训练/验证/测试/确认区间及 purge/embargo
├── metrics.json                # 严格 JSON；不可估值为 null，不伪装成 0/NaN
├── predictions.parquet         # walk_forward 与 confirmation 分开标记
├── walk_forward_daily.csv
├── confirmation_daily.csv
├── confirmation_trades.csv     # 实际成交、费用、部分成交状态
├── model.joblib                # 或 PyTorch model/ 目录
└── report.md
```

默认拒绝覆盖已有实验；确需重跑时显式添加 `--overwrite`。推荐为新实验使用新 `experiment_id`。

## 接入真实数据

准备三个 CSV 或 Parquet 文件：

1. `bars`：`date,symbol,open,high,low,close,volume,amount`，可含逐日 `industry,market_cap,tradable,limit_up,limit_down,is_st,list_date`。
2. `announcements`：`symbol,report_date,ann_date,value`，可含 `version`；`value` 为对应报告期指标。
3. `membership`：`symbol,start_date,end_date`；`end_date` 可为空，区间按历史生效日期展开。

```yaml
experiment_id: csi300_ridge_v1
output_dir: runs
factors: [momentum_20_5, reversal_5, volatility_20, amihud_20, quality_roe]
data:
  source: files
  bars_path: /data/bars.parquet
  announcements_path: /data/roe_announcements.parquet
  membership_path: /data/index_membership.parquet
  volume_unit: shares
  amount_unit: CNY
  price_adjustment: backward
  vwap_adjustment: backward
split:
  train_size: 500
  validation_size: 60
  test_size: 60
  n_splits: 4
  execution_lag: 1
  horizon: 5
  embargo: 5
  confirmation_size: 120
model: {kind: ridge, seed: 42, options: {alpha: 10.0}}
```

随后运行：

```bash
factorgpt run --config /path/experiment.yaml
```

只有 `ann_date` 生效后的财报才能进入特征；只有历史区间内的成分股才能进入对应日期的宇宙。schema 校验通过不代表数据完整性、授权或 PIT 覆盖已经得到证明。

## PyTorch 序列训练

```bash
pip install -e ".[sequence]"
```

```yaml
model:
  kind: gru
  seed: 42
  options:
    lookback: 32
    hidden_size: 32
    num_layers: 1
    learning_rate: 0.001
    batch_size: 64
    max_epochs: 30
    patience: 4
    device: cpu
```

GRU 使用同一股票当前及过去的窗口，缺失 mask 与特征一并输入；标准化仅拟合训练区间，验证日期由外部切分传入。保存目录包含网络配置、权重、normalizer、训练元数据和 history。

## 受限 LLM 研究副驾

核心回测不依赖 LLM。`propose` 只请求带引用的结构化因子假设：

```bash
export OPENAI_API_KEY="..."
factorgpt propose "提出一个低换手的量价研究假设" \
  --base-url https://api.openai.com/v1 \
  --model-name your-model --provider openai \
  --knowledge-cutoff 2024-12-31 \
  --search-start 2021-01-01 --search-end 2024-12-31 \
  --train-start 2020-01-01 --train-end 2022-12-31
```

输出需通过严格 JSON、引用、字段和算子白名单校验。模型引用仍需人工或独立文献工具核实；schema 中存在引用字段不等于引用为真。审计日志只保存请求/响应哈希，不保存 key 或原文。

## 文档

- [架构与研究流程](docs/architecture.md)
- [2021–2026 文献、行业需求与模型训练路线](docs/research.md)
- [数据契约与真实数据验收清单](docs/data-contract.md)
- [从 v1 迁移](docs/migration.md)

## 项目结构

```text
src/factorgpt/
├── data/          # schema、PIT、历史成分、文件输入、合成验收数据
├── factors/       # 因子协议、注册表、因果实现、逐日预处理
├── models/        # sklearn 基线、PyTorch GRU、滚动重训工具
├── backtest/      # 权重、成本、现金/持仓/成交引擎
├── validation/    # 指标、时间切分、DSR/PBO/FDR/Newey–West
├── llm/           # 严格 schema、时间隔离、客户端、provenance
├── config.py      # 严格 YAML 配置
├── experiment.py  # 唯一端到端研究流程
└── cli.py         # run/demo/validate-data/propose
tests/             # 单元与端到端回归测试
```

## 尚未实现

实时交易、融券/做空、整手与最优委托、完整公司行为账本、HIST/MASTER/iTransformer 生产实现、LLM 微调流水线均未被伪装成已完成功能。后续模型必须先通过同一数据、切分、成本和确认集闸门。

## 贡献与免责声明

提交前运行 `pytest -q` 与 `ruff check src tests`。改动标签、日期、成本或成交语义时必须增加反例测试。项目采用 [MIT License](LICENSE)。

**仅用于研究与软件工程验证，不构成投资建议。历史或合成回测不代表未来收益。**
