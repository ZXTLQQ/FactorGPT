# 2021–2026 文献、行业需求与训练路线

检索与复核日期：**2026-12-13**。优先采用原论文、会议/期刊页面和官方项目文档；不把卖方研报的二次转述收益当作本项目证据。五年窗口内文献与更早的方法学基础分开列出。

## 1. 前沿趋势判断

### 1.1 从单股票时序到跨股票关系与市场状态

HIST 将预定义概念、隐藏概念和个股特质信息拆分建模；MASTER 进一步交替聚合股票内与股票间信息，并用市场状态调节特征。它们的共同方向不是单纯堆叠层数，而是显式建模“股票之间如何共享信息”。A 股落地时，行业、概念和股票池必须带历史生效区间，图边不能用全样本相关性或当前成分回填。

### 1.2 从静态训练到非平稳环境适应

DDG-DA 先预测数据分布演变，再据此生成训练样本并训练预测模型。它代表了“分布漂移本身可以建模”的路线，但不应与简单滚动重训混为一谈。本仓库当前只实现滚动重训计划和时间衰减权重，`DDG_DA_STATUS.implemented=False`，没有宣称复现 DDG-DA。

### 1.3 长序列建模更重视 token 结构与归纳偏置

PatchTST 用 patch 和 channel-independent 设计处理长序列；iTransformer 将变量维反置为 token，以注意力描述变量间关系。两者说明时序 Transformer 的关键是表示单位与计算结构，而不是把语言模型直接套在价格上。通用时序基准结果不能外推为 A 股选股收益。

### 1.4 LLM 更适合研究流程，不是天然收益预测器

金融 LLM 综述将主要训练路线概括为领域继续预训练、指令微调和提示/RAG，并强调幻觉、隐私、效率和评测问题。Alpha-GPT 强调人机交互的 alpha 假设生成。对本项目而言，合理定位是：文献结构化、研究假设、受约束因子规格与审计辅助；模型不得直接读取评估期、执行任意代码或下单。

### 1.5 可复现性和多重检验是模型晋级条件

开源资产定价研究说明统一实现和数据口径的重要性。DSR、PBO、purged validation 虽早于五年窗口，却仍是防止“搜索越多、回测越漂亮”的基础设施。新模型应与简单线性/树基线在同一 PIT 数据、同一切分和同一成本下比较，并记录全部试验次数。

## 2. 近五年核心资料

| 年份 | 资料 | 类型与状态 | 对本项目的启示 |
|---|---|---|---|
| 2021/2022 | [HIST: A Graph-based Framework for Stock Trend Forecasting via Mining Concept-Oriented Shared Information](https://arxiv.org/abs/2110.13716) | 股票图建模论文，arXiv v2 2022 | 预定义概念+隐藏概念+个股信息；图数据需要 PIT |
| 2022 | [DDG-DA: Data Distribution Generation for Predictable Concept Drift Adaptation](https://arxiv.org/abs/2201.04038) | AAAI 2022 | 分布预测→样本生成→模型训练；当前仅列研究路线 |
| 2022 | [Open Source Asset Pricing / Chen & Zimmermann](https://www.openassetpricing.com/) | 可复现资产定价项目与论文 | 因子定义、数据和代码版本统一；新因子需与已知因子对照 |
| 2023 | [PatchTST: A Time Series is Worth 64 Words](https://arxiv.org/abs/2211.14730) | ICLR 2023 | patch 化长序列；作为后续序列骨干候选 |
| 2023 | [BloombergGPT: A Large Language Model for Finance](https://arxiv.org/abs/2303.17564) | 金融领域预训练论文 | 领域语料与通用能力平衡；不代表本项目需要从头训练 |
| 2023 | [FinGPT: Open-Source Financial Large Language Models](https://arxiv.org/abs/2306.06031) | 开源金融 LLM 路线 | 轻量适配与开放数据思想；引用和数据许可仍需审计 |
| 2023/2025 | [Alpha-GPT: Human-AI Interactive Alpha Mining for Quantitative Investment](https://arxiv.org/abs/2308.00016) | arXiv 2023，EMNLP 2025 System Demonstration | 人机交互假设生成；必须配合白名单、回测闸门和人工复核 |
| 2024 | [MASTER: Market-Guided Stock Transformer for Stock Price Forecasting](https://arxiv.org/abs/2312.15235) | AAAI 2024 | 市场门控、股票内/股票间交替聚合；当前未实现 |
| 2024 | [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625) | ICLR 2024 | 变量作为 token；通用时序结果不等于选股实证 |
| 2024 | [A Survey of Large Language Models in Finance (FinLLMs)](https://arxiv.org/abs/2402.02315) | 金融 LLM 综述 | 训练、评测、幻觉、隐私与效率的整体图谱 |
| 持续更新 | [Microsoft Qlib 官方文档](https://qlib.readthedocs.io/en/latest/) | 开源量化平台与官方文档 | Handler/Dataset/Model/Backtest/Recorder 分层参考；不是本项目性能来源 |

### 更早但不可省略的方法学基础

- Liu, Stambaugh & Yuan (2019), [Size and Value in China](https://doi.org/10.1016/j.jfineco.2019.03.008)：A 股规模与价值口径的本地化基准。
- Bailey & López de Prado (2014), [The Deflated Sharpe Ratio](https://doi.org/10.3905/jpm.2014.40.5.094)：多重试验与非正态收益下的 Sharpe 修正。
- Bailey et al. (2017), [The Probability of Backtest Overfitting](https://doi.org/10.21314/JCF.2016.322)：CSCV/PBO。
- López de Prado (2018), *Advances in Financial Machine Learning*：purge、embargo 与金融交叉验证。

## 3. 行业需求到工程模块的映射

| 行业需求 | 常见失败 | v2 工程响应 |
|---|---|---|
| 可复现研究 | 数据版本不明、随机种子和试验次数缺失 | 配置哈希、数据指纹、模型元数据、产物 SHA-256、试验闸门 |
| PIT 与全生命周期股票池 | 当前成分/行业/市值回填历史 | 公告生效、版本排序、历史成分区间、逐日协变量 |
| 可成交与容量 | 目标权重等同实际成交，忽略停牌/涨跌停 | 现金与持仓账本、参与率、部分成交、方向性限制、未成交记录 |
| 成本敏感性 | 只报告 gross 或把 commission 当摆设 | 佣金/最低佣金/印花税/过户费/滑点，gross/net 同报 |
| 风险与稳健性 | 单段 OOS、只报 Sharpe | walk-forward、confirmation、回撤、IR、Newey–West、DSR/PBO |
| 模型运维 | 未训练权重也输出分数，模型存档无版本 | 训练契约、fit 状态、seed、normalizer、history、存档恢复 |
| 漂移监控 | 上线后仍沿用固定样本假设 | 滚动重训计划和时间衰减工具；完整监控仍是后续工作 |
| LLM 治理 | 私有上下文/密钥落日志、评估集进入 prompt | 时间上下文白名单、严格 JSON、哈希 provenance、无代码/交易权限 |
| 数据与模型合规 | 数据授权和外部模型引用不清 | 明确输入责任、引用字段、模型/provider/知识截止记录 |

## 4. 深度学习训练方案

### 4.1 当前可运行基线

先运行 Ridge 与 HistGradientBoosting。它们提供低方差、低训练成本和明确对照，避免在错误标签上调复杂网络。训练标签是逐日截面标准化 rank，特征只使用当日及过去信息。

### 4.2 当前 PyTorch GRU

1. 按 symbol 构造过去 `lookback` 个观测的因果窗口。
2. 训练/验证日期由外部 walk-forward fold 指定，网络内部不随机切分。
3. normalizer 只拟合训练日期内的原始行。
4. 缺失值以 mask 表示，标准化后缺失位置归零，不用未来值填充。
5. AdamW、梯度裁剪、early stopping、固定 DataLoader generator 和确定性算法。
6. 保存配置、权重、normalizer、元数据和 history；未 fit 禁止 predict。

### 4.3 后续模型晋级顺序

1. **LightGBM/CatBoost 等强表格基线**：补充前先做时间与成本对照。
2. **PatchTST/iTransformer**：仅在序列长度和多变量关系确有需要时增加。
3. **HIST/MASTER**：先准备 PIT 行业/概念图与市场状态，再实现关系模型。
4. **DDG-DA**：单独复现分布预测和样本生成，不把滚动重训改名冒充。
5. 每次只改变一个主要因素，保存消融、所有试验和失败结果，以 confirmation 和净成本指标晋级。

## 5. 金融大模型训练与应用建议

### 5.1 不默认从头预训练

从零训练需要大规模授权语料、算力、数据去毒与系统评测，不是因子平台的前置条件。优先顺序为：受约束 API/本地模型 → 版本化 RAG → 小规模指令适配；只有明确领域差距和评测证据时才考虑继续预训练。

### 5.2 若进行 LoRA/SFT，必须采用时间化数据集

- 训练样本仅含指定知识截止日前公开且授权的材料；保存语料快照与许可证。
- 输出目标为严格 `FactorProposal`/研究摘要，而非“未来必涨股票”。
- 训练/验证/测试按时间切分，同一文档及其改写不能跨集合泄漏。
- 评测包含 JSON 合法率、白名单合法率、引用可核实率、语义一致性和人工审批通过率。
- 金融表现只在独立量化流程里评估；不能让 LLM 在 confirmation 上反复生成直到指标变好。
- 记录基座模型、适配器版本、prompt、知识截止、训练配置和全部随机种子。

### 5.3 RAG 与引用

RAG 文档需要版本、发布日期和来源。检索结果进入 prompt 前按时间边界过滤；模型生成 citation 后仍需 DOI/arXiv/出版方核验。当前代码只保证“引用字段存在且结构合法”，不保证引用真实，这是有意保留的人工/外部核验边界。

### 5.4 强化学习不作为默认路线

用回测收益直接做 LLM/GP 奖励会放大搜索过拟合和奖励投机。若未来采用，必须把搜索次数纳入 DSR/FDR，冻结独立确认集，限制算子/复杂度/换手，并保留所有失败试验。

## 6. 后续研究问题

- 图关系相对简单行业中性化是否有稳定增量，而非仅提高换手？
- 市场状态门控在不同波动/流动性状态下是否改善净成本表现？
- 时间衰减、滚动重训与真正分布生成各自的增量是多少？
- LLM 假设在引用真实性、原创性、复杂度和可交易性上的通过率分别是多少？
- 模型在不同数据源、复权口径、费用与参与率假设下是否保持方向一致？

这些问题都应由可复现实验回答，而不是由模型名称或单段高收益回答。
