# 从 FactorGPT v1 迁移

v2 是破坏性重构，不提供旧接口的伪兼容层。

## 1. 为什么删除旧结果

旧版默认离线池是当前成分股的历史行情，行业和市值是单一快照；多持有期标签、筛选目标和执行时点也不统一。旧 IC、Sharpe、分组收益和“真实数据验证”因此不能作为可靠研究证据。v2 不迁移这些结果，也不把旧缓存改名为新基准。

## 2. 入口映射

| v1 | v2 |
|---|---|
| `python run_agent.py ...` | `factorgpt propose ...` 只生成受限假设；`factorgpt run` 执行可复现实验 |
| `demo_sim.py` | `factorgpt demo --config config.yaml` |
| `src/engine/backtest.py` | `factorgpt.labels` + `factorgpt.backtest` |
| `src/mining/panel.py` | `factorgpt.data.schema` + `factorgpt.data.pit` |
| `src/mining/split.py` | `factorgpt.validation.splits` |
| 随机初始化 Transformer 因子 | 已删除；使用 `factorgpt.models.sequence.GRURegressor` 真正训练 |
| Streamlit 21 页单体应用 | 当前改为可测试 CLI 与结构化产物；UI 应作为后续薄层，不拥有研究逻辑 |
| ChromaDB/模板兜底/多源静默回退 | 已删除；外部服务失败显式报错 |
| 随仓库分发的静态“真实”离线池 | 已删除；改为显式 synthetic 或用户提供 PIT 文件 |

## 3. 数据迁移

旧 parquet 不能只做列名转换就直接使用。必须补齐：

1. 历史成分区间和退出/退市股票；
2. 逐日行业和市值；
3. 财报实际公告日与版本；
4. 成交量、成交额单位及复权口径；
5. 停牌、ST、涨跌停等交易状态。

完成后再按 `docs/data-contract.md` 验收。

## 4. 研究流程迁移

旧因子公式可以人工迁移，但应实现 `Factor` 协议、声明 lookback/execution_lag/source，并添加“未来扰动不改变过去值”的测试。不要直接复制旧模板中的收益对齐逻辑。

旧 LLM prompt 和学习库不应直接注入 confirmation 区间表现。新 prompt 只能携带文献检索期与训练期上下文；模型生成引用仍需独立核实。

## 5. 实验产物迁移

建议保留旧仓库 Git 历史供审计，但不要复用旧指标作为新 baseline。v2 的 baseline 应在同一 PIT 数据、同一切分、同一成本下重跑，并使用新的 `experiment_id`。
