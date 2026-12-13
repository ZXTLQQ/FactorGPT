# 架构与研究流程

## 1. 设计原则

FactorGPT 2.0 把“结果是否可信”置于“模型是否先进”之前。平台有五个不可绕过的约束：

1. **信息可得性**：财报按公告生效日使用，成分股按历史区间使用，行业和市值必须是逐日数据。
2. **交易时钟**：收盘信号至少延迟一个交易观测执行，标签只由 `factorgpt.labels.forward_returns` 生成。
3. **样本外纪律**：预处理、拟合、早停和调参不得读取 confirmation；样本不足不能退回全样本。
4. **经济可成交性**：费用、滑点、现金、持仓漂移、停牌、涨跌停和参与率进入同一组合账本。
5. **审计优先**：配置、数据、模型、切分、预测、成交和指标均落盘；非有限数值不得写入 JSON 数值字段。

## 2. 数据流

```text
授权行情 + 财报公告 + 历史成分区间
                 │
                 ▼
       严格 schema / 单位 / 复权契约
                 │
                 ▼
       PIT 投影 + 当日宇宙 + 数据指纹
                 │
                 ▼
       因果因子 → 当日 MAD → 中性化 → z-score
                 │
                 ▼
       唯一 forward label（lag + horizon）
                 │
                 ▼
  walk-forward train / validation / test + purge + embargo
                 │
                 ▼
        Ridge / HGB / PyTorch GRU 训练
                 │
                 ▼
      最终模型拟合 search 历史，confirmation 只评一次
                 │
                 ▼
  top-k 目标权重 → 延迟执行 → 现金/持仓/费用/部分成交账本
                 │
                 ▼
  IC + gross/net + 风险 + Newey–West + DSR/PBO + manifest
```

## 3. 时间与切分

设信号在 \(t\) 收盘后形成，执行滞后为 \(lag\)，标签持有期为 \(h\)。标签为：

\[
y_t=\frac{P_{t+lag+h}}{P_{t+lag}}-1.
\]

训练段末端删除 \(lag+h\) 个全局交易日，防止训练标签延伸到评估段。标签也按全局交易日历平移；若标的入场或出场行缺失，标签为 NaN，不会跳到更晚的观测。测试段之后可设置 embargo，后续训练折不能使用 embargo 日期；GRU 与 sklearn 都按 fold 的精确日期集合取样。confirmation 在所有滚动折之前预留，任何折都不把它作为训练数据。

每个滚动折的组合独立以初始现金起账，只复合该折测试信号的执行窗口。validation、purge、embargo 和折间空档不作为被动持仓期计入 OOS。

`validation_size>0` 时，GRU 可用它做 early stopping；sklearn 基线当前不在内部随机切验证集。超参数搜索必须记录试验次数，不能把每次试验后的 confirmation 再当作“未见数据”。

## 4. 模型契约

所有模型实现 `fit/predict/save/load`，并记录：

- 特征名、训练样本数、随机种子、模型版本；
- 训练开始/结束时间；
- `is_trained` 状态。

未执行成功 `fit` 的模型调用 `predict` 会抛出 `NotFittedError`。GRU 还保存训练期 normalizer、网络配置、权重和逐轮 history。未来修改网络结构必须提升模型或配置版本，不能覆盖旧存档语义。

## 5. 组合账本

信号先转为 top-k 等权目标，可设置个股与行业上限。权重矩阵的索引是执行日。引擎在每个执行日：

1. 用最新可得收盘价估值；
2. 先处理卖单，再处理买单；
3. 跳过停牌、涨停买入、跌停卖出和无成交额订单；
4. 按 `volume × max_participation` 限制成交股数，允许部分成交；该口径不与复权价格混用；
5. 用不利方向滑点得到执行价，再扣佣金、最低佣金、印花税和过户费；
6. 保留未成交名义金额，不把目标权重当作实际持仓。

初始 NAV=1 纳入回撤。期末不强制平仓，持仓按最后收盘估值；因此终端平仓成本未计入，需要另做敏感性分析。

## 6. 统计闸门

- **Newey–West**：处理 IC 序列自相关，输出 HAC 均值检验。
- **BH-FDR**：同一研究族多个因子假设的 p 值校正。
- **DSR**：将试验次数、收益偏度和峰度纳入 Sharpe 评价。
- **CSCV/PBO**：需要多策略收益矩阵，衡量样本内优胜者在样本外落入后半区的频率。

输入不足时状态为 `insufficient`，绝不显示 `pass`。单模型演示没有多策略矩阵，因此 PBO 应为 `insufficient`，而不是 0。

## 7. LLM 权限边界

`ResearchCopilot` 高层入口只接收文献检索区间和训练区间摘要。`ResearchContext` 会递归拒绝 evaluation/test/oos/validation/confirmation 等键以及 ISO、斜杠、紧凑、中文和全角形式的越界日期。低层 `OpenAICompatibleClient` 是通用 HTTP 客户端，不自动执行上述研究上下文校验，调用方不得用它绕过高层流程。HTTP 重定向默认禁止，非本地端点必须使用 HTTPS。输出仅是一个 `FactorProposal` JSON，不包含 Python 代码，不提供交易或文件执行接口。

LLM 的引用必须经过独立核实。若要把建议编译成可执行因子，后续应增加纯 DSL 编译器和人工审批；当前版本不会直接把自然语言建议变成可下单策略。

## 8. 可复现性范围

manifest 记录配置哈希、三张输入表指纹、Python/平台、模型元数据和产物 SHA-256。相同数据与配置可复现研究口径，但不承诺不同 BLAS、操作系统或 GPU 上逐 bit 一致。生产复现还应固定容器镜像、硬件、依赖 lock 和数据版本。
