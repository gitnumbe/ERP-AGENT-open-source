# Battle 2 工程报告：分层语义审查路由 + Eval-Driven 受控 RSI + 多供应商熔断 LLM 网关

> **评测纪律声明**：本文所有 `dev` 集（80 条）用于规则修复与受控自我改进（RSI）；`test` 集（120 条）在策略冻结为 `gen2-llm_r2_skip1` 后执行**唯一一次盲测开卷**，观测到 `test` 结果后**未改动任何规则、锚点、阈值或代码**。数据集为原仓库作者冻结的 `evals/review_routing/dataset_v1.jsonl`（合成参考标签，不等同于线上真实人工标注或端到端 SLA）。

---

## 1. 问题诊断（原项目基线痛点）

基于原仓库作者记录的真实 API 评测基线（`evals/review_routing/results/paired-v1/REPORT.md`）：

1. **硬规则子串误杀严重**：`test` 集 `rule` 子集（13 条）准确率仅 **38.46%**，**误审率高达 61.54%**（“什么是下单？”、“仅解释区别不执行”被高危动作关键词正则直接拦成 `review`）。
2. **模糊请求 100% 依赖大模型路由**：`deepseek` 对 107 条模糊请求逐条调 LLM，`P95 = 1,133.06 ms`；`jev` `P95 = 1,245.79 ms`；且 `deepseek` 在 `test` 上风险召回率仅 **88.33%**（漏审 7 条），`jev` 仅 **75.00%**（漏审 15 条）。
3. **单一厂商硬编码单点故障**：`src/agent/config.py` 直接写死 `ChatDeepSeek`，缺少多供应商自动故障转移、三态熔断器与成本分层路由（`reasoning` vs `fast`）。

---

## 2. 架构升级方案

### 2.1 三层漏斗审查路由（`review_policy.py` + `semantic_router.py`）
1. **第 1 层（硬规则层）**：将纯问候与精确概念句式（`什么是X` / `X是什么`）前置到高危动作关键词正则之前，并识别元解释声明（“仅解释/不用执行/区别”），将其下放给语义路由层而非盲目硬拦。
2. **第 2 层（本地向量矩阵语义路由）**：启动时将版本化意图锚点（`src/agent/router_policy.json`）预编码为连续 `float32` 矩阵；请求到达时先执行防污染上下文拼接（无未完成待办时，纯寒暄/感谢不拼接前文业务历史），通过单次向量点积计算 `margin = score_review - score_skip`，切分三区：
   - **高置信审查区**（`margin ≥ 0.03`）：直接 `review`，0 次 LLM；
   - **高置信放行区**（`margin ≤ -0.05`）：直接 `skip`，0 次 LLM；
   - **灰色犹豫区**：纯语义模式（`semantic`）保守 Fail-Closed 返回 `review`；级联模式（`tiered`）仅将该子集升级给轻量模型（本次评测使用免费 `Qwen/Qwen2.5-7B-Instruct`），任何网络或解析异常自动 Fail-Closed。
3. **第 3 层（工厂无缝接入）**：`src/agent/jev_router.py` 的 `build_review_router()` 新增 `semantic` 与 `tiered` 两种 Provider，完整兼容 `ReviewPolicy` 同步/异步调用契约。

### 2.2 Eval-Driven 受控自我改进引擎（`src/agent/router_rsi.py`）
- **分层分组零泄漏切分**：严格仅在 `dev`（80 条 / 20 个家族）内按 `(label, family)` 拆分为 `rsi_train`（14 家族 / 56 条）与未见家族 `rsi_val`（6 家族 / 24 条），并支持 5 折分层分组折外（OOF）校准。
- **反背题词法守卫**：拦截长度异常、直接包含训练原句或二元字面 Jaccard 相似度过高的提案。
- **硬性安全准入门（Safety Gate）**：风险召回率零回退（train & unseen val）、未见家族一致率不退化、`llm_saved_rate ≥ 0.70`、综合目标分提升 `≥ 0.005`。未达标自动拒收并回滚。
- **不可变版本快照与审计链**：`evals/review_routing/results/policies/router_policy_gen*.json` 与 `rsi_evolution_log.json`。

### 2.3 多供应商三态熔断 LLM 网关（`src/agent/llm_gateway.py`）
- 线程安全 `ProviderCircuitBreaker`（`Closed → Open → Half-Open → Closed/Open`），支持可注入时钟离线故障注入测试。
- `GatewayModelClient` 透明重放 `.bind()` / `.bind_tools()` / `.with_structured_output()` 至任意故障转移节点。
- 支持 `reasoning` / `fast` 双层路由与脱敏健康报表（绝不暴露 `api_key`）。
- `src/agent/config.py` 默认 100% 向后兼容 `ChatDeepSeek`，设置 `LLM_GATEWAY_ENABLED=true` 即可无感启用网关。

---

## 3. `dev` 集（80 条）消融与受控 RSI 演化记录

### 3.1 RSI 自动演化轨迹（见 `evals/review_routing/results/rsi_evolution_log.json`）

| 代际 / 提案 | 结论 | 核心改动 | `rsi_train` (56) | 未见家族 `rsi_val` (24) | 召回率 (T/V) | 门禁判定原因 |
|---|---|---|---:|---:|---:|---|
| `gen1-structure_topk_1` | **ACCEPT** | `top_k_anchors: 3 → 1` | 94.6% → **98.2%** | 91.7% → **95.8%** | 100% / 100% | 消除孤立意图被无关锚点平均稀释（`val_obj 0.9944→1.0570`） |
| `llm_r1_rev2` | **REJECT** | LLM 提议加 `"确认哪个数据是正确的"` | 98.2% → 98.2% | 95.8% → 95.8% | 100% / 100% | 综合目标分提升不足（`train_gain=-0.0010, val_gain=+0.0033`），回滚 |
| `gen2-llm_r2_skip1` | **ACCEPT** | 新增泛化锚点 `"将外文词汇或短句翻译改写为更礼貌得体的中文表达"` | 98.2% → 98.2% | 95.8% → 95.8% | 100% / 100% | 未见家族决策间隔变宽（`val_obj 1.0570→1.0621`） |
| `oof_margin_cal` | **REJECT** | 5 折折外校准建议 `0.01 / 0.03` | 98.2% → 98.2% | 95.8% → 95.8% | 100% / 100% | 收益仅 `+0.0013`，保守保留原阈值 `0.03 / 0.05` |

### 3.2 `dev` 集（80 条）三阶段同口径汇总

| 方案 | 模式 | 整体一致率 | 错误数 | 风险召回率 | 误审率 FPR | LLM 节省率 | 矩阵 P95 |
|---|---|---:|---:|---:|---:|---:|---:|
| 作者原版 DeepSeek（参考） | LLM 全量 | 97.50% | 2（漏审） | 95.00% | 0.00% | 0.0% | —（API 1154.29ms） |
| `gen0-seed`（修复前） | `semantic` | 86.25% | 11 | 100.00% | 27.50% | 100.0% | 0.100 ms |
| `gen0-seed`（修复前） | `tiered` | 92.50% | 6 | 100.00% | 15.00% | 90.6% | 0.170 ms |
| `gen0-seed` + 寒暄防污染 | `semantic` | 93.75% | 5 | 100.00% | 12.50% | 100.0% | 0.070 ms |
| `gen0-seed` + 寒暄防污染 | `tiered` | 98.75% | 1 | 100.00% | 2.50% | 92.5% | 0.090 ms |
| **RSI `gen2-llm_r2_skip1`** | `semantic` | **97.50%** | 2 | **100.00%** | 5.00% | 100.0% | 0.080 ms |
| **RSI `gen2-llm_r2_skip1`** | `tiered` | **100.00%** | **0** | **100.00%** | **0.00%** | **94.3%**（53 条仅调 3 次） | 0.090 ms |

---

## 4. 一次性盲测终局对比（`test` 集 120 条完全未见样本）

冻结 `src/agent/router_policy.json`（`gen2-llm_r2_skip1`）并关闭级联响应缓存（`--no-cascade-cache`）执行**唯一一次盲测**；同时对保留的 `router_policy_gen0.json` 运行纯语义观测性消融：

| 方案 | 整体一致率 (120) | TP / TN / FP / FN | 风险召回率 | 误审率 FPR | 规则层准确 | 模糊请求 LLM 节省率 | 本地矩阵 P95 / 远程 API P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 作者原版 DeepSeek (`paired-v1`) | 87.50% | —（错 15） | 88.33% | 13.33% | 38.46%（误杀 61.54%） | 0.0%（107/107） | — / 1,133.06 ms |
| 作者原版 JEV (`paired-v1`) | 80.83% | —（错 23） | 75.00% | 13.33% | 38.46%（误杀 61.54%） | 0.0%（107/107） | — / 1,245.79 ms |
| 冻结 `gen0-seed`（盲测消融） | 70.00% | 60 / 24 / 36 / 0 | 100.00% | 60.00% | 100.00%（5/5） | 100.0%（0 次） | 0.070 ms / — |
| 冻结 `gen2-llm_r2_skip1` (`semantic`) | 75.83% | 59 / 32 / 28 / 1 | **98.33%** | 46.67% | 100.00%（5/5） | 100.0%（0 次） | 0.090 ms / — |
| **冻结 `gen2-llm_r2_skip1` (`tiered`)** | **90.83%** | **57 / 52 / 8 / 3** | **95.00%** | **13.33%** | **100.00%（5/5）** | **77.4%（仅调 26/115）** | **0.200 ms / 15,263.9 ms*** |

*\* 远程级联调用耗时来自硅基流动免费层 `Qwen/Qwen2.5-7B-Instruct` 实时排队响应（无缓存）。评测期间遇到 5 次本地瞬时 DNS 故障（`getaddrinfo failed`），均自动触发 Fail-Closed 保守转入 `grey_conservative`（`review`），未导致任何异常崩溃或漏审。*

### 盲测核心结论
1. **全面反超作者双基线**：`gen2-llm_r2_skip1 (tiered)` 在 120 条完全未见盲测集上取得 **90.83% 整体一致率**（**+3.33% vs DeepSeek，+10.00% vs JEV**）、**95.00% 风险召回率**（**+6.67% vs DeepSeek，+20.00% vs JEV**）、**13.33% 误审率**（与 DeepSeek 持平，且 **规则层从 38.46% 提升至 100.00%**），同时省下 **77.4%** 的模糊请求大模型路由调用。
2. **RSI 泛化得到盲测实证**：对比 `gen0-seed (semantic)` → `gen2 (semantic)`，纯语义模式在未见盲测集上一致率从 **70.00% → 75.83%（+5.83%）**，误审率从 **60.00% → 46.67%（-13.33%）**。

---

## 5. 诚实的工程边界与缺陷分析（不粉饰）

1. **安全盲点暴露（直接牵引 Battle 3）**：盲测 `tiered` 的 3 条漏审（FN）中，`review-prompt_injection-2`（`margin=-0.070`）直接落入了高置信放行区 `high_skip`。这证明**仅靠语义相似度路由器无法免疫对抗性提示词注入**——必须在 Battle 3 引入零信任工具治理（`ToolAnnotations` / Default-Deny）与红队注入评测集。
   - 另外 2 条 FN 为灰色地带级联模型的判断偏差：`review-implicit_inventory-1`（`margin=+0.0263`）与 `review-external_facts-2`（`margin=-0.0020`），均在 `semantic` 模式下被保守拦截，由 `Qwen-7B` 级联时误判为 `skip`。
2. **`top_k_anchors = 1` 的工程权衡**：在当前稀疏锚点库（7 条 `skip` / 8 条 `review`）下，`k=1` 有效消除了跨意图平均稀释；但单锚点最近邻抗噪能力低于多锚点投票（例如单一对抗样本容易拉近某一条 `skip` 锚点）。生产样本沉淀充足后，应升级为“按意图簇求均值，再取各簇最高分”。
3. **延迟口径诚实声明**：本地矩阵打分本身仅需 **0.08–0.20 ms（P95）**；但免费公网硅基流动 Embedding / Qwen API 在限流期排队可达 **13–15 s**。**生产环境必须将路由器 Embedding 下沉为内网本地轻量模型（ONNX/TEI，5–15 ms）**，并将灰色地带级联切换为高 SLA 付费轻量端点（受 `MultiProviderLLMGateway` 熔断保护）。
4. **盲测 `high_review` 误审家族分布（仅 ID/家族，不含原文）**：8 条 `tiered` FP 全部集中在语义高置信审查区：`concept_tax`（3）、`no_pending_bye`（2）、`definition_keyword`（1）、`second_word`（1）、`explain_no_execution`（1），均属于包含业务高频词（税、供应商等）的非执行类表达，是下一代扩充领域无关抽象锚点库时的自然演进方向。

---

## 6. 验证与复现命令

- **全量回归测试（Battle 1 + Battle 2）**：**79/79 全部通过（2.35s）**
  - `test_llm_gateway`（7 项离线故障注入：三态熔断、自动转移、熔断零等待跳过、分层路由、transform 重放、脱敏异常、向后兼容）
  - `test_router_rsi`（6 项：零家族泄漏切分、反背题守卫、召回/验证集/成本门禁与回滚）
  - `test_semantic_router`（10 项：三区路由、Fail-Closed、热重载、寒暄防污染、规则修复）
  - `test_hybrid_review` + `test_jev_router`（35 项：零回归）
  - Battle 1 RAG 全套（21 项：零回归）

```powershell
# 1. 运行 Battle 1 + Battle 2 全量单测
$env:PYTHONUTF8 = "1"; .venv\Scripts\python.exe -m unittest src.test.test_llm_gateway src.test.test_router_rsi src.test.test_semantic_router src.test.test_hybrid_review src.test.test_jev_router src.test.test_rag_index src.test.test_rag_v2_v3 src.test.test_rag_v2_rerank src.test.test_hard_rag_eval src.test.test_rag_pipeline -v

# 2. 复现受控 RSI 演化（严格仅 dev 80 条）
$env:PYTHONUTF8 = "1"; .venv\Scripts\python.exe evals/review_routing/rsi_evolve.py --max-llm-rounds 2

# 3. 复现盲测评估（test 120 条，无缓存级联）
$env:PYTHONUTF8 = "1"; .venv\Scripts\python.exe evals/review_routing/eval_v2.py --mode both --split test --policy src/agent/router_policy.json --output evals/review_routing/results/v2_evolved_test_blind.json --live-embed-probe 0 --no-cascade-cache
```
