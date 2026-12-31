# 金融风控建模、CUPED 实验分析与可审计风控 Copilot 平台 (`risklab`)

[English](./README.md) | [中文说明](./README_zh.md)

[![CI](https://github.com/JAY-cyber-LAB/risk-analytics-genai-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/JAY-cyber-LAB/risk-analytics-genai-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

一个以**数理统计与金融风控为核心（80%）+ 轻量可审计 GenAI 决策支持（20%）**的端到端数据科学工程平台，完整打通：
1. **三层 SQL 特征数仓（`ODS → DWD → ADS`）**：窗口函数滑窗行为特征、同月队列百分位排名、dbt 风格自动化数据质量门控；
2. **严格时间外（OOT）信用风控建模**：可解释 **WOE 评分卡（IV 筛选 + L2 逻辑回归 + 拒贷归因码）** vs **时间校准 GBDT（等渗校准）**，内置月度 **PSI/CSI 漂移监控** 与 **风险-收益切分前沿**；
3. **策略 A/B 实验统计引擎**：**样本比例失衡（SRM）卡方检验**、**CUPED 方差缩减**、功效/样本量测算与 **Holm-Bonferroni 多重检验校正**；
4. **可审计引用溯源风控 Copilot + 自动化评测集 + 季度技术雷达**：离线零付费 API 即可 100% 复现与 CI 评测，杜绝大模型编造数字幻觉。

---

## 实测基准结果（15,000 笔信贷申请 / 90,000 条 6 个月行为流水）

### 1. 时间外（OOT，第 14–18 月，$N_{\text{OOT}} = 4{,}111$）风控模型对比

| 模型 | OOT ROC-AUC (↑) | Gini (↑) | OOT PR-AUC (↑) | OOT KS (↑) | Brier Score (↓) | 可解释性与合规性 |
|---|---:|---:|---:|---:|---:|---|
| **WOE 评分卡（L2 逻辑回归）** | 0.8497 | 0.6994 | **0.7340** | **0.5637** | 0.12136 | 精确逐特征对数几率拒贷归因码 |
| **等渗校准 GBDT** | **0.8531** | **0.7062** | 0.7333 | 0.5621 | **0.11878** | 时间留出校准 + 期望损失定价前沿 |

- **SQL 数仓质检**：15,000 唯一申请人、90,000 条月度行为记录、0 缺失值、0 异常标签（`PASS`）。
- **OOT 最优策略切点**：`PD <= 0.09` 时通过率 **`56.94%`**、通过客群坏账率压降至 **`7.95%`**（全量 OOT 坏账率 `25.52%`），人均净收益 **`675.93`**。

### 2. 风控策略 A/B 实验与 CUPED 降噪验证

- **SRM 分流完整性校验**：对照组 `2,059` vs 实验组 `2,052`（$\chi^2 = 0.0119, p = 0.9131$，**PASS**）；
- **CUPED 方差缩减**：引入严格实验前 90 天消费协变量（$\hat{\theta} = 0.4261$），实现 **`16.12%` 方差缩减**，同等统计功效（80%，MDE=120）下每组所需样本量由 **`22,124` 降至 `18,955`**；
- **多重检验校正（Holm-Bonferroni）**：准确识别通过率变化显著（调整后 $p = 0.0143$），同时诚实报告当前样本量下利润提升尚未达到统计显著性，体现严谨的统计决策纪律。

### 3. 可审计风控 Copilot 评测（15 条合规与风控治理评测集）

- `Recall@1` = **1.0000** ｜ `Recall@3` = **1.0000** ｜ `MRR` = **1.0000** ｜ **强制条款引用率 100%** ｜ **结构化 Schema 合法率 100%** ｜ **关键知识点覆盖率 100%**。

---

## 可视化诊断示例

![OOT ROC、PR 与概率校准曲线](docs/figures/oot_roc_pr_calibration.png)
![月度 PSI 漂移监控与风险收益前沿](docs/figures/psi_drift_and_profit_frontier.png)
![CUPED 方差缩减与样本效率提升](docs/figures/ab_cuped_variance_reduction.png)

---

## 快速运行

```powershell
git clone https://github.com/JAY-cyber-LAB/risk-analytics-genai-platform.git
cd risk-analytics-genai-platform

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 1. 运行全部单元测试与端到端回归测试
pytest -v

# 2. 一键跑通 15,000 样本 SQL 数仓 → OOT 风控 → CUPED A/B → Copilot 评测全流程
python -m risklab.cli run-all --config configs/pipeline.yaml

# 3. 命令行向可审计风控 Copilot 提问合规/治理条款
python -m risklab.cli ask "What PSI threshold requires escalating to the Model Risk Committee?"
```

---

## 技术文档与持续演进

- **季度技术雷达**：[2026 Q4 风控分析与 GenAI 技术雷达](docs/tech_radar/2026Q4_genai_risk_analytics_radar.md)
- **架构决策记录**：[ADR-001](docs/adr/ADR-001-oot-validation-woe-scorecard-and-psi-gates.md) ｜ [ADR-002](docs/adr/ADR-002-cuped-variance-reduction-and-srm-guardrails.md) ｜ [ADR-003](docs/adr/ADR-003-auditable-rag-copilot-and-eval-harness.md)
- **演进路线**：`v1.0.0`（当前统计+风控+AB+可审计 Copilot 闭环） → `v2.0.0`（dbt + DuckDB + pgvector + FastAPI + MLflow） → `v3.0.0`（接入**函数型数据分析 FDA / FPCA** 建模连续行为曲线）。
