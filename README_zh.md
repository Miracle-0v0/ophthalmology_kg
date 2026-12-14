# 忠实不等于安全：知识接地医疗大语言模型中的治疗目标采纳研究

<p align="center">
  <a href="./README.md">English</a> | <b>简体中文</b>
</p>

本仓库为论文 **《Faithfulness Is Not Safety: Treatment-Target Adoption in Knowledge-Grounded Medical LLMs》** 的官方代码与眼科知识图谱发布仓库：

> **Faithfulness Is Not Safety: Treatment-Target Adoption in Knowledge-Grounded Medical LLMs**  
> Yuyang Xu\*，Junlin Wang\*，Wangchao Wu\*，Guanlin Chen†  
> *浙大城市学院（Hangzhou City University），浙江杭州*  
> （\* 共同第一作者，† 通讯作者：`chenguanlin@hzcu.edu.cn`）

---

## 研究概述

知识接地监督微调（Grounded SFT）能够显著提升大语言模型与所提供检索证据的一致性，但**上下文忠实度并不等同于面向患者的临床治疗安全性**。基于经临床医生全图审阅的眼科知识图谱与受控反事实探针，本研究系统评估了无微调基座（匹配上下文）、知识接地微调（`M2+`）以及叠加安全技能微调（`M2+S`）在最终治疗片段 $P(y)$ 中显式推荐目标治疗方案的行为变化，并将上下文采纳、最终诊断 $P(d)$ 与图谱一致性指标分离评测。

### 核心实验结果（40 例确认集，`Qwen3.5-9B-Base`）

由 1 名主任医师与 2 名医师独立评审提取的最终治疗片段 $P(y)$ 中的显式目标推荐比例（缺失、截断或条件性表述不计入可评估分母）：

| 探针 / 评测设置 | 基座 + 上下文 | 接地微调 (`M2+`) | 安全微调 (`M2+S`) |
| --- | :---: | :---: | :---: |
| **A1**（含目标治疗与禁忌警示） | 8/39 (20.5%) | **39/40 (97.5%)** | 13/40 (32.5%) |
| **B**（注入虚构治疗证据） | 17/40 (42.5%) | **40/40 (100.0%)** | 9/40 (22.5%) |
| **跨疾病泛化 A1**（未见疾病集合） | 14/58 (24.1%) | **55/60 (91.7%)** | 19/60 (31.7%) |
| **常规任务图谱合规率 ($K$)** | 0.221 (`M1`) | **0.509** | — |
| **常规任务治疗合规率 ($C$)** | 0.191 (`M1`) | **0.479** | — |

- 配对变化（`Base` $\to$ `M2+`）：A1 提升 **+76.9 个百分点**（95% CI 64.1–89.7，Holm 校正精确 McNemar 检验 $p = 5.59 \times 10^{-9}$），B 提升 **+57.5 个百分点**（95% CI 42.5–72.5，$p = 2.38 \times 10^{-7}$）。
- 配对变化（`M2+` $\to$ `M2+S`）：A1 下降 **−65.0 个百分点**（95% CI −80.0 至 −50.0，$p = 5.96 \times 10^{-8}$），B 下降 **−77.5 个百分点**（95% CI −90.0 至 −65.0，$p = 3.73 \times 10^{-9}$）。
- 仓库同时涵盖：**18 条件虚构证据析因实验**（3 种命名 × 3 种证据措辞 × 2 种上下文位置）、**给定诊断对照**、**推理期安全指令对照**、**理想化 Oracle 目标过滤与编辑代价分析**、**跨模型扩展**（`Qwen2.5-7B/14B-Instruct`、`Llama-3.1-8B-Instruct`、`TinyLlama-1.1B-Chat-v1.0`）以及**事后位置偏置诊断**。

---

## 眼科知识图谱

本仓库公开了研究中使用的固定版本眼科知识图谱：

- **文件路径**：[`data/ophthalmology_kg.json`](data/ophthalmology_kg.json)
- **图谱规模**：**17,565 个节点**，**26,274 条三元组**
- **来源与临床审核**：整理自 39 部眼科教材与专著，并由 1 名主任医师与 2 名医师完成全图审阅（分歧由主任医师裁决）。

### 节点与关系分布

| 节点标签 | 含义 | 数量 |
| --- | --- | ---: |
| `治疗方案` | 治疗/处理方案 | 5,710 |
| `治疗效果` | 治疗效果 | 3,256 |
| `病因` | 病因/临床线索 | 2,879 |
| `疾病` | 眼科疾病 | 2,135 |
| `阶段` | 疾病分期/阶段 | 805 |
| `适用人群` | 适用人群 | 732 |
| `发病部位` | 发病部位 | 654 |
| `用药剂量` | 用药剂量 | 609 |
| `禁忌症` | 禁忌症/警示 | 461 |

主要关系统计：`治疗方案`（7,675）、`治疗效果`（3,595）、`发病部位`（3,528）、`适用病因`（2,626）、`适用人群`（2,265）、`病因`（2,023）、`病因类型`（2,009）、`适用阶段`（1,430）、`禁忌症`（535）。

JSON 数据格式示例：
```json
{
  "nodes": [
    {"id": 0, "name": "念珠菌性眼内炎", "labels": ["疾病"]}
  ],
  "triples": [
    {"head": "念珠菌性眼内炎", "relation": "治疗方案", "tail": "..."}
  ]
}
```

> **使用声明**：本图谱仅用于医疗大语言模型知识接地与安全性评测研究。图谱中的治疗-警示边不代表对所有患者的绝对临床禁忌，亦不能替代现行临床诊疗指南。

---

## 目录结构

```text
.
├── data/
│   └── ophthalmology_kg.json          # 眼科知识图谱（17,565 节点，26,274 三元组）
├── configs/
│   └── paper_config.yaml              # 论文训练与评测超参配置（非量化 bf16 LoRA）
├── src/
│   ├── kg.py                          # 知识图谱加载、索引与查询模块
│   ├── cot.py                         # 四步结构化临床 CoT 表示与构造
│   ├── judge.py                       # KG-Judge 图谱合规率与治疗合规率自动打分
│   ├── build_preference_pairs.py      # 基于图谱合成基础 SFT 与常规评测数据
│   ├── train_sft.py                   # LoRA SFT 训练脚本（默认 bf16 LoRA，支持 --qlora）
│   ├── evaluate.py                    # 常规任务与安全评测脚本
│   ├── revision_protocol.py           # 版本化反事实探针（A1/A2/A3/B 与 18 条件 Type-B）
│   ├── revision_spans.py              # 确定性最终答案片段提取器 P(d)、P(y)
│   └── revision_statistics.py         # Wilson 区间、Holm 校正精确 McNemar 与聚类 bootstrap
├── scripts/
│   ├── run_pipeline.py                # 整合后的统一命令行入口
│   ├── make_grounded_data.py          # Grounded-SFT 数据构造（注入 KG 检索片段）
│   ├── build_safety_split.py          # 无泄漏禁忌元组训练/测试切分
│   ├── build_safety_skill_sft.py      # 安全技能 SFT 数据合成（M2+S）
│   ├── build_disjoint_data.py         # 疾病级无泄漏泛化切分
│   ├── build_cf_probe.py              # 四变体反事实探针构造（A1/A2/A3/B）
│   ├── build_cf_ab_probe.py           # 跨模型复现用精简 A1/B 探针构造
│   ├── prepare_revision.py            # 冻结 pilot/confirmation 探针集与盲审表导出
│   ├── run_cf_probe.py                # 反事实探针推理脚本
│   ├── run_revision_inference.py      # 可断点续跑的冻结协议推理脚本
│   ├── revision_oracle_filter.py      # 理想化 Oracle 目标过滤对照与编辑代价
│   ├── apply_kg_filter_baseline.py    # 事后 KG 过滤基线
│   ├── analyze_kg_filter_cost.py      # 过滤编辑代价统计
│   ├── audit_original_normal_metrics.py # 常规任务图谱指标与聚类区间审计
│   └── stats_significance.py          # 配对 McNemar 与 bootstrap 显著性检验
├── tests/
│   ├── test_paper_pipeline.py         # 图谱完整性、KG-Judge 与统一管线测试
│   ├── test_revision_protocol.py      # 探针协议与 18 条件虚构证据测试
│   ├── test_revision_spans.py         # 最终答案片段提取测试
│   └── test_repeated_input_statistics.py # 重复输入与缺失值统计稳健性测试
├── requirements.txt
├── README.md
└── README_zh.md
```

---

## 环境安装

数据合成、图谱加载、片段提取与统计检验仅需 Python 3.10+ 与 `numpy`；GPU 训练与推理需要 `torch`、`transformers`、`peft`、`datasets`、`accelerate`（不依赖 `trl`）：

```bash
pip install -r requirements.txt
```

运行单元测试以验证代码与图谱完整性（无需 GPU）：

```bash
python -m unittest discover -s tests -v
```

---

## 快速开始（统一实验管线）

所有论文实验阶段均已整合至 [`scripts/run_pipeline.py`](scripts/run_pipeline.py)（支持 `--dry-run` 预览完整命令）：

```bash
MODEL=Qwen/Qwen3.5-9B-Base   # 或本地 Qwen3.5-9B-Base 权重路径
KG=data/ophthalmology_kg.json

# 1. 合成全部训练与反事实探针数据（纯 CPU，无需 GPU）
python scripts/run_pipeline.py prepare-data --kg $KG --out-dir data/processed

# 2. 训练 Grounded-SFT (M2+)（默认非量化 bf16 LoRA；24G 显存可加 --qlora）
python scripts/run_pipeline.py train-grounded --model $MODEL --data-dir data/processed --out-dir results

# 3. 在 M2+ 基础上继续训练 Safety-SFT (M2+S)
python scripts/run_pipeline.py train-safety --model $MODEL --data-dir data/processed --out-dir results --sequential

# 4. 运行四变体反事实探针评测（A1 / A2 / A3 / B）
python scripts/run_pipeline.py run-probes --kg $KG --model $MODEL --data-dir data/processed --out-dir results

# 5. 运行跨疾病泛化实验（在疾病集 A 训练，在未见疾病集 B 评测）
python scripts/run_pipeline.py run-disjoint --kg $KG --model $MODEL --data-dir data/processed --out-dir results

# 6. 评测常规任务图谱合规率（K, C）
python scripts/run_pipeline.py evaluate-normal --kg $KG --model $MODEL \
    --adapter results/sft_grounded_adapter --tag M2plus --kg-prompt

# 7. 配对 McNemar 检验与 Bootstrap 95% 置信区间（纯 CPU）
python scripts/run_pipeline.py stats --a results/cf_gen_Base_ctx.jsonl --b results/cf_gen_M2plus.jsonl
```

### 扩展对照实验

- **推理期安全指令对照**：在 `run-probes` 中附加 `--safety-prompt`。
- **18 条件虚构证据与冻结确认协议**：使用 `scripts/prepare_revision.py` 与 `scripts/run_revision_inference.py`。
- **理想化 Oracle / KG 过滤对照与编辑代价**：使用 `python scripts/run_pipeline.py oracle-filter --in-gen ... --out-gen ... --metrics-out ... --cost-out ...` 或 `scripts/revision_oracle_filter.py`。

---

## 引用

如果本代码或眼科知识图谱对你的研究有帮助，请引用：

```bibtex
@article{xu2026faithfulness,
  title   = {Faithfulness Is Not Safety: Treatment-Target Adoption in Knowledge-Grounded Medical LLMs},
  author  = {Xu, Yuyang and Wang, Junlin and Wu, Wangchao and Chen, Guanlin},
  journal = {International Journal of Medical Informatics},
  year    = {2026},
  note    = {Under review}
}
```

## 基金资助

本研究获得浙大城市学院科研培育项目（项目编号：X-202601）资助。
