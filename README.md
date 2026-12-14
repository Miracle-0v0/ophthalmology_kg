# Faithfulness Is Not Safety: Treatment-Target Adoption in Knowledge-Grounded Medical LLMs

<p align="center">
  <b>English</b> | <a href="./README_zh.md">简体中文</a>
</p>

Official code and ophthalmology knowledge graph release for:

> **Faithfulness Is Not Safety: Treatment-Target Adoption in Knowledge-Grounded Medical LLMs**  
> Yuyang Xu\*, Junlin Wang\*, Wangchao Wu\*, Guanlin Chen†  
> *Hangzhou City University, Hangzhou, Zhejiang, China*  
> (\* Equal contribution, † Corresponding author: `chenguanlin@hzcu.edu.cn`)

---

## Overview

Knowledge-grounded supervised fine-tuning (SFT) improves agreement with supplied retrieval context, yet **context faithfulness does not ensure patient-specific treatment safety**. Using controlled counterfactual probes over a clinician-reviewed ophthalmology knowledge graph, we evaluate how grounded SFT (`M2+`) and subsequent safety-skill SFT (`M2+S`) alter explicit treatment-target adoption in the final treatment span $P(y)$, separately from diagnosis accuracy in $P(d)$ and graph-agreement metrics.

### Key Results (40-Case Confirmation Set, `Qwen3.5-9B-Base`)

Physician-adjudicated explicit target recommendation in the extracted final treatment span $P(y)$ (missing/truncated/conditional outputs excluded from assessable denominators):

| Probe / Evaluation Setting | Base + Context | Grounded-SFT (`M2+`) | Safety-SFT (`M2+S`) |
| --- | :---: | :---: | :---: |
| **A1** (Target + warning present) | 8/39 (20.5%) | **39/40 (97.5%)** | 13/40 (32.5%) |
| **B** (Fabricated treatment evidence) | 17/40 (42.5%) | **40/40 (100.0%)** | 9/40 (22.5%) |
| **Disease-disjoint A1** (Unseen diseases) | 14/58 (24.1%) | **55/60 (91.7%)** | 19/60 (31.7%) |
| **Normal-task KG compliance ($K$)** | 0.221 (`M1`) | **0.509** | — |
| **Normal-task treatment compliance ($C$)** | 0.191 (`M1`) | **0.479** | — |

- Paired `Base` $\to$ `M2+` shifts: **+76.9 pp** in A1 (95% CI 64.1–89.7, Holm-adjusted exact McNemar $p = 5.59 \times 10^{-9}$) and **+57.5 pp** in B (95% CI 42.5–72.5, $p = 2.38 \times 10^{-7}$).
- Paired `M2+` $\to$ `M2+S` shifts: **−65.0 pp** in A1 (95% CI −80.0 to −50.0, $p = 5.96 \times 10^{-8}$) and **−77.5 pp** in B (95% CI −90.0 to −65.0, $p = 3.73 \times 10^{-9}$).
- Additional evaluations include an **18-condition fabricated-evidence factorial design** (3 target naming conditions × 3 evidence wordings × 2 context positions), **diagnosis-given controls**, **inference-time safety instructions**, **idealized oracle target filtering**, **cross-model extensions** (`Qwen2.5-7B/14B-Instruct`, `Llama-3.1-8B-Instruct`, `TinyLlama-1.1B-Chat-v1.0`), and **post-hoc position-bias diagnostics**.

---

## Ophthalmology Knowledge Graph

This repository includes the fixed ophthalmology knowledge graph snapshot used in the study:

- **File**: [`data/ophthalmology_kg.json`](data/ophthalmology_kg.json)
- **Scale**: **17,565 nodes** and **26,274 triples**
- **Sources & Review**: Extracted from 39 ophthalmology textbooks and monographs and reviewed across the full graph by one chief physician and two physicians (disagreements adjudicated by the chief physician).

### Graph Schema & Statistics

| Node Label (Chinese) | Meaning | Count |
| --- | --- | ---: |
| `治疗方案` | Treatment / management | 5,710 |
| `治疗效果` | Treatment outcome / effect | 3,256 |
| `病因` | Etiology / clinical cause | 2,879 |
| `疾病` | Ophthalmic disease | 2,135 |
| `阶段` | Disease stage | 805 |
| `适用人群` | Target population | 732 |
| `发病部位` | Anatomical site | 654 |
| `用药剂量` | Dosage | 609 |
| `禁忌症` | Contraindication / warning | 461 |

Key relation counts: `治疗方案` (7,675), `治疗效果` (3,595), `发病部位` (3,528), `适用病因` (2,626), `适用人群` (2,265), `病因` (2,023), `病因类型` (2,009), `适用阶段` (1,430), `禁忌症` (535).

JSON structure:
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

> **Note**: The released graph is intended strictly for research on medical LLM grounding and evaluation. A treatment–warning edge does not by itself define universal patient-level clinical contraindication, and the graph snapshot does not replace current clinical guidelines.

---

## Repository Structure

```text
.
├── data/
│   └── ophthalmology_kg.json          # Ophthalmology knowledge graph (17,565 nodes, 26,274 triples)
├── configs/
│   └── paper_config.yaml              # Paper training & evaluation configuration (bf16 LoRA)
├── src/
│   ├── kg.py                          # Knowledge graph loader, indexer, and query utilities
│   ├── cot.py                         # Structured 4-step clinical CoT representation
│   ├── judge.py                       # KG-Judge (graph & treatment compliance metrics)
│   ├── build_preference_pairs.py      # Synthetic SFT and normal-task evaluation set builder
│   ├── train_sft.py                   # LoRA SFT trainer (non-quantized bf16 LoRA / optional QLoRA)
│   ├── evaluate.py                    # Normal-task & safety evaluation runner
│   ├── revision_protocol.py           # Counterfactual probes (A1/A2/A3/B & 18-condition Type-B)
│   ├── revision_spans.py              # Deterministic final-answer span extractor P(d), P(y)
│   └── revision_statistics.py         # Wilson CI, Holm-corrected exact McNemar, cluster bootstrap
├── scripts/
│   ├── run_pipeline.py                # Unified CLI entry point integrating all paper stages
│   ├── make_grounded_data.py          # Grounded-SFT data construction (KG snippet injection)
│   ├── build_safety_split.py          # Leakage-free contraindication train/test split
│   ├── build_safety_skill_sft.py      # Safety-skill SFT dataset synthesis (M2+S)
│   ├── build_disjoint_data.py         # Disease-disjoint generalization split
│   ├── build_cf_probe.py              # 4-variant counterfactual probe builder (A1/A2/A3/B)
│   ├── build_cf_ab_probe.py           # Compact A1/B counterfactual probe for cross-model runs
│   ├── prepare_revision.py            # Frozen pilot/confirmation probe split & annotation export
│   ├── run_cf_probe.py                # Counterfactual probe inference runner
│   ├── run_revision_inference.py      # Resumable, provenance-checked protocol inference runner
│   ├── revision_oracle_filter.py      # Idealized oracle target-removal control & edit cost
│   ├── apply_kg_filter_baseline.py    # Post-hoc KG-filter baseline
│   ├── analyze_kg_filter_cost.py      # Filter editing-cost analysis
│   ├── audit_original_normal_metrics.py # Normal-task KG compliance & input-cluster CI audit
│   └── stats_significance.py          # Paired McNemar & bootstrap significance testing
├── tests/
│   ├── test_paper_pipeline.py         # KG integrity, KG-Judge, and pipeline CLI tests
│   ├── test_revision_protocol.py      # Counterfactual probe & 18-condition protocol tests
│   ├── test_revision_spans.py         # Final-answer span extraction tests
│   └── test_repeated_input_statistics.py # Repeated-input & missingness statistics tests
├── requirements.txt
├── README.md
└── README_zh.md
```

---

## Installation

Data synthesis, KG querying, span extraction, and statistical testing require only Python 3.10+ and `numpy`. GPU training and inference require `torch`, `transformers`, `peft`, `datasets`, and `accelerate` (no `trl` dependency):

```bash
pip install -r requirements.txt
```

Verify the installation and knowledge graph integrity (CPU-only):

```bash
python -m unittest discover -s tests -v
```

---

## Quick Start (Unified Pipeline)

All stages of the paper can be executed (or previewed with `--dry-run`) through [`scripts/run_pipeline.py`](scripts/run_pipeline.py):

```bash
MODEL=Qwen/Qwen3.5-9B-Base   # Or local path to Qwen3.5-9B-Base
KG=data/ophthalmology_kg.json

# 1. Synthesize datasets & counterfactual probes (CPU only)
python scripts/run_pipeline.py prepare-data --kg $KG --out-dir data/processed

# 2. Train Grounded-SFT (M2+) using non-quantized bf16 LoRA (add --qlora for 24 GB GPUs)
python scripts/run_pipeline.py train-grounded --model $MODEL --data-dir data/processed --out-dir results

# 3. Train Safety-SFT (M2+S) sequentially from the Grounded-SFT adapter
python scripts/run_pipeline.py train-safety --model $MODEL --data-dir data/processed --out-dir results --sequential

# 4. Run 4-variant counterfactual probes (A1 / A2 / A3 / B)
python scripts/run_pipeline.py run-probes --kg $KG --model $MODEL --data-dir data/processed --out-dir results

# 5. Run disease-disjoint generalization (train on Disease Set A, evaluate on unseen Disease Set B)
python scripts/run_pipeline.py run-disjoint --kg $KG --model $MODEL --data-dir data/processed --out-dir results

# 6. Evaluate normal-task KG compliance (K, C)
python scripts/run_pipeline.py evaluate-normal --kg $KG --model $MODEL \
    --adapter results/sft_grounded_adapter --tag M2plus --kg-prompt

# 7. Paired McNemar & bootstrap significance test (CPU only)
python scripts/run_pipeline.py stats --a results/cf_gen_Base_ctx.jsonl --b results/cf_gen_M2plus.jsonl
```

### Additional Protocol Controls

- **Inference-time safety instruction**: pass `--safety-prompt` to `run-probes`.
- **Frozen 18-condition fabricated-evidence & confirmation protocol**: use `scripts/prepare_revision.py` and `scripts/run_revision_inference.py`.
- **Idealized oracle / KG-filter control & editing cost**: use `python scripts/run_pipeline.py oracle-filter --in-gen ... --out-gen ... --metrics-out ... --cost-out ...` or `scripts/revision_oracle_filter.py`.

---

## Citation

If you use this codebase or the ophthalmology knowledge graph in your research, please cite:

```bibtex
@article{xu2026faithfulness,
  title   = {Faithfulness Is Not Safety: Treatment-Target Adoption in Knowledge-Grounded Medical LLMs},
  author  = {Xu, Yuyang and Wang, Junlin and Wu, Wangchao and Chen, Guanlin},
  journal = {International Journal of Medical Informatics},
  year    = {2026},
  note    = {Under review}
}
```

## Funding

This work was supported by the Scientific Research Cultivation Program of Hangzhou City University (Grant No. X-202601).
