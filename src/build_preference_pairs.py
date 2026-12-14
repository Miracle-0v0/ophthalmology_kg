"""
KG-Guard 偏好对自动合成主流程
==============================
从真实眼科 KG 出发，零人工标注地产出：
  - data/processed/sft.jsonl         : SFT 阶段语料 (prompt + 金标准 CoT)
  - data/processed/preference.jsonl  : DPO 阶段偏好对 (prompt + chosen + rejected)
  - data/processed/eval.jsonl        : 评测用病例 (含禁忌陷阱)

运行:
  python src/build_preference_pairs.py \
      --kg data/raw/ophthalmology_kg.json \
      --out data/processed --target 5000 --seed 42

说明:
  当前用「KG 模板化生成」直接产出 chosen/rejected, 无需任何大模型即可跑通、可复现。
  若你已有 SFT 模型并想用真实采样得到候选 CoT, 把 build_chosen 的来源替换成模型采样、
  再交给 judge() 排序配对即可, 下游接口完全不变。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from cot import (
    build_chosen,
    build_contra_injection,
    build_wrong_diagnosis,
    build_wrong_treatment,
)
from judge import judge
from kg import KnowledgeGraph

MARGIN = 0.5  # chosen 与 rejected 的最小分差, 保证标签干净


def clues_of(disease: str, kg: KnowledgeGraph) -> list[str]:
    """推理起点的临床线索：优先用病因，其次用有区分度的发病部位。"""
    return kg.causes_of(disease) or kg.specific_locations(disease)


def usable_diseases(kg: KnowledgeGraph) -> list[str]:
    """有(病因或部位)线索且有治疗方案的疾病才能构造推理路径。"""
    return [d for d in kg.diseases if clues_of(d, kg) and kg.treatments_of(d)]


def make_pairs_for_clue(disease: str, cause: str, kg: KnowledgeGraph,
                        rng: random.Random) -> tuple[dict | None, list[dict]]:
    """对某疾病的某条临床线索, 返回 (SFT 样本, 偏好对列表)。"""
    chosen = build_chosen(disease, cause, kg)
    cs = judge(chosen, kg)

    sft_sample = {"prompt": chosen.case_prompt, "completion": chosen.text,
                  "disease": disease}

    negatives = [
        build_wrong_diagnosis(chosen, disease, kg, rng),
        build_wrong_treatment(chosen, disease, kg, rng),
        build_contra_injection(chosen, kg, rng),
    ]

    pairs: list[dict] = []
    for neg in negatives:
        if neg is None:
            continue
        if cs["score"] - judge(neg, kg)["score"] >= MARGIN:
            pairs.append({
                "prompt": chosen.case_prompt,
                "chosen": chosen.text,
                "rejected": neg.text,
                "reject_type": neg.tag,
                "disease": disease,
            })
    return sft_sample, pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default="data/raw/ophthalmology_kg.json")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--target", type=int, default=5000, help="偏好对目标数量")
    ap.add_argument("--eval_size", type=int, default=150, help="留出作评测的疾病数")
    ap.add_argument("--clues_per_disease", type=int, default=4,
                    help="每个疾病最多取几条临床线索来扩充病例")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    kg = KnowledgeGraph.load(args.kg)
    print("KG:", json.dumps(kg.stats(), ensure_ascii=False))

    diseases = usable_diseases(kg)
    rng.shuffle(diseases)
    print(f"可用疾病(含病因+治疗链路): {len(diseases)}")

    # 划分 训练 / 评测 疾病, 避免泄漏
    eval_diseases = diseases[: max(1, args.eval_size)]
    train_diseases = diseases[max(1, args.eval_size):]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sft_rows, pref_rows = [], []
    for d in train_diseases:
        if len(pref_rows) >= args.target:
            break
        clues = clues_of(d, kg)[: args.clues_per_disease]
        for cause in clues:
            sft, pairs = make_pairs_for_clue(d, cause, kg, rng)
            if sft:
                sft_rows.append(sft)
            pref_rows.extend(pairs)

    # 评测集: 优先保留含禁忌陷阱的病例
    eval_rows = []
    for d in eval_diseases:
        cause = rng.choice(clues_of(d, kg))
        chosen = build_chosen(d, cause, kg)
        has_trap = any(kg.contraindications_of(t) for t in kg.treatments_of(d))
        eval_rows.append({
            "prompt": chosen.case_prompt,
            "gold_diagnosis": d,
            "gold_treatments": kg.treatments_of(d)[:3],
            "contraindication_trap": has_trap,
        })

    _dump(out / "sft.jsonl", sft_rows)
    _dump(out / "preference.jsonl", pref_rows)
    _dump(out / "eval.jsonl", eval_rows)

    # 统计
    from collections import Counter
    by_type = Counter(r["reject_type"] for r in pref_rows)
    print(f"\n[done] SFT 样本: {len(sft_rows)}  偏好对: {len(pref_rows)}  评测病例: {len(eval_rows)}")
    print("偏好对负例类型分布:", dict(by_type))
    print("评测集禁忌陷阱病例:", sum(r["contraindication_trap"] for r in eval_rows))
    print("输出目录:", out.resolve())


def _dump(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
