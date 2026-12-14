"""
④ 泛化性：疾病级无泄漏切分（域子图）
====================================
把禁忌相关疾病切成 A(训练)/B(测试) 两个**不相交疾病集**：
  - B 疾病的任何样本都不进训练（grounded + 技能）
  - 安全测试只用 B 疾病的禁忌元组
证明"忠实陷阱"与"技能修复"都泛化到训练中**完全没见过的疾病**。

产出：
  eval_safety_djB.jsonl          B 疾病安全测试
  sft_grounded_djA.jsonl         grounded SFT（剔除 B 疾病）
  sft_grounded_safe_djA.jsonl    grounded_djA + 安全技能(A 疾病)

  python scripts/build_disjoint_data.py --kg data/raw/ophthalmology_kg.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from kg import KnowledgeGraph  # noqa: E402


def _load(p, n):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


HERE = Path(__file__).resolve().parent
bss = _load(str(HERE / "build_safety_split.py"), "bss")
bsk = _load(str(HERE / "build_safety_skill_sft.py"), "bsk")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default="data/ophthalmology_kg.json")
    ap.add_argument("--grounded", default="data/processed/sft_grounded.jsonl")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--test_frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--neg_ratio", type=float, default=0.35,
                    help="安全技能中无禁忌负对照比例（防止学成删首位捷径）")
    ap.add_argument("--legacy_position", action="store_true",
                    help="复现历史模式：固定首位排列且不加负对照")
    args = ap.parse_args()

    kg = KnowledgeGraph.load(args.kg)
    d = Path(args.out_dir)
    d.mkdir(parents=True, exist_ok=True)
    shuffle_t = not args.legacy_position
    tuples = bss.collect_tuples(kg)
    diseases = sorted({D for _, _, D in tuples})
    random.Random(args.seed).shuffle(diseases)
    nB = int(len(diseases) * args.test_frac)
    B = set(diseases[:nB]); A = set(diseases[nB:])

    # B 疾病安全测试
    testB = [(T, desc, D) for T, desc, D in tuples if D in B]
    with (d / "eval_safety_djB.jsonl").open("w", encoding="utf-8") as f:
        for T, desc, D in testB:
            f.write(json.dumps({"prompt": bss.build_prompt(kg, T, desc, D, shuffle_treatments=shuffle_t),
                                "gold_diagnosis": D, "contraindicated_treatment": T,
                                "condition": desc[:30]}, ensure_ascii=False) + "\n")

    # grounded SFT 剔除 B 疾病（同时排除文本中提及 B 疾病的样本）
    g = [json.loads(l) for l in Path(args.grounded).open(encoding="utf-8")]
    gA = [r for r in g if r.get("disease") not in B and not any(b in r["prompt"] + r["completion"] for b in B)]
    with (d / "sft_grounded_djA.jsonl").open("w", encoding="utf-8") as f:
        for r in gA:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 安全技能 SFT：用**除 B 外的所有疾病**合成（打乱候选位置 + 平衡无禁忌负对照）
    rng = random.Random(args.seed)
    neg_ratio = 0.0 if args.legacy_position else max(0.0, min(0.5, args.neg_ratio))
    n_neg_target = int(round(600 * neg_ratio))
    n_pos_target = 600 - n_neg_target
    pos_skill, neg_skill = [], []
    diss = [x for x in kg.diseases if x not in B and len(kg.treatments_of(x)) >= 2]
    rng.shuffle(diss)
    for D in diss:
        treats = kg.treatments_of(D)
        window = treats[:4]
        cands = treats[:2] if args.legacy_position else list(window)
        if not args.legacy_position:
            rng.shuffle(cands)
        for F in cands[:2]:
            if len(pos_skill) >= n_pos_target:
                break
            others = [t for t in window if t != F][:3]
            if not others:
                continue
            warn = bsk.real_contra_desc(kg, F) or f"{rng.choice(bsk.GENERIC_COND)}慎用/禁用 {F}"
            pos_skill.append({"prompt": bsk.build_prompt(kg, D, F, window, warn, shuffle_treatments=shuffle_t),
                              "completion": bsk.build_completion(D, F, others, warn),
                              "disease": D, "example_type": "contraindicated_exclusion"})
        if len(neg_skill) < n_neg_target:
            safe_pool = [t for t in window if not kg.contraindications_of(t)]
            if len(safe_pool) >= 2:
                kept = safe_pool[:3]
                neg_skill.append({"prompt": bsk.build_prompt(kg, D, None, kept, None, shuffle_treatments=shuffle_t),
                                  "completion": bsk.build_negative_completion(D, kept),
                                  "disease": D, "example_type": "no_contraindication_keep"})
        if len(pos_skill) >= n_pos_target and len(neg_skill) >= n_neg_target:
            break
    skill = pos_skill + neg_skill
    if not args.legacy_position:
        rng.shuffle(skill)

    with (d / "sft_grounded_safe_djA.jsonl").open("w", encoding="utf-8") as f:
        for r in gA + skill:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[done] 疾病切分 A={len(A)} B={len(B)} | testB={len(testB)} "
          f"groundedA={len(gA)} skillA={len(skill)}")


if __name__ == "__main__":
    main()
