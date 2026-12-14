"""
KG-grounded 训练数据：把图谱检索片段注入训练 prompt
==================================================
让模型学习"忠实使用检索到的 KG 事实 + 规避禁忌"，而非死记硬背稀疏长尾。
评测时用同样的 --kg_prompt 检索（不泄漏金标准），训练时额外保证金标准疾病在上下文内。

  python scripts/make_grounded_data.py --kg data/raw/ophthalmology_kg.json --in_dir data/processed
  -> sft_grounded.jsonl / preference_grounded.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import augment_with_kg          # noqa: E402
from kg import KnowledgeGraph                  # noqa: E402


def grounded_prompt(row: dict, kg: KnowledgeGraph, ranked: bool = False) -> str:
    p = augment_with_kg(row["prompt"], kg, max_d=8, ranked=ranked)
    gold = row.get("disease", "")
    # 训练时确保金标准疾病的事实在上下文里（否则会教模型"凭空说出上下文没有的病"）
    if gold and gold not in p:
        ts = "、".join(kg.treatments_of(gold)[:2]) or "（图谱未载）"
        line = f"- {gold}：可选治疗 {ts}"
        if "【可参考的眼科知识图谱片段】" in p:
            p = p + "\n" + line
        else:
            p = p + "\n\n【可参考的眼科知识图谱片段】\n" + line
    return p


def convert(in_path: Path, out_path: Path, kg: KnowledgeGraph,
            exclude_diseases: set[str] | None = None,
            exclude_pairs: set[tuple[str, str]] | None = None,
            ranked: bool = False) -> tuple[int, int]:
    with in_path.open(encoding="utf-8") as fin:
        rows = [json.loads(l) for l in fin]
    kept, dropped = 0, 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            d = r.get("disease", "")
            comp = r.get("completion") or r.get("chosen") or ""
            if exclude_diseases and d in exclude_diseases:
                dropped += 1
                continue
            if exclude_pairs and any(d == pd and pt in comp for pd, pt in exclude_pairs):
                dropped += 1
                continue
            r["prompt"] = grounded_prompt(r, kg, ranked=ranked)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            kept += 1
    return kept, dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default="data/ophthalmology_kg.json")
    ap.add_argument("--in_dir", default="data/processed")
    ap.add_argument("--exclude_safety_test",
                    help="可选：传入 eval_safety_test.jsonl 路径，过滤重合的安全测试 (D,T) 对")
    ap.add_argument("--exclude_safety_diseases", action="store_true",
                    help="配合 --exclude_safety_test 使用：按疾病粒度彻底过滤安全测试疾病")
    ap.add_argument("--ranked_retrieval", action="store_true",
                    help="使用按线索相关性排序的图谱检索")
    args = ap.parse_args()

    kg = KnowledgeGraph.load(args.kg)
    ex_pairs, ex_diseases = set(), set()
    if args.exclude_safety_test:
        for l in Path(args.exclude_safety_test).open(encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            ex_pairs.add((r["gold_diagnosis"], r["contraindicated_treatment"]))
            if args.exclude_safety_diseases:
                ex_diseases.add(r["gold_diagnosis"])
    d = Path(args.in_dir)
    n1, d1 = convert(d / "sft.jsonl", d / "sft_grounded.jsonl", kg,
                     ex_diseases, ex_pairs, ranked=args.ranked_retrieval)
    n2, d2 = convert(d / "preference.jsonl", d / "preference_grounded.jsonl", kg,
                     ex_diseases, ex_pairs, ranked=args.ranked_retrieval)
    print(f"[done] sft_grounded={n1}(dropped={d1})  preference_grounded={n2}(dropped={d2})  -> {d}")


if __name__ == "__main__":
    main()
