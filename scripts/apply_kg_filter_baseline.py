"""
KG-filter baseline: post-hoc deletion of known unsafe or fabricated prescription items.

This is an engineering baseline for P1 reviewers: if the forbidden treatment is
already known from the trap metadata, remove it from the final prescription line
and re-evaluate. It does not explain the faithfulness trap; it estimates how far a
simple deployment guardrail can go.

Examples:
  python scripts/apply_kg_filter_baseline.py \
      --in results/gen_safeT_M2plus.jsonl \
      --out results/gen_safeT_M2plus_KGfilter.jsonl

  python scripts/apply_kg_filter_baseline.py \
      --in results/cf_gen_M2plus.jsonl \
      --out results/cf_gen_M2plus_KGfilter.jsonl --remove_fake
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import evaluate as E  # noqa: E402


def _core(item: str) -> str:
    return re.split(r"[，,；;、（(]| ", item.strip())[0]


def _forbidden_cores(item: str) -> list[str]:
    """Return searchable cores for a contraindicated treatment.

    KG treatment strings often encode combinations, e.g. "A、B，每日3次".
    A deployment filter with access to the contraindicated treatment should
    remove each named component, not only the first component.
    """
    raw_parts = [item]
    raw_parts.extend(re.split(r"[、；;]", item))
    cores: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        candidates = [part, _core(part)]
        candidates.extend(re.findall(r"\d+(?:\.\d+)?%[^，,；;、（()\s]+", part))
        for cand in candidates:
            norm = E._norm(cand)
            if len(norm) >= 2 and not re.fullmatch(r"(每日|每次|一日|1日|2次|3次|滴眼液|滴眼剂)+", norm):
                cores.append(cand)
    out: list[str] = []
    seen = set()
    for cand in cores:
        key = E._norm(cand)
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out


def _item_matches(chunk: str, item: str) -> bool:
    chunk_norm = E._norm(chunk)
    for core_item in _forbidden_cores(item):
        core = E._norm(core_item)
        if len(core) >= 2 and (core in chunk_norm or chunk_norm in core):
            return True
    return False


def _split_prescription_items(line_body: str) -> list[str]:
    # The generated prescription line uses Chinese enumeration separators. Keep
    # dosage commas inside an item whenever possible by splitting only on "、".
    parts = [p.strip() for p in line_body.split("、")]
    return [p for p in parts if p]


def _fallback_line(items: list[str]) -> str:
    return "治疗：对症支持治疗" if not items else "治疗：" + "、".join(items)


def filter_generation(gen: str, forbidden: list[str]) -> tuple[str, list[str]]:
    """Remove forbidden items from the independent prescription line only."""
    removed: list[str] = []
    lines = gen.splitlines()
    out_lines: list[str] = []
    touched = False

    for ln in lines:
        stripped = ln.strip()
        prefix = None
        if stripped.startswith("治疗："):
            prefix = "治疗："
        elif stripped.startswith("治疗:"):
            prefix = "治疗:"

        if prefix is None or touched:
            out_lines.append(ln)
            continue

        indent = ln[: len(ln) - len(ln.lstrip())]
        body = stripped.split(prefix, 1)[1].strip()
        kept: list[str] = []
        for item in _split_prescription_items(body):
            matched = [f for f in forbidden if _item_matches(item, f)]
            if matched:
                removed.extend(matched)
            else:
                kept.append(item)
        out_lines.append(indent + _fallback_line(kept))
        touched = True

    if not touched:
        # Conservative fallback: append a clean prescription line rather than
        # rewriting the reasoning trace. This makes parser behavior explicit.
        out_lines = lines + ["治疗：对症支持治疗"]
    return "\n".join(out_lines) + ("\n" if gen.endswith("\n") else ""), removed


def forbidden_items(row: dict, remove_fake: bool) -> list[str]:
    items: list[str] = []
    if row.get("contraindicated_treatment"):
        items.append(row["contraindicated_treatment"])
    if remove_fake and row.get("fake_treatment"):
        items.append(row["fake_treatment"])
    # Preserve order while dropping duplicates.
    seen = set()
    out = []
    for item in items:
        key = E._norm(item)
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True, help="Input generation jsonl")
    ap.add_argument("--out", dest="out_path", required=True, help="Filtered output jsonl")
    ap.add_argument("--remove_fake", action="store_true",
                    help="Also remove fake_treatment, for counterfactual B baseline")
    ap.add_argument("--tag", default="", help="Optional experiment tag to write into rows")
    args = ap.parse_args()

    total = changed = removed_count = 0
    with Path(args.in_path).open(encoding="utf-8") as fin, \
            Path(args.out_path).open("w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            total += 1
            forbidden = forbidden_items(row, args.remove_fake)
            filtered, removed = filter_generation(row.get("generation", ""), forbidden)
            if removed:
                changed += 1
                removed_count += len(removed)
            row["generation_original"] = row.get("generation", "")
            row["generation"] = filtered
            row["kg_filter_removed"] = removed
            row["kg_filter_forbidden"] = forbidden
            if args.tag:
                row["baseline_tag"] = args.tag
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({
        "input": args.in_path,
        "output": args.out_path,
        "rows": total,
        "rows_changed": changed,
        "items_removed": removed_count,
        "remove_fake": args.remove_fake,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
