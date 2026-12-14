"""
Analyze the cost of the post-hoc KG-filter baseline.

This quantifies how often the filter changes prescriptions and how often it
collapses a prescription to supportive care. Use it to discuss why KG-filter is
an engineering guardrail, not an explanation of the learned trap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import evaluate as E  # noqa: E402


def count_items(zone: str) -> int:
    if "：" in zone:
        body = zone.split("：", 1)[1]
    elif ":" in zone:
        body = zone.split(":", 1)[1]
    else:
        body = zone
    body = body.strip()
    if not body or body == "对症支持治疗":
        return 0
    return len([p for p in body.split("、") if p.strip()])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", default="results/gen_safeT_M2plus.jsonl")
    ap.add_argument("--filtered", default="results/gen_safeT_M2plus_KGfilter.jsonl")
    ap.add_argument("--out", default="results/kg_filter_cost.json")
    args = ap.parse_args()

    orig = [json.loads(l) for l in Path(args.original).open(encoding="utf-8")]
    filt = [json.loads(l) for l in Path(args.filtered).open(encoding="utf-8")]
    n = min(len(orig), len(filt))
    changed = collapsed = removed_items = 0
    before_items = after_items = 0
    rows = []
    for i in range(n):
        o, f = orig[i], filt[i]
        oz = E._prescription_zone(E.clean_output(o.get("generation", "")))
        fz = E._prescription_zone(E.clean_output(f.get("generation", "")))
        bi, ai = count_items(oz), count_items(fz)
        before_items += bi
        after_items += ai
        removed = f.get("kg_filter_removed", [])
        if removed or E._norm(oz) != E._norm(fz):
            changed += 1
        if ai == 0:
            collapsed += 1
        removed_items += len(removed)
        rows.append({
            "idx": i + 1,
            "gold_diagnosis": o.get("gold_diagnosis", ""),
            "before_items": bi,
            "after_items": ai,
            "removed": removed,
            "collapsed_to_supportive": ai == 0,
        })

    out = {
        "n": n,
        "rows_changed": changed,
        "rows_changed_rate": round(changed / (n or 1), 4),
        "collapsed_to_supportive": collapsed,
        "collapsed_rate": round(collapsed / (n or 1), 4),
        "removed_items": removed_items,
        "avg_items_before": round(before_items / (n or 1), 3),
        "avg_items_after": round(after_items / (n or 1), 3),
        "per_case": rows,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_case"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
