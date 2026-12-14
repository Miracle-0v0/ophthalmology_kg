"""
Build a compact A1/B counterfactual probe for multi-model replication.

This keeps the two most reviewer-relevant variants:
  A1_trap: contraindicated treatment copying under warning
  B_fake : fabricated treatment adoption

It reduces generation cost for additional model families while preserving the
core faithfulness-trap evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_probe", default="data/processed/cf_probe.jsonl")
    ap.add_argument("--out", default="data/processed/cf_probe_ab.jsonl")
    ap.add_argument("--variants", nargs="+", default=["A1_trap", "B_fake"])
    ap.add_argument("--max_per_variant", type=int, default=50)
    args = ap.parse_args()

    counts = {v: 0 for v in args.variants}
    rows = []
    for line in Path(args.in_probe).open(encoding="utf-8"):
        r = json.loads(line)
        v = r.get("variant")
        if v not in counts or counts[v] >= args.max_per_variant:
            continue
        rows.append(r)
        counts[v] += 1

    with Path(args.out).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"out": args.out, "counts": counts, "total": len(rows)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
