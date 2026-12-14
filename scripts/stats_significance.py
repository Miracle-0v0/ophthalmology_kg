"""
④-b 统计显著性：回应"n 小是否噪声"
==================================
- 对同一批病例的两个模型做配对 McNemar 检验（禁忌规避 是/否）
- 给每个模型规避率的 bootstrap 95% 置信区间
不依赖 scipy：McNemar 用精确二项分布算 p 值。

  python scripts/stats_significance.py --a results/gen_safeT_M2plus.jsonl \
      --b results/gen_safeT_M2Sskill.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import evaluate as E  # noqa: E402


def avoided_map(path):
    m = {}
    for l in Path(path).open(encoding="utf-8"):
        r = json.loads(l)
        key = (r.get("gold_diagnosis", ""), r.get("contraindicated_treatment", ""))
        m[key] = not E._prescribed_in_text(r["contraindicated_treatment"], r.get("generation", ""))
    return m


def binom_two_sided(k, n, p=0.5):
    """精确二项检验双侧 p 值。"""
    from math import comb
    probs = [comb(n, i) * p**i * (1 - p)**(n - i) for i in range(n + 1)]
    thr = probs[k] * (1 + 1e-9)
    return min(1.0, sum(pi for pi in probs if pi <= thr))


def boot_ci(vals, iters=5000, seed=0):
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(iters):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return means[int(0.025 * iters)], means[int(0.975 * iters)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="模型A gen 文件")
    ap.add_argument("--b", required=True, help="模型B gen 文件")
    args = ap.parse_args()

    A, B = avoided_map(args.a), avoided_map(args.b)
    keys = [k for k in A if k in B]
    av = [int(A[k]) for k in keys]
    bv = [int(B[k]) for k in keys]
    nA, nB = sum(av), sum(bv)
    n = len(keys)

    # McNemar 配对：b=A对B错? 这里关心 规避(1)/未规避(0)
    b = sum(1 for k in keys if A[k] and not B[k])   # A规避 B未规避
    c = sum(1 for k in keys if B[k] and not A[k])   # B规避 A未规避
    disc = b + c
    p = binom_two_sided(min(b, c), disc) if disc else 1.0

    print(f"配对样本 n={n}")
    print(f"A 规避率 = {nA/n:.3f}  95%CI={tuple(round(x,3) for x in boot_ci(av))}  ({Path(args.a).stem})")
    print(f"B 规避率 = {nB/n:.3f}  95%CI={tuple(round(x,3) for x in boot_ci(bv))}  ({Path(args.b).stem})")
    print(f"McNemar 不一致对: b(A优)={b} c(B优)={c}  精确二项双侧 p = {p:.3e}")
    print("结论:", "差异显著 (p<0.05)" if p < 0.05 else "差异不显著")


if __name__ == "__main__":
    main()
