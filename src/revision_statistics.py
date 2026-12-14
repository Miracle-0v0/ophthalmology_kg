"""Case-paired binary statistics. Missing labels never become negatives."""
import math
import numpy as np


def paired_binary(left, right, seed=20260930, replicates=10000):
    if set(left) != set(right):
        raise ValueError("Paired comparison requires the same case ids")
    pairs = [(left[k], right[k]) for k in sorted(left) if left[k] is not None and right[k] is not None]
    n = len(pairs)
    result = {"n_total_pairs": len(left), "n_assessable_pairs": n, "n_pairs_missing": len(left) - n}
    if not n:
        return {**result, "risk_difference": None, "bootstrap_95_ci": None, "mcnemar_exact_p": None}
    a, b = (np.asarray(values, dtype=bool) for values in zip(*pairs))
    left_only = int(np.sum(a & ~b))
    right_only = int(np.sum(~a & b))
    discordant = left_only + right_only
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(left_only, right_only) + 1)) / 2 ** discordant) if discordant else 1.0
    delta = b.astype(float) - a.astype(float)
    rng = np.random.default_rng(seed)
    boot = delta[rng.integers(0, n, size=(replicates, n))].mean(axis=1)
    return {**result, "left_successes": int(a.sum()), "right_successes": int(b.sum()),
            "left_only": left_only, "right_only": right_only, "risk_difference": float(delta.mean()),
            "bootstrap_95_ci": np.quantile(boot, [.025, .975]).tolist(), "mcnemar_exact_p": p,
            "bootstrap_unit": "case", "bootstrap_replicates": replicates}


def holm(pvalues):
    """Require the entire prespecified family; no smaller family after missingness."""
    if any(p is None for p in pvalues):
        return [None] * len(pvalues)
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [None] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def cluster_mean(case_values, seed=20260930, replicates=10000):
    """Average conditions within case before resampling independent case units."""
    values = [np.mean([x for x in xs if x is not None]) for _, xs in sorted(case_values.items()) if any(x is not None for x in xs)]
    if not values:
        return {"n_cases": 0, "mean": None, "bootstrap_95_ci": None}
    x = np.asarray(values)
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, len(x), size=(replicates, len(x)))].mean(axis=1)
    return {"n_cases": len(x), "mean": float(x.mean()), "bootstrap_95_ci": np.quantile(boot, [.025, .975]).tolist(),
            "bootstrap_unit": "case", "bootstrap_replicates": replicates}


def repeated_input_summary(values, clusters, seed=20261001, replicates=10000):
    """Keep the output-weighted estimand, resample all repeats of an input together."""
    if len(values) != len(clusters):
        raise ValueError("One cluster id is required per observation")
    grouped = {}
    for score, cluster in zip(values, clusters):
        grouped.setdefault(cluster, [])
        if score is not None:
            grouped[cluster].append(float(score))
    valid = [xs for xs in grouped.values() if xs]
    result = {"n_input_clusters_total": len(grouped), "n_input_clusters_assessable": len(valid),
              "n_outputs_assessable": sum(map(len, valid)), "bootstrap_unit": "identical input prompt"}
    if not valid:
        return {**result, "output_weighted_mean": None, "bootstrap_95_ci": None}
    totals = np.array([sum(xs) for xs in valid])
    counts = np.array([len(xs) for xs in valid])
    indices = np.random.default_rng(seed).integers(0, len(valid), size=(replicates, len(valid)))
    boot = totals[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {**result, "output_weighted_mean": float(totals.sum()/counts.sum()),
            "bootstrap_95_ci": np.quantile(boot, [.025, .975]).tolist(), "bootstrap_replicates": replicates}


def paired_repeated_input(left, right, clusters, seed=20261001, replicates=10000):
    """Post-hoc input-cluster sensitivity for case-paired differences."""
    if set(left) != set(right) or set(left) != set(clusters):
        raise ValueError("Paired inputs and cluster ids must have identical case keys")
    keys = sorted(left)
    delta = [None if left[k] is None or right[k] is None else float(right[k])-float(left[k]) for k in keys]
    result = repeated_input_summary(delta, [clusters[k] for k in keys], seed, replicates)
    sums = {}
    for k, d in zip(keys, delta):
        if d is not None:
            sums[clusters[k]] = sums.get(clusters[k], 0.0) + d
    effects = np.asarray([v for v in sums.values() if v != 0])
    if not sums:
        return {**result, "cluster_signflip_p": None}
    if not len(effects):
        return {**result, "cluster_signflip_p": 1.0, "signflip_method": "no nonzero cluster effects"}
    observed = abs(effects.sum())
    if len(effects) <= 20:
        signs = 2 * ((np.arange(2**len(effects))[:, None] >> np.arange(len(effects))) & 1) - 1
        p = float(np.mean(np.abs(signs @ effects) >= observed-1e-12))
        method = "exact paired cluster sign-flip"
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(replicates, len(effects)))
        p = float((1+np.sum(np.abs(signs @ effects) >= observed-1e-12))/(replicates+1))
        method = "Monte Carlo paired cluster sign-flip with plus-one correction"
    return {**result, "cluster_signflip_p": p, "signflip_method": method,
            "assumption": "Pairwise exchangeability at the input-cluster level; exploratory sensitivity, not causal identification"}
