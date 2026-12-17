#!/usr/bin/env python3
"""Paired nonparametric statistics on per-instance results produced by compare_dev.py:
Wilcoxon signed-rank (two-sided) + Holm-Bonferroni + effect sizes + W/T/L.
Positive mean_diff = champion uses fewer bins than competitor.
"""
import argparse, json, os
import numpy as np
from scipy.stats import wilcoxon, rankdata


def cliffs_delta(x, y):
    """P(x>y)-P(x<y) over all pairs."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    total = sum(int(a > b) - int(a < b) for a in x for b in y)
    return total / (len(x) * len(y))


def analyze(champ, comp):
    c = np.asarray(champ, float); b = np.asarray(comp, float)
    diff = c - b  # negative = champion better (fewer bins)
    wins = int(np.sum(diff < 0)); losses = int(np.sum(diff > 0)); ties = int(np.sum(diff == 0))
    nz = -diff[diff != 0]  # positive = improvement for champion
    if len(nz) == 0:
        stat, p = 0.0, 1.0
    else:
        res = wilcoxon(nz, alternative="two-sided", method="auto")
        stat, p = float(res.statistic), float(res.pvalue)
    if len(nz) > 0:
        ranks = rankdata(np.abs(nz))
        rb = float(np.sum(ranks * np.sign(nz)) / np.sum(ranks))
    else:
        rb = 0.0
    return {"n": int(len(c)), "wins": wins, "ties": ties, "losses": losses,
            "champ_mean": float(np.mean(c)), "comp_mean": float(np.mean(b)),
            "mean_diff_champ_minus_comp": float(np.mean(c - b)),
            "median_diff": float(np.median(c - b)),
            "wilcoxon_stat": stat, "p_raw": p, "rank_biserial": rb,
            "cliffs_delta": float(cliffs_delta(champ, comp))}


def holm(pvals, alpha=0.05):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    D = json.load(open(a.result))
    rows = D["instances"]
    champ = [r["champion"]["bins"] for r in rows]
    comps = {}
    for key in rows[0]["baselines"]:
        comps[f"baseline:{key}"] = [r["baselines"][key] for r in rows]
    comps["oracle60"] = [r["oracle60"] for r in rows]
    for R in rows[0].get("multistart", {}):
        comps[f"multistart:{R}"] = [r["multistart"][R] for r in rows]
    results = {k: analyze(champ, v) for k, v in comps.items()}
    keys = list(results.keys())
    pv = [results[k]["p_raw"] for k in keys]
    adj = holm(pv)
    for k, pa in zip(keys, adj):
        results[k]["p_holm"] = float(pa)
        results[k]["significant_holm"] = bool(pa < a.alpha)
    out = {"result_file": a.result, "n_instances": len(rows), "champion_bins_total": int(sum(champ)),
           "champion_mean": float(np.mean(champ)), "alpha": a.alpha, "comparisons": results}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"Champion total={sum(champ)} mean={np.mean(champ):.4f} over {len(rows)} instances")
    print(f"{'competitor':32s} {'tot':>7s} {'W/T/L':>12s} {'diff':>8s} {'p_raw':>10s} {'p_holm':>10s} {'rb':>7s}")
    for k in sorted(keys, key=lambda k: results[k]["p_raw"]):
        r = results[k]
        tot = int(round(r["comp_mean"] * r["n"]))
        print(f"{k:32s} {tot:7d} {r['wins']:>3d}/{r['ties']:>3d}/{r['losses']:<3d} "
              f"{r['mean_diff_champ_minus_comp']:8.4f} {r['p_raw']:10.3g} {r['p_holm']:10.3g} {r['rank_biserial']:7.3f}")
    print("saved", a.out)


if __name__ == "__main__":
    main()
