#!/usr/bin/env python3
"""Paired statistics for the complementary clean LargeScale-R-rot1 experiments.

Reads per-instance JSONs produced by eval_lns_large_clean.py:
  * 43.0 s wall-clock budget per instance (methods 0,1,2)
  * 500 iterations per instance, no wall-clock limit (deterministic control)
plus the corrected Greedy-Evolved run, verifies layout validity and iteration
counts, and writes large_clean_stats.json and large_clean_table.csv.

mean_diff = LNS-Evolved minus comparator (negative = LNS-Evolved uses fewer bins).
Holm adjustment is applied within the family of the two classical comparators
(LNS-Classical-BSSF|area, LNS-Classical-BSSF|maxside); the Greedy-Evolved row is
reported as a single reference comparison.
"""
import csv, json, os, sys
import numpy as np
from scipy.stats import wilcoxon, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "data", "results")

NAMES = {0: "LNS-Evolved", 1: "LNS-Classical-BSSF|area", 2: "LNS-Classical-BSSF|maxside"}
CLASSICAL = ["LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside"]


def holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx]); running = max(running, val); adj[idx] = running
    return adj


def analyze(champ, comp):
    c = np.asarray(champ, float); b = np.asarray(comp, float)
    diff = c - b
    wins = int(np.sum(diff < 0)); losses = int(np.sum(diff > 0)); ties = int(np.sum(diff == 0))
    nz = -diff[diff != 0]
    if len(nz) == 0:
        stat, p = 0.0, 1.0; rb = 0.0
    else:
        res = wilcoxon(nz, alternative="two-sided", method="auto")
        stat, p = float(res.statistic), float(res.pvalue)
        ranks = rankdata(np.abs(nz))
        rb = float(np.sum(ranks * np.sign(nz)) / np.sum(ranks))
    a = np.rint(c).astype(int); bb = np.rint(b).astype(int)
    vals = np.arange(min(a.min(), bb.min()), max(a.max(), bb.max()) + 1)
    ca = np.array([(a == v).sum() for v in vals], dtype=float)
    cb = np.array([(bb == v).sum() for v in vals], dtype=float)
    greater = sum(ca[i] * cb[:i].sum() for i in range(len(vals)))
    less = sum(ca[i] * cb[i + 1:].sum() for i in range(len(vals)))
    delta = (greater - less) / (len(a) * len(bb))
    return {"n": int(len(c)), "wins": wins, "ties": ties, "losses": losses,
            "champ_mean": float(np.mean(c)), "comp_mean": float(np.mean(b)),
            "mean_diff_champ_minus_comp": float(np.mean(c - b)),
            "median_diff": float(np.median(c - b)), "wilcoxon_stat": stat, "p_raw": p,
            "rank_biserial": rb, "cliffs_delta": float(delta),
            "comp_total_bins": int(bb.sum())}


def load_protocol(prefix, mode, time_limit, iter_limit):
    merged = {}
    meta = None
    for m in (0, 1, 2):
        fn = os.path.join(RES, f"{prefix}_m{m}.json")
        D = json.load(open(fn))
        assert len(D["instances"]) == 200, (fn, len(D["instances"]))
        assert D["mode"] == mode and D["n_instances"] == 200, fn
        assert abs(D["time_limit_s"] - time_limit) < 1e-12 if mode == "time" else D["time_limit_s"] == 0.0
        assert D["iter_limit"] == iter_limit
        nm = NAMES[m]
        assert D["method_names"] == [nm], (fn, D["method_names"])
        for r in D["instances"]:
            rec = r["lns"][nm]
            assert rec["valid"] is True, (fn, r["name"])
            if mode == "iter":
                assert rec["iters"] == iter_limit, (fn, r["name"], rec["iters"])
            else:
                assert rec["iters"] > 0, (fn, r["name"])
        merged[nm] = {r["name"]: r for r in D["instances"]}
        if meta is None:
            meta = {k: D[k] for k in ("suite", "dataset", "dataset_sha256", "lns_config_sha256",
                                      "lns_engine_source_sha256", "lns_lib_sha256", "base_seed",
                                      "seed_rule", "workers", "n_instances")}
            meta["order"] = [r["name"] for r in D["instances"]]
    order = meta["order"]
    arrays = {nm: np.array([merged[nm][n]["lns"][nm]["bins"] for n in order], float) for nm in NAMES.values()}
    G = json.load(open(os.path.join(RES, "canon_lns_large_rot1_greedy_lns.json")))
    gmap = {r["name"]: r for r in G["instances"]}
    assert all(n in gmap and gmap[n]["greedy"]["valid"] for n in order)
    arrays["Greedy-Evolved"] = np.array([gmap[n]["greedy"]["bins"] for n in order], float)

    timing = {}
    for nm in list(NAMES.values()) + ["Greedy-Evolved"]:
        if nm == "Greedy-Evolved":
            rows = [gmap[n]["greedy"] for n in order]
            timing[nm] = {
                "bins": int(sum(r["bins"] for r in rows)),
                "mean_bins": float(np.mean([r["bins"] for r in rows])),
                "invalid": int(sum(not r["valid"] for r in rows)),
                "iters_total": int(sum(r["iters"] for r in rows)),
                "zero_iter_instances": int(sum(r["iters"] == 0 for r in rows)),
                "lt10_iter_instances": int(sum(r["iters"] < 10 for r in rows)),
                "cpu_engine_sec_total": float(sum(r["cpu_engine_sec"] for r in rows)),
                "wall_engine_sec_total": float(sum(r["sec_engine"] for r in rows)),
                "cpu_solve_sec_total": float(sum(r["cpu_sec"] for r in rows)),
                "wall_solve_sec_total": float(sum(r["sec"] for r in rows)),
                "max_sec_engine": float(max(r["sec_engine"] for r in rows)),
                "min_sec_engine": float(min(r["sec_engine"] for r in rows)),
                "mean_iters": float(np.mean([r["iters"] for r in rows])),
            }
        else:
            rows = [merged[nm][n]["lns"][nm] for n in order]
            timing[nm] = {
                "bins": int(sum(r["bins"] for r in rows)),
                "mean_bins": float(np.mean([r["bins"] for r in rows])),
                "invalid": int(sum(not r["valid"] for r in rows)),
                "iters_total": int(sum(r["iters"] for r in rows)),
                "zero_iter_instances": int(sum(r["iters"] == 0 for r in rows)),
                "lt10_iter_instances": int(sum(r["iters"] < 10 for r in rows)),
                "cpu_engine_sec_total": float(sum(r["cpu_engine_sec"] for r in rows)),
                "wall_engine_sec_total": float(sum(r["sec_engine"] for r in rows)),
                "cpu_solve_sec_total": float(sum(r["cpu_solve"] for r in rows)),
                "wall_solve_sec_total": float(sum(r["sec_solve"] for r in rows)),
                "max_sec_engine": float(max(r["sec_engine"] for r in rows)),
                "min_sec_engine": float(min(r["sec_engine"] for r in rows)),
                "mean_iters": float(np.mean([r["iters"] for r in rows])),
            }
    # paired stats
    stats = {}
    for nm in CLASSICAL:
        stats[nm] = analyze(arrays["LNS-Evolved"], arrays[nm])
    adj = holm([stats[nm]["p_raw"] for nm in CLASSICAL])
    for nm, p in zip(CLASSICAL, adj):
        stats[nm]["p_holm"] = float(p); stats[nm]["significant_holm"] = bool(p < 0.05)
    stats["Greedy-Evolved"] = analyze(arrays["LNS-Evolved"], arrays["Greedy-Evolved"])
    stats["Greedy-Evolved"]["p_holm"] = stats["Greedy-Evolved"]["p_raw"]
    stats["Greedy-Evolved"]["significant_holm"] = bool(stats["Greedy-Evolved"]["p_raw"] < 0.05)
    stats["LNS-Evolved"] = {"n": 200, "own_total_bins": int(arrays["LNS-Evolved"].sum()),
                            "own_mean": float(arrays["LNS-Evolved"].mean())}
    # per-size breakdown
    by_size = {}
    for pref in ("20", "40", "60", "80", "100"):
        sel = [i for i, n in enumerate(order) if n.split("_")[0] == pref]
        rec = {"n_instances": len(sel), "items": int(sum(merged["LNS-Evolved"][order[i]]["n"] for i in sel)),
               "bins": {}, "iterations": {}, "zero_iter_instances": {}}
        for nm in list(NAMES.values()) + ["Greedy-Evolved"]:
            rec["bins"][nm] = int(arrays[nm][sel].sum())
            if nm == "Greedy-Evolved":
                rec["iterations"][nm] = 0; rec["zero_iter_instances"][nm] = len(sel)
            else:
                rec["iterations"][nm] = int(sum(merged[nm][order[i]]["lns"][nm]["iters"] for i in sel))
                rec["zero_iter_instances"][nm] = int(sum(merged[nm][order[i]]["lns"][nm]["iters"] == 0 for i in sel))
        by_size[pref] = rec
    # timing alignment diagnostics
    nominal = 200.0 * time_limit if mode == "time" else None
    wall_total = timing["LNS-Evolved"]["wall_engine_sec_total"]
    out = {
        "protocol": prefix, "mode": mode, "time_limit_s": time_limit, "iter_limit": iter_limit,
        "meta": meta, "n_instances": 200, "method_order": list(NAMES.values()),
        "totals": {nm: int(round(arrays[nm].sum())) for nm in arrays},
        "stats_vs_lns_evolved": stats, "timing": timing, "by_size": by_size,
        "validation": {"layouts_validated": 600, "invalid": int(sum(t["invalid"] for nm, t in timing.items() if nm != "Greedy-Evolved")),
                       "methods": 3, "n_instances": 200},
    }
    if mode == "time":
        out["nominal_wall_sec_total"] = float(nominal)
        out["engine_wall_over_nominal_pct"] = float(100.0 * (wall_total - nominal) / nominal)
        out["engine_wall_over_nominal_ratio"] = float(wall_total / nominal)
    # diagnostics quoted in the paper (all derivable from stored totals)
    diag = {"engine_cpu_ms_per_iter": {}, "iters_ratio_vs_evolved": {},
            "delta_bins_vs_greedy": {}, "delta_bins_vs_3s_canonical": {}}
    for nm in list(NAMES.values()) + ["Greedy-Evolved"]:
        tm = timing[nm]
        if tm["iters_total"] > 0:
            diag["engine_cpu_ms_per_iter"][nm] = float(1000.0 * tm["cpu_engine_sec_total"] / tm["iters_total"])
            if nm != "LNS-Evolved":
                diag["iters_ratio_vs_evolved"][nm] = float(tm["iters_total"] / timing["LNS-Evolved"]["iters_total"])
        diag["delta_bins_vs_greedy"][nm] = int(tm["bins"] - timing["Greedy-Evolved"]["bins"])
    # reference 3.0 s canonical totals recomputed from per-instance canonical results
    L3 = json.load(open(os.path.join(RES, "canon_lns_large_rot1_lns.json")))
    ref3 = {"LNS-Evolved": sum(r["lns"]["LNS-Evolved"]["bins"] for r in L3["instances"]),
            "LNS-Classical-BSSF|area": sum(r["lns"]["LNS-Classical-BSSF|area"]["bins"] for r in L3["instances"]),
            "LNS-Classical-BSSF|maxside": sum(r["lns"]["LNS-Classical-BSSF|maxside"]["bins"] for r in L3["instances"]),
            "Greedy-Evolved": sum(r["greedy"]["bins"] for r in L3["instances"])}
    diag["canonical_3s_totals"] = ref3
    for nm in list(NAMES.values()) + ["Greedy-Evolved"]:
        diag["delta_bins_vs_3s_canonical"][nm] = int(timing[nm]["bins"] - ref3[nm])
    diag["bins_reduction_vs_greedy_pct"] = {
        nm: float(100.0 * (timing["Greedy-Evolved"]["bins"] - timing[nm]["bins"]) / timing["Greedy-Evolved"]["bins"])
        for nm in NAMES.values()}
    out["diagnostics"] = diag
    return out, arrays


def main():
    out = {"protocols": {}}
    csv_rows = []
    for prefix, mode, tl, il, label in (
            ("large_clean_t43", "time", 43.0, 0, "LargeScale-R 43.0s budget"),
            ("large_clean_iter500", "iter", 0.0, 500, "LargeScale-R 500 iterations")):
        rec, arrays = load_protocol(prefix, mode, tl, il)
        rec["label"] = label
        out["protocols"][prefix] = rec
        print(f"== {label}")
        print(" totals:", rec["totals"])
        for nm, st in rec["stats_vs_lns_evolved"].items():
            if nm == "LNS-Evolved":
                continue
            print(f"  E vs {nm:28s} {st['wins']}/{st['ties']}/{st['losses']} diff {st['mean_diff_champ_minus_comp']:+.4f} "
                  f"p_holm {st['p_holm']:.3g} rb {st['rank_biserial']:+.3f} cliff {st['cliffs_delta']:+.5f}")
        for nm, tm in rec["timing"].items():
            print(f"  {nm:28s} bins {tm['bins']} iters {tm['iters_total']} zero {tm['zero_iter_instances']} "
                  f"cpu {tm['cpu_engine_sec_total']:.2f} wall {tm['wall_engine_sec_total']:.2f}")
            if nm != "Greedy-Evolved":
                csv_rows.append({"protocol": prefix, "mode": mode, "time_limit_s": tl, "iter_limit": il,
                                 "method": nm, "n": 200, "total_bins": tm["bins"],
                                 "mean_bins": tm["bins"] / 200.0, "iters_total": tm["iters_total"],
                                 "zero_iter_instances": tm["zero_iter_instances"],
                                 "invalid": tm["invalid"], "cpu_engine_sec_total": tm["cpu_engine_sec_total"],
                                 "wall_engine_sec_total": tm["wall_engine_sec_total"],
                                 "max_sec_engine": tm["max_sec_engine"]})
        if mode == "time":
            print(f"  nominal wall 8600 s, engine wall {rec['timing']['LNS-Evolved']['wall_engine_sec_total']:.2f}, "
                  f"over nominal {rec['engine_wall_over_nominal_pct']:+.3f}%")
    json.dump(out, open(os.path.join(RES, "large_clean_stats.json"), "w"), indent=1)
    with open(os.path.join(RES, "large_clean_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)
    print("saved large_clean_stats.json and large_clean_table.csv")


if __name__ == "__main__":
    main()
