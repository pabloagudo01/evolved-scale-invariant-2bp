#!/usr/bin/env python3
"""Paired statistical analysis of blind canonical LNS evaluation results.

Outputs JSON + CSV tables. mean_diff = LNS-Evolved minus comparator (negative = E uses fewer bins).
"""
import csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LAB_SRC = os.path.join(ROOT, "src")
for _p in (HERE, LAB_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from stats_bench import analyze, holm  # noqa: E402

RES = os.path.join(ROOT, "data", "results")
SMALL_SUITES = [
    ("CLASS-rot0", "canon_class_rot0_lns.json", "canon_class_rot0_comparison.json"),
    ("CLASS-rot1", "canon_class_rot1_lns.json", "canon_class_rot1_comparison.json"),
    ("lns2bp-rot0", "canon_lns2bp_rot0_lns.json", "canon_lns2bp_rot0_comparison.json"),
    ("lns2bp-rot1", "canon_lns2bp_rot1_lns.json", "canon_lns2bp_rot1_comparison.json"),
    ("BENG-rot0", "canon_beng_rot0_lns.json", "canon_beng_rot0_comparison.json"),
    ("BENG-rot1", "canon_beng_rot1_lns.json", "canon_beng_rot1_comparison.json"),
]
METHOD_ORDER = ["LNS-Evolved", "LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside",
                "LNS-Classical-CP|area", "LNS-Classical-BAF|area"]


def load_suite(tag, fn, comp_fn=None, kind="small"):
    D = json.load(open(os.path.join(RES, fn)))
    rows = D["instances"]
    names = [r["name"] for r in rows]
    arrays = {}
    arrays["Greedy-Evolved"] = np.array([r["greedy"]["bins"] for r in rows], float)
    if D.get("rollout3_included", False) and rows[0].get("rollout3"):
        arrays["Rollout-3-Evolved"] = np.array([r["rollout3"]["bins"] for r in rows], float)
    for m in METHOD_ORDER:
        arrays[m] = np.array([r["lns"][m]["bins"] for r in rows], float)
    oracle = None
    if comp_fn:
        C = json.load(open(os.path.join(RES if os.path.exists(os.path.join(RES, comp_fn)) else os.path.join(ROOT, "resultados"), comp_fn)))
        cmap = {r["name"]: r for r in C["instances"]}
        oracle = np.array([cmap[n]["oracle60"] for n in names], float)
        arrays["Oracle60"] = oracle
    if tag.startswith("lns2bp"):
        ref = json.load(open(os.path.join(RES, "lns2bp_ref.json")))
        key = "lns_noR_bins" if tag.endswith("rot0") else "lns_R_bins"
        arrays["Published-LNS"] = np.array([ref[n][key] for n in names], float)
    elif tag.startswith("LargeScale"):
        ref = json.load(open(os.path.join(RES, "lns_large_ref.json")))
        arrays["Published-LNS"] = np.array([ref[n]["bins_R"] for n in names], float)
    # timing summaries
    timing = {}
    def tsum(key, sub=None):
        vals = [r["greedy"] if key == "greedy" else r["rollout3"] for r in rows] if key in ("greedy", "rollout3") else None
        return vals
    timing["Greedy-Evolved"] = {"cpu_sec": float(sum(r["greedy"].get("cpu_sec", 0) for r in rows)),
                                "wall_sec": float(sum(r["greedy"]["sec"] for r in rows)),
                                "invalid": int(sum(not r["greedy"]["valid"] for r in rows))}
    if "Rollout-3-Evolved" in arrays:
        timing["Rollout-3-Evolved"] = {"cpu_sec": float(sum(r["rollout3"].get("cpu_sec", 0) for r in rows)),
                                       "wall_sec": float(sum(r["rollout3"]["sec"] for r in rows)),
                                       "invalid": int(sum(not r["rollout3"]["valid"] for r in rows))}
    else:
        timing["Rollout-3-Evolved"] = None
    for m in METHOD_ORDER:
        timing[m] = {"cpu_sec": float(sum(r["lns"][m]["cpu_engine_sec"] for r in rows)),
                     "wall_sec": float(sum(r["lns"][m]["sec"] for r in rows)),
                     "iters": int(sum(r["lns"][m]["iters"] for r in rows)),
                     "invalid": int(sum(not r["lns"][m]["valid"] for r in rows)),
                     "min_fill_mean": float(np.mean([r["lns"][m]["min_fill"] for r in rows]))}
    return {"suite": tag, "n": len(rows), "names": names, "arrays": arrays, "timing": timing,
            "time_limit_s": D["time_limit_s"], "dataset": D["dataset"],
            "rollout_included": D.get("rollout3_included", False)}


FAMILIES = {
    "a_vs_lns_classical": ["LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside",
                           "LNS-Classical-CP|area", "LNS-Classical-BAF|area"],
    "b_vs_rollout_oracle": ["Rollout-3-Evolved", "Oracle60"],
    "c_vs_greedy_published": ["Greedy-Evolved", "Published-LNS"],
}


def apply_family_holm(stats):
    for fam, keys in FAMILIES.items():
        ks = [k for k in keys if k in stats and stats[k] is not None]
        if not ks:
            continue
        adj = holm([stats[k]["p_raw"] for k in ks])
        for k, p in zip(ks, adj):
            stats[k]["p_holm_family"] = float(p)
            stats[k]["holm_family"] = fam


def compare_suite(S):
    ref = S["arrays"]["LNS-Evolved"]
    comps = [k for k in S["arrays"] if k != "LNS-Evolved"]
    stats = {k: analyze(ref, S["arrays"][k]) for k in comps}
    pv = [stats[k]["p_raw"] for k in comps]
    adj = holm(pv)
    for k, p in zip(comps, adj):
        stats[k]["p_holm"] = float(p)
        stats[k]["significant_holm"] = bool(p < 0.05)
        stats[k]["comp_total_bins"] = int(round(S["arrays"][k].sum()))
    stats["LNS-Evolved"] = {"n": len(ref), "own_total_bins": int(round(ref.sum())),
                            "own_mean": float(ref.mean())}
    apply_family_holm(stats)
    return stats


def main():
    data = {}
    for tag, fn, cfn in SMALL_SUITES:
        S = load_suite(tag, fn, cfn)
        data[tag] = S
    S = load_suite("LargeScale-R-rot1", "canon_lns_large_rot1_lns.json", None, kind="large")
    # corrected oracle60 from phase2 v2b full recomputation
    O = json.load(open(os.path.join(RES, "large_oracle60_v2b.json")))
    omap = {r["name"]: r for r in O["instances"]}
    S["arrays"]["Oracle60"] = np.array([omap[n]["oracle60"] for n in S["names"]], float)
    data["LargeScale-R-rot1"] = S
    out = {"suites": {}, "pooled_small_canonical": {}, "timing": {}}
    # per-suite stats
    for tag, S in data.items():
        st = compare_suite(S)
        out["suites"][tag] = {"n": S["n"], "dataset": S["dataset"], "time_limit_s": S["time_limit_s"],
                              "rollout_included": S["rollout_included"],
                              "totals": {k: int(round(v.sum())) for k, v in S["arrays"].items()},
                              "stats_vs_lns_evolved": st,
                              "timing": S["timing"]}
        print(f"== {tag} n={S['n']} totals={out['suites'][tag]['totals']}")
        for k, stt in st.items():
            if k == "LNS-Evolved" or "wins" not in stt: continue
            print(f"  E vs {k:28s} W/T/L {stt['wins']}/{stt['ties']}/{stt['losses']} "
                  f"diff {stt['mean_diff_champ_minus_comp']:+.4f} p_holm {stt['p_holm']:.3g} "
                  f"rb {stt['rank_biserial']:+.3f} cliff {stt['cliffs_delta']:+.3f}")
    # pooled over all small canonical suites, and over the four main suites (exclude 20 BENG instances)
    def pool_stats(tags, label):
        pooled_keys = ["Greedy-Evolved", "Rollout-3-Evolved", "LNS-Classical-BSSF|area",
                       "LNS-Classical-BSSF|maxside", "LNS-Classical-CP|area",
                       "LNS-Classical-BAF|area", "Oracle60", "Published-LNS"]
        if len(tags) > 2 and any(t.startswith("BENG") for t in tags):
            # Published-LNS only covers lns2bp; handled separately for the lns2bp pool
            pass
        pooled = {k: [] for k in pooled_keys}
        pooled["LNS-Evolved"] = []
        for tag in tags:
            S = data[tag]
            for k in pooled:
                if k in S["arrays"]:
                    pooled[k].append(S["arrays"][k])
        pooled = {k: np.concatenate(v) for k, v in pooled.items() if v}
        ref = pooled["LNS-Evolved"]
        pooled = {k: v for k, v in pooled.items() if len(v) == len(ref)}
        pstats = {k: analyze(ref, pooled[k]) for k in pooled if k != "LNS-Evolved"}
        pv = [pstats[k]["p_raw"] for k in pstats]
        adj = holm(pv)
        for k, p in zip(pstats, adj):
            pstats[k]["p_holm"] = float(p)
            pstats[k]["significant_holm"] = bool(p < 0.05)
            pstats[k]["comp_total_bins"] = int(round(pooled[k].sum()))
        pstats["LNS-Evolved"] = {"n": len(ref), "own_total_bins": int(round(ref.sum())),
                                "own_mean": float(ref.mean())}
        apply_family_holm(pstats)
        return {"label": label, "n": int(len(ref)),
                "totals": {k: int(round(v.sum())) for k, v in pooled.items()},
                "stats_vs_lns_evolved": pstats}
    out["pooled_small_canonical"] = pool_stats([t for t, _, _ in SMALL_SUITES], "all_six_small_suites")
    out["pooled_main_canonical"] = pool_stats(["CLASS-rot0", "CLASS-rot1", "lns2bp-rot0", "lns2bp-rot1"],
                                              "four_main_small_suites")
    out["pooled_lns2bp"] = pool_stats(["lns2bp-rot0", "lns2bp-rot1"], "lns2bp_rot0_plus_rot1")
    pstats = out["pooled_small_canonical"]["stats_vs_lns_evolved"]
    pooled = {k: v for k, v in out["pooled_small_canonical"]["totals"].items()}
    # timing rollup + CSV table
    csv_rows = []
    for tag, S in data.items():
        for m, arr in S["arrays"].items():
            tm = S["timing"].get(m) or {}
            csv_rows.append({"suite": tag, "method": m, "n": S["n"],
                             "total_bins": int(round(arr.sum())), "mean_bins": float(arr.mean()),
                             "invalid": tm.get("invalid", 0),
                             "iters_total": tm.get("iters", 0),
                             "cpu_sec_total": tm.get("cpu_sec", 0.0),
                             "wall_sec_total": tm.get("wall_sec", 0.0)})
    for plabel, pkey in (("POOLED-SMALL-ALL", "pooled_small_canonical"),
                         ("POOLED-SMALL-MAIN4", "pooled_main_canonical"),
                         ("POOLED-LNS2BP", "pooled_lns2bp")):
        pp = out[pkey]
        for m, tb in pp["totals"].items():
            csv_rows.append({"suite": plabel, "method": m, "n": pp["n"],
                             "total_bins": tb, "mean_bins": tb / pp["n"],
                             "invalid": "", "iters_total": "", "cpu_sec_total": "", "wall_sec_total": ""})
    with open(os.path.join(RES, "canonical_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)
    json.dump(out, open(os.path.join(RES, "canonical_stats.json"), "w"), indent=1)
    print("POOLED SMALL", out["pooled_small_canonical"]["totals"])
    for k, stt in pstats.items():
        if k == "LNS-Evolved" or "wins" not in stt: continue
        print(f"  E vs {k:28s} W/T/L {stt['wins']}/{stt['ties']}/{stt['losses']} "
              f"diff {stt['mean_diff_champ_minus_comp']:+.4f} p_holm {stt['p_holm']:.3g} "
              f"rb {stt['rank_biserial']:+.3f} cliff {stt['cliffs_delta']:+.3f}")
    print("saved canonical_stats.json canonical_table.csv")


if __name__ == "__main__":
    main()
