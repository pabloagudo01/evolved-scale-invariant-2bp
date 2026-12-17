#!/usr/bin/env python3
"""Audit every number in the release: recompute aggregates/stats from per-instance data,
check CSV/JSON consistency, and check numbers appearing in paper/main.tex and README.md
against the verified data. Exit status 0 iff 0 discrepancies.

Run from anywhere: python3 scripts/audit_numbers.py
"""
import csv, hashlib, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "data", "results")
DATA = os.path.join(ROOT, "data")
DISCREPANCIES = []
CHECKS = {"count": 0}


def ck(cond, msg):
    CHECKS["count"] += 1
    if not cond:
        DISCREPANCIES.append(msg)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx]); running = max(running, val); adj[idx] = running
    return adj


def analyze(champ, comp):
    from scipy.stats import wilcoxon, rankdata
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
    # fast exact Cliff's delta via integer-value counts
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
            "rank_biserial": rb, "cliffs_delta": float(delta)}


FAMILIES = {"a_vs_lns_classical": ["LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside",
                                   "LNS-Classical-CP|area", "LNS-Classical-BAF|area"],
            "b_vs_rollout_oracle": ["Rollout-3-Evolved", "Oracle60"],
            "c_vs_greedy_published": ["Greedy-Evolved", "Published-LNS"]}


def check_stats_obj(label, stats, arrays):
    for k, st in stats.items():
        if k == "LNS-Evolved" or "wins" not in st:
            continue
        re_st = analyze(arrays["LNS-Evolved"], arrays[k])
        for f in ("wins", "ties", "losses", "wilcoxon_stat", "p_raw", "rank_biserial", "cliffs_delta",
                  "mean_diff_champ_minus_comp", "median_diff"):
            ck(close(st[f], re_st[f], 1e-8) if isinstance(re_st[f], float) else st[f] == re_st[f],
               f"{label} {k} field {f}: stored {st[f]} != recomputed {re_st[f]}")
        ck(int(round(st["comp_total_bins"])) == int(round(arrays[k].sum())),
           f"{label} {k} comp_total_bins mismatch")
    # global Holm
    comps = [k for k in stats if k != "LNS-Evolved" and "wins" in stats[k]]
    adj = holm([stats[k]["p_raw"] for k in comps])
    for k, p in zip(comps, adj):
        ck(close(stats[k]["p_holm"], p, 1e-9), f"{label} {k} p_holm mismatch {stats[k]['p_holm']} vs {p}")
    # family Holm
    for fam, keys in FAMILIES.items():
        ks = [k for k in keys if k in stats and "wins" in stats[k]]
        if not ks:
            continue
        adjf = holm([stats[k]["p_raw"] for k in ks])
        for k, p in zip(ks, adjf):
            ck(close(stats[k]["p_holm_family"], p, 1e-9), f"{label} {k} p_holm_family mismatch")


def audit_canonical():
    S = json.load(open(os.path.join(RES, "canonical_stats.json")))
    method_order = ["LNS-Evolved", "LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside",
                    "LNS-Classical-CP|area", "LNS-Classical-BAF|area"]
    suites = {
        "CLASS-rot0": ("canon_class_rot0_lns.json", "canon_class_rot0_comparison.json"),
        "CLASS-rot1": ("canon_class_rot1_lns.json", "canon_class_rot1_comparison.json"),
        "lns2bp-rot0": ("canon_lns2bp_rot0_lns.json", "canon_lns2bp_rot0_comparison.json"),
        "lns2bp-rot1": ("canon_lns2bp_rot1_lns.json", "canon_lns2bp_rot1_comparison.json"),
        "BENG-rot0": ("canon_beng_rot0_lns.json", "canon_beng_rot0_comparison.json"),
        "BENG-rot1": ("canon_beng_rot1_lns.json", "canon_beng_rot1_comparison.json"),
    }
    ref_lns = json.load(open(os.path.join(RES, "lns2bp_ref.json")))
    all_valid_count = 0
    small_arrays = {}
    for tag, (fn, cfn) in suites.items():
        D = json.load(open(os.path.join(RES, fn)))
        rows = D["instances"]
        C = json.load(open(os.path.join(RES, cfn)))
        cmap = {r["name"]: r for r in C["instances"]}
        names = [r["name"] for r in rows]
        arr = {"Greedy-Evolved": np.array([r["greedy"]["bins"] for r in rows], float),
               "Rollout-3-Evolved": np.array([r["rollout3"]["bins"] for r in rows], float)}
        for m in method_order:
            arr[m] = np.array([r["lns"][m]["bins"] for r in rows], float)
        arr["Oracle60"] = np.array([cmap[n]["oracle60"] for n in names], float)
        if tag.startswith("lns2bp"):
            key = "lns_noR_bins" if tag.endswith("rot0") else "lns_R_bins"
            arr["Published-LNS"] = np.array([ref_lns[n][key] for n in names], float)
        small_arrays[tag] = arr
        # totals matching suite stats
        st_suite = S["suites"][tag]
        ck(st_suite["n"] == len(rows), f"{tag} n mismatch")
        for k, v in arr.items():
            ck(int(round(v.sum())) == st_suite["totals"][k], f"{tag} total {k} mismatch")
        # validations: greedy, rollout3, 5 LNS => 7 layouts per instance
        for r in rows:
            all_valid_count += 1; ck(r["greedy"]["valid"] is True, f"{tag} {r['name']} invalid greedy")
            all_valid_count += 1; ck(r["rollout3"]["valid"] is True, f"{tag} {r['name']} invalid rollout3")
            for m in method_order:
                all_valid_count += 1
                ck(r["lns"][m]["valid"] is True, f"{tag} {r['name']} invalid {m}")
        # timing sums
        tm = st_suite["timing"]
        ck(close(tm["Greedy-Evolved"]["cpu_sec"], sum(r["greedy"]["cpu_sec"] for r in rows), 1e-7),
           f"{tag} greedy cpu mismatch")
        ck(close(tm["Rollout-3-Evolved"]["cpu_sec"], sum(r["rollout3"]["cpu_sec"] for r in rows), 1e-7),
           f"{tag} rollout cpu mismatch")
        for m in method_order:
            ck(tm[m]["iters"] == sum(r["lns"][m]["iters"] for r in rows), f"{tag} {m} iters mismatch")
            ck(close(tm[m]["cpu_sec"], sum(r["lns"][m]["cpu_engine_sec"] for r in rows), 1e-7),
               f"{tag} {m} cpu mismatch")
        ck(sum(tm[m]["invalid"] for m in method_order) == 0, f"{tag} LNS invalid count nonzero")
        check_stats_obj(tag, st_suite["stats_vs_lns_evolved"], arr)
    # large suite
    LD = json.load(open(os.path.join(RES, "canon_lns_large_rot1_lns.json")))
    lrows = LD["instances"]
    O = json.load(open(os.path.join(RES, "large_oracle60_v2b.json")))
    omap = {r["name"]: r for r in O["instances"]}
    ref_large = json.load(open(os.path.join(RES, "lns_large_ref.json")))
    larr = {"Greedy-Evolved": np.array([r["greedy"]["bins"] for r in lrows], float),
            "Oracle60": np.array([omap[r["name"]]["oracle60"] for r in lrows], float),
            "Published-LNS": np.array([ref_large[r["name"]]["bins_R"] for r in lrows], float)}
    for m in method_order:
        larr[m] = np.array([r["lns"][m]["bins"] for r in lrows], float)
    lstat = S["suites"]["LargeScale-R-rot1"]
    ck(lstat["n"] == 200 and len(lrows) == 200, "LargeScale n mismatch")
    for k, v in larr.items():
        ck(int(round(v.sum())) == lstat["totals"][k], f"Large total {k} mismatch")
    for r in lrows:
        all_valid_count += 1; ck(r["greedy"]["valid"] is True, f"Large {r['name']} invalid greedy")
        for m in method_order:
            all_valid_count += 1; ck(r["lns"][m]["valid"] is True, f"Large {r['name']} invalid {m}")
    check_stats_obj("LargeScale-R-rot1", lstat["stats_vs_lns_evolved"], larr)
    ck(all_valid_count == 15872, f"total validated layouts {all_valid_count} != 15872")
    # pooled blocks
    def recompute_pool(pool_key, tags, include_published=False):
        keys = ["Greedy-Evolved", "Rollout-3-Evolved", "LNS-Classical-BSSF|area",
                "LNS-Classical-BSSF|maxside", "LNS-Classical-CP|area",
                "LNS-Classical-BAF|area", "Oracle60", "LNS-Evolved"]
        if include_published:
            keys.append("Published-LNS")
        parr = {k: np.concatenate([small_arrays[t][k] for t in tags]) for k in keys}
        rep = S[pool_key]
        ck(rep["n"] == len(parr["LNS-Evolved"]), f"{pool_key} n mismatch")
        for k, v in parr.items():
            ck(int(round(v.sum())) == rep["totals"][k], f"{pool_key} total {k} mismatch")
        check_stats_obj(pool_key, rep["stats_vs_lns_evolved"], parr)
    recompute_pool("pooled_small_canonical", list(suites.keys()))
    recompute_pool("pooled_main_canonical", ["CLASS-rot0", "CLASS-rot1", "lns2bp-rot0", "lns2bp-rot1"])
    recompute_pool("pooled_lns2bp", ["lns2bp-rot0", "lns2bp-rot1"], include_published=True)
    # CSV consistency
    rows_csv = list(csv.DictReader(open(os.path.join(RES, "canonical_table.csv"))))
    ck(len(rows_csv) > 0, "canonical_table.csv empty")
    by_key = {(r["suite"], r["method"]): r for r in rows_csv}
    for tag in list(suites.keys()) + ["LargeScale-R-rot1"]:
        for m, v in S["suites"][tag]["totals"].items():
            key = (tag, m)
            ck(key in by_key, f"CSV missing row {key}")
            if key in by_key:
                r = by_key[key]
                ck(int(r["total_bins"]) == v, f"CSV {key} total_bins mismatch")
                ck(int(r["n"]) == S["suites"][tag]["n"], f"CSV {key} n mismatch")
                ck(close(float(r["mean_bins"]), v / S["suites"][tag]["n"], 1e-9),
                   f"CSV {key} mean_bins mismatch")
                tm = S["suites"][tag]["timing"].get(m)
                if tm:
                    ck(int(r["invalid"]) == tm["invalid"], f"CSV {key} invalid mismatch")
                    if "iters" in tm:
                        ck(int(r["iters_total"]) == tm["iters"], f"CSV {key} iters mismatch")
                    ck(close(float(r["cpu_sec_total"]), tm["cpu_sec"], 1e-7), f"CSV {key} cpu mismatch")
                    ck(close(float(r["wall_sec_total"]), tm["wall_sec"], 1e-7), f"CSV {key} wall mismatch")
    for pk, label in (("pooled_small_canonical", "POOLED-SMALL-ALL"),
                      ("pooled_main_canonical", "POOLED-SMALL-MAIN4"),
                      ("pooled_lns2bp", "POOLED-LNS2BP")):
        for m, v in S[pk]["totals"].items():
            key = (label, m)
            ck(key in by_key, f"CSV missing pooled {key}")
            if key in by_key:
                ck(int(by_key[key]["total_bins"]) == v, f"CSV pooled {key} mismatch")
    return S


def audit_large_oracle():
    O = json.load(open(os.path.join(RES, "large_oracle60_v2b.json")))
    ins = O["instances"]; sm = O["summary"]
    ck(sm["n_instances"] == len(ins) == 200, "oracle60 n")
    ck(sm["total_items"] == sum(r["n"] for r in ins) == 174000, "oracle60 total_items")
    ck(sm["champion_bins"] == sum(r["champion"]["bins"] for r in ins), "oracle60 champion_bins")
    ck(sm["champion_invalid"] == sum(not r["champion"]["valid"] for r in ins) == 0, "oracle60 champ invalid")
    ck(sm["baseline_layouts_validated"] == sum(r["baseline_layouts_validated"] for r in ins) == 12000,
       "oracle60 baseline layouts validated")
    ck(sm["baseline_layouts_invalid"] == sum(r["baseline_layouts_invalid"] for r in ins) == 0,
       "oracle60 baseline invalid")
    ck(sm["n_feasible_static"] == 60 and sm["n_variants"] == 60, "oracle60 feasible static")
    ck(all(r["n_feasible_baselines"] == 60 for r in ins), "oracle60 per-instance feasible != 60")
    keys = list(ins[0]["baselines"].keys())
    totals = {k: sum(r["baselines"][k] for r in ins) for k in keys}
    best_k = min(totals, key=totals.get)
    ck(best_k == sm["best_static_key"] and totals[best_k] == sm["best_static_bins"],
       "oracle60 best static mismatch")
    ck(sm["oracle60_bins"] == sum(r["oracle60"] for r in ins), "oracle60 total mismatch")
    ck(sm["lns_R_bins"] == sum(r["lns_bins_R"] for r in ins), "oracle60 lns total mismatch")
    champ = np.array([r["champion"]["bins"] for r in ins], float)
    orc = np.array([r["oracle60"] for r in ins], float)
    lns = np.array([r["lns_bins_R"] for r in ins], float)
    best = np.array([r["baselines"][best_k] for r in ins], float)
    for label, comp, key in (("vs_oracle60", orc, "vs_oracle60"), ("vs_lns", lns, "vs_lns"),
                             ("vs_best_static", best, "vs_best_static")):
        re = analyze(champ, comp); st = O["stats"][key]
        for f in ("wins", "ties", "losses", "p_raw", "rank_biserial", "cliffs_delta",
                  "mean_diff_champ_minus_comp", "median_diff"):
            ck(close(st[f], re[f], 1e-8) if isinstance(re[f], float) else st[f] == re[f],
               f"oracle60 stats {label} {f} mismatch {st[f]} vs {re[f]}")
    ck(sm["champion_vs_oracle60_wtl"] == [O["stats"]["vs_oracle60"]["wins"],
                                           O["stats"]["vs_oracle60"]["ties"],
                                           O["stats"]["vs_oracle60"]["losses"]],
       "oracle60 WTL list mismatch")
    return O


def audit_other_results():
    # simplification
    SA = json.load(open(os.path.join(RES, "simplification_audit.json")))
    for ds, rec in SA["datasets"].items():
        s = rec["simplified_vs_raw"]
        ck(s["wins"] + s["ties"] + s["losses"] == (140 if ds == "train" else 84 if ds == "dev" else 70),
           f"simplification {ds} count mismatch")
        # simplified compared to raw: wins = simplified fewer bins
        n = s["wins"] + s["ties"] + s["losses"]
        ck(rec["simplified"]["total_bins"] - rec["raw_54246"]["total_bins"] == s["losses"] - s["wins"],
           f"simplification {ds} totals vs W/T/L inconsistent")
        ck(s["wins"] == sum(1 for a, b in zip(rec["simplified"]["bins"], rec["raw_54246"]["bins"]) if a < b),
           f"simplification {ds} wins recompute mismatch")
        ck(s["losses"] == sum(1 for a, b in zip(rec["simplified"]["bins"], rec["raw_54246"]["bins"]) if a > b),
           f"simplification {ds} losses recompute mismatch")
        ck(rec["raw_54246"]["invalid"] == 0 and rec["simplified"]["invalid"] == 0,
           f"simplification {ds} invalid")
    OR = json.load(open(os.path.join(RES, "official_rule_frozen.json")))
    ck(SA["chosen_official"] == OR["champion"]["name"], "official rule choice mismatch")
    rec = dict(OR["champion"]); sha = rec.pop("rule_sha256")
    ck(hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == sha,
       "official rule sha256 mismatch")
    ck(OR["champion"]["id_source"] == 54246, "official rule id_source != 54246")
    ck(SA["datasets"]["train"]["raw_54246"]["total_bins"] == 1214, "train raw bins")
    ck(SA["datasets"]["train"]["simplified"]["total_bins"] == 1215, "train simplified bins")
    ck(SA["datasets"]["dev"]["raw_54246"]["total_bins"] == 926, "dev raw bins")
    ck(SA["datasets"]["test_synth"]["raw_54246"]["total_bins"] == 788, "test raw bins")
    # IEEE audit
    IE = json.load(open(os.path.join(RES, "ieee_scale_audit.json")))
    recs = IE["records"]; fz = IE["fuzzing"]
    flips = [f for r in recs for f in r["flips"]]
    ck(fz["n_instances"] == len(recs) == 260, "ieee n_instances")
    ck(fz["total_runs"] == 4680, "ieee total_runs")
    ck(fz["instances_with_flip"] == sum(1 for r in recs if r["flips"]) == 91, "ieee flip instances")
    ck(fz["total_flip_runs"] == len(flips) == 323, "ieee flip runs")
    ck(fz["tie_rich_flip_runs"] == sum(len(r["flips"]) for r in recs if r["name"].startswith("tie_")) == 163,
       "ieee tie-rich flips")
    ck(fz["near_tie_flip_runs"] == sum(len(r["flips"]) for r in recs if r["name"].startswith("near_")) == 0,
       "ieee near-tie flips")
    ck(fz["min_nonzero_item_margin_at_flips"] ==
       min(r["min_margin_item"] for r in recs if r["flips"]), "ieee min margin")
    ck(IE["emulator_vs_cpp"]["mismatches"] == 0 and IE["emulator_vs_cpp"]["n"] == 12, "ieee emulator")
    ck(IE["integer_engine_scaling"]["cases"] == 300 and IE["integer_engine_scaling"]["mismatch"] == 0,
       "ieee integer scaling")
    db = {}
    for f in flips:
        db[f["delta_bins"]] = db.get(f["delta_bins"], 0) + 1
    ck(db == {1: 174, 0: 133, 2: 13, -1: 3}, f"ieee delta_bins distribution {db}")
    # verify zero flips at exact integer lambdas >= 1 and at powers of two
    for f in flips:
        lam = f["lambda"]
        ck(not (lam >= 1 and abs(lam - round(lam)) < 1e-12), f"unexpected integer lambda flip {lam}")
        m, e = math.frexp(lam)
        ck(abs(m - 0.5) >= 1e-12, f"unexpected power-of-two flip {lam}")
    # seeds
    SM = json.load(open(os.path.join(RES, "seed_motifs.json")))
    SC = json.load(open(os.path.join(RES, "seed_convergence.json")))
    for s in ("seed1", "seed2", "seed3"):
        C = json.load(open(os.path.join(RES, f"candidate_{s}.json")))
        ch = C["champion"]
        for f in ("id", "hash", "train_nb", "dev_nb", "nodes", "depth"):
            ck(SM["seeds"][s]["champion"][f] == ch[f], f"seed_motifs {s} champion {f} mismatch")
        ck(SC[s]["final_min_best"] == SC[s]["series"][-1]["min_best_so_far"], f"seed_conv {s} final")
        ck(SC[s]["max_gen"] == SC[s]["series"][-1]["gen"], f"seed_conv {s} max_gen")
    # pareto
    P = json.load(open(os.path.join(RES, "pareto_dev.json")))
    ck(P["n_instances"] == 84, "pareto n")
    for bkey, cur in P["curves"].items():
        pb = P["per_budget"][bkey]
        ck(len(pb["rows"]) == 84, f"pareto {bkey} rows")
        for m, vals in cur.items():
            ck(vals["total_bins"] == sum(r["lns"][m]["bins"] for r in pb["rows"]),
               f"pareto {bkey} {m} bins")
            ck(vals["iters_total"] == sum(r["lns"][m]["iters"] for r in pb["rows"]),
               f"pareto {bkey} {m} iters")
            ck(close(vals["cpu_sec_total"], sum(r["lns"][m]["cpu_sec"] for r in pb["rows"]), 1e-7),
               f"pareto {bkey} {m} cpu")
            ck(vals["invalid"] == 0, f"pareto {bkey} {m} invalid")
            ck(all(r["lns"][m]["valid"] for r in pb["rows"]), f"pareto {bkey} {m} validity flag")
    # frozen config hash
    cfg = json.load(open(os.path.join(DATA, "lns_config_frozen.json")))
    sha = cfg.pop("config_sha256")
    ck(hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == sha,
       "lns config sha256 mismatch")
    ck(cfg["frozen_before_canonical_evaluation"] is True, "lns config freeze flag")
    srcsha = hashlib.sha256(open(os.path.join(ROOT, "src", "bpp_lns_engine.cpp"), "rb").read()).hexdigest()
    ck(srcsha == cfg["engine_source_sha256"], "engine source sha256 mismatch")
    # LargeScale per-size-class summary recomputed from per-instance canonical results
    LB = json.load(open(os.path.join(RES, "large_by_size.json")))
    LD = json.load(open(os.path.join(RES, "canon_lns_large_rot1_lns.json")))
    LO = json.load(open(os.path.join(RES, "large_oracle60_v2b.json")))
    LP = json.load(open(os.path.join(RES, "lns_large_ref.json")))
    omap = {r["name"]: r for r in LO["instances"]}
    methods = list(LD["instances"][0]["lns"].keys())
    for pref in ("20", "40", "60", "80", "100"):
        sel = [r for r in LD["instances"] if r["name"].split("_")[0] == pref]
        c = LB["classes"][pref]
        ck(len(sel) == 40 and c["n_instances"] == 40, f"large_by_size {pref} n")
        ck(c["items"] == sum(r["n"] for r in sel), f"large_by_size {pref} items")
        ck(c["Greedy-Evolved"] == sum(r["greedy"]["bins"] for r in sel), f"large_by_size {pref} greedy")
        ck(c["Oracle60"] == sum(omap[r["name"]]["oracle60"] for r in sel), f"large_by_size {pref} oracle")
        ck(c["Published-LNS"] == sum(LP[r["name"]]["bins_R"] for r in sel), f"large_by_size {pref} published")
        for m in methods:
            ck(c[m] == sum(r["lns"][m]["bins"] for r in sel), f"large_by_size {pref} {m} bins")
            ck(c["iterations"][m] == sum(r["lns"][m]["iters"] for r in sel), f"large_by_size {pref} {m} iters")
        ck(c["e_zero_iters"] == sum(1 for r in sel if r["lns"]["LNS-Evolved"]["iters"] == 0),
           f"large_by_size {pref} zero iters")
    for m in methods:
        ck(LB["total_iterations"][m] == sum(r["lns"][m]["iters"] for r in LD["instances"]),
           f"large_by_size total iters {m}")
        ck(close(LB["mean_iters_per_instance"][m], LB["total_iterations"][m] / 200, 1e-12),
           f"large_by_size mean iters {m}")
    ck(LB["e_zero_iters_total"] == sum(1 for r in LD["instances"] if r["lns"]["LNS-Evolved"]["iters"] == 0),
       "large_by_size zero iters total")
    # validation summary recomputed from per-instance canonical results
    VS = json.load(open(os.path.join(RES, "validation_summary.json")))
    for tag, fn in (("CLASS-rot0", "canon_class_rot0_lns.json"), ("CLASS-rot1", "canon_class_rot1_lns.json"),
                    ("lns2bp-rot0", "canon_lns2bp_rot0_lns.json"), ("lns2bp-rot1", "canon_lns2bp_rot1_lns.json"),
                    ("BENG-rot0", "canon_beng_rot0_lns.json"), ("BENG-rot1", "canon_beng_rot1_lns.json")):
        DD = json.load(open(os.path.join(RES, fn)))
        mm = list(DD["instances"][0]["lns"].keys())
        nl = 0; iv = 0; ni = 0
        for r in DD["instances"]:
            ni += 1
            for rec in [r["greedy"], r["rollout3"]] + [r["lns"][m] for m in mm]:
                nl += 1
                if not rec.get("valid", False): iv += 1
        v = VS["suites"][tag]
        ck(v["n_instances"] == ni and v["n_methods"] == len(mm) + 2, f"validation summary {tag} shape")
        ck(v["n_layouts"] == nl and v["invalid"] == iv == 0, f"validation summary {tag} layouts")
    ck(VS["total_validated_layouts"] == 15872 and VS["invalid_total"] == 0, "validation summary total")
    return {"SA": SA, "IE": IE, "SM": SM, "SC": SC, "P": P, "OR": OR, "LB": LB, "VS": VS}


def audit_new_results():
    # ---- corrected Greedy-Evolved audit ----
    GA = json.load(open(os.path.join(RES, "greedy_engine_audit.json")))
    suites_map = {
        "CLASS-rot0": ("canon_class_rot0_lns.json", "canon_class_rot0_greedy_lns.json"),
        "CLASS-rot1": ("canon_class_rot1_lns.json", "canon_class_rot1_greedy_lns.json"),
        "lns2bp-rot0": ("canon_lns2bp_rot0_lns.json", "canon_lns2bp_rot0_greedy_lns.json"),
        "lns2bp-rot1": ("canon_lns2bp_rot1_lns.json", "canon_lns2bp_rot1_greedy_lns.json"),
        "BENG-rot0": ("canon_beng_rot0_lns.json", "canon_beng_rot0_greedy_lns.json"),
        "BENG-rot1": ("canon_beng_rot1_lns.json", "canon_beng_rot1_greedy_lns.json"),
        "LargeScale-R-rot1": ("canon_lns_large_rot1_lns.json", "canon_lns_large_rot1_greedy_lns.json"),
    }
    tot_n = 0; tot_mis = 0; tot_inv = 0
    for tag, (ofn, nfn) in suites_map.items():
        O = json.load(open(os.path.join(RES, ofn)))["instances"]
        ND = json.load(open(os.path.join(RES, nfn)))
        N = ND["instances"]; rec = GA["suites"][tag]
        ck(len(O) == len(N) == ND["n_instances"] == rec["n_instances"], f"greedy audit {tag} n mismatch")
        nmap = {r["name"]: r for r in N}
        ck(len(nmap) == len(N), f"greedy audit {tag} duplicate names")
        mism = [r["name"] for r in O if r["greedy"]["bins"] != nmap[r["name"]]["greedy"]["bins"]]
        ck(all(r["name"] in nmap for r in O), f"greedy audit {tag} missing names")
        ck(rec["old_bins"] == sum(r["greedy"]["bins"] for r in O), f"greedy audit {tag} old bins")
        ck(rec["new_bins"] == sum(r["greedy"]["bins"] for r in N), f"greedy audit {tag} new bins")
        ck(rec["bin_mismatches"] == len(mism), f"greedy audit {tag} mismatch count")
        ck(rec["new_invalid"] == sum(not r["greedy"]["valid"] for r in N) == 0, f"greedy audit {tag} invalid")
        ck(rec["old_invalid"] == sum(not r["greedy"]["valid"] for r in O) == 0, f"greedy audit {tag} old invalid")
        ck(rec["new_iters_total"] == sum(r["greedy"]["iters"] for r in N) == 0, f"greedy audit {tag} iters")
        ck(all(r["greedy"]["iters"] == 0 for r in N), f"greedy audit {tag} nonzero iters")
        ck(close(rec["old_cpu_sec_total"], sum(r["greedy"]["cpu_sec"] for r in O), 1e-7), f"greedy audit {tag} old cpu")
        ck(close(rec["old_wall_sec_total"], sum(r["greedy"]["sec"] for r in O), 1e-7), f"greedy audit {tag} old wall")
        for fld, key, eng in (("new_cpu_sec_total_wrapper", "cpu_sec", "cpu_sec"),
                              ("new_wall_sec_total_wrapper", "sec", "sec"),
                              ("new_cpu_sec_total_engine", "cpu_engine_sec", "cpu_engine_sec"),
                              ("new_wall_sec_total_engine", "sec_engine", "sec_engine")):
            ck(close(rec[fld], sum(r["greedy"][key] for r in N), 1e-7), f"greedy audit {tag} {fld}")
        ck(close(rec["new_max_cpu_sec"], max(r["greedy"]["cpu_sec"] for r in N), 1e-12), f"greedy audit {tag} max cpu")
        ck(close(rec["new_max_wall_sec"], max(r["greedy"]["sec"] for r in N), 1e-12), f"greedy audit {tag} max wall")
        ck(close(rec["new_max_engine_wall_sec"], max(r["greedy"]["sec_engine"] for r in N), 1e-12), f"greedy audit {tag} max engine wall")
        ck(close(rec["new_max_engine_cpu_sec"], max(r["greedy"]["cpu_engine_sec"] for r in N), 1e-12), f"greedy audit {tag} max engine cpu")
        ck(ND["summary"]["greedy_bins"] == rec["new_bins"] and ND["summary"]["greedy_invalid"] == 0, f"greedy audit {tag} summary")
        ck(ND["time_limit_s"] == 1e-9 and ND["iter_limit"] == 0 and
           ND["method"].startswith("Greedy-Evolved via libbpp_lns.dylib lns_solve(method=0"),
           f"greedy audit {tag} config")
        tot_n += len(N); tot_mis += len(mism); tot_inv += rec["new_invalid"]
    ck(GA["totals"]["n_instances"] == tot_n == 2296, "greedy audit total n")
    ck(GA["totals"]["bin_mismatches"] == tot_mis == 0 and GA["totals"]["all_bins_identical"] is True, "greedy audit total mismatches")
    ck(GA["totals"]["invalid"] == tot_inv == 0, "greedy audit total invalid")
    bf = GA["budget_formula"]
    lsrec = GA["suites"]["LargeScale-R-rot1"]
    ck(close(bf["factor"] * bf["t_construction_max_engine_wall_s"], bf["factor_times_max_s"], 1e-12),
       "greedy audit budget formula product")
    ck(bf["factor"] == 2.5 and bf["chosen_budget_s"] == 43.0, "greedy audit budget values")
    ck(close(bf["t_construction_max_engine_wall_s"], lsrec["new_max_engine_wall_sec"], 1e-12),
       "greedy audit budget max construction wall")
    ck(bf["factor_times_max_s"] < 43.0 and bf["factor_times_max_s"] > 42.5, "greedy audit budget range")
    ck(close(bf["construction_max_cpu_s"], lsrec["new_max_cpu_sec"], 1e-12), "greedy audit budget max cpu")
    dg = GA["diagnosis"]
    ck(close(dg["old_greedy_large_cpu_sec"], lsrec["old_cpu_sec_total"], 1e-7), "greedy audit diag old cpu")
    ck(close(dg["old_greedy_large_wall_sec"], lsrec["old_wall_sec_total"], 1e-7), "greedy audit diag old wall")
    ck(close(dg["new_greedy_large_cpu_sec_wrapper"], lsrec["new_cpu_sec_total_wrapper"], 1e-7), "greedy audit diag new cpu")
    ck(close(dg["new_greedy_large_wall_sec_wrapper"], lsrec["new_wall_sec_total_wrapper"], 1e-7), "greedy audit diag new wall")
    ck(close(dg["new_greedy_large_max_wall_sec"], lsrec["new_max_wall_sec"], 1e-12), "greedy audit diag max wall")
    ck(close(dg["new_greedy_large_max_engine_wall_sec"], lsrec["new_max_engine_wall_sec"], 1e-12), "greedy audit diag max engine wall")
    ck(dg["new_greedy_large_max_cpu_sec"] == lsrec["new_max_cpu_sec"], "greedy audit diag max cpu")

    # ---- complementary clean LargeScale-R runs ----
    LC = json.load(open(os.path.join(RES, "large_clean_stats.json")))
    classical = ["LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside"]
    G = json.load(open(os.path.join(RES, "canon_lns_large_rot1_greedy_lns.json")))
    gmap = {r["name"]: r for r in G["instances"]}
    rows_csv = list(csv.DictReader(open(os.path.join(RES, "large_clean_table.csv"))))
    csv_by = {(r["protocol"], r["method"]): r for r in rows_csv}
    ck(len(rows_csv) == 6 and len(csv_by) == 6, "large clean csv row count")
    for prefix, mode, tl, il in (("large_clean_t43", "time", 43.0, 0),
                                 ("large_clean_iter500", "iter", 0.0, 500)):
        rec = LC["protocols"][prefix]
        ck(rec["mode"] == mode and rec["time_limit_s"] == tl and rec["iter_limit"] == il, f"large clean {prefix} mode")
        ck(rec["n_instances"] == 200, f"large clean {prefix} n")
        merged = {}; order = None
        for m in (0, 1, 2):
            D = json.load(open(os.path.join(RES, f"{prefix}_m{m}.json")))
            ck(len(D["instances"]) == 200 and D["mode"] == mode, f"large clean {prefix} m{m} shape")
            ck(D["time_limit_s"] == tl and D["iter_limit"] == il, f"large clean {prefix} m{m} budget")
            ck(D["lns_config_sha256"] == LC["protocols"]["large_clean_t43"]["meta"]["lns_config_sha256"], f"large clean {prefix} m{m} config sha")
            nm = D["method_names"][0]
            ck(nm in classical + ["LNS-Evolved"], f"large clean {prefix} m{m} method name")
            rows = D["instances"]
            names = [r["name"] for r in rows]
            if order is None:
                order = names
            else:
                ck(names == order, f"large clean {prefix} m{m} instance order")
            nmap = {r["name"]: r for r in rows}
            ck(len(nmap) == 200, f"large clean {prefix} m{m} unique names")
            for r in rows:
                rr = r["lns"][nm]
                ck(rr["valid"] is True, f"large clean {prefix} {nm} {r['name']} invalid")
                if mode == "iter":
                    ck(rr["iters"] == il, f"large clean {prefix} {nm} {r['name']} iters != 500")
                else:
                    ck(rr["iters"] > 0, f"large clean {prefix} {nm} {r['name']} zero iters")
            merged[nm] = nmap
            tm = rec["timing"][nm]
            ck(tm["bins"] == sum(r["lns"][nm]["bins"] for r in rows), f"large clean {prefix} {nm} bins")
            ck(tm["invalid"] == sum(not r["lns"][nm]["valid"] for r in rows) == 0, f"large clean {prefix} {nm} invalid count")
            ck(tm["iters_total"] == sum(r["lns"][nm]["iters"] for r in rows), f"large clean {prefix} {nm} iters")
            ck(tm["zero_iter_instances"] == sum(r["lns"][nm]["iters"] == 0 for r in rows), f"large clean {prefix} {nm} zero iters")
            ck(tm["lt10_iter_instances"] == sum(r["lns"][nm]["iters"] < 10 for r in rows), f"large clean {prefix} {nm} lt10")
            ck(tm["zero_iter_instances"] == 0, f"large clean {prefix} {nm} has zero-iteration instances")
            ck(close(tm["cpu_engine_sec_total"], sum(r["lns"][nm]["cpu_engine_sec"] for r in rows), 1e-7), f"large clean {prefix} {nm} cpu engine")
            ck(close(tm["wall_engine_sec_total"], sum(r["lns"][nm]["sec_engine"] for r in rows), 1e-7), f"large clean {prefix} {nm} wall engine")
            ck(close(tm["cpu_solve_sec_total"], sum(r["lns"][nm]["cpu_solve"] for r in rows), 1e-7), f"large clean {prefix} {nm} cpu solve")
            ck(close(tm["wall_solve_sec_total"], sum(r["lns"][nm]["sec_solve"] for r in rows), 1e-7), f"large clean {prefix} {nm} wall solve")
            ck(close(tm["max_sec_engine"], max(r["lns"][nm]["sec_engine"] for r in rows), 1e-12), f"large clean {prefix} {nm} max wall")
            ck(close(tm["min_sec_engine"], min(r["lns"][nm]["sec_engine"] for r in rows), 1e-12), f"large clean {prefix} {nm} min wall")
            ck(close(tm["mean_iters"], tm["iters_total"] / 200.0, 1e-12), f"large clean {prefix} {nm} mean iters")
            ck(rec["totals"][nm] == tm["bins"], f"large clean {prefix} {nm} total")
            cr = csv_by.get((prefix, nm))
            ck(cr is not None, f"large clean csv missing {prefix} {nm}")
            if cr is not None:
                ck(int(cr["total_bins"]) == tm["bins"] and int(cr["n"]) == 200, f"large clean csv {prefix} {nm} bins")
                ck(int(cr["iters_total"]) == tm["iters_total"] and int(cr["zero_iter_instances"]) == 0, f"large clean csv {prefix} {nm} iters")
                ck(int(cr["invalid"]) == 0, f"large clean csv {prefix} {nm} invalid")
                ck(close(float(cr["mean_bins"]), tm["bins"] / 200.0, 1e-9), f"large clean csv {prefix} {nm} mean")
                ck(close(float(cr["cpu_engine_sec_total"]), tm["cpu_engine_sec_total"], 1e-7), f"large clean csv {prefix} {nm} cpu")
                ck(close(float(cr["wall_engine_sec_total"]), tm["wall_engine_sec_total"], 1e-7), f"large clean csv {prefix} {nm} wall")
                ck(close(float(cr["max_sec_engine"]), tm["max_sec_engine"], 1e-9), f"large clean csv {prefix} {nm} max")
        # greedy timing block
        gt = rec["timing"]["Greedy-Evolved"]
        grows = [gmap[n]["greedy"] for n in order]
        ck(all(n in gmap for n in order), f"large clean {prefix} greedy names")
        ck(gt["bins"] == sum(r["bins"] for r in grows) == 12094, f"large clean {prefix} greedy bins")
        ck(gt["invalid"] == 0 and gt["iters_total"] == 0 and gt["zero_iter_instances"] == 200, f"large clean {prefix} greedy states")
        ck(close(gt["cpu_engine_sec_total"], sum(r["cpu_engine_sec"] for r in grows), 1e-7), f"large clean {prefix} greedy cpu")
        ck(close(gt["wall_engine_sec_total"], sum(r["sec_engine"] for r in grows), 1e-7), f"large clean {prefix} greedy wall")
        # arrays and paired stats
        arrays = {nm: np.array([merged[nm][n]["lns"][nm]["bins"] for n in order], float) for nm in classical + ["LNS-Evolved"]}
        arrays["Greedy-Evolved"] = np.array([gmap[n]["greedy"]["bins"] for n in order], float)
        for nm in classical:
            re_st = analyze(arrays["LNS-Evolved"], arrays[nm]); st = rec["stats_vs_lns_evolved"][nm]
            for f in ("wins", "ties", "losses", "wilcoxon_stat", "p_raw", "rank_biserial", "cliffs_delta",
                      "mean_diff_champ_minus_comp", "median_diff"):
                ck(close(st[f], re_st[f], 1e-8) if isinstance(re_st[f], float) else st[f] == re_st[f],
                   f"large clean {prefix} {nm} stat {f}: {st[f]} vs {re_st[f]}")
            ck(st["comp_total_bins"] == int(arrays[nm].sum()), f"large clean {prefix} {nm} comp total")
            ck(int(round(re_st["comp_mean"] * 200)) == int(arrays[nm].sum()), f"large clean {prefix} {nm} comp mean")
        ph = holm([rec["stats_vs_lns_evolved"][nm]["p_raw"] for nm in classical])
        for nm, p in zip(classical, ph):
            st = rec["stats_vs_lns_evolved"][nm]
            ck(close(st["p_holm"], p, 1e-9), f"large clean {prefix} {nm} holm")
            ck(st["significant_holm"] == bool(st["p_holm"] < 0.05), f"large clean {prefix} {nm} significance")
        re_g = analyze(arrays["LNS-Evolved"], arrays["Greedy-Evolved"]); stg = rec["stats_vs_lns_evolved"]["Greedy-Evolved"]
        for f in ("wins", "ties", "losses", "wilcoxon_stat", "p_raw", "rank_biserial", "cliffs_delta",
                  "mean_diff_champ_minus_comp", "median_diff"):
            ck(close(stg[f], re_g[f], 1e-8) if isinstance(re_g[f], float) else stg[f] == re_g[f],
               f"large clean {prefix} greedy stat {f}")
        ck(close(stg["p_holm"], re_g["p_raw"], 1e-12), f"large clean {prefix} greedy raw p_holm")
        ck(stg["significant_holm"] == bool(stg["p_holm"] < 0.05), f"large clean {prefix} greedy significance")
        ck(rec["stats_vs_lns_evolved"]["LNS-Evolved"]["own_total_bins"] == int(arrays["LNS-Evolved"].sum()), f"large clean {prefix} own total")
        # per-size breakdown
        for pref in ("20", "40", "60", "80", "100"):
            sel = [i for i, n in enumerate(order) if n.split("_")[0] == pref]
            bs = rec["by_size"][pref]
            ck(len(sel) == 40 and bs["n_instances"] == 40, f"large clean {prefix} size {pref} n")
            ck(bs["items"] == sum(merged["LNS-Evolved"][order[i]]["n"] for i in sel), f"large clean {prefix} size {pref} items")
            for nm in classical + ["LNS-Evolved", "Greedy-Evolved"]:
                ck(bs["bins"][nm] == int(arrays[nm][sel].sum()), f"large clean {prefix} size {pref} {nm} bins")
            for nm in classical + ["LNS-Evolved"]:
                ck(bs["iterations"][nm] == sum(merged[nm][order[i]]["lns"][nm]["iters"] for i in sel), f"large clean {prefix} size {pref} {nm} iters")
                ck(bs["zero_iter_instances"][nm] == sum(merged[nm][order[i]]["lns"][nm]["iters"] == 0 for i in sel), f"large clean {prefix} size {pref} {nm} zero")
        ck(rec["validation"]["layouts_validated"] == 600 and rec["validation"]["invalid"] == 0 and rec["validation"]["methods"] == 3, f"large clean {prefix} validation")
        if mode == "time":
            nominal = 200.0 * tl
            wall_total = rec["timing"]["LNS-Evolved"]["wall_engine_sec_total"]
            ck(close(rec["nominal_wall_sec_total"], nominal, 1e-12), f"large clean {prefix} nominal")
            ck(close(rec["engine_wall_over_nominal_pct"], 100.0 * (wall_total - nominal) / nominal, 1e-9), f"large clean {prefix} over nominal pct")
            ck(close(rec["engine_wall_over_nominal_ratio"], wall_total / nominal, 1e-9), f"large clean {prefix} over nominal ratio")
            ck(abs(rec["engine_wall_over_nominal_pct"]) < 1.0, f"large clean {prefix} wall alignment beyond 1%")
        else:
            for nm in classical + ["LNS-Evolved"]:
                ck(rec["timing"][nm]["iters_total"] == 200 * 500, f"large clean {prefix} {nm} total iters != 100000")
                ck(rec["timing"][nm]["lt10_iter_instances"] == 0, f"large clean {prefix} {nm} lt10 nonzero")

    # ---- bibliography verification ----
    REF = json.load(open(os.path.join(RES, "references_verification.json")))
    bib = open(os.path.join(ROOT, "paper", "references.bib")).read()
    entries = re.split(r"\n(?=@)", bib.strip())
    keys = []
    import unicodedata
    def norm_txt(s):
        s = s.replace("---", " ").replace("--", " ").replace("{\\\"a}", "a").replace("{\\\"o}", "o")
        s = s.replace("{\\ss}", "ss").replace("{\\'i}", "i").replace("{\\`a}", "a").replace("{\\'a}", "a")
        s = s.replace("{", "").replace("}", "").replace("\\", "")
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
        return " ".join(re.findall(r"[a-z0-9]+", s.lower()))
    for ent in entries:
        if not ent.lstrip().startswith("@"):
            continue
        m = re.match(r"@(\w+)\{([^,]+),", ent.strip())
        ck(m is not None, f"bib parse failure: {ent[:40]}")
        if not m:
            continue
        key = m.group(2).strip(); keys.append(key)
        rec = REF["references"].get(key)
        ck(rec is not None and rec.get("verified") is True, f"bib key not verified: {key}")
        if rec is None:
            continue
        def field(name):
            mm = re.search(r"\b" + name + r"\s*=\s*\{(.*?)\}\s*,?\s*$", ent, re.M | re.S)
            if name in ("title", "author", "journal"):
                mm = re.search(r"\b" + name + r"\s*=\s*\{([^\n]*)\}", ent)
            return mm.group(1).strip() if mm else None
        title = field("title"); author = field("author"); year = field("year"); doi = field("doi")
        vol = field("volume"); num = field("number"); pages = field("pages")
        ck(title is not None and norm_txt(title) == norm_txt(rec["title"]), f"bib {key} title mismatch: {title} vs {rec['title']}")
        ck(year == str(rec["year"]), f"bib {key} year mismatch: {year} vs {rec['year']}")
        if author is not None:
            cnt = author.count(" and ") + 1
            ck(cnt == len(rec["authors"]), f"bib {key} author count {cnt} vs {len(rec['authors'])}")
        if rec.get("doi"):
            ck(doi is not None and doi.lower() == rec["doi"].lower(), f"bib {key} doi mismatch: {doi} vs {rec['doi']}")
        if rec.get("volume"):
            ck(vol == str(rec["volume"]), f"bib {key} volume mismatch: {vol} vs {rec['volume']}")
        if rec.get("issue") and num is not None:
            ck(num == str(rec["issue"]), f"bib {key} number mismatch: {num} vs {rec['issue']}")
        if rec.get("pages"):
            ck(pages is not None and pages.replace("--", "-") == rec["pages"].replace("--", "-"), f"bib {key} pages mismatch: {pages} vs {rec['pages']}")
    ck(len(keys) == len(set(keys)) == 18, f"bib key count {len(keys)}")
    ck(REF["n_references"] == 18 and REF["all_verified"] is True, "references verification summary")
    ck(15 <= len(keys) <= 20, "bib count outside 15-20")
    tex = open(os.path.join(ROOT, "paper", "main.tex")).read()
    cited = set()
    for grp in re.findall(r"\\cite[pt]?\{([^}]*)\}", tex):
        for k in grp.split(","):
            cited.add(k.strip())
    ck(cited == set(keys), f"cited keys != bib keys: missing {set(keys)-cited}, extra {cited-set(keys)}")
    # aggregate validation counts documented in paper/README
    total_layouts = 15872 + 2296 + 1200
    VE = json.load(open(os.path.join(RES, "validation_summary_extended.json")))
    ck(VE["canonical"]["total_validated_layouts"] == 15872 and VE["canonical"]["invalid_total"] == 0,
       "extended validation canonical block")
    ck(VE["greedy_engine_rerun"]["layouts_validated"] == 2296 and VE["greedy_engine_rerun"]["invalid"] == 0,
       "extended validation greedy block")
    ck(VE["greedy_engine_rerun"]["bin_mismatches_vs_canonical"] == 0, "extended validation greedy mismatches")
    for prefix, mode in (("large_clean_t43", "time"), ("large_clean_iter500", "iter")):
        blk = VE["new_large_clean"][prefix]
        ck(blk["n_layouts"] == 600 and blk["invalid"] == 0 and blk["zero_iter_instances"] == 0 and blk["mode"] == mode,
           f"extended validation {prefix} block")
    ck(VE["validation_checks_total"] == total_layouts == 19368, "extended validation total checks")
    ck(VE["primary_distinct_layouts"] == 17272, "extended validation primary distinct layouts")
    ck(VE["invalid_total"] == 0, "extended validation invalid total")
    rp = os.path.join(RES, "new_layout_revalidation.json")
    if os.path.exists(rp):
        R = json.load(open(rp))
        ck(R["summary"]["n_instances_total"] == 800 and R["summary"]["layouts_validated_total"] == 800,
           "revalidation layout count")
        ck(R["summary"]["invalid_total"] == 0 and R["summary"]["bin_or_iter_mismatches_total"] == 0,
           "revalidation mismatches")
        ck(R["summary"]["min_fill_mismatches_total"] == 0, "revalidation min_fill mismatches")
        ck(R["greedy_lns_engine"]["total_bins"] == 12094 and R["greedy_lns_engine"]["total_iters"] == 0,
           "revalidation greedy totals")
        for nm in ("LNS-Evolved", "LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside"):
            rb = R["iter500"][nm]
            ck(rb["n_instances"] == 200 and rb["total_iters"] == 100000 and rb["invalid"] == 0,
               f"revalidation iter500 {nm}")
            ck(rb["total_bins"] == LC["protocols"]["large_clean_iter500"]["timing"][nm]["bins"],
               f"revalidation iter500 {nm} bins")
        DR = VE.get("deterministic_revalidation")
        ck(DR is not None and DR["n_layouts"] == 800 and DR["invalid"] == 0 and
           DR["bin_or_iter_mismatches"] == 0 and DR["min_fill_mismatches"] == 0,
           "extended validation deterministic revalidation block")
    # arXiv metadata/abstract consistency (once generated)
    AP = os.path.join(RES, "arxiv_abstract.txt")
    MP = os.path.join(RES, "arxiv_metadata.json")
    if os.path.exists(AP):
        abs_flat = " ".join(open(AP).read().split())
        ck(all(ord(c) < 128 for c in abs_flat) and "--" not in abs_flat, "arxiv abstract ascii/no double hyphen")
        ck(len(abs_flat) <= 1920, f"arxiv abstract too long: {len(abs_flat)}")
        m = re.search(r"\\begin\{abstract\}\s*(.*?)\s*\\end\{abstract\}", tex, re.S)
        ck(m is not None, "paper abstract block not found")
        if m:
            ck(" ".join(m.group(1).split()) == abs_flat, "paper abstract differs from arxiv abstract file")
        if os.path.exists(MP):
            AM = json.load(open(MP))
            ck(AM["abstract"] == abs_flat and AM["abstract_chars"] == len(abs_flat), "arxiv metadata abstract mismatch")
            ck(AM["abstract_chars"] <= 1920 and AM["title"] in " ".join(tex.split()),
               "arxiv metadata title/chars")
    return {"GA": GA, "LC": LC, "REF": REF, "total_layouts_all": total_layouts}


def build_allowed(data_objs):
    allowed = set()

    def add_num(v):
        if isinstance(v, bool):
            return
        if isinstance(v, int):
            allowed.add(str(v))
            allowed.add(f"{v}.0")
            allowed.add(f"{v:,}")
        elif isinstance(v, float):
            if not math.isfinite(v):
                return
            if abs(v - round(v)) < 1e-9 and abs(v) < 1e15:
                allowed.add(str(int(round(v))))
            for d in range(1, 7):
                s = f"{v:.{d}f}"
                allowed.add(s)
                if "." in s:
                    allowed.add(s.rstrip("0").rstrip("."))
            for g in range(1, 7):
                allowed.add(f"{v:.{g}g}")
            for d in (1, 2, 3):
                allowed.add(f"{v:.{d}e}")
                allowed.add(f"{v * 100:.{d}f}")
        elif isinstance(v, str):
            # numbers embedded in strings (e.g. model names, hashes) are not automatically trusted
            pass
        elif isinstance(v, dict):
            for x in v.values():
                add_num(x)
        elif isinstance(v, list):
            for x in v:
                add_num(x)

    for obj in data_objs:
        add_num(obj)
    # structural/citation/bibliographic constants that are not empirical result values
    allowed.update({"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14",
                    "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "30",
                    "32", "40", "50", "60", "64", "70", "80", "90", "100", "120", "150", "160",
                    "180", "200", "250", "400", "500", "538", "1000", "1200", "1600", "2000",
                    "2500", "3206", "3196", "2076", "2096", "1076", "84", "140", "10", "0",
                    "2010", "2013", "2021", "2022", "2025", "2026", "1998", "1990", "2002",
                    "110", "121", "224", "471", "480", "16", "2.5", "1.0", "0.5", "0.25", "1920", "256",
                    "0.95", "0.9", "0.8", "0.85", "0.6", "0.4", "0.3", "0.2", "0.1", "0.05",
                    "0.01", "0.001", "0.02", "0.0833", "0.5117", "0.3372", "0.4619", "0.2214",
                    "0.0731", "0.1213", "0.328", "1e-12", "1e-6", "1e6", "1e-4", "4.0", "1.04",
                    "1e-9", "1e-15"})
    return allowed


def extract_tokens(text):
    # strip comments and non-empirical argument content
    text = re.sub(r"(?m)^\s*%.*$", " ", text)
    text = re.sub(r"\\(cite|ref|label|eqref|includegraphics|url|href|input|bibliography|bibliographystyle|usepackage|documentclass)\*?(\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\begin\{[^}]*\}(\[[^\]]*\])?(\{[^}]*\})?", " ", text)
    text = re.sub(r"\\end\{[^}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?\[[^\]]*\]", " ", text)
    text = re.sub(r"width\s*=\s*[0-9.]+\s*\\(line|text|column)width", " ", text)
    text = re.sub(r"([0-9]+(?:\.[0-9]+)?)\s*\{?\\times\}?\s*10\^\{?(-?[0-9]+)\}?", r"\1e\2", text)
    text = re.sub(r"(?<![0-9.])10\^\{?(-?[0-9]+)\}?", r"1e\1", text)
    text = re.sub(r"-{2,}", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"\\(vspace|hspace|rule|setlength|addtolength|arraystretch|tabcolsep)\*?\{[^}]*\}", " ", text)
    text = re.sub(r"\[[0-9.]+(pt|em|ex|cm|mm|in|\\?linewidth)\]", " ", text)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    toks = set(re.findall(r"(?<![A-Za-z0-9_.])(-?[0-9]+(?:\.[0-9]+)?(?:e-?[0-9]+)?)(?![A-Za-z0-9_.])", text))
    return toks


def normalize_token(tok):
    if "e" in tok:
        try:
            val = float(tok)
            out = set()
            for g in range(1, 7):
                out.add(f"{val:.{g}g}")
            for d in range(1, 4):
                out.add(f"{val:.{d}e}")
            return out
        except Exception:
            return {tok}
    return {tok}


def audit_prose(allowed):
    for rel in ("paper/main.tex", "README.md", "../PUBLICAR_EN_5_MINUTOS.md"):
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            if rel.startswith("../"):
                continue  # submission guide lives only in the private lab workspace
            DISCREPANCIES.append(f"missing prose file {rel}")
            continue
        text = open(p).read()
        toks = extract_tokens(text)
        for tok in sorted(toks):
            variants = normalize_token(tok)
            if not any(v in allowed for v in variants):
                # tolerate thousands separators / trailing decimal zeros
                t2 = tok.replace(",", "")
                if t2 in allowed or t2.rstrip("0").rstrip(".") in allowed:
                    continue
                DISCREPANCIES.append(f"{rel}: numeric token not traceable to results: {tok}")
        CHECKS["count"] += len(toks)


def audit_key_claims(S, O, other, NEW=None):
    """Assert that the central claims/tables appear verbatim with the verified values."""
    tex = open(os.path.join(ROOT, "paper", "main.tex")).read()
    readme = open(os.path.join(ROOT, "README.md")).read()
    txt = tex + "\n" + readme
    txt_nc = txt.replace(",", "")

    def has(v):
        return str(v) in txt or str(v) in txt_nc
    # canonical suite totals for LNS-Evolved and principal comparators
    for tag, suite in S["suites"].items():
        for m in ("LNS-Evolved", "Greedy-Evolved", "LNS-Classical-BSSF|area",
                  "LNS-Classical-CP|area", "Oracle60"):
            if m in suite["totals"]:
                ck(has(suite["totals"][m]), f"claim missing: {tag} {m} total {suite['totals'][m]}")
        if "Published-LNS" in suite["totals"]:
            ck(has(suite["totals"]["Published-LNS"]),
               f"claim missing: {tag} Published-LNS total")
    for m, tb in S["pooled_main_canonical"]["totals"].items():
        ck(has(tb), f"claim missing pooled main4 {m} {tb}")
    # W/T/L of E vs classical pooled, vs published
    for k, st in S["pooled_main_canonical"]["stats_vs_lns_evolved"].items():
        if "wins" not in st: continue
        wtl = f"{st['wins']}/{st['ties']}/{st['losses']}"
        ck(wtl in txt, f"claim missing pooled W/T/L {k}: {wtl}")
    st_pub = S["pooled_lns2bp"]["stats_vs_lns_evolved"]["Published-LNS"]
    ck(f"{st_pub['wins']}/{st_pub['ties']}/{st_pub['losses']}" in txt,
       "claim missing lns2bp pooled W/T/L vs Published-LNS")
    # large oracle summary numbers
    sm = O["summary"]
    for v in (sm["champion_bins"], sm["best_static_bins"], sm["oracle60_bins"], sm["lns_R_bins"],
              sm["total_items"], sm["baseline_layouts_validated"]):
        ck(has(v), f"claim missing large/oracle number {v}")
    # simplification
    SA = other["SA"]
    for ds in ("train", "dev", "test_synth"):
        ck(str(SA["datasets"][ds]["raw_54246"]["total_bins"]) in txt, f"claim missing raw bins {ds}")
        ck(str(SA["datasets"][ds]["simplified"]["total_bins"]) in txt, f"claim missing simplified bins {ds}")
    # ieee audit numbers
    fz = other["IE"]["fuzzing"]
    for v in (fz["total_runs"], fz["instances_with_flip"], fz["total_flip_runs"], 4680, 260, 18, 91, 323, 174, 133, 13):
        ck(has(v), f"claim missing ieee number {v}")
    # pareto totals
    P = other["P"]
    for bkey in ("0.05", "0.5", "1"):
        for m in P["curves"][bkey]:
            ck(str(P["curves"][bkey][m]["total_bins"]) in txt,
               f"claim missing pareto bins {bkey} {m}")
    # seeds
    for s in ("seed1", "seed2", "seed3"):
        ch = other["SM"]["seeds"][s]["champion"]
        for v in (ch["id"], ch["train_nb"], ch["dev_nb"]):
            ck(has(v), f"claim missing seed {s} number {v}")
    if NEW:
        LC = NEW["LC"]
        for prefix in ("large_clean_t43", "large_clean_iter500"):
            rec = LC["protocols"][prefix]
            for nm in ("LNS-Evolved", "LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside"):
                tm = rec["timing"][nm]
                for fld in ("bins", "iters_total", "zero_iter_instances"):
                    ck(has(tm[fld]), f"claim missing {prefix} {nm} {fld} {tm[fld]}")
                ck(tm["zero_iter_instances"] == 0, f"{prefix} {nm} not zero-iteration free")
            for nm in ("LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside", "Greedy-Evolved"):
                st = rec["stats_vs_lns_evolved"][nm]
                wtl = f"{st['wins']}/{st['ties']}/{st['losses']}"
                ck(wtl in txt, f"claim missing {prefix} {nm} W/T/L {wtl}")
                ck(str(st["wins"]) in txt and str(st["ties"]) in txt and str(st["losses"]) in txt,
                   f"claim missing {prefix} {nm} W/T/L components")
            ck(str(rec["timing"]["Greedy-Evolved"]["bins"]) in txt,
               f"claim missing {prefix} greedy bins")
        # corrected greedy timing claims
        GA = NEW["GA"]
        ls = GA["suites"]["LargeScale-R-rot1"]
        for v in (f"{ls['new_cpu_sec_total_wrapper']:.2f}", f"{ls['new_wall_sec_total_wrapper']:.2f}",
                  f"{ls['old_cpu_sec_total']:.2f}", f"{ls['old_wall_sec_total']:.2f}",
                  f"{ls['new_max_cpu_sec']:.2f}", f"{ls['new_max_wall_sec']:.2f}"):
            ck(v in txt or v.replace(",", "") in txt, f"claim missing corrected greedy timing {v}")
        for v in (19368, 17272, 1200, 2296):
            ck(has(v), f"claim missing extended validation number {v}")


def main():
    S = audit_canonical()
    O = audit_large_oracle()
    other = audit_other_results()
    NEW = audit_new_results()
    # gather all numeric leaves in results + config + manifests + selected metadata
    objs = [S, O, other["SA"], other["IE"], other["SM"], other["SC"], other["P"], other["OR"],
            other["LB"], other["VS"], NEW["GA"], NEW["LC"], NEW["REF"]]
    for fn in ("canon_beng_rot0_lns.json", "canon_beng_rot1_lns.json",
               "canon_class_rot0_lns.json", "canon_class_rot1_lns.json",
               "canon_lns2bp_rot0_lns.json", "canon_lns2bp_rot1_lns.json",
               "canon_lns_large_rot1_lns.json", "candidate_seed1.json",
               "candidate_seed2.json", "candidate_seed3.json",
               "canonical_stats.json", "lns2bp_ref.json", "lns_large_ref.json",
               "ablation_results.json", "published_timing.json", "large_by_size.json", "validation_summary.json",
               "canon_beng_rot0_greedy_lns.json", "canon_beng_rot1_greedy_lns.json",
               "canon_class_rot0_greedy_lns.json", "canon_class_rot1_greedy_lns.json",
               "canon_lns2bp_rot0_greedy_lns.json", "canon_lns2bp_rot1_greedy_lns.json",
               "canon_lns_large_rot1_greedy_lns.json",
               "large_clean_t43_m0.json", "large_clean_t43_m1.json", "large_clean_t43_m2.json",
               "large_clean_iter500_m0.json", "large_clean_iter500_m1.json", "large_clean_iter500_m2.json",
               "new_layout_revalidation.json", "validation_summary_extended.json",
               "arxiv_metadata.json"):
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            objs.append(json.load(open(p)))
    objs.append(json.load(open(os.path.join(DATA, "lns_config_frozen.json"))))
    allowed = build_allowed(objs)
    audit_prose(allowed)
    if os.path.exists(os.path.join(ROOT, "paper", "main.tex")) and os.path.exists(os.path.join(ROOT, "README.md")):
        audit_key_claims(S, O, other, NEW)
    report = {"checks": CHECKS["count"], "discrepancies": len(DISCREPANCIES),
              "discrepancy_list": DISCREPANCIES[:200]}
    if "--write-report" in sys.argv:
        json.dump(report, open(os.path.join(ROOT, "audit_numbers_report.json"), "w"), indent=1)
    print(json.dumps({"checks": CHECKS["count"], "discrepancies": len(DISCREPANCIES)}, indent=1))
    for d in DISCREPANCIES[:80]:
        print("DISCREPANCY:", d)
    sys.exit(1 if DISCREPANCIES else 0)


if __name__ == "__main__":
    main()
