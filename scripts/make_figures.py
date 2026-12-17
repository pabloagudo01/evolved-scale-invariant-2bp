#!/usr/bin/env python3
"""Generate publication-quality vector figures (PDF + PNG) from phase2 results.

Figures:
  fig1_canonical_totals_wtl : pooled small canonical totals + W/T/L of LNS-Evolved vs comparators
  fig2_largescale_scaling   : LargeScale-R bins by size prefix i=20..100 with corrected Oracle60
  fig3_pareto_dev           : dev synthetic quality-vs-time Pareto curves of LNS repair operators
  fig4_ablation_convergence : ablation deltas and GP seed convergence
  fig5_largescale_clean     : complementary LargeScale-R runs (43 s budget and 500-iteration control)
All numbers are read from result JSON files; no hardcoded result values.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "data", "results")
OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)
for p in (os.path.join(ROOT, "src"),):
    if p not in sys.path:
        sys.path.insert(0, p)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
})
COL = {
    "Greedy-Evolved": "#7f7f7f", "Rollout-3-Evolved": "#9467bd",
    "Oracle60": "#2ca02c", "Published-LNS": "#111111",
    "LNS-Evolved": "#1f77b4", "LNS-Classical-BSSF|area": "#ff7f0e",
    "LNS-Classical-BSSF|maxside": "#8c564b", "LNS-Classical-CP|area": "#e377c2",
    "LNS-Classical-BAF|area": "#bcbd22",
}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220)
    plt.close(fig)
    print("saved", name)


def fig1():
    S = json.load(open(os.path.join(RES, "canonical_stats.json")))
    main = S["pooled_main_canonical"]
    totals = main["totals"]
    stats = main["stats_vs_lns_evolved"]
    order = ["Greedy-Evolved", "Rollout-3-Evolved", "Oracle60",
             "LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside",
             "LNS-Classical-CP|area", "LNS-Classical-BAF|area", "LNS-Evolved"]
    labels = {"LNS-Classical-BSSF|area": "Classical BSSF|area",
              "LNS-Classical-BSSF|maxside": "Classical BSSF|maxside",
              "LNS-Classical-CP|area": "Classical CP|area",
              "LNS-Classical-BAF|area": "Classical BAF|area"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35),
                                   gridspec_kw={"width_ratios": [1.05, 1.0]})
    vals = [totals[k] for k in order]
    base = totals["LNS-Evolved"]
    y = np.arange(len(order))
    colors = [COL.get(k, "#333333") for k in order]
    bars = ax1.barh(y, vals, color=colors, height=0.68)
    ax1.set_yticks(y); ax1.set_yticklabels([labels.get(k, k) for k in order])
    ax1.invert_yaxis()
    lo = min(vals) - 60; hi = max(vals) + 55
    ax1.set_xlim(lo, hi)
    ax1.set_xlabel("Total bins over four small canonical suites (n = %d)" % main["n"])
    ax1.set_title("(a) Canonical totals (lower is better)")
    for b, v, k in zip(bars, vals, order):
        delta = v - base
        txt = f"{v}" + ("" if k == "LNS-Evolved" else f" ({delta:+d})")
        ax1.text(v + 4, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=7.2)
    ax1.grid(axis="x", alpha=0.25, lw=0.6); ax1.set_axisbelow(True)
    # panel b: pooled W/T/L stacked bars for E vs each comparator
    comps = [k for k in order if k != "LNS-Evolved"]
    w = [stats[k]["wins"] for k in comps]
    t = [stats[k]["ties"] for k in comps]
    l = [stats[k]["losses"] for k in comps]
    y2 = np.arange(len(comps))
    ax2.barh(y2, w, color="#2ca02c", height=0.62, label="E wins")
    ax2.barh(y2, t, left=w, color="#cfcfcf", height=0.62, label="Tie")
    ax2.barh(y2, l, left=np.array(w) + np.array(t), color="#d62728", height=0.62, label="E loses")
    ax2.set_yticks(y2); ax2.set_yticklabels([labels.get(k, k) for k in comps])
    ax2.invert_yaxis()
    ax2.set_xlim(0, main["n"])
    ax2.set_xlabel("Paired outcomes of LNS-Evolved (n = %d)" % main["n"])
    ax2.set_title("(b) Wins / ties / losses of LNS-Evolved")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False, ncol=3, handlelength=1.2)
    for yy, wi, ti, li in zip(y2, w, t, l):
        if wi + li > 0:
            ax2.text(main["n"] * 0.985, yy, f"{wi}/{ti}/{li}", va="center", ha="right", fontsize=7)
    ax2.grid(axis="x", alpha=0.25, lw=0.6); ax2.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig1_canonical_totals_wtl")


def fig2():
    D = json.load(open(os.path.join(RES, "canon_lns_large_rot1_lns.json")))
    O = json.load(open(os.path.join(RES, "large_oracle60_v2b.json")))
    P = json.load(open(os.path.join(RES, "lns_large_ref.json")))
    omap = {r["name"]: r for r in O["instances"]}
    prefixes = ["20", "40", "60", "80", "100"]
    keys = ["Greedy-Evolved", "Oracle60", "LNS-Evolved", "LNS-Classical-BSSF|area",
            "LNS-Classical-CP|area", "Published-LNS"]
    rows = D["instances"]
    sums = {k: [] for k in keys}
    items = []
    for p in prefixes:
        sel = [r for r in rows if r["name"].split("_")[0] == p]
        items.append(sum(r["n"] for r in sel))
        for k in keys:
            if k == "Greedy-Evolved": v = sum(r["greedy"]["bins"] for r in sel)
            elif k == "Oracle60": v = sum(omap[r["name"]]["oracle60"] for r in sel)
            elif k == "Published-LNS": v = sum(P[r["name"]]["bins_R"] for r in sel)
            else: v = sum(r["lns"][k]["bins"] for r in sel)
            sums[k].append(v)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    x = np.arange(len(prefixes))
    markers = {"Greedy-Evolved": "o", "Oracle60": "s", "LNS-Evolved": "D",
               "LNS-Classical-BSSF|area": "^", "LNS-Classical-CP|area": "v",
               "Published-LNS": "P"}
    labels = {"LNS-Classical-BSSF|area": "LNS-Classical BSSF|area",
              "LNS-Classical-CP|area": "LNS-Classical CP|area"}
    for k in keys:
        ax1.plot(x, sums[k], marker=markers[k], ms=4.2, lw=1.6, color=COL.get(k, "#333"),
                 label=labels.get(k, k))
        ax2.plot(x, np.array(sums[k]) - np.array(sums["LNS-Evolved"]), marker=markers[k], ms=4.2,
                 lw=1.6, color=COL.get(k, "#333"), label=labels.get(k, k))
    ax2.axhline(0, color="k", lw=0.7)
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([f"i={p}\n{it//1000}k it." for p, it in zip(prefixes, items)])
        ax.grid(alpha=0.25, lw=0.6); ax.set_axisbelow(True)
    ax1.set_ylabel("Bins summed over 40 instances per class")
    ax1.set_title("(a) Absolute totals")
    ax2.set_ylabel("Bins minus LNS-Evolved total")
    ax2.set_title("(b) Difference vs. LNS-Evolved")
    ax1.legend(loc="upper left", frameon=False, fontsize=6.6, ncol=1)
    # shared legend in panel (a)
    fig.suptitle("LargeScale-R (rot=1): scaling with size class i (200 instances, 174,000 items)", fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "fig2_largescale_scaling")


def fig3():
    P = json.load(open(os.path.join(RES, "pareto_dev.json")))
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    methods = ["LNS-Evolved", "LNS-Classical-BSSF|area", "LNS-Classical-CP|area"]
    labels = {"LNS-Evolved": "LNS-Evolved", "LNS-Classical-BSSF|area": "LNS-Classical BSSF|area",
              "LNS-Classical-CP|area": "LNS-Classical CP|area"}
    markers = {"LNS-Evolved": "D", "LNS-Classical-BSSF|area": "o", "LNS-Classical-CP|area": "^"}
    for m in methods:
        xs = [P["curves"][f"{b:g}"][m]["cpu_sec_total"] for b in P["budgets_s"]]
        ys = [P["curves"][f"{b:g}"][m]["total_bins"] for b in P["budgets_s"]]
        order = np.argsort(xs)
        ax.plot(np.array(xs)[order], np.array(ys)[order], marker=markers[m], ms=4.5, lw=1.7,
                color=COL[m], label=labels[m])
    ax.set_xlabel("Total engine CPU time on synthetic dev (s, 84 instances)")
    ax.set_ylabel("Total bins (lower is better)")
    ax.set_title("Quality vs. time on dev (frozen config, budgets 0.05-1.0 s/instance)")
    ax.grid(alpha=0.25, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig3_pareto_dev")


def fig4():
    A = json.load(open(os.path.join(RES, "ablation_results.json")))
    C = json.load(open(os.path.join(RES, "seed_convergence.json")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1),
                                   gridspec_kw={"width_ratios": [1.15, 1.0]})
    variants = ["item_drop_contact", "item_drop_bssf_bonus", "place_classic_bssf__item_champion",
                "place_champion__item_perim_only", "place_drop_rankmax", "place_drop_imin",
                "v1_1217_rule", "classic_static_area", "classic_static_perim"]
    short = {"item_drop_contact": "-contact", "item_drop_bssf_bonus": "-bssf bonus",
             "place_classic_bssf__item_champion": "PLACE=bssf",
             "place_champion__item_perim_only": "ITEM=-perim",
             "place_drop_rankmax": "-rank_max", "place_drop_imin": "-imin",
             "v1_1217_rule": "v1 rule", "classic_static_area": "static area",
             "classic_static_perim": "static perim"}
    dsets = [("dev.json", "dev"), ("test_synth.json", "test"), ("canon_class_rot0.json", "CLASS r0"),
             ("canon_lns2bp_rot0.json", "lns2bp r0")]
    x = np.arange(len(dsets)); w = 0.2
    for i, (v, col) in enumerate(zip(variants[:4],
                                     ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])):
        base = [A["datasets"][d]["full_champion"]["total_bins"] for d, _ in dsets]
        vals = [A["datasets"][d][v]["total_bins"] - A["datasets"][d]["full_champion"]["total_bins"]
                for d, _ in dsets]
        ax1.bar(x + (i - 1.5) * w, vals, width=w * 0.95, color=col, label=short[v])
    ax1.axhline(0, color="k", lw=0.7)
    ax1.set_xticks(x); ax1.set_xticklabels([l for _, l in dsets], fontsize=7.5)
    ax1.set_ylabel("Bins vs full champion (+ = worse)")
    ax1.set_title("(a) Rule ablation (frozen prior results)")
    ax1.legend(frameon=False, fontsize=6.8, ncol=2, loc="upper left")
    ax1.grid(axis="y", alpha=0.25, lw=0.6); ax1.set_axisbelow(True)
    for seed, col in (("seed1", "#1f77b4"), ("seed2", "#ff7f0e"), ("seed3", "#2ca02c")):
        ser = C[seed]["series"]
        gens = [0] + [p["gen"] for p in ser]
        vals = [ser[0]["min_best_so_far"]] + [p["min_best_so_far"] for p in ser]
        # step plot best-so-far
        ax2.step(gens, vals, where="post", color=col, lw=1.6,
                 label=f"{seed} (min {ser[-1]['min_best_so_far']}, max gen {C[seed]['max_gen']})")
    ax2.set_xlabel("Generation (4 islands)")
    ax2.set_ylabel("Best train bins so far")
    ax2.set_title("(b) GP seed convergence (train only)")
    ax2.grid(alpha=0.25, lw=0.6); ax2.set_axisbelow(True)
    ax2.legend(frameon=False, fontsize=6.8, loc="upper right")
    fig.tight_layout()
    save(fig, "fig4_ablation_convergence")


def fig5():
    S = json.load(open(os.path.join(RES, "large_clean_stats.json")))
    P = S["protocols"]
    methods = ["LNS-Evolved", "LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside"]
    labels = {"LNS-Evolved": "LNS-Evolved", "LNS-Classical-BSSF|area": "BSSF|area",
              "LNS-Classical-BSSF|maxside": "BSSF|maxside"}
    protos = [("large_clean_t43", "43.0 s/instance", "#1f77b4"),
              ("large_clean_iter500", "500 iterations", "#ff7f0e")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25),
                                   gridspec_kw={"width_ratios": [1.25, 1.0]})
    x = np.arange(len(methods)); w = 0.36
    for j, (pk, lab, col) in enumerate(protos):
        vals = [P[pk]["timing"][m]["bins"] for m in methods]
        its = [P[pk]["timing"][m]["iters_total"] for m in methods]
        bars = ax1.bar(x + (j - 0.5) * w, vals, width=w * 0.92, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 8, str(v), ha="center", va="bottom", fontsize=6.8)
        ax2.bar(x + (j - 0.5) * w, its, width=w * 0.92, color=col, label=lab)
    greedy = P["large_clean_t43"]["totals"]["Greedy-Evolved"]
    ax1.axhline(greedy, color="#555555", ls="--", lw=1.0)
    ax1.text(2.45, greedy + 9, f"Greedy-Evolved = {greedy}", ha="right", va="bottom",
             fontsize=6.8, color="#333333")
    ax1.set_xticks(x); ax1.set_xticklabels([labels[m] for m in methods], fontsize=8)
    ax1.set_ylabel("Total bins over 200 LargeScale-R instances")
    ax1.set_ylim(min(P[p]["timing"][m]["bins"] for p, _, _ in protos for m in methods) - 80,
                 max(greedy, max(P[p]["timing"][m]["bins"] for p, _, _ in protos for m in methods)) + 90)
    ax1.set_title("(a) Total bins (lower is better)")
    ax1.grid(axis="y", alpha=0.25, lw=0.6); ax1.set_axisbelow(True)
    ax1.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.98))
    ax2.set_yscale("log")
    ax2.set_xticks(x); ax2.set_xticklabels([labels[m] for m in methods], fontsize=8)
    ax2.set_ylabel("Total LNS iterations (log scale)")
    ax2.set_title("(b) Iterations executed")
    ax2.grid(axis="y", alpha=0.25, lw=0.6, which="both"); ax2.set_axisbelow(True)
    for j, (pk, lab, col) in enumerate(protos):
        for i, m in enumerate(methods):
            v = P[pk]["timing"][m]["iters_total"]
            ax2.text(i + (j - 0.5) * w, v * 1.12, f"{v/1000:.0f}k" if v >= 1000 else str(v),
                     ha="center", va="bottom", fontsize=6.4)
    fig.suptitle("LargeScale-R clean paired protocols (n = 200; every layout independently validated)",
                 fontsize=9.5, y=1.02)
    fig.tight_layout()
    save(fig, "fig5_largescale_clean")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "1"): fig1()
    if which in ("all", "2"): fig2()
    if which in ("all", "3"): fig3()
    if which in ("all", "4"): fig4()
    if which in ("all", "5"): fig5()
