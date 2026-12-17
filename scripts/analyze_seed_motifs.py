#!/usr/bin/env python3
"""Reproducible GP motif and convergence analysis across seeds 1,2,3 (train/dev synthetic only)."""
import json, os, sqlite3
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "data", "results")
DBS = {}
CANDS = {"seed1": "candidate_seed1.json", "seed2": "candidate_seed2.json", "seed3": "candidate_seed3.json"}


def walk(e, feats, consts, tags):
    if not isinstance(e, list) or not e:
        return
    t = e[0]
    tags.append(t)
    if t == "f":
        feats.add(int(e[1]))
    elif t == "c":
        consts.append(round(float(e[1]), 4))
    elif t == "min":
        tags.append("min_node")
        if any(isinstance(x, list) and x and x[0] == "c" for x in e[1:]):
            tags.append("min_with_const")
        walk(e[1], feats, consts, tags); walk(e[2], feats, consts, tags)
    elif t in ("add", "sub", "mul", "div", "max"):
        walk(e[1], feats, consts, tags); walk(e[2], feats, consts, tags)
    elif len(e) > 1:
        walk(e[1], feats, consts, tags)


def motif(place, item):
    fp, cp, tp = set(), [], []
    fi, ci, ti = set(), [], []
    walk(place, fp, cp, tp); walk(item, fi, ci, ti)
    allf = fp | fi
    return {
        "place_uses_bssf": 10 in fp, "item_uses_bssf": 10 in fi,
        "place_uses_rank_max": 30 in fp, "place_uses_imin": 3 in fp,
        "place_uses_rank_area": 29 in fp,
        "item_uses_item_perim": 31 in fi, "item_uses_contact": 32 in fi,
        "item_perim_neg": ("neg" in ti and 31 in fi),
        "min_with_const": "min_with_const" in tp or "min_with_const" in ti,
        "any_bssf": 10 in allf, "any_contact": 32 in allf, "any_item_perim": 31 in allf,
        "feats": sorted(allf), "consts_place": sorted(set(cp)), "consts_item": sorted(set(ci)),
    }


def convergence(db):
    con = sqlite3.connect(db)
    rows = con.execute("SELECT island_id, gen, best_nb FROM generations ORDER BY island_id, gen").fetchall()
    con.close()
    islands = sorted(set(r[0] for r in rows))
    by = {}
    for isl, g, nb in rows:
        by.setdefault(g, {})[isl] = nb
    maxg = max(by)
    # carry-forward per island best-so-far
    best_island = {i: 10**9 for i in islands}
    series = []
    global_best = 10**9
    for g in range(1, maxg + 1):
        for i in islands:
            if i in by.get(g, {}):
                best_island[i] = min(best_island[i], by[g][i])
        cur_min = min(best_island.values())
        global_best = min(global_best, cur_min)
        mean_isl = sum(best_island.values()) / len(islands)
        series.append({"gen": g, "min_best_so_far": int(global_best),
                       "mean_island_best_so_far": float(mean_isl)})
    return {"max_gen": maxg, "islands": len(islands), "series": series}


def main():
    out = {"seeds": {}, "motif_fractions_top40": {}, "convergence": {}}
    for seed, fn in CANDS.items():
        C = json.load(open(os.path.join(RES, fn)))
        ch = C["champion"]
        cands = C["candidates"]
        flags = [motif(c["place"], c["item"]) for c in cands]
        chm = motif(ch["place"], ch["item"])
        frac = {}
        keys = [k for k in flags[0] if k not in ("feats", "consts_place", "consts_item")]
        for k in keys:
            frac[k] = sum(1 for f in flags if f[k]) / len(flags)
        out["seeds"][seed] = {
            "champion": {"id": ch["id"], "hash": ch["hash"], "db_nb": ch["db_nb"],
                         "train_nb": ch["train_nb"], "dev_nb": ch["dev_nb"], "dev_fit": ch["dev_fit"],
                         "nodes": ch["nodes"], "depth": ch["depth"],
                         "place_str": ch["place_str"], "item_str": ch["item_str"], "motifs": chm},
            "top40_best_train_nb": min(c["train_nb"] for c in cands),
            "top40_best_dev_nb": min(c["dev_nb"] for c in cands),
            "top40_dev_nb_at_best_train": None,
        }
        bt = out["seeds"][seed]["top40_best_train_nb"]
        devs = [c["dev_nb"] for c in cands if c["train_nb"] == bt]
        out["seeds"][seed]["top40_dev_nb_at_best_train"] = min(devs)
        out["motif_fractions_top40"][seed] = frac
        conv = convergence(DBS[seed])
        out["convergence"][seed] = {"max_gen": conv["max_gen"], "islands": conv["islands"],
                                    "final_min_best": conv["series"][-1]["min_best_so_far"],
                                    "series": conv["series"]}
        print(seed, out["seeds"][seed]["champion"]["id"], "train", ch["train_nb"], "dev", ch["dev_nb"],
              "top40 best train/dev", bt, min(devs))
        print("  motif frac", {k: round(v, 2) for k, v in frac.items() if v > 0})
        print("  conv gens", conv["max_gen"], "final", conv["series"][-1]["min_best_so_far"])
    json.dump(out, open(os.path.join(RES, "seed_motifs.json"), "w"), indent=1)
    json.dump(out["convergence"], open(os.path.join(RES, "seed_convergence.json"), "w"), indent=1)
    print("saved seed_motifs.json seed_convergence.json")


if __name__ == "__main__":
    main()
