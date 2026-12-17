#!/usr/bin/env python3
"""Dev-only quality-vs-time Pareto curve for LNS repair operators (synthetic dev, frozen config)."""
import argparse, json, os, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("BPP_LIB", os.path.join(ROOT, "src", "libbpp_v2b.dylib"))

_D = None; _CH = None; _CFG = None; _METHODS = None; _TL = None


def init_worker(path, champ, cfg, methods, tl):
    global _D, _CH, _CFG, _METHODS, _TL
    try: os.nice(10)
    except Exception: pass
    _D = json.load(open(path)); _CH = json.load(open(champ))["champion"]
    _CFG = json.load(open(cfg)); _METHODS = methods; _TL = tl


def work(idx):
    from bpp_core import Instance, validate_layout
    from lns_core import solve_lns, METHODS
    inst = Instance.from_dict(_D[idx])
    des = _CFG["destruction_shared"]; acc = _CFG["acceptance_shared"]
    row = {"name": _D[idx]["name"], "family": _D[idx].get("family"), "n": inst.n, "rot": inst.rot, "lns": {}}
    for m in _METHODS:
        t0 = time.perf_counter()
        r = solve_lns(inst, m, _CH["place"], _CH["item"], seed=int(_CFG["base_seed"]) + idx,
                      time_limit=_TL, iter_limit=0,
                      k_min=des["k_min"], k_max=des["k_max"],
                      w_least=des["strategies"]["least_filled"],
                      w_random=des["strategies"]["random_bins"],
                      w_partial=des["strategies"]["partial_small_items"],
                      partial_frac=des["partial_frac"],
                      noise=_CFG["evolved_perturbation_noise"],
                      sa_t0=acc["sa_t0"], sa_t1=acc["sa_t1"], want_layout=True)
        ok, errs, ub = validate_layout(inst, r["layout"], r["binof"], r["bins"])
        row["lns"][METHODS[m]] = {"bins": r["bins"], "iters": r["iters"], "min_fill": r["min_fill"],
                                  "cpu_sec": r["cpu_sec"], "wall": time.perf_counter() - t0,
                                  "valid": bool(ok and ub == r["bins"])}
    return idx, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "data", "dev.json"))
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.5, 1.0])
    ap.add_argument("--methods", default="0,1,2,3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "results", "pareto_dev.json"))
    a = ap.parse_args()
    D = json.load(open(a.dataset)); methods = [int(x) for x in a.methods.split(",")]
    cfgp = os.path.join(ROOT, "data", "lns_config_frozen.json")
    champ = os.path.join(ROOT, "data", "results", "official_rule_frozen.json")
    out = {"dataset": "dev.json", "n_instances": len(D), "budgets_s": a.budgets,
           "methods": methods, "curves": {}, "per_budget": {}}
    for tl in a.budgets:
        t0 = time.time()
        with Pool(a.workers, initializer=init_worker, initargs=(a.dataset, champ, cfgp, methods, tl)) as pool:
            rows = [None] * len(D)
            for idx, row in pool.imap_unordered(work, range(len(D)), chunksize=1):
                rows[idx] = row
        key = f"{tl:g}"
        from lns_core import METHODS
        summ = {}
        for m in methods:
            nm = METHODS[m]
            tot = sum(r["lns"][nm]["bins"] for r in rows)
            inv = sum(not r["lns"][nm]["valid"] for r in rows)
            it = sum(r["lns"][nm]["iters"] for r in rows)
            cpu = sum(r["lns"][nm]["cpu_sec"] for r in rows)
            wall = sum(r["lns"][nm]["wall"] for r in rows)
            summ[nm] = {"total_bins": int(tot), "mean_bins": tot / len(rows), "invalid": int(inv),
                        "iters_total": int(it), "cpu_sec_total": float(cpu),
                        "wall_sec_total": float(wall)}
        out["curves"][key] = summ
        out["per_budget"][key] = {"budget_s": tl, "rows": rows, "sec_wall": time.time() - t0}
        print(key, {k: v["total_bins"] for k, v in summ.items()}, "wall", round(time.time() - t0, 1), flush=True)
    # keep curves and per-budget summaries, plus instance-level rows for budget=1 (validation record)
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
