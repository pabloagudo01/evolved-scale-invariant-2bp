#!/usr/bin/env python3
"""Clean complementary evaluation of LNS on LargeScale-R-rot1.

Runs the frozen libbpp_lns engine with the frozen rule/config on all 200 LargeScale-R
instances, using either a wall-clock budget or an iteration limit.  The destruction,
acceptance, seeds and budget are shared by all requested methods (0=LNS-Evolved,
1=LNS-Classical-BSSF|area, 2=LNS-Classical-BSSF|maxside).  Every produced layout is
independently validated in Python (0 overlaps, 0 overflow, exact item multiset,
rotation respected).  Per-instance rows are checkpointed to JSONL (resumable).

Timing convention: ``sec_engine``/``cpu_engine_sec`` are measured inside the C++
engine around the complete lns_solve call (initial construction + LNS loop);
``sec_solve``/``cpu_solve`` are measured in Python around the ctypes call only
(excluding validation, which is executed after the timers stop).
"""
import argparse, hashlib, json, os, platform, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LAB_SRC = os.path.join(ROOT, "src")
for _p in (HERE, LAB_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_D = None; _CH = None; _CFG = None; _INSTS = None; _METHODS = None; _TIME = None; _ITER = None
_NAMES = {0: "LNS-Evolved", 1: "LNS-Classical-BSSF|area", 2: "LNS-Classical-BSSF|maxside"}


def init_worker(dataset_path, champ_path, cfg_path, methods, time_limit, iter_limit):
    global _D, _CH, _CFG, _INSTS, _METHODS, _TIME, _ITER
    try:
        os.nice(10)
    except Exception:
        pass
    _D = json.load(open(dataset_path))
    _CH = json.load(open(champ_path))["champion"]
    _CFG = json.load(open(cfg_path))
    _METHODS = methods
    _TIME = float(time_limit)
    _ITER = int(iter_limit)
    from bpp_core import Instance
    _INSTS = [Instance.from_dict(d) for d in _D]


def work(idx):
    from bpp_core import validate_layout
    from lns_core import solve_lns, METHODS
    inst = _INSTS[idx]
    d = _D[idx]
    des = _CFG["destruction_shared"]
    acc = _CFG["acceptance_shared"]
    seed = int(_CFG["base_seed"]) + idx
    row = {"name": d["name"], "idx": idx, "family": d.get("family"), "n": inst.n,
           "W": inst.W, "H": inst.H, "rot": inst.rot, "lns_seed": seed, "lns": {}}
    for m in _METHODS:
        t0 = time.perf_counter(); c0 = time.process_time()
        r = solve_lns(inst, m, _CH["place"], _CH["item"], seed=seed,
                      time_limit=_TIME, iter_limit=_ITER,
                      k_min=des["k_min"], k_max=des["k_max"],
                      w_least=des["strategies"]["least_filled"],
                      w_random=des["strategies"]["random_bins"],
                      w_partial=des["strategies"]["partial_small_items"],
                      partial_frac=des["partial_frac"],
                      noise=_CFG["evolved_perturbation_noise"],
                      sa_t0=acc["sa_t0"], sa_t1=acc["sa_t1"], want_layout=True)
        cpu_solve = time.process_time() - c0
        sec_solve = time.perf_counter() - t0
        ok, errs, ub = validate_layout(inst, r["layout"], r["binof"], r["bins"])
        row["lns"][METHODS[m]] = {
            "bins": int(r["bins"]), "min_fill": float(r["min_fill"]),
            "last_fill": float(r["last_fill"]), "iters": int(r["iters"]),
            "sec_engine": float(r["sec"]), "cpu_engine_sec": float(r["cpu_sec"]),
            "sec_solve": float(sec_solve), "cpu_solve": float(cpu_solve),
            "valid": bool(ok and ub == r["bins"]), "errs": errs[:3],
        }
    row["done_ts"] = time.time()
    return idx, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--mode", choices=["time", "iter"], required=True)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--iter-limit", type=int, default=0)
    ap.add_argument("--methods", default="0,1,2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--champ", default=os.path.join(ROOT, "data", "results", "official_rule_frozen.json"))
    ap.add_argument("--cfg", default=os.path.join(ROOT, "data", "lns_config_frozen.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    chk = dict(cfg); sha = chk.pop("config_sha256")
    assert hashlib.sha256(json.dumps(chk, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == sha, "config hash mismatch"
    D = json.load(open(a.dataset))
    methods = [int(x) for x in a.methods.split(",") if x.strip() != ""]
    time_limit = float(a.time_limit) if a.mode == "time" else 0.0
    iter_limit = int(a.iter_limit) if a.mode == "iter" else 0
    done = {}
    if os.path.exists(a.checkpoint):
        for line in open(a.checkpoint):
            try:
                r = json.loads(line); done[r["name"]] = r
            except Exception:
                pass
    todo = [i for i in range(len(D)) if D[i]["name"] not in done]
    print(f"suite={a.suite} total={len(D)} done={len(done)} todo={len(todo)} methods={methods} "
          f"mode={a.mode} time_limit={time_limit} iter_limit={iter_limit} workers={a.workers}", flush=True)
    rows = [done.get(d["name"]) for d in D]
    t0 = time.time()
    if todo:
        with Pool(a.workers, initializer=init_worker,
                  initargs=(a.dataset, a.champ, a.cfg, methods, time_limit, iter_limit),
                  maxtasksperchild=8) as pool:
            k = 0
            with open(a.checkpoint, "a") as ck:
                for idx, row in pool.imap_unordered(work, todo, chunksize=1):
                    rows[idx] = row
                    ck.write(json.dumps(row, separators=(",", ":")) + "\n"); ck.flush()
                    k += 1
                    if k % 20 == 0 or k == len(todo):
                        print(f"done {k}/{len(todo)} elapsed {time.time()-t0:.1f}s", flush=True)
    names = [_NAMES[m] for m in methods]
    summary = {}
    for nm in names:
        summary[nm] = {
            "bins": int(sum(r["lns"][nm]["bins"] for r in rows)),
            "iters_total": int(sum(r["lns"][nm]["iters"] for r in rows)),
            "zero_iter_instances": int(sum(1 for r in rows if r["lns"][nm]["iters"] == 0)),
            "lt10_iter_instances": int(sum(1 for r in rows if r["lns"][nm]["iters"] < 10)),
            "invalid": int(sum(not r["lns"][nm]["valid"] for r in rows)),
            "cpu_engine_sec_total": float(sum(r["lns"][nm]["cpu_engine_sec"] for r in rows)),
            "wall_engine_sec_total": float(sum(r["lns"][nm]["sec_engine"] for r in rows)),
            "cpu_solve_sec_total": float(sum(r["lns"][nm]["cpu_solve"] for r in rows)),
            "wall_solve_sec_total": float(sum(r["lns"][nm]["sec_solve"] for r in rows)),
            "max_sec_engine": float(max(r["lns"][nm]["sec_engine"] for r in rows)),
            "min_sec_engine": float(min(r["lns"][nm]["sec_engine"] for r in rows)),
        }
    out = {
        "suite": a.suite, "dataset": os.path.basename(a.dataset),
        "dataset_sha256": hashlib.sha256(open(a.dataset, "rb").read()).hexdigest(),
        "n_instances": len(rows), "mode": a.mode, "time_limit_s": time_limit,
        "iter_limit": iter_limit, "methods_requested": methods, "method_names": names,
        "workers": a.workers, "note": a.note,
        "lns_config_sha256": cfg["config_sha256"],
        "lns_engine_source_sha256": cfg["engine_source_sha256"],
        "lns_lib_sha256": hashlib.sha256(open(os.path.join(LAB_SRC, "libbpp_lns.dylib"), "rb").read()).hexdigest(),
        "base_seed": cfg["base_seed"], "seed_rule": cfg["seed_rule"],
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "cpu_count": os.cpu_count(), "python": platform.python_version()},
        "wall_sec": time.time() - t0, "ts": time.time(), "summary": summary, "instances": rows,
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items()}, indent=1), flush=True)
    print("saved", a.out, "wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
