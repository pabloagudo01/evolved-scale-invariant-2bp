#!/usr/bin/env python3
"""Re-evaluate Greedy-Evolved on LargeScale-R using exactly the same optimized C++ LNS
engine and measurement harness as LNS-Evolved, with zero search iterations.

Greedy-Evolved is the initial construction of repair_evolved (method 0) in
libbpp_lns.dylib. We call lns_solve with iter_limit=0 and a tiny positive wall limit
(1e-9 s) so that the loop condition terminates immediately after construction while
still timing the complete call identically to an LNS run. Every layout is validated
independently in Python. Per-instance output is checkpointed (JSONL) and resumable.
"""
import argparse, hashlib, json, os, platform, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LAB_SRC = os.path.join(ROOT, "src")
for _p in (HERE, LAB_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_D = None; _CH = None; _INSTS = None


def init_worker(dataset_path, champ_path):
    global _D, _CH, _INSTS
    try:
        os.nice(10)
    except Exception:
        pass
    _D = json.load(open(dataset_path))
    _CH = json.load(open(champ_path))["champion"]
    from bpp_core import Instance
    _INSTS = [Instance.from_dict(d) for d in _D]


def work(idx):
    from bpp_core import validate_layout
    from lns_core import solve_lns
    inst = _INSTS[idx]
    d = _D[idx]
    t0 = time.perf_counter(); c0 = time.process_time()
    r = solve_lns(inst, 0, _CH["place"], _CH["item"], seed=1,
                  time_limit=1e-9, iter_limit=0,
                  k_min=2, k_max=12, w_least=0.5, w_random=0.25, w_partial=0.25,
                  partial_frac=0.5, noise=0.0, sa_t0=0.02, sa_t1=0.001,
                  want_layout=True)
    wall = time.perf_counter() - t0
    cpu = time.process_time() - c0
    ok, errs, ub = validate_layout(inst, r["layout"], r["binof"], r["bins"])
    row = {"name": d["name"], "idx": idx, "family": d.get("family"), "n": inst.n,
           "W": inst.W, "H": inst.H, "rot": inst.rot,
           "greedy": {"bins": int(r["bins"]), "avg_last": float(r["last_fill"]),
                      "iters": int(r["iters"]), "valid": bool(ok and ub == r["bins"]),
                      "errs": errs[:3], "sec_engine": float(r["sec"]),
                      "cpu_engine_sec": float(r["cpu_sec"]),
                      "sec": wall, "cpu_sec": cpu},
           "done_ts": time.time()}
    return idx, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--champ", default=os.path.join(ROOT, "data", "results", "official_rule_frozen.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", required=True)
    a = ap.parse_args()
    D = json.load(open(a.dataset))
    done = {}
    if os.path.exists(a.checkpoint):
        for line in open(a.checkpoint):
            try:
                r = json.loads(line); done[r["name"]] = r
            except Exception:
                pass
    todo = [i for i in range(len(D)) if D[i]["name"] not in done]
    print(f"suite={a.suite} total={len(D)} done={len(done)} todo={len(todo)} workers={a.workers}", flush=True)
    rows = [done.get(d["name"]) for d in D]
    t0 = time.time()
    if todo:
        with Pool(a.workers, initializer=init_worker,
                  initargs=(a.dataset, a.champ), maxtasksperchild=8) as pool:
            k = 0
            with open(a.checkpoint, "a") as ck:
                for idx, row in pool.imap_unordered(work, todo, chunksize=1):
                    rows[idx] = row
                    ck.write(json.dumps(row, separators=(",", ":")) + "\n"); ck.flush()
                    k += 1
                    if k % 20 == 0 or k == len(todo):
                        print(f"done {k}/{len(todo)} elapsed {time.time()-t0:.1f}s", flush=True)
    out = {
        "suite": a.suite, "dataset": os.path.basename(a.dataset),
        "dataset_sha256": hashlib.sha256(open(a.dataset, "rb").read()).hexdigest(),
        "n_instances": len(rows),
        "method": "Greedy-Evolved via libbpp_lns.dylib lns_solve(method=0, iter_limit=0, time_limit=1e-9)",
        "lns_engine_sha256": hashlib.sha256(open(os.path.join(HERE, "bpp_lns_engine.cpp"), "rb").read()).hexdigest(),
        "lns_lib_sha256": hashlib.sha256(open(os.path.join(HERE, "libbpp_lns.dylib"), "rb").read()).hexdigest(),
        "time_limit_s": 1e-9, "iter_limit": 0,
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "cpu_count": os.cpu_count(), "python": platform.python_version()},
        "wall_sec": time.time() - t0, "ts": time.time(), "instances": rows,
    }
    out["summary"] = {
        "greedy_bins": int(sum(r["greedy"]["bins"] for r in rows)),
        "greedy_invalid": int(sum(not r["greedy"]["valid"] for r in rows)),
        "greedy_iters_total": int(sum(r["greedy"]["iters"] for r in rows)),
        "greedy_cpu_sec_total_wrapper": float(sum(r["greedy"]["cpu_sec"] for r in rows)),
        "greedy_wall_sec_total_wrapper": float(sum(r["greedy"]["sec"] for r in rows)),
        "greedy_cpu_sec_total_engine": float(sum(r["greedy"]["cpu_engine_sec"] for r in rows)),
        "greedy_wall_sec_total_engine": float(sum(r["greedy"]["sec_engine"] for r in rows)),
        "greedy_max_cpu_sec": float(max(r["greedy"]["cpu_sec"] for r in rows)),
        "greedy_max_wall_sec": float(max(r["greedy"]["sec"] for r in rows)),
        "greedy_max_engine_wall_sec": float(max(r["greedy"]["sec_engine"] for r in rows)),
        "greedy_max_engine_cpu_sec": float(max(r["greedy"]["cpu_engine_sec"] for r in rows)),
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["summary"], indent=1), flush=True)
    print("saved", a.out, "wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
