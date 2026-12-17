#!/usr/bin/env python3
"""Blind canonical evaluation of libbpp_lns with frozen config (checked before run).

Per instance: Greedy-Evolved (official rule), optional Rollout-3-Evolved (v3 engine),
and LNS with every specified repair operator sharing destruction/seed/acceptance/budget.
Every layout (greedy, rollout, every LNS run) is independently validated in Python.
Incremental JSONL checkpoint -> resumable; final JSON summary.
"""
import argparse, hashlib, json, os, platform, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
os.environ.setdefault("BPP_LIB", os.path.join(SRC, "libbpp_v2b.dylib"))
for _p in (SRC,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_D = None; _CH = None; _CFG = None; _METHODS = None; _DO_ROLLOUT = True; _INSTS = None


def init_worker(dataset_path, champ_path, cfg_path, methods, do_rollout):
    global _D, _CH, _CFG, _METHODS, _DO_ROLLOUT, _INSTS
    try: os.nice(10)
    except Exception: pass
    _D = json.load(open(dataset_path))
    _CH = json.load(open(champ_path))["champion"]
    _CFG = json.load(open(cfg_path))
    _METHODS = methods
    _DO_ROLLOUT = do_rollout
    from bpp_core import Instance
    _INSTS = [Instance.from_dict(d) for d in _D]


def work(idx):
    global _D, _CH, _CFG, _METHODS, _DO_ROLLOUT, _INSTS
    from bpp_core import Instance, compile_expr, eval_rule, validate_layout
    from lns_core import solve_lns, METHODS
    try:
        from bbp_v3 import eval_rollout
    except Exception:
        eval_rollout = None
    inst = _INSTS[idx]
    d = _D[idx]
    pc, ic = compile_expr(_CH["place"]), compile_expr(_CH["item"])
    row = {"name": d["name"], "idx": idx, "family": d.get("family"), "n": inst.n,
           "W": inst.W, "H": inst.H, "rot": inst.rot,
           "lns_seed": int(_CFG["base_seed"]) + idx}
    # Greedy-Evolved
    t0 = time.perf_counter(); c0 = time.process_time()
    f, nb, la, layout, binof = eval_rule(inst, pc, ic, want_layout=True)
    ok, errs, ub = validate_layout(inst, layout, binof, nb)
    row["greedy"] = {"bins": int(nb), "avg_last": float(la), "valid": bool(ok and ub == nb),
                     "errs": errs[:3], "sec": time.perf_counter() - t0,
                     "cpu_sec": time.process_time() - c0}
    # Rollout-3-Evolved
    if _DO_ROLLOUT:
        t0 = time.perf_counter(); c0 = time.process_time()
        if eval_rollout is None:
            row["rollout3"] = {"error": "v3 wrapper unavailable"}
        else:
            f3, nb3, la3, lay3, bo3 = eval_rollout(inst, pc, ic, 3, True)
            ok3, errs3, ub3 = validate_layout(inst, lay3, bo3, nb3)
            row["rollout3"] = {"bins": int(nb3), "avg_last": float(la3),
                               "valid": bool(ok3 and ub3 == nb3), "errs": errs3[:3],
                               "sec": time.perf_counter() - t0,
                               "cpu_sec": time.process_time() - c0}
    else:
        row["rollout3"] = None
    # LNS methods
    des = _CFG["destruction_shared"]; acc = _CFG["acceptance_shared"]
    row["lns"] = {}
    for m in _METHODS:
        t0 = time.perf_counter(); c0 = time.process_time()
        r = solve_lns(inst, m, _CH["place"], _CH["item"], seed=row["lns_seed"],
                      time_limit=float(_CFG["budgets"]["_time_limit_override_s"]),
                      iter_limit=int(_CFG["budgets"]["iteration_limit"]),
                      k_min=des["k_min"], k_max=des["k_max"],
                      w_least=des["strategies"]["least_filled"],
                      w_random=des["strategies"]["random_bins"],
                      w_partial=des["strategies"]["partial_small_items"],
                      partial_frac=des["partial_frac"],
                      noise=_CFG["evolved_perturbation_noise"],
                      sa_t0=acc["sa_t0"], sa_t1=acc["sa_t1"], want_layout=True)
        okm, errsm, ubm = validate_layout(inst, r["layout"], r["binof"], r["bins"])
        row["lns"][METHODS[m]] = {
            "bins": int(r["bins"]), "min_fill": float(r["min_fill"]), "last_fill": float(r["last_fill"]),
            "iters": int(r["iters"]), "sec_engine": float(r["sec"]), "cpu_engine_sec": float(r["cpu_sec"]),
            "sec": time.perf_counter() - t0, "cpu_sec": time.process_time() - c0,
            "valid": bool(okm and ubm == r["bins"]), "errs": errsm[:3]}
    row["done_ts"] = time.time()
    return idx, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--time-limit", type=float, required=True)
    ap.add_argument("--methods", default="0,1,2,3,4")
    ap.add_argument("--rollout", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--champ", default=os.path.join(ROOT, "data", "results", "official_rule_frozen.json"))
    ap.add_argument("--cfg", default=os.path.join(ROOT, "data", "lns_config_frozen.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    # verify frozen config sha256
    chk = dict(cfg); sha = chk.pop("config_sha256")
    assert hashlib.sha256(json.dumps(chk, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == sha, "config hash mismatch"
    # runtime override is NOT persisted to frozen config file; used only for the budget schedule
    cfg["budgets"]["_time_limit_override_s"] = a.time_limit
    import tempfile
    tmp_cfg = os.path.join(tempfile.gettempdir(), f"lns_cfg_run_{os.getpid()}.json")
    json.dump(cfg, open(tmp_cfg, "w"))
    D = json.load(open(a.dataset))
    methods = [int(x) for x in a.methods.split(",") if x.strip() != ""]
    done = {}
    if os.path.exists(a.checkpoint):
        for line in open(a.checkpoint):
            try:
                r = json.loads(line); done[r["name"]] = r
            except Exception:
                pass
    todo = [i for i in range(len(D)) if D[i]["name"] not in done]
    print(f"suite={a.suite} total={len(D)} done={len(done)} todo={len(todo)} methods={methods} time_limit={a.time_limit} rollout={a.rollout}", flush=True)
    rows = [done.get(d["name"]) for d in D]
    t0 = time.time()
    if todo:
        with Pool(a.workers, initializer=init_worker,
                  initargs=(a.dataset, a.champ, tmp_cfg, methods, bool(a.rollout)),
                  maxtasksperchild=8) as pool:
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
        "lns_config_sha256": cfg["config_sha256"],
        "lns_engine_sha256": cfg["engine_source_sha256"],
        "time_limit_s": a.time_limit, "methods_requested": methods, "rollout3_included": bool(a.rollout),
        "base_seed": cfg["base_seed"], "seed_rule": cfg["seed_rule"],
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "cpu_count": os.cpu_count(), "python": platform.python_version()},
        "wall_sec": time.time() - t0, "ts": time.time(), "instances": rows,
    }
    json.dump(out, open(a.out, "w"), indent=1)
    # quick summary
    def tot(keyfn):
        vals = [keyfn(r) for r in rows]
        if any(v is None for v in vals): return None
        return int(sum(vals))
    summary = {"greedy_bins": tot(lambda r: r["greedy"]["bins"]),
               "greedy_invalid": sum(not r["greedy"]["valid"] for r in rows)}
    if a.rollout:
        summary["rollout3_bins"] = tot(lambda r: r["rollout3"]["bins"])
        summary["rollout3_invalid"] = sum(not (r["rollout3"] or {}).get("valid", False) for r in rows)
    summary["lns_bins"] = {k: tot(lambda r, k=k: r["lns"][k]["bins"]) for k in rows[0]["lns"]}
    summary["lns_invalid"] = {k: sum(not r["lns"][k]["valid"] for r in rows) for k in rows[0]["lns"]}
    summary["lns_iters_total"] = {k: int(sum(r["lns"][k]["iters"] for r in rows)) for k in rows[0]["lns"]}
    summary["lns_cpu_sec_total"] = {k: float(sum(r["lns"][k]["cpu_engine_sec"] for r in rows)) for k in rows[0]["lns"]}
    summary["lns_wall_sec_total"] = {k: float(sum(r["lns"][k]["sec"] for r in rows)) for k in rows[0]["lns"]}
    out["summary"] = summary
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    print("saved", a.out, "wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
