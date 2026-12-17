"""Isolated worker evaluation: compile, run, independently validate every placement."""
from __future__ import annotations
import os, sys, json, time, resource, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from bpp_core import Instance, compile_expr, eval_rule, validate_layout
from expr_utils import tree_size, tree_depth

_INSTS = None
_FAMS = None
_DATASET = None


def init_worker(dataset_path=None, nice=10, mem_gb=2.0):
    global _INSTS, _FAMS, _DATASET
    try:
        os.nice(nice)
    except Exception:
        pass
    try:
        lim = int(mem_gb * 1024**3)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except Exception:
        pass
    if dataset_path is None:
        dataset_path = os.path.join(ROOT, "data", "train.json")
    _DATASET = dataset_path
    with open(dataset_path) as f:
        D = json.load(f)
    _INSTS = [Instance.from_dict(d) for d in D]
    _FAMS = [d.get("family", "x") for d in D]
    return _FAMS


def evaluate_genome(payload, validate=True, detail=False, dataset=None):
    """payload = [place_expr, item_expr]. Returns strict evaluation dict."""
    global _INSTS, _FAMS, _DATASET
    t0 = time.perf_counter()
    place, item = payload
    if _INSTS is None or (dataset is not None and dataset != _DATASET):
        init_worker(dataset)
    try:
        pc = compile_expr(place)
        ic = compile_expr(item)
    except Exception as e:
        return {"ok": False, "error": f"compile: {e}", "fitness": 1e9, "nb_total": 10**6,
                "avg_last": 1.0, "valid": 0, "n": len(_INSTS), "families": {},
                "nodes": tree_size(place) + tree_size(item),
                "depth": max(tree_depth(place), tree_depth(item)), "sec": time.perf_counter() - t0}
    nb_total = 0
    sum_last = 0.0
    fams = {}
    per_inst = []
    invalid = 0
    first_err = None
    try:
        for idx_inst, inst in enumerate(_INSTS):
            if validate:
                f, nb, la, layout, binof = eval_rule(inst, pc, ic, want_layout=True)
                ok, errs, ub = validate_layout(inst, layout, binof, nb)
                if not ok or ub != nb:
                    invalid += 1
                    if first_err is None:
                        first_err = f"{inst.name}: {errs[:2]}"
                    # penalize invalid heavily but continue for diagnostics
                    nb = 10**4
            else:
                f, nb, la = eval_rule(inst, pc, ic)
            nb_total += int(nb)
            sum_last += float(la)
            fam = _FAMS[idx_inst] if _FAMS is not None else "x"
            fams[fam] = fams.get(fam, 0) + int(nb)
            if detail:
                per_inst.append([inst.name, int(nb), float(la)])
        n = len(_INSTS)
        avg_last = sum_last / max(1, n)
        ok_all = invalid == 0
        fitness = (nb_total + 0.01 * avg_last) if ok_all else 1e9 + invalid
        res = {"ok": ok_all, "error": first_err, "fitness": float(fitness), "nb_total": int(nb_total),
               "avg_last": float(avg_last), "valid": int(n - invalid), "n": int(n),
               "families": fams, "nodes": int(tree_size(place) + tree_size(item)),
               "depth": int(max(tree_depth(place), tree_depth(item))),
               "sec": float(time.perf_counter() - t0)}
        if detail:
            res["per_instance"] = per_inst
        return res
    except Exception as e:
        return {"ok": False, "error": f"eval: {e} {traceback.format_exc()[-300:]}",
                "fitness": 1e9, "nb_total": 10**6, "avg_last": 1.0, "valid": 0,
                "n": len(_INSTS) if _INSTS else 0, "families": {},
                "nodes": tree_size(place) + tree_size(item),
                "depth": max(tree_depth(place), tree_depth(item)), "sec": time.perf_counter() - t0}
