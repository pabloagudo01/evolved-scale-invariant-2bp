#!/usr/bin/env python3
"""Phase 1.2: Formal/empirical IEEE-754 scale-invariance audit for the 2BP rule.

- Reimplements the C++ engine feature extraction, MaxRects placement, expression evaluator,
  tie tolerances (1e-12) and clamps in Python float64, verified against libbpp.dylib.
- Exact arithmetic (R): every one of the 40 features is homogeneous of degree 0 under uniform
  scaling of all lengths by lambda>0; constants and tie order are scale-independent => the
  entire trajectory is invariant (Theorem; see paper).
- Fuzzing: scales dimensions by lambda in [1e-6,1e6] (floats) and searches for decision flips,
  including tie-rich and crafted near-tie instances. Reports all discrepancies and margins.
- Also integer-engine scaling checks (C++ libbpp) at representable integer lambdas.
"""
import hashlib, json, math, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from bpp_core import Instance, compile_expr, eval_rule, validate_layout

SCORE_CLAMP = 1e9
TOL = 1e-12


def eval_expr_ast(e, x):
    tag = e[0]
    if tag == "f":
        return x[int(e[1])]
    if tag == "c":
        return round(float(e[1]), 8)
    a = eval_expr_ast(e[1], x)
    if tag in ("neg", "abs", "sq", "sqrt", "inv", "tanh", "clamp01"):
        if tag == "neg": return -a
        if tag == "abs": return abs(a)
        if tag == "sq":
            v = a * a
            return SCORE_CLAMP if v > SCORE_CLAMP else v
        if tag == "sqrt": return math.sqrt(abs(a))
        if tag == "inv":
            if abs(a) < 1e-9: a = 1e-9 if a >= 0 else -1e-9
            v = 1.0 / a
            return max(-SCORE_CLAMP, min(SCORE_CLAMP, v))
        if tag == "tanh": return math.tanh(a)
        if tag == "clamp01": return 0.0 if a < 0 else (1.0 if a > 1 else a)
    b = eval_expr_ast(e[2], x)
    if tag == "add": return a + b
    if tag == "sub": return a - b
    if tag == "mul":
        v = a * b
        return max(-SCORE_CLAMP, min(SCORE_CLAMP, v))
    if tag == "div":
        if abs(b) < 1e-9: b = 1e-9 if b >= 0 else -1e-9
        v = a / b
        return max(-SCORE_CLAMP, min(SCORE_CLAMP, v))
    if tag == "min": return a if a < b else b
    if tag == "max": return a if a > b else b
    raise ValueError(tag)


def uses_extra(e):
    tag = e[0]
    if tag == "f": return int(e[1]) >= 32
    if tag == "c": return False
    if tag in ("neg", "abs", "sq", "sqrt", "inv", "tanh", "clamp01"):
        return uses_extra(e[1])
    return uses_extra(e[1]) or uses_extra(e[2])


def rect_contains(a, b):
    return a[0] <= b[0] and a[1] <= b[1] and a[0] + a[2] >= b[0] + b[2] and a[1] + a[3] >= b[1] + b[3]


def rect_intersects(a, b):
    return not (a[0] >= b[0] + b[2] or b[0] >= a[0] + a[2] or a[1] >= b[1] + b[3] or b[1] >= a[1] + a[3])


def prune_free(fr):
    out = []
    for i, a in enumerate(fr):
        if a[2] <= 0 or a[3] <= 0: continue
        contained = False
        for j, b in enumerate(fr):
            if i == j or b[2] <= 0 or b[3] <= 0: continue
            if rect_contains(b, a):
                if b[0] == a[0] and b[1] == a[1] and b[2] == a[2] and b[3] == a[3]:
                    if j < i:
                        contained = True; break
                else:
                    contained = True; break
        if not contained: out.append(a)
    return out


def place_in_bin(binp, p):
    nf = []
    for f in binp["free"]:
        if not rect_intersects(f, p):
            nf.append(f); continue
        if p[0] > f[0]: nf.append((f[0], f[1], p[0] - f[0], f[3]))
        if p[0] + p[2] < f[0] + f[2]: nf.append((p[0] + p[2], f[1], f[0] + f[2] - (p[0] + p[2]), f[3]))
        if p[1] > f[1]: nf.append((f[0], f[1], f[2], p[1] - f[1]))
        if p[1] + p[3] < f[1] + f[3]: nf.append((f[0], p[1] + p[3], f[2], f[1] + f[3] - (p[1] + p[3])))
    binp["free"] = prune_free(nf)
    binp["placed"].append(p)
    binp["used"] += p[2] * p[3]


def contact_score(binp, p, W, H):
    c = 0.0
    if p[0] <= 0: c += p[3]
    if p[0] + p[2] >= W: c += p[3]
    if p[1] <= 0: c += p[2]
    if p[1] + p[3] >= H: c += p[2]
    for q in binp["placed"]:
        if p[0] == q[0] + q[2] or p[0] + p[2] == q[0]:
            lo = max(p[1], q[1]); hi = min(p[1] + p[3], q[1] + q[3])
            if hi > lo: c += hi - lo
        if p[1] == q[1] + q[3] or p[1] + p[3] == q[1]:
            lo = max(p[0], q[0]); hi = min(p[0] + p[2], q[0] + q[2])
            if hi > lo: c += hi - lo
    return c


def compute_features(items, W, H, i, iw, ih, f, pos, used_b, nbins, rem_count,
                     bigA_i, bigM_i, rem_area_abs, ranks_area, ranks_max, total_area, rem, binp):
    A = W * H
    x = [0.0] * 40
    ia = iw * ih / A
    fw = f[2] / W; fh = f[3] / H
    fa = f[2] * f[3] / A
    lw = (f[2] - iw) / W; lh = (f[3] - ih) / H
    fill_before = used_b / A
    wall = 0.0
    if pos[0] <= 0: wall += ih
    if pos[0] + iw >= W: wall += ih
    if pos[1] <= 0: wall += iw
    if pos[1] + ih >= H: wall += iw
    wall /= (iw + ih)
    w_i, h_i = items[i]
    minab = min(w_i, h_i); maxab = max(w_i, h_i)
    imax = max(iw / W, ih / H); imin = min(iw / W, ih / H)
    x[0] = 1.0; x[1] = ia; x[2] = imax; x[3] = imin; x[4] = minab / maxab
    x[5] = fw; x[6] = fh; x[7] = fa; x[8] = lw; x[9] = lh; x[10] = min(lw, lh); x[11] = max(lw, lh)
    x[12] = fa - ia; x[13] = pos[1] / H; x[14] = pos[0] / W; x[15] = (pos[1] + ih) / H
    x[16] = (pos[0] + iw) / W; x[17] = fill_before; x[18] = fill_before + ia
    x[19] = iw / f[2]; x[20] = ih / f[3]; x[21] = wall; x[22] = min(f[2], f[3]) / max(f[2], f[3])
    x[23] = fa / ia if ia > 0 else fa / 1e-12
    x[24] = (A - used_b - ia * A) / A
    x[25] = bigA_i / rem_count if rem_count > 0 else 0.0
    x[26] = bigM_i / rem_count if rem_count > 0 else 0.0
    x[27] = rem_area_abs / A
    x[28] = nbins * A / total_area - 1.0
    x[29] = ranks_area[i]; x[30] = ranks_max[i]
    x[31] = (iw + ih) / (W + H)
    # extra 32..39 (computed on demand; only 32 is used by our rules)
    cs = contact_score(binp, pos, W, H)
    x[32] = cs / (2.0 * (iw + ih))
    return x


def run_rule_py(dims_w, dims_h, W, H, rot, place_expr, item_expr, want_margin=False):
    n = len(dims_w)
    items = list(zip(dims_w, dims_h))
    A = W * H
    total_area = sum(w * h for w, h in items)
    ar = [w * h for w, h in items]
    mx = [max(w, h) for w, h in items]
    ranks_area = [sum(1 for j in range(n) if ar[j] >= ar[i]) / n for i in range(n)]
    ranks_max = [sum(1 for j in range(n) if mx[j] >= mx[i]) / n for i in range(n)]
    rem = [True] * n
    bins = []
    place_extra = uses_extra(place_expr); item_extra = uses_extra(item_expr)
    placed_cnt = 0
    min_margin_item = float("inf"); min_margin_place = float("inf")
    while placed_cnt < n:
        rem_count = n - placed_cnt
        rem_area_abs = sum(items[i][0] * items[i][1] for i in range(n) if rem[i])
        bigA = [0] * n; bigM = [0] * n
        for i in range(n):
            if not rem[i]: continue
            ai = ar[i]; mi = mx[i]
            bigA[i] = sum(1 for j in range(n) if rem[j] and ar[j] > ai)
            bigM[i] = sum(1 for j in range(n) if rem[j] and mx[j] > mi)
        found = False
        best_item_score = float("inf"); best_place_score = float("inf")
        chosen = None
        # pass 0: existing bins
        item_best = {}
        for i in range(n):
            if not rem[i]: continue
            w0, h0 = items[i]
            nori = 2 if (rot and w0 != h0) else 1
            bi_score = float("inf"); bp_score = float("inf"); bplace = None
            for b in range(len(bins)):
                binp = bins[b]
                for fi, f in enumerate(binp["free"]):
                    for oi in range(nori):
                        iw = h0 if oi else w0; ih = w0 if oi else h0
                        if iw > f[2] or ih > f[3]: continue
                        pos = (f[0], f[1], iw, ih)
                        x = compute_features(items, W, H, i, iw, ih, f, pos, binp["used"], len(bins), rem_count,
                                             bigA[i], bigM[i], rem_area_abs, ranks_area, ranks_max, total_area, rem, binp)
                        ps = eval_expr_ast(place_expr, x)
                        if not math.isfinite(ps): ps = 1e18
                        if bi_score == float("inf") or ps < bp_score - TOL:
                            bi_score = 0.0; bp_score = ps; bplace = (b, fi, oi, iw, ih, f, pos)
            if bplace is not None:
                b, fi, oi, iw, ih, f, pos = bplace
                x = compute_features(items, W, H, i, iw, ih, f, pos, bins[b]["used"], len(bins), rem_count,
                                     bigA[i], bigM[i], rem_area_abs, ranks_area, ranks_max, total_area, rem, bins[b])
                isc = eval_expr_ast(item_expr, x)
                if not math.isfinite(isc): isc = 1e18
                item_best[i] = (isc, bp_score, bplace)
        if item_best:
            # exact engine order: iterate i ascending, strict tolerance compare
            for i in range(n):
                if i not in item_best: continue
                isc, bp_score, bplace = item_best[i]
                if not found or isc < best_item_score - TOL or (abs(isc - best_item_score) <= TOL and bp_score < best_place_score - TOL):
                    found = True; best_item_score = isc; best_place_score = bp_score
                    chosen = (i, bplace)
            if want_margin and len(item_best) > 1:
                sc = sorted(v[0] for v in item_best.values())
                if abs(sc[1] - sc[0]) > 0:
                    min_margin_item = min(min_margin_item, abs(sc[1] - sc[0]))
        if not found:
            # pass 1: open one new bin
            nbins = len(bins) + 1
            binp = {"placed": [], "free": [(0.0, 0.0, W, H)], "used": 0.0}
            item_best = {}
            for i in range(n):
                if not rem[i]: continue
                w0, h0 = items[i]
                nori = 2 if (rot and w0 != h0) else 1
                bp_score = float("inf"); bplace = None
                f = binp["free"][0]
                for oi in range(nori):
                    iw = h0 if oi else w0; ih = w0 if oi else h0
                    if iw > f[2] or ih > f[3]: continue
                    pos = (f[0], f[1], iw, ih)
                    x = compute_features(items, W, H, i, iw, ih, f, pos, 0.0, nbins, rem_count,
                                         bigA[i], bigM[i], rem_area_abs, ranks_area, ranks_max, total_area, rem, binp)
                    ps = eval_expr_ast(place_expr, x)
                    if not math.isfinite(ps): ps = 1e18
                    if bp_score == float("inf") or ps < bp_score - TOL:
                        bp_score = ps; bplace = (len(bins), 0, oi, iw, ih, f, pos)
                if bplace is not None:
                    f = bplace[5]; pos = bplace[6]
                    x = compute_features(items, W, H, i, bplace[3], bplace[4], f, pos, 0.0, nbins, rem_count,
                                         bigA[i], bigM[i], rem_area_abs, ranks_area, ranks_max, total_area, rem, binp)
                    isc = eval_expr_ast(item_expr, x)
                    if not math.isfinite(isc): isc = 1e18
                    item_best[i] = (isc, bp_score, bplace)
            bins.append(binp)
            for i in range(n):
                if i not in item_best: continue
                isc, bp_score, bplace = item_best[i]
                if not found or isc < best_item_score - TOL or (abs(isc - best_item_score) <= TOL and bp_score < best_place_score - TOL):
                    found = True; best_item_score = isc; best_place_score = bp_score
                    chosen = (i, bplace)
        if not found:
            return {"bins": 10**9, "avg_last": 1.0, "min_margin_item": min_margin_item}
        i, bplace = chosen
        b, fi, oi, iw, ih, f, pos = bplace
        p = (pos[0], pos[1], iw, ih)
        if b == len(bins):  # shouldn't happen (bins appended already for pass1 -> b < len)
            pass
        place_in_bin(bins[b], p)
        rem[i] = False; placed_cnt += 1
    la = bins[-1]["used"] / A if bins else 0.0
    return {"bins": len(bins), "avg_last": la, "min_margin_item": min_margin_item}


def main():
    champ = json.load(open(os.path.join(ROOT, "data", "results", "official_rule_frozen.json")))["champion"]
    place_expr = champ["place"]; item_expr = champ["item"]
    out = {"rule": champ["name"], "rule_sha256": champ["rule_sha256"], "floats": "IEEE-754 binary64 (Python float)"}
    # (1) Verify Python emulator vs C++ engine on dev subset (bins & avg_last)
    dev = json.load(open(os.path.join(ROOT, "data", "dev.json")))[:12]
    mism = 0
    for d in dev:
        inst = Instance.from_dict(d)
        pc, ic = compile_expr(place_expr), compile_expr(item_expr)
        f, nb, la = eval_rule(inst, pc, ic)
        py = run_rule_py([float(v) for v in d["w"]], [float(v) for v in d["h"]], float(d["W"]), float(d["H"]), d["rot"], place_expr, item_expr)
        if py["bins"] != nb or abs(py["avg_last"] - la) > 1e-9:
            mism += 1
            print("EMULATOR MISMATCH", d["name"], py, nb, la)
    out["emulator_vs_cpp"] = {"n": len(dev), "mismatches": mism}
    print("emulator vs C++ mismatches:", mism)
    assert mism == 0
    # (2) Fuzzing family generation
    rng = random.Random(20261217)
    lambdas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]
    instances = []
    # random general
    for k in range(160):
        W = rng.randint(20, 100); H = rng.randint(20, 100); n = rng.randint(4, 10); rot = rng.randint(0, 1)
        if rot:
            ws, hs = [], []
            for _ in range(n):
                a = rng.randint(1, W); b = rng.randint(1, H)
                ws.append(a); hs.append(b)
            # ensure both orientations valid: regenerate item inside min(W,H)
            ws, hs = [], []
            for _ in range(n):
                a = rng.randint(1, min(W, H)); b = rng.randint(1, min(W, H))
                if rng.random() < 0.3: a, b = b, a
                ws.append(a); hs.append(b)
        else:
            ws = [rng.randint(1, W) for _ in range(n)]; hs = [rng.randint(1, H) for _ in range(n)]
        instances.append({"name": f"rand_{k}", "tie": False, "W": W, "H": H, "rot": rot, "w": ws, "h": hs})
    # tie-rich families
    for k in range(60):
        kind = k % 4
        if kind == 0:  # identical squares/rects with ties everywhere
            s = rng.randint(2, 10); b = rng.randint(2, 4); W = H = s * b; n = b * b
            ws = [s] * n; hs = [s] * n; rot = 0
        elif kind == 1:  # duplicate item multiset already complete tiling (no free space)
            W = H = 12; ws = [6, 6, 6, 6, 4, 4, 4, 4, 4, 4, 4, 4]; hs = [6, 6, 6, 6, 4, 4, 4, 4, 4, 4, 4, 4]; rot = 0
        elif kind == 2:  # exact half/quarter splits, rotations ties
            W = 12; H = 8; ws = [12, 6, 6, 6, 6, 8, 4, 4, 4, 4]; hs = [4, 8, 4, 4, 4, 4, 4, 4, 4, 4]; rot = 1
        else:  # rows/columns symmetric with exact equal-contact alternatives
            W = 20; H = 10; ws = [10, 10, 5, 5, 5, 5, 10, 10]; hs = [10, 10, 5, 5, 5, 5, 5, 5]; rot = 1
        instances.append({"name": f"tie_{kind}_{k}", "tie": True, "W": W, "H": H, "rot": rot, "w": ws, "h": hs})
    # crafted near-ties: perturb by tiny relative eps in float dims (base dims as float)
    near = []
    for k in range(40):
        # two nearly identical big items + filler, perturb one dimension by eps around 1e-15..1e-9
        eps = 10.0 ** (-15 + (k % 7))
        W = 100.0; H = 100.0; n = 6
        w = [50.0, 50.0 * (1 + eps), 25.0, 25.0, 10.0, 10.0]
        h = [30.0, 30.0, 30.0, 30.0, 40.0, 40.0]
        near.append({"name": f"near_{k}_eps{eps:g}", "tie": True, "W": W, "H": H, "rot": 0, "w": w, "h": h, "eps": eps})
    all_inst = instances + near
    records = []
    n_flips = 0; n_tie_flips = 0; n_near_flips = 0
    min_flip_margin = float("inf")
    t0 = time.time()
    for inst in all_inst:
        base = run_rule_py([float(v) for v in inst["w"]], [float(v) for v in inst["h"]], float(inst["W"]), float(inst["H"]), inst["rot"], place_expr, item_expr, want_margin=True)
        rec = {"name": inst["name"], "tie": inst["tie"], "bins": base["bins"], "avg_last": base["avg_last"],
               "min_margin_item": base["min_margin_item"], "flips": []}
        scales = lambdas + [10 ** rng.uniform(-6, 6) for _ in range(3)]
        for lam in scales:
            py = run_rule_py([float(v) * lam for v in inst["w"]], [float(v) * lam for v in inst["h"]], float(inst["W"]) * lam, float(inst["H"]) * lam, inst["rot"], place_expr, item_expr)
            same = (py["bins"] == base["bins"] and abs(py["avg_last"] - base["avg_last"]) <= 1e-9 * max(1.0, abs(base["avg_last"])))
            if not same:
                rec["flips"].append({"lambda": lam, "bins": py["bins"], "avg_last": py["avg_last"],
                                     "delta_bins": py["bins"] - base["bins"],
                                     "delta_avg_last": py["avg_last"] - base["avg_last"]})
        if rec["flips"]:
            n_flips += len(rec["flips"])
            if inst["name"].startswith("near_"):
                n_near_flips += len(rec["flips"])
            else:
                n_tie_flips += len(rec["flips"]) if inst["tie"] else 0
            min_flip_margin = min(min_flip_margin, base["min_margin_item"])
        records.append(rec)
    out["fuzzing"] = {
        "n_instances": len(all_inst), "n_random": len(instances) - 60, "n_tie_rich": 60, "n_near_tie": len(near),
        "n_scales_per_instance": len(lambdas) + 3, "lambda_min": 1e-6, "lambda_max": 1e6,
        "total_runs": len(all_inst) * (len(lambdas) + 3),
        "instances_with_flip": sum(1 for r in records if r["flips"]),
        "total_flip_runs": n_flips, "tie_rich_flip_runs": n_tie_flips, "near_tie_flip_runs": n_near_flips,
        "min_nonzero_item_margin_at_flips": None if min_flip_margin == float("inf") else min_flip_margin,
        "all_random_general_instances_invariant": all(not r["flips"] for r in records if r["name"].startswith("rand_")),
        "all_tie_rich_instances_invariant": all(not r["flips"] for r in records if r["name"].startswith("tie_")),
        "max_abs_delta_avg_last_among_flips": max((abs(f["delta_avg_last"]) for r in records for f in r["flips"]), default=0.0),
        "sec": time.time() - t0,
    }
    out["records"] = records
    print("FUZZ RESULT:", json.dumps(out["fuzzing"], indent=1))
    # summarize flip instances
    for r in records:
        if r["flips"]:
            print("FLIP", r["name"], "base_bins", r["bins"], "margin", r["min_margin_item"], "first", r["flips"][0])
            if len([x for x in records if x["flips"]]) > 12:
                break
    # (3) Integer engine scaling audit (C++ libbpp) for integer lambdas up to 1e6-safe dimensions
    int_out = {"cases": 0, "mismatch": 0, "details": []}
    pc, ic = compile_expr(place_expr), compile_expr(item_expr)
    for k in range(30):
        W = rng.randint(20, 80); H = rng.randint(20, 80); n = rng.randint(5, 12)
        rot = rng.randint(0, 1)
        if rot:
            ws = [rng.randint(1, min(W, H)) for _ in range(n)]; hs = [rng.randint(1, min(W, H)) for _ in range(n)]
        else:
            ws = [rng.randint(1, W) for _ in range(n)]; hs = [rng.randint(1, H) for _ in range(n)]
        base = eval_rule(Instance(ws, hs, W, H, rot, "b"), pc, ic)
        int_lams = [1, 2, 3, 5, 7, 11, 13, 101, 1009, 10007]
        for lam in int_lams:
            w2 = [v * lam for v in ws]; h2 = [v * lam for v in hs]; W2 = W * lam; H2 = H * lam
            # guard int32/area limits
            if max(w2 + h2 + [W2, H2]) > 2_000_000_000: continue
            if W2 * H2 > 4e18: continue
            r2 = eval_rule(Instance(w2, h2, W2, H2, rot, "s"), pc, ic)
            int_out["cases"] += 1
            ok = (r2[1] == base[1] and abs(r2[2] - base[2]) <= 1e-9)
            if not ok:
                int_out["mismatch"] += 1
                if len(int_out["details"]) < 10:
                    int_out["details"].append({"k": k, "lam": lam, "base": [base[1], base[2]], "scaled": [r2[1], r2[2]]})
    out["integer_engine_scaling"] = int_out
    print("INTEGER ENGINE:", json.dumps(int_out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "data", "results", "ieee_scale_audit.json"), "w"), indent=1)
    print("saved ieee_scale_audit.json")


if __name__ == "__main__":
    main()
