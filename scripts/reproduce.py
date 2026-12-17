#!/usr/bin/env python3
"""Reproduce / verify the v1.0.0 release.

Default (fast, ~10 s):
  * verify SHA-256 manifest of data/
  * verify frozen config, official rule and engine source hashes
  * run pytest on tests/
  * run scripts/audit_numbers.py (0 discrepancies required)
  * deterministic smoke test: 6 synthetic dev instances, iteration-limited LNS
    (iter_limit=25, time_limit=0) for all 5 repair operators + greedy + rollout-3,
    every layout independently validated in Python

Options:
  --full-eval     re-run the complete canonical evaluation with the frozen config
                  into reproduced_results/ (wall-clock budgets 1 s small / 3 s large;
                  several hours on a contended laptop, ~40 min single core large)
  --suite NAME    with --full-eval, restrict to one suite (BENG-rot0, BENG-rot1,
                  CLASS-rot0, CLASS-rot1, lns2bp-rot0, lns2bp-rot1, LargeScale-R-rot1)
  --figures       regenerate paper/figures from data/results
  --skip-tests    skip pytest
"""
import argparse, hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
DATA = os.path.join(ROOT, "data")
RES = os.path.join(DATA, "results")
for p in (SRC,):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("BPP_LIB", os.path.join(SRC, "libbpp_v2b.dylib"))

SUITES = {
    "BENG-rot0": ("canon_beng_rot0.json", 1.0, 1),
    "BENG-rot1": ("canon_beng_rot1.json", 1.0, 1),
    "CLASS-rot0": ("canon_class_rot0.json", 1.0, 1),
    "CLASS-rot1": ("canon_class_rot1.json", 1.0, 1),
    "lns2bp-rot0": ("canon_lns2bp_rot0.json", 1.0, 1),
    "lns2bp-rot1": ("canon_lns2bp_rot1.json", 1.0, 1),
    "LargeScale-R-rot1": ("canon_lns_large_rot1.json", 3.0, 0),
}


def verify_hashes():
    man = json.load(open(os.path.join(DATA, "data_manifest.json")))
    bad = []
    for rel, sha in man.items():
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            bad.append((rel, "missing")); continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if h != sha:
            bad.append((rel, "hash"))
    print(f"[manifest] {len(man)} files verified, {len(bad)} problems")
    if bad:
        print(bad[:10]); sys.exit(1)
    cfg = json.load(open(os.path.join(DATA, "lns_config_frozen.json")))
    sha = cfg.pop("config_sha256")
    got = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert got == sha, "frozen config hash mismatch"
    srcsha = hashlib.sha256(open(os.path.join(SRC, "bpp_lns_engine.cpp"), "rb").read()).hexdigest()
    assert srcsha == cfg["engine_source_sha256"], "engine source hash mismatch"
    rule = json.load(open(os.path.join(RES, "official_rule_frozen.json")))["champion"]
    rsha = rule.pop("rule_sha256")
    gotr = hashlib.sha256(json.dumps(rule, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert gotr == rsha, "official rule hash mismatch"
    print(f"[hashes] config {sha[:16]}... engine {srcsha[:16]}... rule {rsha[:16]}... OK")
    return cfg, rule


def smoke(cfg, rule):
    from bpp_core import Instance, compile_expr, eval_rule, validate_layout
    from bbp_v3 import eval_rollout
    from lns_core import solve_lns, METHODS
    D = json.load(open(os.path.join(DATA, "dev.json")))[:6]
    pc, ic = compile_expr(rule["place"]), compile_expr(rule["item"])
    total = {"valid": 0, "invalid": 0, "lns_iters": 0}
    t0 = time.time()
    for idx, d in enumerate(D):
        inst = Instance.from_dict(d)
        f, nb, la, layout, binof = eval_rule(inst, pc, ic, want_layout=True)
        ok, errs, ub = validate_layout(inst, layout, binof, nb)
        total["valid" if ok and ub == nb else "invalid"] += 1
        f3, nb3, la3, lay3, bo3 = eval_rollout(inst, pc, ic, 3, True)
        ok3, errs3, ub3 = validate_layout(inst, lay3, bo3, nb3)
        total["valid" if ok3 and ub3 == nb3 else "invalid"] += 1
        des = cfg["destruction_shared"]; acc = cfg["acceptance_shared"]
        for m in range(5):
            r = solve_lns(inst, m, rule["place"], rule["item"], seed=int(cfg["base_seed"]) + idx,
                          iter_limit=25, time_limit=0.0, k_min=des["k_min"], k_max=des["k_max"],
                          w_least=des["strategies"]["least_filled"],
                          w_random=des["strategies"]["random_bins"],
                          w_partial=des["strategies"]["partial_small_items"],
                          partial_frac=des["partial_frac"], noise=cfg["evolved_perturbation_noise"],
                          sa_t0=acc["sa_t0"], sa_t1=acc["sa_t1"], want_layout=True)
            okm, errsm, ubm = validate_layout(inst, r["layout"], r["binof"], r["bins"])
            total["valid" if okm and ubm == r["bins"] else "invalid"] += 1
            assert r["iters"] == 25, (m, r["iters"])
            total["lns_iters"] += r["iters"]
    print(f"[smoke] 6 dev instances x 7 methods -> {total['valid']} valid layouts, "
          f"{total['invalid']} invalid, {total['lns_iters']} LNS iterations in {time.time()-t0:.2f}s")
    assert total["invalid"] == 0


def full_eval(which):
    outp = os.path.join(ROOT, "reproduced_results")
    os.makedirs(outp, exist_ok=True)
    logp = os.path.join(ROOT, "reproduced_results_logs")
    os.makedirs(logp, exist_ok=True)
    for tag, (ds, tl, rollout) in SUITES.items():
        if which and tag != which:
            continue
        out = os.path.join(outp, f"canon_{tag.lower().replace('-', '_')}_lns.json")
        ckpt = out + "l"
        cmd = [sys.executable, os.path.join(HERE, "eval_canonical_lns.py"),
               "--dataset", os.path.join(DATA, ds), "--suite", tag,
               "--time-limit", str(tl), "--methods", "0,1,2,3,4",
               "--rollout", str(rollout), "--workers", "3",
               "--out", out, "--checkpoint", ckpt]
        print("[full-eval]", " ".join(cmd), flush=True)
        with open(os.path.join(logp, tag + ".log"), "w") as lf:
            subprocess.run(cmd, check=True, stdout=lf, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-eval", action="store_true")
    ap.add_argument("--suite", default=None)
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    cfg, rule = verify_hashes()
    if a.full_eval:
        full_eval(a.suite)
        return
    if not a.skip_tests:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", os.path.join(ROOT, "tests")])
        if r.returncode != 0:
            sys.exit(r.returncode)
    smoke(cfg, rule)
    r = subprocess.run([sys.executable, os.path.join(HERE, "audit_numbers.py")])
    if r.returncode != 0:
        sys.exit(r.returncode)
    if a.figures:
        subprocess.run([sys.executable, os.path.join(HERE, "make_figures.py")], check=True)
    print("[reproduce] verification complete")


if __name__ == "__main__":
    main()
