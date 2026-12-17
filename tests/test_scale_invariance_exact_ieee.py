"""Unit tests: exact vs IEEE-754 scale invariance of frozen 2BP rule."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
P2 = os.path.dirname(HERE); ROOT = P2
for p in (os.path.join(ROOT, "src"),):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_exact_power_of_two_scaling_emulator():
    from ieee_scale_audit import run_rule_py
    D = json.load(open(os.path.join(ROOT, "data", "dev.json")))
    # Power-of-two scaling is exact in binary64 (no mantissa rounding) and resolves ties identically.
    tested = 0
    champ = json.load(open(os.path.join(ROOT, "data", "results", "official_rule_frozen.json")))["champion"]
    for d in D[:8]:
        base = run_rule_py([float(x) for x in d["w"]], [float(x) for x in d["h"]],
                           float(d["W"]), float(d["H"]), d["rot"], champ["place"], champ["item"])
        for lam in (0.5, 2.0, 8.0, 0.125):
            r = run_rule_py([float(x) * lam for x in d["w"]], [float(x) * lam for x in d["h"]],
                            float(d["W"]) * lam, float(d["H"]) * lam, d["rot"], champ["place"], champ["item"])
            assert r["bins"] == base["bins"]
            assert abs(r["avg_last"] - base["avg_last"]) < 1e-9
        tested += 1
    assert tested >= 4


def test_integer_engine_scaling_invariance():
    from bpp_core import Instance, compile_expr, eval_rule
    champ = json.load(open(os.path.join(ROOT, "data", "results", "official_rule_frozen.json")))["champion"]
    pc, ic = compile_expr(champ["place"]), compile_expr(champ["item"])
    for w, h, W, H in [([30, 50, 40], [20, 10, 40], 100, 100), ([6, 5, 4, 3], [6, 5, 4, 4], 10, 10)]:
        base = eval_rule(Instance(w, h, W, H, 0, "b"), pc, ic)
        for lam in (2, 3, 7, 101):
            r = eval_rule(Instance([x * lam for x in w], [x * lam for x in h], W * lam, H * lam, 0, "s"), pc, ic)
            assert r[1] == base[1] and abs(r[2] - base[2]) < 1e-9, (lam, base, r)


def test_python_emulator_matches_cpp_engine():
    from bpp_core import Instance, compile_expr, eval_rule
    from ieee_scale_audit import run_rule_py
    champ = json.load(open(os.path.join(ROOT, "data", "results", "official_rule_frozen.json")))["champion"]
    pc, ic = compile_expr(champ["place"]), compile_expr(champ["item"])
    D = json.load(open(os.path.join(ROOT, "data", "dev.json")))
    for d in D[:4]:
        inst = Instance.from_dict(d)
        f, nb, la = eval_rule(inst, pc, ic)
        r = run_rule_py([float(x) for x in d["w"]], [float(x) for x in d["h"]],
                        float(d["W"]), float(d["H"]), d["rot"], champ["place"], champ["item"])
        assert r["bins"] == nb and abs(r["avg_last"] - la) < 1e-9

