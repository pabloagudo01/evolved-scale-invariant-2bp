"""Pytest suite: engine correctness, baseline validity, orientation rules, scale invariance."""
import json, os, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from bpp_core import (Instance, compile_expr, eval_rule, eval_baseline, validate_layout,
                      expr_to_str, NF, FEATURE_NAMES)


def load_sample(k=12):
    D = json.load(open(os.path.join(ROOT, "data", "train.json")))
    return [Instance.from_dict(d) for d in D[:k]]


def test_compile_roundtrip():
    e = ["add", ["neg", ["f", 1]], ["min", ["c", 0.3], ["f", 10]]]
    ops, args, consts = compile_expr(e)
    assert ops[-1] == 2 and len(ops) == 6
    assert "item_area" in expr_to_str(["f", 1]) or "ia" in expr_to_str(["f", 1])
    assert len(FEATURES_OK()) == NF


def FEATURES_OK():
    return FEATURE_NAMES


def test_trivial_instance_exact_bins():
    # four 50x50 squares in a 100x100 bin -> exactly 1 bin
    inst = Instance([50, 50, 50, 50], [50, 50, 50, 50], 100, 100, rot=0, name="four")
    place = compile_expr(["f", 10]); item = compile_expr(["neg", ["f", 1]])
    f, nb, la, layout, binof = eval_rule(inst, place, item, want_layout=True)
    ok, errs, ub = validate_layout(inst, layout, binof, nb)
    assert ok and nb == 1 and ub == 1


def test_orientation_forced_when_no_rotation():
    # (80x60) and (30x80): without rotation they cannot coexist in 100x100
    # (side-by-side 110>100; stacked 140>100). With rotation, (60x80)+(30x80) fit side by side.
    w, h = [80, 30], [60, 80]
    inst0 = Instance(w, h, 100, 100, rot=0)
    inst1 = Instance(w, h, 100, 100, rot=1)
    place = compile_expr(["f", 10]); item = compile_expr(["neg", ["f", 1]])
    assert eval_rule(inst0, place, item)[1] == 2
    f, nb, la = eval_rule(inst1, place, item)
    ok, errs, ub = validate_layout(inst1, *eval_rule(inst1, place, item, want_layout=True)[3:5], nb)
    assert ok and nb == 1


def test_all_baselines_valid_on_sample():
    insts = load_sample(14)
    for inst in insts:
        for alg in [1, 2, 3, 4, 5, 10, 11, 12, 13, 14]:
            for sort in [0, 2, 4]:
                f, nb, la, layout, binof = eval_baseline(inst, alg, sort, want_layout=True)
                ok, errs, ub = validate_layout(inst, layout, binof, nb)
                assert ok, f"{inst.name} alg={alg} sort={sort}: {errs[:2]}"
                assert ub == nb


def test_seed_rules_valid_and_layout_consistent():
    from expr_utils import SEED_PLACE, SEED_ITEM
    insts = load_sample(8)
    for p, it in zip(SEED_PLACE[:12], SEED_ITEM[:12]):
        pc, ic = compile_expr(p), compile_expr(it)
        for inst in insts:
            f, nb, la = eval_rule(inst, pc, ic)
            f2, nb2, la2, layout, binof = eval_rule(inst, pc, ic, want_layout=True)
            assert nb == nb2 and abs(la - la2) < 1e-9
            ok, errs, ub = validate_layout(inst, layout, binof, nb)
            assert ok and ub == nb, errs[:2]


def test_scale_invariance_discrete():
    # multiply all lengths by 1, 2, 10, 1000 -> identical bin counts and last-bin area fractions
    insts = load_sample(5)
    place = compile_expr(["add", ["f", 10], ["mul", ["c", 0.3], ["neg", ["f", 32]]]])
    item = compile_expr(["add", ["neg", ["f", 31]], ["min", ["c", 0.328], ["f", 10]]])
    for inst in insts:
        base = eval_rule(inst, place, item)
        for lam in [2, 10, 1000]:
            inst2 = Instance(inst.w * lam, inst.h * lam, inst.W * lam, inst.H * lam, inst.rot, name="scaled")
            r = eval_rule(inst2, place, item)
            assert r[1] == base[1]
            assert abs(r[2] - base[2]) < 1e-9
            _, nb, la, layout, binof = eval_rule(inst2, place, item, want_layout=True)
            ok, errs, ub = validate_layout(inst2, layout, binof, nb)
            assert ok and ub == nb


def test_invalid_layout_detector():
    inst = Instance([50, 50], [50, 50], 100, 100, rot=0)
    # overlapping two 50x50 at same position
    layout = [0, 0, 50, 50, 0, 0, 50, 50]; binof = [0, 0]
    ok, errs, ub = validate_layout(inst, layout, binof, 1)
    assert not ok and any("overlap" in e for e in errs)
    # out of bounds
    layout = [60, 60, 50, 50, 0, 0, 50, 50]
    ok, errs, ub = validate_layout(inst, layout, binof, 2)
    assert not ok and any("bounds" in e for e in errs)
    # wrong orientation when rot=0
    inst_r = Instance([80], [20], 100, 100, rot=0)
    ok, errs, ub = validate_layout(inst_r, [0, 0, 20, 80], [0], 1)
    assert not ok and any("orientation" in e for e in errs)
