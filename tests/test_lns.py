"""Unit tests: libbpp_lns engine, interchangeable repairs, budgets, determinism, validation."""
import json, os, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
P2 = os.path.dirname(HERE)
ROOT = P2
for p in (os.path.join(ROOT, "src"),):
    if p not in sys.path:
        sys.path.insert(0, p)

CHAMP = json.load(open(os.path.join(ROOT, "data", "results", "official_rule_frozen.json")))["champion"]


def _inst(rot=0):
    from bpp_core import Instance
    if rot:
        return Instance([8, 8, 4, 4, 2, 2], [3, 3, 4, 4, 3, 3], 6, 8, 1, "tr")
    return Instance([6, 5, 4, 3, 3, 2, 2], [6, 5, 4, 4, 3, 3, 2], 10, 10, 0, "t")


@pytest.mark.parametrize("method", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("rot", [0, 1])
def test_lns_methods_valid_layouts(method, rot):
    from lns_core import solve_lns
    from bpp_core import validate_layout
    inst = _inst(rot)
    r = solve_lns(inst, method, CHAMP["place"], CHAMP["item"], iter_limit=40, time_limit=0,
                  seed=11, k_min=2, k_max=4, want_layout=True)
    assert r["bins"] >= 1
    assert r["iters"] == 40
    ok, errs, ub = validate_layout(inst, r["layout"], r["binof"], r["bins"])
    assert ok and ub == r["bins"], errs[:3]


def test_lns_deterministic_same_seed():
    from lns_core import solve_lns
    inst = _inst(1)
    r1 = solve_lns(inst, 0, CHAMP["place"], CHAMP["item"], iter_limit=80, seed=123,
                   k_min=2, k_max=4, want_layout=True)
    r2 = solve_lns(inst, 0, CHAMP["place"], CHAMP["item"], iter_limit=80, seed=123,
                   k_min=2, k_max=4, want_layout=True)
    assert r1["bins"] == r2["bins"]
    assert r1["min_fill"] == r2["min_fill"]
    assert r1["layout"] == r2["layout"]
    assert r1["binof"] == r2["binof"]


def test_lns_time_budget_terminates():
    from lns_core import solve_lns
    inst = _inst(0)
    r = solve_lns(inst, 1, None, None, iter_limit=0, time_limit=0.08, seed=1, want_layout=False)
    assert r["iters"] >= 1
    assert r["sec"] < 1.0


def test_lns_shared_destruction_seed_budget():
    from lns_core import solve_lns
    from bpp_core import validate_layout
    inst = _inst(0)
    # Same seed and budget, both operators must be valid and respect iteration budget exactly
    for m in (0, 1, 3):
        r = solve_lns(inst, m, CHAMP["place"], CHAMP["item"], iter_limit=25, seed=99,
                      k_min=2, k_max=4, want_layout=True)
        ok, errs, ub = validate_layout(inst, r["layout"], r["binof"], r["bins"])
        assert ok and ub == r["bins"]
        assert r["iters"] == 25
