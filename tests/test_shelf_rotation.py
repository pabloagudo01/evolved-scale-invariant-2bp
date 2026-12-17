"""Unit tests: rotation-aware shelf heuristics (libbpp_v2b) and validation."""
import json, os, sys
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
P2 = os.path.dirname(HERE)
ROOT = P2
for p in (os.path.join(ROOT, "src"),):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_rotated_shelf_required_orientation_valid():
    from bpp_core import Instance, validate_layout
    from v2b_core import eval_baseline_v2b
    # Items require rotation: 8x3 cannot fit in W=5 unless rotated to 3x8 (H=10).
    d = {"name": "rot_req", "W": 5, "H": 10, "rot": 1, "w": [8, 8, 4, 2], "h": [3, 3, 4, 3]}
    inst = Instance.from_dict(d)
    for alg in (1, 2, 3):
        for sid in range(2):
            f, nb, la, layout, binof = eval_baseline_v2b(inst, alg, sid)
            assert nb > 0
            ok, errs, ub = validate_layout(inst, layout, binof, nb)
            assert ok and ub == nb, (alg, sid, errs[:3])


def test_shelf_v2b_matches_v2_when_no_rotation_needed():
    from bpp_core import Instance, eval_baseline
    from v2b_core import eval_baseline_v2b
    rng = __import__("random").Random(7)
    for k in range(6):
        W = rng.randint(20, 60); H = rng.randint(20, 60); n = rng.randint(5, 15)
        w = [rng.randint(1, W) for _ in range(n)]
        h = [rng.randint(1, H) for _ in range(n)]
        inst = Instance(w, h, W, H, 0, f"norot_{k}")
        for alg in (1, 2, 3, 10, 14):
            for sid in range(6):
                r2 = eval_baseline(inst, alg, sid)
                rb = eval_baseline_v2b(inst, alg, sid)
                assert r2[1] == rb[1] and abs(r2[2] - rb[2]) < 1e-12, (k, alg, sid, r2, rb)


def test_shelf_rotated_largescale_sample_zero_invalid():
    from bpp_core import Instance, validate_layout
    from v2b_core import eval_baseline_v2b
    D = json.load(open(os.path.join(ROOT, "data", "canon_lns_large_rot1.json")))
    for d in D[:8]:
        inst = Instance.from_dict(d)
        for alg in (1, 2, 3):
            f, nb, la, layout, binof = eval_baseline_v2b(inst, alg, 0)
            assert nb > 0
            ok, errs, ub = validate_layout(inst, layout, binof, nb)
            assert ok and ub == nb, (d["name"], alg, errs[:2])
