"""Unit tests: independent Python layout validator rejects every violation class."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
P2 = os.path.dirname(HERE); ROOT = P2
sys.path.insert(0, os.path.join(ROOT, "src"))


def _base():
    from bpp_core import Instance
    inst = Instance([5, 5, 4], [5, 5, 4], 10, 10, 0, "v")
    layout = [0, 0, 5, 5, 5, 0, 5, 5, 0, 5, 4, 4]
    binof = [0, 0, 0]
    return inst, layout, binof


def test_validator_accepts_valid_layout():
    from bpp_core import validate_layout
    inst, layout, binof = _base()
    ok, errs, ub = validate_layout(inst, layout, binof, 1)
    assert ok and ub == 1 and not errs


def test_validator_rejects_overlap():
    from bpp_core import validate_layout
    inst, layout, binof = _base()
    layout[4:8] = [1, 0, 5, 5]  # overlaps item 0
    ok, errs, _ = validate_layout(inst, layout, binof, 1)
    assert not ok and any("overlap" in e for e in errs)


def test_validator_rejects_overflow():
    from bpp_core import validate_layout
    inst, layout, binof = _base()
    layout[8:12] = [7, 0, 4, 4]  # x+w = 11 > 10
    ok, errs, _ = validate_layout(inst, layout, binof, 1)
    assert not ok and any("bounds" in e for e in errs)


def test_validator_rejects_wrong_orientation_when_rot0():
    from bpp_core import validate_layout
    # swap item 2 dims in a rot=0 instance -> must reject
    from bpp_core import Instance
    inst2 = Instance([5, 5, 3], [5, 5, 4], 10, 10, 0, "v2")
    layout2 = [0, 0, 5, 5, 5, 0, 5, 5, 0, 5, 4, 3]
    binof = [0, 0, 0]
    ok, errs, _ = validate_layout(inst2, layout2, binof, 1)
    assert not ok and any("orientation" in e for e in errs)


def test_validator_rejects_claimed_bin_mismatch():
    from bpp_core import validate_layout
    inst, layout, binof = _base()
    ok, errs, ub = validate_layout(inst, layout, binof, 2)
    assert not ok and ub == 1 and any("claimed" in e for e in errs)
