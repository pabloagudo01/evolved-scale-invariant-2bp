"""Release-data integrity tests: corrected Greedy timing audit and complementary LargeScale-R runs."""
import hashlib, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P2 = os.path.dirname(HERE)
_CAND = [os.path.join(P2, "data", "results"), os.path.join(P2, "results")]
RES = next(p for p in _CAND if os.path.isdir(p))


def test_greedy_engine_audit_identical_and_valid():
    A = json.load(open(os.path.join(RES, "greedy_engine_audit.json")))
    assert A["totals"]["n_instances"] == 2296
    assert A["totals"]["bin_mismatches"] == 0
    assert A["totals"]["all_bins_identical"] is True
    assert A["totals"]["invalid"] == 0
    ls = A["suites"]["LargeScale-R-rot1"]
    assert ls["old_bins"] == 12094 and ls["new_bins"] == 12094
    assert ls["new_iters_total"] == 0 and ls["new_invalid"] == 0
    assert ls["new_max_engine_wall_sec"] < 25.0
    assert A["budget_formula"]["chosen_budget_s"] == 43.0
    files = {
        "BENG-rot0": "canon_beng_rot0_greedy_lns.json",
        "BENG-rot1": "canon_beng_rot1_greedy_lns.json",
        "CLASS-rot0": "canon_class_rot0_greedy_lns.json",
        "CLASS-rot1": "canon_class_rot1_greedy_lns.json",
        "lns2bp-rot0": "canon_lns2bp_rot0_greedy_lns.json",
        "lns2bp-rot1": "canon_lns2bp_rot1_greedy_lns.json",
        "LargeScale-R-rot1": "canon_lns_large_rot1_greedy_lns.json",
    }
    for tag, rec in A["suites"].items():
        D = json.load(open(os.path.join(RES, files[tag])))
        assert D["summary"]["greedy_bins"] == rec["new_bins"]
        assert D["summary"]["greedy_invalid"] == 0
        assert all(r["greedy"]["valid"] is True and r["greedy"]["iters"] == 0 for r in D["instances"])


def test_large_clean_stats_and_validity():
    S = json.load(open(os.path.join(RES, "large_clean_stats.json")))
    P = S["protocols"]
    assert set(P) == {"large_clean_t43", "large_clean_iter500"}
    for key, prefix, mode in (("large_clean_t43", "large_clean_t43", "time"),
                              ("large_clean_iter500", "large_clean_iter500", "iter")):
        rec = P[key]
        assert rec["mode"] == mode and rec["n_instances"] == 200
        assert rec["validation"]["layouts_validated"] == 600 and rec["validation"]["invalid"] == 0
        for m in (0, 1, 2):
            D = json.load(open(os.path.join(RES, f"{prefix}_m{m}.json")))
            assert len(D["instances"]) == 200
            nm = D["method_names"][0]
            assert all(r["lns"][nm]["valid"] is True for r in D["instances"])
            tm = rec["timing"][nm]
            assert tm["invalid"] == 0
            assert tm["zero_iter_instances"] == 0
            if mode == "iter":
                assert tm["iters_total"] == 500 * 200
                assert tm["lt10_iter_instances"] == 0
            else:
                assert tm["iters_total"] > 0
        for nm in ("LNS-Classical-BSSF|area", "LNS-Classical-BSSF|maxside"):
            st = rec["stats_vs_lns_evolved"][nm]
            assert st["wins"] + st["ties"] + st["losses"] == 200
            assert 0.0 <= st["p_holm"] <= 1.0
            assert -1.0 <= st["cliffs_delta"] <= 1.0
        if mode == "time":
            assert abs(rec["nominal_wall_sec_total"] - 8600.0) < 1e-9
            assert abs(rec["engine_wall_over_nominal_pct"]) < 2.0
    # LNS-Evolved total at both clean protocols must be <= corrected greedy total 12094
    assert P["large_clean_t43"]["totals"]["LNS-Evolved"] <= 12094
    assert P["large_clean_iter500"]["totals"]["LNS-Evolved"] <= 12094
