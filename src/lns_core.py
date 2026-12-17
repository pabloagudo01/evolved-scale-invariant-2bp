"""ctypes wrapper for libbpp_lns: controlled LNS with interchangeable repair operators."""
from __future__ import annotations
import ctypes, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from bpp_core import compile_expr, Instance, validate_layout  # noqa: E402

LIB_PATH = os.environ.get("BPP_LNS_LIB", os.path.join(HERE, "libbpp_lns.dylib"))
lns = ctypes.CDLL(LIB_PATH)
I_P = ctypes.POINTER(ctypes.c_int)
D_P = ctypes.POINTER(ctypes.c_double)
lns.lns_solve.argtypes = [
    ctypes.c_int, I_P, I_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int, I_P, I_P, D_P,
    ctypes.c_int, I_P, I_P, D_P,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_double, ctypes.c_ulonglong,
    I_P, D_P, D_P, I_P, D_P, D_P,
    I_P, I_P,
]
lns.lns_solve.restype = ctypes.c_int

METHODS = {
    0: "LNS-Evolved",
    1: "LNS-Classical-BSSF|area",
    2: "LNS-Classical-BSSF|maxside",
    3: "LNS-Classical-CP|area",
    4: "LNS-Classical-BAF|area",
}


def solve_lns(inst: Instance, method: int, place=None, item=None, *,
              k_min=2, k_max=6, w_least=0.4, w_random=0.3, w_partial=0.3,
              partial_frac=0.5, noise=0.0, sa_t0=0.02, sa_t1=0.001,
              iter_limit=0, time_limit=0.5, seed=1, want_layout=True):
    n = inst.n
    w = inst.w; h = inst.h
    wp = w.ctypes.data_as(I_P); hp = h.ctypes.data_as(I_P)
    if method == 0:
        assert place is not None and item is not None
        po, pa, pc = compile_expr(place)
        io, ia, ic = compile_expr(item)
        po_a = np.asarray(po, dtype=np.int32); pa_a = np.asarray(pa, dtype=np.int32); pc_a = np.asarray(pc, dtype=np.float64)
        io_a = np.asarray(io, dtype=np.int32); ia_a = np.asarray(ia, dtype=np.int32); ic_a = np.asarray(ic, dtype=np.float64)
        args_expr = (len(po), po_a.ctypes.data_as(I_P), pa_a.ctypes.data_as(I_P), pc_a.ctypes.data_as(D_P),
                     len(io), io_a.ctypes.data_as(I_P), ia_a.ctypes.data_as(I_P), ic_a.ctypes.data_as(D_P))
    else:
        # Dummy constant expression (unused by classical repair)
        dummy_ops = np.asarray([1], dtype=np.int32); dummy_args = np.asarray([0], dtype=np.int32)
        dummy_c = np.asarray([0.0], dtype=np.float64)
        args_expr = (1, dummy_ops.ctypes.data_as(I_P), dummy_args.ctypes.data_as(I_P), dummy_c.ctypes.data_as(D_P),
                     1, dummy_ops.ctypes.data_as(I_P), dummy_args.ctypes.data_as(I_P), dummy_c.ctypes.data_as(D_P))
    ob = ctypes.c_int(0); omf = ctypes.c_double(0.0); olf = ctypes.c_double(0.0)
    oit = ctypes.c_int(0); osec = ctypes.c_double(0.0); ocpu = ctypes.c_double(0.0)
    layout = np.zeros(4 * n, dtype=np.int32); binof = np.zeros(n, dtype=np.int32)
    nb = lns.lns_solve(n, wp, hp, inst.W, inst.H, inst.rot, method, *args_expr,
                       int(k_min), int(k_max), float(w_least), float(w_random), float(w_partial), float(partial_frac),
                       float(noise), float(sa_t0), float(sa_t1), int(iter_limit), float(time_limit), int(seed),
                       ctypes.byref(ob), ctypes.byref(omf), ctypes.byref(olf), ctypes.byref(oit),
                       ctypes.byref(osec), ctypes.byref(ocpu),
                       layout.ctypes.data_as(I_P) if want_layout else None,
                       binof.ctypes.data_as(I_P) if want_layout else None)
    res = {"bins": int(ob.value), "min_fill": float(omf.value), "last_fill": float(olf.value),
           "iters": int(oit.value), "sec": float(osec.value), "cpu_sec": float(ocpu.value)}
    if want_layout:
        res["layout"] = layout.tolist(); res["binof"] = binof.tolist()
    return res
