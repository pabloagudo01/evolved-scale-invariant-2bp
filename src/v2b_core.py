"""Direct ctypes access to phase2 rotation-aware shelf engine libbpp_v2b.dylib."""
from __future__ import annotations
import ctypes, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.environ.get("BPP_LIB_V2B", os.path.join(HERE, "libbpp_v2b.dylib"))
lib = ctypes.CDLL(LIB_PATH)
I_P = ctypes.POINTER(ctypes.c_int)
D_P = ctypes.POINTER(ctypes.c_double)
lib.eval_baseline_layout.argtypes = [ctypes.c_int, I_P, I_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, I_P,
                                     I_P, D_P, I_P, I_P]
lib.eval_baseline_layout.restype = ctypes.c_int
lib.eval_rule_layout.argtypes = [ctypes.c_int, I_P, I_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, I_P, I_P, D_P, ctypes.c_int, I_P, I_P, D_P,
                                 I_P, D_P, I_P, I_P]
lib.eval_rule_layout.restype = ctypes.c_int


def eval_baseline_v2b(inst, alg, sort_id=0):
    w = np.asarray(inst.w, dtype=np.int32); h = np.asarray(inst.h, dtype=np.int32)
    ob = ctypes.c_int(0); ola = ctypes.c_double(0.0)
    layout = np.zeros(4 * inst.n, dtype=np.int32); binof = np.zeros(inst.n, dtype=np.int32)
    lib.eval_baseline_layout(inst.n, w.ctypes.data_as(I_P), h.ctypes.data_as(I_P),
                             int(inst.W), int(inst.H), int(inst.rot), int(alg), int(sort_id), None,
                             ctypes.byref(ob), ctypes.byref(ola),
                             layout.ctypes.data_as(I_P), binof.ctypes.data_as(I_P))
    return float(ob.value + 0.01 * ola.value), int(ob.value), float(ola.value), layout.tolist(), binof.tolist()
