"""ctypes wrapper for v3 rollout/beam engine (libbpp_v3.dylib)."""
import ctypes, os, numpy as np
from bpp_core import Instance, compile_expr, _arr_i, _arr_d, I_P, D_P, validate_layout
HERE = os.path.dirname(os.path.abspath(__file__))
lib3 = ctypes.CDLL(os.environ.get("BPP_LIB_V3", os.path.join(HERE, "libbpp_v3.dylib")))
_COMMON = [ctypes.c_int, I_P, I_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
           ctypes.c_int, I_P, I_P, D_P, ctypes.c_int, I_P, I_P, D_P]
lib3.eval_rule_rollout.argtypes = _COMMON + [ctypes.c_int, I_P, D_P, I_P, I_P]
lib3.eval_rule_rollout.restype = ctypes.c_double
lib3.eval_rule_beam.argtypes = _COMMON + [ctypes.c_int, ctypes.c_int, I_P, D_P, I_P, I_P]
lib3.eval_rule_beam.restype = ctypes.c_double


def _prep(inst, place, item):
    po, pa, pc = place; io, ia, ic = item
    return (_arr_i(po), _arr_i(pa), _arr_d(pc), _arr_i(io), _arr_i(ia), _arr_d(ic))


def eval_rollout(inst, place, item, topk=2, want_layout=True):
    po, pa, pc, io, ia, ic = _prep(inst, place, item)
    ob = ctypes.c_int(0); ola = ctypes.c_double(0.0)
    layout = np.zeros(4 * inst.n, dtype=np.int32); binof = np.zeros(inst.n, dtype=np.int32)
    w = inst.w; h = inst.h
    f = lib3.eval_rule_rollout(inst.n, w.ctypes.data_as(I_P), h.ctypes.data_as(I_P), inst.W, inst.H, inst.rot,
                               len(po), po.ctypes.data_as(I_P), pa.ctypes.data_as(I_P), pc.ctypes.data_as(D_P),
                               len(io), io.ctypes.data_as(I_P), ia.ctypes.data_as(I_P), ic.ctypes.data_as(D_P),
                               int(topk), ctypes.byref(ob), ctypes.byref(ola),
                               layout.ctypes.data_as(I_P), binof.ctypes.data_as(I_P))
    if want_layout:
        return float(f), int(ob.value), float(ola.value), layout.tolist(), binof.tolist()
    return float(f), int(ob.value), float(ola.value)


def eval_beam(inst, place, item, beam=2, topk=2, want_layout=True):
    po, pa, pc, io, ia, ic = _prep(inst, place, item)
    ob = ctypes.c_int(0); ola = ctypes.c_double(0.0)
    layout = np.zeros(4 * inst.n, dtype=np.int32); binof = np.zeros(inst.n, dtype=np.int32)
    w = inst.w; h = inst.h
    f = lib3.eval_rule_beam(inst.n, w.ctypes.data_as(I_P), h.ctypes.data_as(I_P), inst.W, inst.H, inst.rot,
                            len(po), po.ctypes.data_as(I_P), pa.ctypes.data_as(I_P), pc.ctypes.data_as(D_P),
                            len(io), io.ctypes.data_as(I_P), ia.ctypes.data_as(I_P), ic.ctypes.data_as(D_P),
                            int(beam), int(topk), ctypes.byref(ob), ctypes.byref(ola),
                            layout.ctypes.data_as(I_P), binof.ctypes.data_as(I_P))
    if want_layout:
        return float(f), int(ob.value), float(ola.value), layout.tolist(), binof.tolist()
    return float(f), int(ob.value), float(ola.value)
