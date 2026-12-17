"""2D Orthogonal Bin Packing: ctypes wrapper, expression compiler and validator."""
from __future__ import annotations
import ctypes, math, os, hashlib, json
from typing import Sequence
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.environ.get("BPP_LIB", os.path.join(HERE, "libbpp.dylib"))
lib = ctypes.CDLL(LIB_PATH)

I_P = ctypes.POINTER(ctypes.c_int)
D_P = ctypes.POINTER(ctypes.c_double)

lib.eval_rule.argtypes = [ctypes.c_int, I_P, I_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, I_P, I_P, D_P, ctypes.c_int, I_P, I_P, D_P,
                          I_P, D_P]
lib.eval_rule.restype = ctypes.c_double
lib.eval_rule_layout.argtypes = [ctypes.c_int, I_P, I_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, I_P, I_P, D_P, ctypes.c_int, I_P, I_P, D_P,
                                 I_P, D_P, I_P, I_P]
lib.eval_rule_layout.restype = ctypes.c_int
lib.eval_baseline.argtypes = [ctypes.c_int, I_P, I_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, I_P, D_P]
lib.eval_baseline.restype = ctypes.c_double
lib.eval_baseline_layout.argtypes = [ctypes.c_int, I_P, I_P, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, I_P,
                                     I_P, D_P, I_P, I_P]
lib.eval_baseline_layout.restype = ctypes.c_int

NF = 40
FEATURE_NAMES = [
    "one", "ia", "imax", "imin", "iasp", "fw", "fh", "fa", "lw", "lh",
    "bssf", "blsf", "afit", "y", "x", "top", "right", "fill_before",
    "fill_after", "rel_w", "rel_h", "wall", "free_asp", "area_ratio",
    "bin_rem_after", "frac_big_area", "frac_big_max", "rem_area", "slack",
    "rank_area", "rank_max", "item_perim",
    "contact", "touch_edges", "fit_right_after", "fit_top_after", "fit_union_after",
    "right_area", "top_area", "close_ratio",
]

OPS = {"f": 0, "c": 1, "add": 2, "sub": 3, "mul": 4, "div": 5, "min": 6,
       "max": 7, "neg": 8, "abs": 9, "sq": 10, "sqrt": 11, "inv": 12,
       "tanh": 13, "clamp01": 14}
UNARY = {"neg", "abs", "sq", "sqrt", "inv", "tanh", "clamp01"}
BINARY = {"add", "sub", "mul", "div", "min", "max"}


def compile_expr(expr) -> tuple[list[int], list[int], list[float]]:
    """Compile nested-list AST into postfix ops/args/consts."""
    ops: list[int] = []
    args: list[int] = []
    consts: list[float] = []
    cmap: dict[float, int] = {}

    def walk(e):
        tag = e[0]
        if tag == "f":
            idx = int(e[1])
            if not (0 <= idx < NF):
                raise ValueError(f"feature idx {idx}")
            ops.append(0); args.append(idx)
        elif tag == "c":
            val = float(e[1])
            if not math.isfinite(val):
                val = 0.0
            val = round(val, 8)
            if val not in cmap:
                cmap[val] = len(consts); consts.append(val)
            ops.append(1); args.append(cmap[val])
        elif tag in UNARY:
            walk(e[1])
            ops.append(OPS[tag]); args.append(0)
        elif tag in BINARY:
            walk(e[1]); walk(e[2])
            ops.append(OPS[tag]); args.append(0)
        else:
            raise ValueError(f"unknown tag {tag}")

    walk(expr)
    if len(ops) > 250:
        raise ValueError("expression too long")
    return ops, args, consts


def expr_to_str(e) -> str:
    tag = e[0]
    if tag == "f":
        return FEATURE_NAMES[int(e[1])]
    if tag == "c":
        return f"{float(e[1]):.4g}"
    if tag in UNARY:
        inner = expr_to_str(e[1])
        return {"neg": f"(-{inner})", "abs": f"|{inner}|", "sq": f"({inner})^2",
                "sqrt": f"sqrt|{inner}|", "inv": f"(1/{inner})", "tanh": f"tanh({inner})",
                "clamp01": f"clip01({inner})"}[tag]
    a, b = expr_to_str(e[1]), expr_to_str(e[2])
    sym = {"add": "+", "sub": "-", "mul": "*", "div": "/", "min": "min", "max": "max"}[tag]
    if tag in ("min", "max"):
        return f"{sym}({a},{b})"
    return f"({a} {sym} {b})"


def _arr_i(a): return np.asarray(a, dtype=np.int32)
def _arr_d(a): return np.asarray(a, dtype=np.float64)


class Instance:
    __slots__ = ("w", "h", "W", "H", "rot", "n", "name")

    def __init__(self, w, h, W=100, H=100, rot=0, name=""):
        self.w = _arr_i(w); self.h = _arr_i(h)
        self.W = int(W); self.H = int(H); self.rot = int(rot); self.n = len(w); self.name = name
        assert len(w) == len(h)
        if self.rot:
            assert all(((1 <= int(a) <= self.W and 1 <= int(b) <= self.H) or
                        (1 <= int(b) <= self.W and 1 <= int(a) <= self.H))
                       for a, b in zip(self.w, self.h)), "item does not fit in either orientation"
        else:
            assert all(1 <= int(x) <= self.W for x in self.w)
            assert all(1 <= int(x) <= self.H for x in self.h)

    def as_dict(self):
        return {"name": self.name, "W": self.W, "H": self.H, "rot": self.rot,
                "w": self.w.tolist(), "h": self.h.tolist()}

    @staticmethod
    def from_dict(d):
        return Instance(d["w"], d["h"], d.get("W", 100), d.get("H", 100), d.get("rot", 0), d.get("name", ""))


def eval_rule(inst: Instance, place, item, want_layout=False):
    """place, item are compiled tuples (ops,args,consts)."""
    po, pa, pc = place; io, ia, ic = item
    po_a = _arr_i(po); pa_a = _arr_i(pa); pc_a = _arr_d(pc)
    io_a = _arr_i(io); ia_a = _arr_i(ia); ic_a = _arr_d(ic)
    ob = ctypes.c_int(0); ola = ctypes.c_double(0.0)
    w = inst.w; h = inst.h
    w_p = w.ctypes.data_as(I_P); h_p = h.ctypes.data_as(I_P)
    if not want_layout:
        f = lib.eval_rule(inst.n, w_p, h_p, inst.W, inst.H, inst.rot,
                          len(po), po_a.ctypes.data_as(I_P), pa_a.ctypes.data_as(I_P), pc_a.ctypes.data_as(D_P),
                          len(io), io_a.ctypes.data_as(I_P), ia_a.ctypes.data_as(I_P), ic_a.ctypes.data_as(D_P),
                          ctypes.byref(ob), ctypes.byref(ola))
        return float(f), int(ob.value), float(ola.value)
    layout = np.zeros(4 * inst.n, dtype=np.int32)
    binof = np.zeros(inst.n, dtype=np.int32)
    nb = lib.eval_rule_layout(inst.n, w_p, h_p, inst.W, inst.H, inst.rot,
                              len(po), po_a.ctypes.data_as(I_P), pa_a.ctypes.data_as(I_P), pc_a.ctypes.data_as(D_P),
                              len(io), io_a.ctypes.data_as(I_P), ia_a.ctypes.data_as(I_P), ic_a.ctypes.data_as(D_P),
                              ctypes.byref(ob), ctypes.byref(ola),
                              layout.ctypes.data_as(I_P), binof.ctypes.data_as(I_P))
    return float(ob.value + 0.01 * ola.value), int(ob.value), float(ola.value), layout.tolist(), binof.tolist()


def eval_baseline(inst: Instance, alg: int, sort_id: int = 0, order=None, want_layout=False):
    w = inst.w; h = inst.h
    w_p = w.ctypes.data_as(I_P); h_p = h.ctypes.data_as(I_P)
    ob = ctypes.c_int(0); ola = ctypes.c_double(0.0)
    if not want_layout:
        f = lib.eval_baseline(inst.n, w_p, h_p, inst.W, inst.H, inst.rot, alg, sort_id,
                              ctypes.byref(ob), ctypes.byref(ola))
        return float(f), int(ob.value), float(ola.value)
    layout = np.zeros(4 * inst.n, dtype=np.int32)
    binof = np.zeros(inst.n, dtype=np.int32)
    if order is not None:
        oarr = _arr_i(order)
        op = oarr.ctypes.data_as(I_P)
    else:
        op = None
    nb = lib.eval_baseline_layout(inst.n, w_p, h_p, inst.W, inst.H, inst.rot, alg, sort_id,
                                  op, ctypes.byref(ob), ctypes.byref(ola),
                                  layout.ctypes.data_as(I_P), binof.ctypes.data_as(I_P))
    return float(ob.value + 0.01 * ola.value), int(ob.value), float(ola.value), layout.tolist(), binof.tolist()


def validate_layout(inst: Instance, layout: Sequence[int], binof: Sequence[int], claimed_bins: int | None = None):
    """Independent Python validator. Returns (ok, errors, bins_used). Never modifies layout."""
    errs = []
    n = inst.n
    if len(layout) != 4 * n or len(binof) != n:
        return False, ["layout/binof length mismatch"], -1
    W, H, rot = inst.W, inst.H, inst.rot
    w = inst.w.tolist(); h = inst.h.tolist()
    bins_rects: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for i in range(n):
        x, y, ow, oh = map(int, layout[4*i:4*i+4])
        b = int(binof[i])
        if b < 0:
            errs.append(f"item {i}: negative bin {b}"); continue
        ori_ok = (ow == w[i] and oh == h[i]) or (bool(rot) and ow == h[i] and oh == w[i])
        if not ori_ok:
            errs.append(f"item {i}: orientation/size mismatch ({ow},{oh}) vs ({w[i]},{h[i]}), rot={rot}")
        if x < 0 or y < 0 or x + ow > W or y + oh > H:
            errs.append(f"item {i}: out of bin bounds ({x},{y},{ow},{oh}) in {W}x{H}")
        bins_rects.setdefault(b, []).append((i, x, y, ow, oh))
    used_bins = len(bins_rects)
    if claimed_bins is not None and claimed_bins != used_bins:
        errs.append(f"claimed bins {claimed_bins} != used bins {used_bins}")
    for b, rects in bins_rects.items():
        # sweep-line overlap check O(k log k) for large instances
        rects_sorted = sorted(rects, key=lambda r: r[1])
        active = []
        for r in rects_sorted:
            i, x, y, ow, oh = r
            active = [a for a in active if a[1] + a[3] > x]
            for a in active:
                j, ax, ay, aow, aoh = a
                if y < ay + aoh and ay < y + oh:
                    errs.append(f"overlap in bin {b}: item {i} and {j}")
                    if len(errs) > 20: return False, errs, used_bins
            active.append(r)
    return len(errs) == 0, errs, used_bins


def geometric_sanity(inst: Instance) -> bool:
    return bool(np.all(inst.w >= 1) and np.all(inst.h >= 1) and np.all(inst.w <= inst.W) and np.all(inst.h <= inst.H))
