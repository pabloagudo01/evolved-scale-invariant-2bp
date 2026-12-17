"""Expression-tree GP utilities for 2BP priority rules."""
from __future__ import annotations
import copy, hashlib, json, math, random
from bpp_core import FEATURE_NAMES, NF, UNARY, BINARY

OPS_ALL = list(UNARY) + list(BINARY)
BIN = ["add", "sub", "mul", "div", "min", "max"]
UN = ["neg", "abs", "sq", "sqrt", "inv", "tanh", "clamp01"]
NICE_CONSTS = [-2.0, -1.0, -0.5, -0.3, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]


def is_leaf(e):
    return e[0] in ("f", "c")


def tree_size(e):
    if is_leaf(e):
        return 1
    if e[0] in UNARY:
        return 1 + tree_size(e[1])
    return 1 + tree_size(e[1]) + tree_size(e[2])


def tree_depth(e):
    if is_leaf(e):
        return 0
    if e[0] in UNARY:
        return 1 + tree_depth(e[1])
    return 1 + max(tree_depth(e[1]), tree_depth(e[2]))


def all_paths(e, prefix=()):
    out = [(prefix, e)]
    if e[0] in UNARY:
        out += all_paths(e[1], prefix + ("a",))
    elif e[0] in BINARY:
        out += all_paths(e[1], prefix + ("a",))
        out += all_paths(e[2], prefix + ("b",))
    return out


def get_at(e, path):
    for step in path:
        e = e[1] if step == "a" else e[2]
    return e


def set_at(e, path, new):
    if not path:
        return new
    e = copy.deepcopy(e)
    step = path[0]
    idx = 1 if step == "a" else 2
    e[idx] = set_at(e[idx], path[1:], new)
    return e


def random_const(rng):
    if rng.random() < 0.5:
        return ["c", float(rng.choice(NICE_CONSTS))]
    return ["c", round(float(rng.uniform(-2.0, 2.0)), 4)]


def random_leaf(rng):
    if rng.random() < 0.72:
        return ["f", int(rng.randrange(NF))]
    return random_const(rng)


def random_expr(rng, depth=2, max_nodes=45):
    """Random expression, size-aware."""
    def rec(d):
        if d <= 0 or rng.random() < 0.30:
            return random_leaf(rng)
        # choose op
        if rng.random() < 0.22:
            op = rng.choice(UN)
            child = rec(d - 1)
            return [op, child]
        op = rng.choice(BIN)
        a = rec(d - 1)
        b = rec(d - 1)
        return [op, a, b]
    for _ in range(20):
        e = rec(depth)
        if tree_size(e) <= max_nodes:
            return e
    return random_leaf(rng)


def simplify(e):
    tag = e[0]
    if tag == "f":
        return [tag, int(e[1]) % NF]
    if tag == "c":
        v = float(e[1])
        if not math.isfinite(v):
            v = 0.0
        if v > 10.0: v = 10.0
        if v < -10.0: v = -10.0
        return ["c", round(v, 6)]
    if tag in UNARY:
        a = simplify(e[1])
        if a[0] == "c":
            try:
                v = {"neg": -a[1], "abs": abs(a[1]), "sq": a[1] * a[1],
                     "sqrt": math.sqrt(abs(a[1])), "inv": 1.0 / a[1] if abs(a[1]) > 1e-9 else 1e9,
                     "tanh": math.tanh(a[1]), "clamp01": min(1.0, max(0.0, a[1]))}[tag]
                if tag == "inv" and abs(v) > 1e8:
                    v = math.copysign(1e8, v)
                return simplify(["c", v])
            except Exception:
                pass
        if tag == "neg" and a[0] == "neg":
            return a[1]
        if tag == "abs" and a[0] == "abs":
            return a
        return [tag, a]
    # binary
    a, b = simplify(e[1]), simplify(e[2])
    if tag == "add":
        if a[0] == "c" and a[1] == 0.0: return b
        if b[0] == "c" and b[1] == 0.0: return a
    if tag == "sub":
        if b[0] == "c" and b[1] == 0.0: return a
        if a[0] == "c" and a[1] == 0.0: return simplify(["neg", b])
    if tag == "mul":
        if (a[0] == "c" and a[1] == 0.0) or (b[0] == "c" and b[1] == 0.0):
            return ["c", 0.0]
        if a[0] == "c" and a[1] == 1.0: return b
        if b[0] == "c" and b[1] == 1.0: return a
        if a[0] == "c" and a[1] == -1.0: return simplify(["neg", b])
        if b[0] == "c" and b[1] == -1.0: return simplify(["neg", a])
    if tag == "div":
        if a[0] == "c" and a[1] == 0.0: return ["c", 0.0]
        if b[0] == "c" and b[1] == 1.0: return a
    if a[0] == "c" and b[0] == "c":
        x, y = a[1], b[1]
        try:
            if tag == "add": v = x + y
            elif tag == "sub": v = x - y
            elif tag == "mul": v = x * y
            elif tag == "div": v = x / y if abs(y) > 1e-9 else math.copysign(1e8, x)
            elif tag == "min": v = min(x, y)
            else: v = max(x, y)
            if math.isfinite(v):
                return simplify(["c", v])
        except Exception:
            pass
    if tag in ("min", "max") and a == b:
        return a
    return [tag, a, b]


def _truncate(e, rng, max_nodes=45):
    e = simplify(e)
    tries = 0
    while tree_size(e) > max_nodes and tries < 20:
        paths = all_paths(e)
        # hoist a non-root subtree, preferring one that reduces size
        cand = [(tree_size(n), p, n) for p, n in paths if p]
        if not cand:
            break
        # remove a large subtree
        cand.sort(key=lambda t: t[0], reverse=True)
        _, p, n = cand[min(len(cand) - 1, int(rng.random() ** 2 * min(5, len(cand))))]
        e = set_at(e, p, random_leaf(rng)) if rng.random() < 0.5 else set_at(e, p, random_expr(rng, 1))
        e = simplify(e)
        tries += 1
    return e


def mutate(e, rng, max_nodes=45, strength=1.0):
    e = copy.deepcopy(e)
    if tree_size(e) < 3 or rng.random() < 0.25 * strength:
        # global random perturbation by wrapping / replacing root
        if rng.random() < 0.5:
            r = rng.random()
            if r < 0.4:
                e = [rng.choice(["add", "sub", "mul"]), e, random_leaf(rng)]
            elif r < 0.7:
                e = [rng.choice(UN), e]
            else:
                e = ["add", ["mul", ["c", round(float(rng.uniform(-1, 1)), 4)], e], random_leaf(rng)]
        else:
            e = random_expr(rng, depth=2, max_nodes=max_nodes)
        return _truncate(e, rng, max_nodes)
    paths = all_paths(e)
    path, node = rng.choice(paths)
    r = rng.random()
    if node[0] == "f":
        if r < 0.50:
            new = ["f", int(rng.randrange(NF))]
        elif r < 0.75:
            new = random_const(rng)
        else:
            new = random_expr(rng, 1)
    elif node[0] == "c":
        if r < 0.45:
            new = ["c", round(float(node[1] + rng.gauss(0, 0.4)), 4)]
        elif r < 0.75:
            new = ["c", round(float(node[1] * rng.uniform(0.4, 1.8)), 4)]
        elif r < 0.90:
            new = random_const(rng)
        else:
            new = random_expr(rng, 1)
    else:
        if r < 0.32:
            new = random_expr(rng, rng.randint(1, 2))
        elif r < 0.48:
            # hoist one child
            new = copy.deepcopy(rng.choice(node[1:]))
        elif r < 0.68:
            # wrap node
            if rng.random() < 0.5:
                new = [rng.choice(UN), copy.deepcopy(node)]
            else:
                new = ["add", copy.deepcopy(node), random_leaf(rng)] if rng.random() < 0.5 else ["mul", copy.deepcopy(node), random_leaf(rng)]
        elif r < 0.86:
            # change operator
            arity = len(node) - 1
            pool = UN if arity == 1 else BIN
            others = [o for o in pool if o != node[0]]
            new = [rng.choice(others)] + copy.deepcopy(node[1:])
        else:
            # replace this subtree by mutated child subtree (deeper)
            new = random_expr(rng, 1)
    out = set_at(e, path, new)
    out = _truncate(out, rng, max_nodes)
    return out


def crossover(a, b, rng, max_nodes=45):
    a = copy.deepcopy(a); b = copy.deepcopy(b)
    pa = all_paths(a)
    pb = all_paths(b)
    # bias replacement target by size (smaller-ish)
    path, _ = rng.choice(pa)
    # pick non-root subtree of b with prob .8
    sub = rng.choice([n for p, n in pb if p]) if rng.random() < 0.8 and any(p for p, n in pb) else rng.choice(pb)[1]
    out = set_at(a, path, copy.deepcopy(sub))
    out = _truncate(out, rng, max_nodes)
    return out


# --------------------------- seed expressions --------------------------------
def F(i): return ["f", int(i)]
def C(v): return ["c", float(v)]

SEED_PLACE = [
    F(10), F(11), F(12), F(15), F(16), ["neg", F(21)],
    ["add", F(10), ["mul", C(0.3), ["neg", F(21)]]],
    ["add", F(10), ["mul", C(0.5), ["neg", F(21)]]],
    ["add", F(10), ["mul", C(0.5), F(12)]],
    ["add", ["mul", C(0.5), F(10)], ["mul", C(0.5), ["neg", F(21)]]],
    ["add", F(10), ["mul", C(0.3), F(12)]],
    ["min", F(10), F(12)],
    ["max", F(10), F(12)],
    ["add", F(15), ["mul", C(0.1), F(10)]],
    ["add", F(10), ["mul", C(0.1), F(17)]],
    ["sub", ["mul", C(0.5), F(10)], ["mul", C(0.5), F(24)]],
    ["add", ["mul", C(0.6), F(10)], ["mul", C(0.3), ["neg", F(21)]]],
    ["min", ["add", F(10), F(12)], ["add", ["neg", F(21)], F(11)]],
    # v2 extra features
    ["neg", F(32)], F(32), ["neg", F(36)], ["neg", F(34)], ["neg", F(35)],
    ["add", F(10), ["mul", C(0.3), ["neg", F(32)]]],
    ["add", F(10), ["mul", C(0.3), ["neg", F(36)]]],
    ["add", ["mul", C(0.5), F(10)], ["mul", C(0.5), ["neg", F(32)]]],
    ["sub", F(10), ["mul", C(0.2), F(32)]],
    ["add", F(10), ["mul", C(-0.2), F(36)]],
    ["add", F(12), ["mul", C(0.3), ["neg", F(36)]]],
]

SEED_ITEM = [
    ["neg", F(1)], ["neg", F(2)], ["neg", F(31)], ["neg", F(29)], ["neg", F(30)],
    ["neg", F(4)], ["neg", F(17)],
    ["add", ["neg", F(1)], ["mul", C(0.5), F(10)]],
    ["add", ["neg", F(31)], ["mul", C(0.5), F(10)]],
    ["add", ["mul", C(0.5), ["neg", F(1)]], ["mul", C(0.5), ["neg", F(31)]]],
    ["add", ["neg", F(1)], ["mul", C(0.2), F(25)]],
    ["add", ["neg", F(31)], ["mul", C(0.3), F(25)]],
    ["add", ["neg", F(1)], ["mul", C(0.2), F(12)]],
    ["add", F(25), ["mul", C(0.2), F(10)]],
    ["neg", ["add", ["mul", C(0.6), F(1)], ["mul", C(0.4), F(31)]]],
    ["sub", ["neg", F(1)], ["mul", C(0.1), F(10)]],
    # v2 extra features
    ["add", ["neg", F(31)], ["min", C(0.328), F(10)]],
    ["add", ["mul", C(-1.0), F(31)], ["mul", C(0.3), ["min", C(0.33), F(10)]]],
    ["add", ["neg", F(32)], ["mul", C(0.3), F(10)]],
    ["add", ["neg", F(31)], ["mul", C(0.3), ["neg", F(36)]]],
    ["add", ["neg", F(31)], ["mul", C(0.3), ["neg", F(32)]]],
    ["add", ["neg", F(31)], ["mul", C(0.2), ["f", 10]], ["mul", C(0.2), ["neg", F(36)]]],
    ["add", ["neg", F(31)], ["mul", C(0.2), ["neg", F(32)]], ["mul", C(0.1), ["neg", F(36)]]],
    ["add", ["neg", F(31)], ["mul", C(0.3), ["neg", F(34)]]],
    ["add", ["neg", F(31)], ["mul", C(0.3), ["neg", F(35)]]],
    ["neg", F(36)], ["neg", F(32)], ["neg", F(39)],
]


def seed_genome(rng=None):
    if rng is None:
        return copy.deepcopy(random.choice(SEED_PLACE)), copy.deepcopy(random.choice(SEED_ITEM))
    p = copy.deepcopy(rng.choice(SEED_PLACE))
    it = copy.deepcopy(rng.choice(SEED_ITEM))
    if rng.random() < 0.5:
        p = mutate(p, rng, strength=0.6)
    if rng.random() < 0.5:
        it = mutate(it, rng, strength=0.6)
    return p, it


def random_genome(rng):
    r = rng.random()
    if r < 0.35:
        return seed_genome(rng)
    return (random_expr(rng, rng.randint(1, 3)), random_expr(rng, rng.randint(1, 3)))


def genome_hash(place, item, version="v1"):
    s = json.dumps([version, place, item], separators=(",", ":"), sort_keys=False)
    return hashlib.sha256(s.encode()).hexdigest()[:24]

def canonical_genome(place, item):
    return copy.deepcopy([place, item])
