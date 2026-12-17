"""Unit tests: deterministic GP operators/seeds and frozen rule hashes."""
import hashlib, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
P2 = os.path.dirname(HERE); ROOT = P2
for p in (os.path.join(ROOT, "src"),):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_gp_genome_operators_deterministic_with_seed():
    from expr_utils import random_genome, mutate, crossover
    a = random.Random(12345); b = random.Random(12345)
    g1 = random_genome(a); g2 = random_genome(b)
    assert g1 == g2
    m1 = mutate(g1[0], a); m2 = mutate(g2[0], b)
    assert m1 == m2
    a1, b1 = random_genome(random.Random(7)), random_genome(random.Random(8))
    a2, b2 = random_genome(random.Random(7)), random_genome(random.Random(8))
    c1 = crossover(a1[0], b1[0], a); c2 = crossover(a2[0], b2[0], b)
    assert c1 == c2


def test_official_rule_frozen_hash():
    p = os.path.join(ROOT, "data", "results", "official_rule_frozen.json")
    rec = json.load(open(p))["champion"]
    sha = rec.pop("rule_sha256")
    assert hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == sha
    assert rec["name"] == "raw_54246"  # chosen on synthetic: raw beat simplified on train by 1 bin


def test_frozen_lns_config_hash_presence():
    p = os.path.join(ROOT, "data", "lns_config_frozen.json")
    cfg = json.load(open(p))
    sha = cfg.pop("config_sha256")
    assert hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == sha
    assert cfg["frozen_before_canonical_evaluation"] is True
