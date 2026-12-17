#!/usr/bin/env python3
"""One-shot selection of frozen champion using train (DB) and synthetic dev set.
Dev is used ONLY here for final model selection, never inside the evolutionary loop.
After freezing, canonical literature benchmarks may be downloaded and evaluated.
"""
import argparse, json, os, sqlite3, sys, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from bpp_core import compile_expr, expr_to_str, Instance, eval_rule, validate_layout
from eval_worker import init_worker, evaluate_genome

TRAIN = os.path.join(ROOT, "data", "train.json")
DEV = os.path.join(ROOT, "data", "dev.json")
OUT = os.path.join(ROOT, "data", "results", "campeon_congelado.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--db", default=os.path.join(ROOT, "poblacion.db"))
    ap.add_argument("--tag", default="freeze")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    rows = con.execute("""SELECT id, hash, nb_total, fitness, avg_last, nodes, depth, place_json, item_json, place_str, item_str
                          FROM individuals WHERE ok=1
                          ORDER BY nb_total ASC, fitness ASC, nodes ASC LIMIT ?""", (a.top,)).fetchall()
    con.close()
    # Evaluate all top candidates on train and dev with full validation.
    init_worker(TRAIN, nice=0)
    train_res = {}; dev_res = {}
    cands = []
    seen_sig = set()
    for r in rows:
        iid, h, nb, fit, last, nodes, depth, pj, ij, ps, is_ = r
        place = json.loads(pj); item = json.loads(ij)
        init_worker(TRAIN, nice=0)
        rt = evaluate_genome([place, item], validate=True)
        init_worker(DEV, nice=0)
        rd = evaluate_genome([place, item], validate=True)
        sig = (rt["nb_total"], rd["nb_total"], rd["fitness"])
        cands.append({"id": iid, "hash": h, "db_nb": nb, "place": place, "item": item, "place_str": ps, "item_str": is_,
                      "nodes": nodes, "depth": depth, "train_nb": rt["nb_total"], "train_fit": rt["fitness"],
                      "train_ok": rt["ok"], "dev_nb": rd["nb_total"], "dev_fit": rd["fitness"],
                      "dev_avg_last": rd["avg_last"], "dev_valid": rd["valid"], "dev_n": rd["n"],
                      "dev_families": rd["families"], "train_families": rt["families"], "dev_ok": rd["ok"]})
        # keep all but sort later
        if not rd["ok"]:
            print("WARNING invalid dev candidate", iid, rd.get("error"))
    # Selection rule: lowest dev bins, then lowest dev fitness, then train bins, then simplicity (nodes)
    cands.sort(key=lambda c: (0 if c["dev_ok"] else 1, c["dev_nb"], c["dev_fit"], c["train_nb"], c["nodes"], c["id"]))
    print(f"Evaluated top {len(cands)} candidates on train and dev.")
    print("id     db_nb  train_nb dev_nb dev_fit   nodes  place | item")
    for c in cands[:15]:
        print(f"{c['id']:6d} {c['db_nb']:6d} {c['train_nb']:8d} {c['dev_nb']:6d} {c['dev_fit']:8.4f} {c['nodes']:5d}  {c['place_str'][:55]} | {c['item_str'][:65]}")
    champ = cands[0]
    champ["selected_ts"] = time.time()
    champ["selection_rule"] = "min dev bins, then dev fitness, then train bins, then nodes"
    # verify champion layouts fully and record determinism
    champ["dev_per_family"] = champ["dev_families"]
    champ["frozen"] = True
    with open(a.out, "w") as f:
        json.dump({"champion": champ, "candidates": cands}, f, indent=2)
    print("FROZEN champion:", champ["id"], champ["hash"], "dev_nb", champ["dev_nb"], "train_nb", champ["train_nb"])
    print("saved", a.out)


if __name__ == "__main__":
    main()
