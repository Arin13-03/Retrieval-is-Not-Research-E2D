"""Variant of the learned stance re-ranker: always place the most probable supporting and the most
probable refuting candidate (from the base top-100) at ranks K-1 and K. No thresholds, no tuning.

Usage: python3 -I e2d_insert.py <climate-fever.jsonl> <healthver_data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2d_study import (DEPTH, REF, SEED, SUP, StanceModel, boot, labelled_pairs, load_climatefever,  # noqa: E402
                       load_healthver, paired, per_query, rank_bm25, tokenize)


def insert_rerank(base, p_sup, p_ref, k):
    base = [int(d) for d in base[:DEPTH]]
    top = base[:k]
    for slot, probs in ((k - 1, p_sup), (k - 2, p_ref)):
        best = max(base, key=lambda d: (probs[d], -base.index(d)))
        if best in top:
            continue
        top[slot] = best
    return np.array(top + [d for d in base if d not in top])


def run(name, docs, claims, out):
    rng = np.random.default_rng(SEED)
    q = [c["text"] for c in claims]
    has_title = any(d["title"] for d in docs)
    texts = [(d["title"] + " . " + d["text"]) if d["title"] else d["text"] for d in docs]
    base = rank_bm25([tokenize(t) for t in texts], q)
    if name == "HealthVer":
        folds = [([i for i, c in enumerate(claims) if c["split"] == "train"],
                  [i for i, c in enumerate(claims) if c["split"] in ("dev", "test")])]
    else:
        parts = np.array_split(np.random.default_rng(SEED).permutation(len(claims)), 5)
        folds = [(sorted(set(range(len(claims))) - set(p.tolist())), sorted(p.tolist())) for p in parts]
    reranked, picks = {}, {}
    for tr, te in folds:
        model = StanceModel().fit(*labelled_pairs(claims, docs, tr))
        bc, bd, owner = [], [], []
        for i in te:
            for d in base[i][:DEPTH]:
                bc.append(claims[i]["text"]); bd.append(docs[int(d)]["text"]); owner.append((i, int(d)))
        p = model.predict_proba(bc, bd)
        ps, pr = {}, {}
        for j, (i, d) in enumerate(owner):
            ps.setdefault(i, {})[d] = p[SUP][j]
            pr.setdefault(i, {})[d] = p[REF][j]
        for i in te:
            reranked[i] = insert_rerank(base[i], ps[i], pr[i], 10)
            cand = [int(d) for d in base[i][:DEPTH]]
            top_s = max(cand, key=lambda d: (ps[i][d], -cand.index(d)))
            top_r = max(cand, key=lambda d: (pr[i][d], -cand.index(d)))
            picks[i] = (claims[i]["labels"].get(top_s) == SUP, claims[i]["labels"].get(top_r) == REF)
    disp = [i for i in reranked if SUP in claims[i]["labels"].values() and REF in claims[i]["labels"].values()]
    ev = [i for i in reranked if any(l in (SUP, REF) for l in claims[i]["labels"].values())]
    b = {i: per_query(base[i], claims[i]["labels"], 10) for i in reranked}
    r = {i: per_query(reranked[i], claims[i]["labels"], 10) for i in reranked}
    out[name] = {"base_label": "BM25+T" if has_title else "BM25", "n_disp": len(disp),
                 "base_both": boot([b[i]["both"] for i in disp], rng),
                 "both_abs": boot([r[i]["both"] for i in disp], rng),
                 "both": paired([r[i]["both"] for i in disp], [b[i]["both"] for i in disp], rng),
                 "ndcg_disp": paired([r[i]["ndcg"] for i in disp], [b[i]["ndcg"] for i in disp], rng),
                 "ndcg_all": paired([r[i]["ndcg"] for i in ev], [b[i]["ndcg"] for i in ev], rng),
                 "pick_prec_sup": float(np.mean([picks[i][0] for i in disp])),
                 "pick_prec_ref": float(np.mean([picks[i][1] for i in disp]))}


def main(cf, hv, out_dir):
    out = {}
    run("CLIMATE-FEVER", *load_climatefever(cf), out)
    run("HealthVer", *load_healthver(hv), out)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "insert.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
