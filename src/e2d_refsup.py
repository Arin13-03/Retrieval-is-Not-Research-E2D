"""Refuting-minus-supporting recall@10 within disputed claims, for every retriever (paired bootstrap).

Usage: python3 -I e2d_refsup.py <climate-fever.jsonl> <healthver_data_dir> <out_dir>
Uses the same retrievers and settings as e2d_study.py; deterministic.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2d_study import (REF, SEED, SUP, TfidfVectorizer, TruncatedSVD, load_climatefever,  # noqa: E402
                       load_healthver, mmr, normalize, paired, per_query, rank_bm25, rank_dense, rrf,
                       tokenize, word_llama, word_vectors)


def run(docs, claims):
    q = [c["text"] for c in claims]
    has_title = any(d["title"] for d in docs)
    sent = [d["text"] for d in docs]
    titled = [(d["title"] + " . " + d["text"]) if d["title"] else d["text"] for d in docs]
    tf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
    d_tf = tf.fit_transform(titled)
    q_tf = tf.transform(q)
    svd = TruncatedSVD(n_components=min(256, d_tf.shape[1] - 1, d_tf.shape[0] - 1), random_state=SEED)
    d_lsa = normalize(svd.fit_transform(d_tf))
    q_lsa = normalize(svd.transform(q_tf))
    runs = {"BM25": rank_bm25([tokenize(t) for t in sent], q)}
    base = "BM25"
    if has_title:
        runs["BM25+T"] = rank_bm25([tokenize(t) for t in titled], q)
        base = "BM25+T"
    runs["TF-IDF"] = rank_dense(d_tf, q_tf)
    runs["LSA-256"] = rank_dense(d_lsa, q_lsa)
    runs["WordVec"] = rank_dense(word_vectors(titled), word_vectors(q))
    runs["WordLlama"] = rank_dense(word_llama(titled), word_llama(q))
    runs["RRF"] = rrf([runs[base], runs["WordLlama"]])
    runs["MMR"] = mmr(runs[base], d_tf, q_tf, lam=0.5)
    disp = [i for i, c in enumerate(claims) if SUP in c["labels"].values() and REF in c["labels"].values()]
    rng = np.random.default_rng(SEED)
    out = {}
    for name, rk in runs.items():
        pq = [per_query(rk[i], claims[i]["labels"], 10) for i in disp]
        out[name] = paired([p["rec_ref"] for p in pq], [p["rec_sup"] for p in pq], rng)
    return {"base": base, "refsup": out}


def main(cf, hv, out_dir):
    res = {"CLIMATE-FEVER": run(*load_climatefever(cf)), "HealthVer": run(*load_healthver(hv))}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "refsup.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
