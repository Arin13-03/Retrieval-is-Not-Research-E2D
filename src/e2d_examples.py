"""Print the two one-sided, high-nDCG examples quoted in the paper (finding F1).

Usage: python3 -I e2d_examples.py <climate-fever.jsonl> <healthver_data_dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2d_study import (SEED, TfidfVectorizer, TruncatedSVD, load_climatefever, load_healthver,  # noqa: E402
                       normalize, per_query, rank_bm25, rank_dense, rrf, tokenize, word_llama)


def show(name, ranking, claim, docs):
    pos = {int(d): r + 1 for r, d in enumerate(ranking)}
    m = per_query(ranking, claim["labels"], 10)
    print(f"[{name}] {claim['text']}\n  nDCG@10={m['ndcg']:.3f} both={m['both']:.0f}")
    for d, lab in sorted(claim["labels"].items(), key=lambda x: pos.get(x[0], 999)):
        print(f"  rank {pos.get(d, '>100')!s:>4}  {lab:16s} {docs[d]['text']}")


def main(cf, hv):
    docs, claims = load_climatefever(cf)
    q = [c["text"] for c in claims]
    titled = [d["title"] + " . " + d["text"] for d in docs]
    rr = rrf([rank_bm25([tokenize(t) for t in titled], q), rank_dense(word_llama(titled), word_llama(q))])
    i = next(i for i, c in enumerate(claims) if c["text"].startswith("A longer and warmer growing season"))
    show("CLIMATE-FEVER, RRF", rr[i], claims[i], docs)
    docs, claims = load_healthver(hv)
    q = [c["text"] for c in claims]
    texts = [d["text"] for d in docs]
    tf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
    d_tf = tf.fit_transform(texts)
    svd = TruncatedSVD(n_components=min(256, d_tf.shape[1] - 1, d_tf.shape[0] - 1), random_state=SEED)
    lsa = rank_dense(normalize(svd.fit_transform(d_tf)), normalize(svd.transform(tf.transform(q))))
    i = next(i for i, c in enumerate(claims)
             if c["text"].startswith("patients with sufficient vitamin D levels had lower risk of death"))
    show("HealthVer, LSA-256", lsa[i], claims[i], docs)


if __name__ == "__main__":
    main(*sys.argv[1:3])
