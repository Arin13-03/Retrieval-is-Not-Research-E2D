"""E2D study: retrieval quality vs. two-sided evidence on CLIMATE-FEVER and HealthVer,
plus oracle headroom and a learned stance-quota re-ranker.

Usage: python3 -I e2d_study.py <climate-fever.jsonl> <healthver_data_dir> <out_dir>
Deterministic; CPU only; no network.
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from rank_bm25 import BM25Okapi
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import normalize

SEED = 0
KS = (5, 10, 20, 50, 100)
N_BOOT = 2000
DEPTH = 100
TOK = re.compile(r"[a-z0-9]+")
SUP, REF, NEI = "SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"
NEG_CUES = {"not", "no", "never", "none", "nor", "cannot", "neither", "nothing", "without", "lack", "lacks",
            "unlikely", "false", "myth", "fail", "fails", "failed", "ineffective", "insufficient", "unproven",
            "however", "although", "despite", "contrary", "decrease", "decreased", "decline", "declined",
            "reduce", "reduced", "lower", "less", "fewer", "doesn", "don", "isn", "aren", "wasn", "weren", "didn"}


def tokenize(text):
    return [t for t in TOK.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


def tokenize_keep_neg(text):
    return [t for t in TOK.findall(text.lower()) if t not in ENGLISH_STOP_WORDS or t in NEG_CUES]


# ----------------------------------------------------------------------------- data
def load_climatefever(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    doc_index, docs = {}, []
    for r in rows:
        for e in r["evidences"]:
            if e["evidence_id"] not in doc_index:
                doc_index[e["evidence_id"]] = len(docs)
                docs.append({"title": e["article"], "text": e["evidence"]})
    claims = []
    for r in rows:
        labels = {doc_index[e["evidence_id"]]: e["evidence_label"] for e in r["evidences"]}
        claims.append({"text": r["claim"], "labels": labels, "split": "all"})
    return docs, claims


def load_healthver(data_dir):
    lab = {"Supports": SUP, "Refutes": REF, "Neutral": NEI}
    doc_index, docs, claim_index, claims = {}, [], {}, []
    for split in ("train", "dev", "test"):
        with open(Path(data_dir) / f"healthver_{split}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ev = r["evidence"].strip()
                if ev not in doc_index:
                    doc_index[ev] = len(docs)
                    docs.append({"title": "", "text": ev})
                key = (split, r["claim"].strip())
                if key not in claim_index:
                    claim_index[key] = len(claims)
                    claims.append({"text": r["claim"].strip(), "labels": {}, "split": split})
                claims[claim_index[key]]["labels"][doc_index[ev]] = lab[r["label"]]
    return docs, claims


# ----------------------------------------------------------------------------- retrievers
def rank_bm25(corpus_tokens, queries, k1=0.9, b=0.4, depth=DEPTH):
    bm25 = BM25Okapi(corpus_tokens, k1=k1, b=b)
    return [np.argsort(-bm25.get_scores(tokenize(q)), kind="stable")[:depth] for q in queries]


def rank_dense(doc_mat, q_mat, depth=DEPTH):
    sims = q_mat @ doc_mat.T
    sims = sims.toarray() if hasattr(sims, "toarray") else np.asarray(sims)
    return [np.argsort(-row, kind="stable")[:depth] for row in sims]


def word_vectors(texts):
    import spacy
    nlp = spacy.load("en_core_web_md", exclude=["tagger", "parser", "ner", "lemmatizer", "attribute_ruler", "senter"])
    out = np.zeros((len(texts), 300), dtype=np.float32)
    for i, doc in enumerate(nlp.pipe(texts, batch_size=256)):
        vecs = [t.vector for t in doc if t.has_vector and not t.is_stop and not t.is_punct]
        if vecs:
            out[i] = np.mean(vecs, axis=0)
    return normalize(out)


def word_llama(texts):
    """WordLlama l2_supercat, 256-d: static token embeddings recycled from LLM embedding layers and trained
    for semantic similarity. The weights ship inside the pip wheel; we copy them into a local cache so that
    loading never touches the network."""
    import shutil
    import wordllama
    from wordllama import WordLlama
    pkg = Path(wordllama.__file__).resolve().parent
    cache = Path(__file__).resolve().parent / "wl_cache"
    for sub, fn in (("tokenizers", "l2_supercat_tokenizer_config.json"), ("weights", "l2_supercat_256.safetensors")):
        (cache / sub).mkdir(parents=True, exist_ok=True)
        if not (cache / sub / fn).exists():
            shutil.copy(pkg / sub / fn, cache / sub / fn)
    wl = WordLlama.load(config="l2_supercat", dim=256, cache_dir=cache, disable_download=True)
    return np.asarray(wl.embed(list(texts), norm=True), dtype=np.float32)


def rrf(rankings_list, k=60, depth=DEPTH):
    out = []
    for q in range(len(rankings_list[0])):
        score = {}
        for rk in rankings_list:
            for r, d in enumerate(rk[q][:depth]):
                score[int(d)] = score.get(int(d), 0.0) + 1.0 / (k + r + 1)
        out.append(np.array(sorted(score, key=lambda d: (-score[d], d))[:depth]))
    return out


def mmr(rankings, doc_vecs, q_vecs, lam=0.5, depth=DEPTH):
    out = []
    for qi, cand in enumerate(rankings):
        cand = list(cand[:depth])
        rel = doc_vecs[cand] @ q_vecs[qi].T
        rel = rel.toarray().ravel() if hasattr(rel, "toarray") else np.asarray(rel).ravel()
        dd = doc_vecs[cand] @ doc_vecs[cand].T
        dd = dd.toarray() if hasattr(dd, "toarray") else np.asarray(dd)
        chosen, remaining = [], list(range(len(cand)))
        while remaining:
            if not chosen:
                best = max(remaining, key=lambda i: (rel[i], -i))
            else:
                best = max(remaining, key=lambda i: (lam * rel[i] - (1 - lam) * dd[i, chosen].max(), -i))
            chosen.append(best)
            remaining.remove(best)
        out.append(np.array([cand[i] for i in chosen]))
    return out


# ----------------------------------------------------------------------------- metrics
def per_query(ranking, labels, k):
    top = [int(d) for d in ranking[:k]]
    topset = set(top)
    ev = {d for d, l in labels.items() if l in (SUP, REF)}
    sup = {d for d, l in labels.items() if l == SUP}
    ref = {d for d, l in labels.items() if l == REF}
    m = {}
    if ev:
        dcg = sum(1.0 / np.log2(i + 2) for i, d in enumerate(top) if d in ev)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(ev), k)))
        m["ndcg"] = dcg / idcg
        m["recall"] = len(ev & topset) / len(ev)
    if sup and ref:
        hs, hr = bool(sup & topset), bool(ref & topset)
        m.update(both=float(hs and hr), one=float(hs != hr), neither=float(not hs and not hr),
                 rc=(hs + hr) / 2.0, omega=2.0 - (hs + hr),
                 rec_sup=len(sup & topset) / len(sup), rec_ref=len(ref & topset) / len(ref))
    return m


def boot(values, rng):
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=float)
    means = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1)
    return [float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), int(len(v))]


def paired(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    means = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return [float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), int(len(d))]


def depth_to_both(ranking, labels):
    pos = {int(d): r + 1 for r, d in enumerate(ranking[:DEPTH])}
    fs = min([pos[d] for d, l in labels.items() if l == SUP and d in pos], default=None)
    fr = min([pos[d] for d, l in labels.items() if l == REF and d in pos], default=None)
    return max(fs, fr) if fs is not None and fr is not None else np.inf


# ----------------------------------------------------------------------------- stance model
def pair_features(vec, claims_txt, docs_txt):
    c = normalize(vec.transform(claims_txt))
    d = normalize(vec.transform(docs_txt))
    inter = c.multiply(d)
    cos = np.asarray(inter.sum(axis=1)).reshape(-1, 1)
    def negs(texts):
        return np.array([[sum(t in NEG_CUES for t in TOK.findall(x.lower()))] for x in texts], dtype=float)
    nc, nd = negs(claims_txt), negs(docs_txt)
    dense = np.hstack([cos, np.minimum(nc, 3), np.minimum(nd, 3), ((nc > 0) != (nd > 0)).astype(float),
                       cos * ((nc > 0) != (nd > 0))])
    return sp.hstack([d, inter, sp.csr_matrix(dense)]).tocsr()


class StanceModel:
    def __init__(self):
        self.vec = TfidfVectorizer(tokenizer=tokenize_keep_neg, lowercase=False, token_pattern=None,
                                   ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")

    def fit(self, claims_txt, docs_txt, y):
        self.vec.fit(list(claims_txt) + list(docs_txt))
        self.clf.fit(pair_features(self.vec, claims_txt, docs_txt), y)
        return self

    def predict_proba(self, claims_txt, docs_txt):
        p = self.clf.predict_proba(pair_features(self.vec, claims_txt, docs_txt))
        return {c: p[:, i] for i, c in enumerate(self.clf.classes_)}


def labelled_pairs(claims, docs, idxs):
    ct, dt, y = [], [], []
    for i in idxs:
        for d, l in sorted(claims[i]["labels"].items()):
            ct.append(claims[i]["text"]); dt.append(docs[d]["text"]); y.append(l)
    return ct, dt, np.array(y)


def quota_rerank(ranking, stance_of, k):
    """Keep the base top-k; if a stance is missing, swap in the best-ranked candidate (within the top
    DEPTH) carrying that stance, replacing the lowest-ranked item. Fixed a priori; no tuning."""
    base = [int(d) for d in ranking[:DEPTH]]
    top = base[:k]
    slot = k - 1
    for s in (SUP, REF):
        if any(stance_of(d) == s for d in top):
            continue
        cand = next((d for d in base[k:] if stance_of(d) == s and d not in top), None)
        if cand is None:
            continue
        while slot >= 0 and stance_of(top[slot]) in (SUP, REF) and \
                sum(stance_of(x) == stance_of(top[slot]) for x in top) == 1:
            slot -= 1
        if slot < 0:
            continue
        top[slot] = cand
        slot -= 1
    rest = [d for d in base if d not in top]
    return np.array(top + rest)


# ----------------------------------------------------------------------------- main study
def run_dataset(name, docs, claims, rng, out):
    q_text = [c["text"] for c in claims]
    has_title = any(d["title"] for d in docs)
    sent = [d["text"] for d in docs]
    titled = [(d["title"] + " . " + d["text"]) if d["title"] else d["text"] for d in docs]
    tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
    d_tfidf = tfidf.fit_transform(titled)
    q_tfidf = tfidf.transform(q_text)
    svd = TruncatedSVD(n_components=min(256, d_tfidf.shape[1] - 1, d_tfidf.shape[0] - 1), random_state=SEED)
    d_lsa = normalize(svd.fit_transform(d_tfidf))
    q_lsa = normalize(svd.transform(q_tfidf))
    runs = {"BM25": rank_bm25([tokenize(t) for t in sent], q_text)}
    base_name = "BM25"
    if has_title:
        runs["BM25+T"] = rank_bm25([tokenize(t) for t in titled], q_text)
        base_name = "BM25+T"
    runs["TF-IDF"] = rank_dense(d_tfidf, q_tfidf)
    runs["LSA-256"] = rank_dense(d_lsa, q_lsa)
    runs["WordVec"] = rank_dense(word_vectors(titled), word_vectors(q_text))
    runs["WordLlama"] = rank_dense(word_llama(titled), word_llama(q_text))
    runs["RRF"] = rrf([runs[base_name], runs["WordLlama"]])
    runs["MMR"] = mmr(runs[base_name], d_tfidf, q_tfidf, lam=0.5)

    ev_idx = [i for i, c in enumerate(claims) if any(l in (SUP, REF) for l in c["labels"].values())]
    disp = [i for i, c in enumerate(claims) if SUP in c["labels"].values() and REF in c["labels"].values()]
    res = {"n_docs": len(docs), "n_claims": len(claims), "n_evidence_claims": len(ev_idx), "n_disputed": len(disp),
           "base": base_name, "runs": {}, "instance": {}, "paired": {}}
    perq = {}
    for rn, rk in runs.items():
        res["runs"][rn] = {}
        for k in KS:
            pq = [per_query(rk[i], claims[i]["labels"], k) for i in range(len(claims))]
            perq[(rn, k)] = pq
            r = {"ndcg_all": boot([pq[i]["ndcg"] for i in ev_idx], rng)}
            for key in ("ndcg", "both", "one", "neither", "rc", "omega"):
                r[f"disp_{key}"] = boot([pq[i][key] for i in disp], rng)
            res["runs"][rn][k] = r
        pq = perq[(rn, 10)]
        nd = np.array([pq[i]["ndcg"] for i in disp])
        one = np.array([1.0 - pq[i]["both"] for i in disp])
        hi = nd >= 0.5
        res["instance"][rn] = {"n_hi": int(hi.sum()), "k_not_both_hi": int(one[hi].sum()),
                               "spearman": float(spearmanr(nd, [pq[i]["both"] for i in disp]).statistic)}
    b10 = perq[(base_name, 10)]
    for rn in runs:
        if rn == base_name:
            continue
        for key in ("ndcg", "both"):
            res["paired"][f"{rn}-{base_name}/{key}"] = paired([perq[(rn, 10)][i][key] for i in disp],
                                                             [b10[i][key] for i in disp], rng)
    res["paired"]["refrec-suprec"] = paired([b10[i]["rec_ref"] for i in disp], [b10[i]["rec_sup"] for i in disp], rng)
    for lam in (0.7, 0.9):
        rk = mmr(runs[base_name], d_tfidf, q_tfidf, lam=lam)
        res["paired"][f"MMR{lam}-{base_name}/both"] = paired(
            [per_query(rk[i], claims[i]["labels"], 10)["both"] for i in disp], [b10[i]["both"] for i in disp], rng)
    depths = np.array([depth_to_both(runs[base_name][i], claims[i]["labels"]) for i in disp], dtype=float)
    fin = depths[np.isfinite(depths)]
    res["depth"] = {"share_not_within_100": float(np.mean(~np.isfinite(depths))),
                    "finite_quartiles": [float(x) for x in np.percentile(fin, [25, 50, 75])]}

    # ---- oracle headroom: quota re-ranking with gold stance labels (upper bound)
    def oracle_for(i):
        return lambda d: claims[i]["labels"].get(d)
    orc = [quota_rerank(runs[base_name][i], oracle_for(i), 10) for i in range(len(claims))]
    res["oracle"] = {key: paired([per_query(orc[i], claims[i]["labels"], 10)[key] for i in disp],
                                 [b10[i][key] for i in disp], rng) for key in ("both", "ndcg")}
    res["oracle"]["both_abs"] = boot([per_query(orc[i], claims[i]["labels"], 10)["both"] for i in disp], rng)
    res["oracle"]["ndcg_all"] = paired([per_query(orc[i], claims[i]["labels"], 10)["ndcg"] for i in ev_idx],
                                       [b10[i]["ndcg"] for i in ev_idx], rng)

    # ---- learned stance model + quota re-ranking (claims never seen in training)
    if name == "HealthVer":
        folds = [([i for i, c in enumerate(claims) if c["split"] == "train"],
                  [i for i, c in enumerate(claims) if c["split"] in ("dev", "test")])]
    else:
        order = np.random.default_rng(SEED).permutation(len(claims))
        parts = np.array_split(order, 5)
        folds = [(sorted(set(range(len(claims))) - set(p.tolist())), sorted(p.tolist())) for p in parts]
    learned = {}
    believed = {}
    y_true, y_pred = [], []
    for tr, te in folds:
        model = StanceModel().fit(*labelled_pairs(claims, docs, tr))
        ct, dt, y = labelled_pairs(claims, docs, te)
        pr = model.predict_proba(ct, dt)
        classes = list(pr)
        y_true += list(y); y_pred += [classes[j] for j in np.argmax(np.vstack([pr[c] for c in classes]).T, axis=1)]
        bc, bd, owner = [], [], []
        for i in te:
            for d in runs[base_name][i][:DEPTH]:
                bc.append(claims[i]["text"]); bd.append(docs[int(d)]["text"]); owner.append((i, int(d)))
        p = model.predict_proba(bc, bd)
        arg = np.argmax(np.vstack([p[c] for c in classes]).T, axis=1)
        labs = {}
        for (i, d), j in zip(owner, arg):
            labs.setdefault(i, {})[d] = classes[j]
        for i in te:
            learned[i] = quota_rerank(runs[base_name][i], lambda d, lab=labs[i]: lab.get(d, NEI), 10)
            top_pred = {labs[i].get(int(d), NEI) for d in runs[base_name][i][:10]}
            believed[i] = float(SUP in top_pred and REF in top_pred)
    test_claims = sorted(learned)
    t_disp = [i for i in disp if i in learned]
    t_ev = [i for i in ev_idx if i in learned]
    not_both = [i for i in t_disp if b10[i]["both"] == 0.0]
    changed = [i for i in t_disp if list(learned[i][:10]) != [int(d) for d in runs[base_name][i][:10]]]
    res["learned_diag"] = {
        "believed_both_all": float(np.mean([believed[i] for i in t_disp])),
        "true_both_all": float(np.mean([b10[i]["both"] for i in t_disp])),
        "false_cert": float(np.mean([believed[i] for i in not_both])), "n_not_both": len(not_both),
        "changed_share": len(changed) / len(t_disp),
        "per_class_f1": {c: float(f) for c, f in zip(sorted(set(y_true)), f1_score(y_true, y_pred, average=None,
                                                                              labels=sorted(set(y_true))))},
    }
    res["learned"] = {
        "stance_acc": float(accuracy_score(y_true, y_pred)),
        "stance_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "n_eval_claims": len(test_claims), "n_eval_disputed": len(t_disp),
        "base_both": boot([b10[i]["both"] for i in t_disp], rng),
        "both_abs": boot([per_query(learned[i], claims[i]["labels"], 10)["both"] for i in t_disp], rng),
        "both": paired([per_query(learned[i], claims[i]["labels"], 10)["both"] for i in t_disp],
                       [b10[i]["both"] for i in t_disp], rng),
        "ndcg_disp": paired([per_query(learned[i], claims[i]["labels"], 10)["ndcg"] for i in t_disp],
                            [b10[i]["ndcg"] for i in t_disp], rng),
        "ndcg_all": paired([per_query(learned[i], claims[i]["labels"], 10)["ndcg"] for i in t_ev],
                           [b10[i]["ndcg"] for i in t_ev], rng),
    }
    out[name] = res


def main(cf_path, hv_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    run_dataset("CLIMATE-FEVER", *load_climatefever(cf_path), np.random.default_rng(SEED), out)
    run_dataset("HealthVer", *load_healthver(hv_dir), np.random.default_rng(SEED), out)
    (out_dir / "study.json").write_text(json.dumps(out, indent=1))
    for name, r in out.items():
        print(f"== {name}: docs {r['n_docs']} claims {r['n_claims']} evidence-claims {r['n_evidence_claims']} disputed {r['n_disputed']}")
        for rn, v in r["runs"].items():
            x = v[10]
            print(f"  {rn:8s} nDCG@10 all {x['ndcg_all'][0]:.3f} disp {x['disp_ndcg'][0]:.3f} both {x['disp_both'][0]:.3f} "
                  f"one {x['disp_one'][0]:.3f} neither {x['disp_neither'][0]:.3f} omega {x['disp_omega'][0]:.2f} | "
                  f"both@50 {v[50]['disp_both'][0]:.3f} omega50 {v[50]['disp_omega'][0]:.2f}")
        print("  instance", r["instance"][r["base"]], "depth", r["depth"])
        print("  oracle", json.dumps(r["oracle"]))
        print("  learned", json.dumps(r["learned"]))
        print("  learned_diag", json.dumps(r["learned_diag"]))
        print("  paired", json.dumps({k: [round(x, 3) for x in v[:3]] for k, v in r["paired"].items()}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
