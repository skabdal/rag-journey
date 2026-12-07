"""Day 7: BM25 keyword search (built from scratch) vs embedding search (Chroma).

Put this next to rag.py, eval.py and day6_vectordb.py, then run:  python day7_bm25.py
"""
import math
import re
from collections import Counter

from day6_vectordb import get_collection, load_chunks
from eval import EVAL_SET, contains_any
from rag import embed

STEM = False  # set True to apply a very crude plural-stripping stemmer


def tokenize(text, stem=STEM):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if stem:  # "employees" -> "employee" (crude on purpose)
        tokens = [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in tokens]
    return tokens


class BM25:
    """score(q, d) = sum over query words w of IDF(w) * tf*(k1+1) / (tf + k1*(1 - b + b*len(d)/avglen))"""

    def __init__(self, docs, k1=1.5, b=0.75, stem=STEM):
        self.k1, self.b, self.stem = k1, b, stem
        self.tokens = [tokenize(d, stem) for d in docs]
        self.n_docs = len(docs)
        self.avg_len = sum(len(t) for t in self.tokens) / self.n_docs
        self.tf = [Counter(t) for t in self.tokens]
        doc_freq = Counter()
        for t in self.tokens:
            doc_freq.update(set(t))
        # rare words get a high IDF; words in almost every document get a low one
        self.idf = {w: math.log((self.n_docs - n + 0.5) / (n + 0.5) + 1) for w, n in doc_freq.items()}

    def scores(self, query):
        words = tokenize(query, self.stem)
        out = []
        for i, tf in enumerate(self.tf):
            length, score = len(self.tokens[i]), 0.0
            for w in words:
                if w in tf:
                    f = tf[w]
                    score += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            out.append(score)
        return out

    def top(self, query, k=3):
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[:k]
        return [(i, sc[i]) for i in order]


IDS, DOCS, METAS = load_chunks()
BM = BM25(DOCS)
COLLECTION = get_collection()


def label(meta):
    return f"{meta['source']} | {meta['section']}"


def embedding_top(query, k=3):
    q_vec = embed([query])[0].tolist()
    res = COLLECTION.query(query_embeddings=[q_vec], n_results=k)
    return [(meta, 1 - dist, doc) for meta, dist, doc in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def compare(query, k=3):
    print(f"\nQUERY: {query}")
    for i, score in BM.top(query, k):
        print(f"  BM25      {score:6.2f} | {label(METAS[i])}")
    for meta, sim, _ in embedding_top(query, k):
        print(f"  embedding {sim:6.3f} | {label(meta)}")


def eval_retrievers(k=3):
    """Does the chunk containing the expected phrase appear in the top-1 / top-k?"""
    answerable = [x for x in EVAL_SET if x["answerable"]]
    hits = {"BM25": [0, 0], "embedding": [0, 0]}
    for item in answerable:
        bm_docs = [DOCS[i] for i, _ in BM.top(item["q"], k)]
        em_docs = [doc for _, _, doc in embedding_top(item["q"], k)]
        for name, docs in (("BM25", bm_docs), ("embedding", em_docs)):
            hits[name][0] += contains_any(docs[0], item["expected"])
            hits[name][1] += any(contains_any(d, item["expected"]) for d in docs)
    print(f"\nRETRIEVAL ON THE EVAL SET ({len(answerable)} answerable questions, {len(DOCS)} chunks)")
    for name, (h1, hk) in hits.items():
        print(f"  {name:<10} hit@1 {h1}/{len(answerable)}   hit@{k} {hk}/{len(answerable)}")


if __name__ == "__main__":
    for q in [
        "Can I work from home?",                 # paraphrase vs exact words
        "How do I get reimbursed for food while travelling?",
        "access removed after 60 days",          # exact number
        "Which policies mention 14 days?",       # numbers can be ambiguous
        "How quickly must I report a lost laptop?",
        "What is the company dress code?",        # not in any document
    ]:
        compare(q)

    eval_retrievers()

    # Your turn: set STEM = True at the top and rerun. Then add 2 queries of your own:
    # one where you expect BM25 to win and one where you expect embeddings to win.
