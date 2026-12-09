"""Day 8: hybrid search = BM25 + embeddings, fused with reciprocal rank fusion (RRF).

Put this next to day7_bm25.py, day6_vectordb.py, rag.py and eval.py, then run:
    python day8_hybrid.py
(It only makes embedding calls, no generation calls.)
"""
from functools import lru_cache

from day7_bm25 import BM, COLLECTION, DOCS, IDS, METAS
from eval import EVAL_SET, contains_any
from rag import embed

DEPTH = 10            # candidates taken from each retriever before fusing
RRF_K = 60            # damping constant in 1 / (RRF_K + rank)
W_BM25, W_EMB = 1.0, 1.0   # weight of each retriever in the fusion

ID_TO_INDEX = {cid: i for i, cid in enumerate(IDS)}

# Extra questions: paraphrases, exact terms, and the outdated-FAQ trap.
EXTRA = [
    {"q": "Can I work from home?", "expected": ["3 days"]},
    {"q": "access removed after 60 days", "expected": ["60 days"]},
    {"q": "How much is the on-call stipend?", "expected": ["$150"]},
    {"q": "Can I expense a beer on a business trip?", "expected": ["not reimbursable"]},
    {"q": "How many days of annual leave do full-time employees get?", "expected": ["24 days"]},
    {"q": "How much is the learning budget?", "expected": ["$1,200"]},
    {"q": "What is the review requirement for changes to payment code?", "expected": ["two approved reviews"]},
]


def bm25_ranking(query, n=DEPTH):
    # drop zero-score chunks: they matched no query word, so their order is arbitrary
    return [i for i, score in BM.top(query, n) if score > 0]


@lru_cache(maxsize=None)
def embedding_ranking(query, n=DEPTH):
    q_vec = embed([query])[0].tolist()
    res = COLLECTION.query(query_embeddings=[q_vec], n_results=n)
    return tuple(ID_TO_INDEX[cid] for cid in res["ids"][0])


def rrf(rankings, weights, k=RRF_K):
    """Reciprocal rank fusion: each list gives a chunk weight / (k + rank)."""
    scores = {}
    for ranking, w in zip(rankings, weights):
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def hybrid_ranking(query, n=DEPTH):
    fused = rrf([bm25_ranking(query, n), embedding_ranking(query, n)], (W_BM25, W_EMB))
    return [idx for idx, _ in fused]


RETRIEVERS = (("BM25", bm25_ranking), ("embedding", embedding_ranking), ("hybrid", hybrid_ranking))


def label(i):
    m = METAS[i]
    return f"{m['source']} ({m['year']}) | {m['section']}"


def compare(query, k=3):
    print(f"\nQUERY: {query}")
    for name, fn in RETRIEVERS:
        for rank, i in enumerate(fn(query)[:k], start=1):
            print(f"  {name:<9} #{rank}  {label(i)}")


def evaluate(k=3):
    questions = [x for x in EVAL_SET if x["answerable"]] + EXTRA
    n = len(questions)
    print(f"\nRETRIEVAL ON {n} QUESTIONS ({len(DOCS)} chunks, depth={DEPTH}, weights BM25={W_BM25}, emb={W_EMB})")
    print("  stale@1 = the top result came from the outdated 2024 FAQ")
    for name, fn in RETRIEVERS:
        h1 = hk = stale = 0
        for item in questions:
            top = fn(item["q"])[:k]
            if not top:
                continue
            h1 += contains_any(DOCS[top[0]], item["expected"])
            hk += any(contains_any(DOCS[i], item["expected"]) for i in top)
            stale += METAS[top[0]]["year"] < 2026
        print(f"  {name:<10} hit@1 {h1:>2}/{n}   hit@{k} {hk:>2}/{n}   stale@1 {stale:>2}/{n}")


if __name__ == "__main__":
    for q in [
        "Can I work from home?",
        "access removed after 60 days",
        "How many sick days does an employee get?",
        "How quickly must I report a lost laptop?",   # two valid answers: 1 hour vs 2 hours
        "Can I expense a beer on a business trip?",
        "How much is the on-call stipend?",
        "What is the company dress code?",              # not in any document
    ]:
        compare(q)

    evaluate()

    # Experiments (change ONE thing at a time, then rerun):
    #   1. W_BM25 = 2.0   or   W_EMB = 2.0
    #   2. DEPTH = 3, then DEPTH = 26
    #   3. RRF_K = 5 (rank 1 matters much more) vs RRF_K = 200 (flatter)
