"""Day 9: reranking. Retrieve candidates (hybrid), then re-order them with a cross-encoder.

Setup:  python -m pip install sentence-transformers
        (installs PyTorch, so it is a big download; the first run also downloads the model)
Run:    python day9_rerank.py
No API calls are made for reranking: the model runs on your own computer.
"""
import time

from sentence_transformers import CrossEncoder

from day8_hybrid import (DEPTH, DOCS, EVAL_SET, EXTRA, METAS, RETRIEVERS,
                         contains_any, hybrid_ranking, label)

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 10          # how many hybrid candidates the reranker re-scores
RERANKER = CrossEncoder(RERANK_MODEL)
RERANK_SECONDS = []      # time spent reranking, one entry per call


def rerank_scored(query, candidates=CANDIDATES):
    """Return [(chunk_index, reranker_score), ...], best first."""
    cand = hybrid_ranking(query, DEPTH)[:candidates]
    start = time.perf_counter()
    scores = RERANKER.predict([(query, DOCS[i]) for i in cand])  # reads query + chunk TOGETHER
    RERANK_SECONDS.append(time.perf_counter() - start)
    return sorted(zip(cand, (float(s) for s in scores)), key=lambda x: x[1], reverse=True)


def rerank_ranking(query, candidates=CANDIDATES):
    return [i for i, _ in rerank_scored(query, candidates)]


ALL = RETRIEVERS + (("hybrid+rerank", rerank_ranking),)


def compare(query, k=3):
    print(f"\nQUERY: {query}")
    for rank, i in enumerate(hybrid_ranking(query)[:k], start=1):
        print(f"  hybrid        #{rank}  {label(i)}")
    for rank, (i, score) in enumerate(rerank_scored(query)[:k], start=1):
        print(f"  +rerank       #{rank}  score {score:6.2f}  {label(i)}")


def score_table(queries):
    """Does the reranker's top score separate real matches from questions with no answer?"""
    print("\nTOP RERANKER SCORE PER QUERY")
    for q in queries:
        i, score = rerank_scored(q)[0]
        print(f"  {score:7.2f}  {q}   ->  {label(i)}")


def evaluate(k=3):
    questions = [x for x in EVAL_SET if x["answerable"]] + EXTRA
    n = len(questions)
    print(f"\nRETRIEVAL ON {n} QUESTIONS (reranking the top {CANDIDATES} hybrid candidates)")
    for name, fn in ALL:
        h1 = hk = stale = 0
        for item in questions:
            top = fn(item["q"])[:k]
            if not top:
                continue
            h1 += contains_any(DOCS[top[0]], item["expected"])
            hk += any(contains_any(DOCS[i], item["expected"]) for i in top)
            stale += METAS[top[0]]["year"] < 2026
        print(f"  {name:<14} hit@1 {h1:>2}/{n}   hit@{k} {hk:>2}/{n}   stale@1 {stale:>2}/{n}")
    avg_ms = 1000 * sum(RERANK_SECONDS) / len(RERANK_SECONDS)
    print(f"  average reranking time: {avg_ms:.0f} ms per query ({CANDIDATES} candidates)")


if __name__ == "__main__":
    for q in [
        "Can I expense a beer on a business trip?",
        "How many sick days does an employee get?",
        "How quickly must I report a lost laptop?",     # two valid answers
        "What is the company dress code?",              # not in any document
    ]:
        compare(q)

    score_table([
        "How quickly must I report a lost laptop?",
        "access removed after 60 days",
        "How much is the on-call stipend?",
        "What is the company dress code?",
        "Does the company provide free lunch?",
        "Who won the football match yesterday?",
    ])

    evaluate()

    # Experiment (change ONE thing, then rerun): CANDIDATES = 3, then CANDIDATES = 20.
