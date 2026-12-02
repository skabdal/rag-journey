"""Small evaluation harness for the RAG system.

Usage:
    python eval.py                       # uses TOP_K from rag.py
    python eval.py 3                     # try top_k = 3
    python eval.py 3 --retrieval-only    # no generation calls (saves your daily quota)

Metrics (crude on purpose; Week 3 replaces them with better ones):
  retrieval hit : an expected phrase appears in at least one retrieved chunk
  answer correct: an expected phrase appears in the model's answer
  refusal       : for unanswerable questions, the answer says it doesn't know
"""
import json
import sys
import time

import rag

# "expected" lists alternative phrasings; any one match counts. answerable=False -> should refuse.
EVAL_SET = [
    {"q": "How many days per week can employees work remotely?", "expected": ["3 days"], "answerable": True},
    {"q": "How long is parental leave for the primary caregiver?", "expected": ["24 weeks"], "answerable": True},
    {"q": "How quickly must a lost laptop be reported?", "expected": ["2 hours", "two hours"], "answerable": True},
    {"q": "What is the daily meal limit while travelling?", "expected": ["$40"], "answerable": True},
    {"q": "How often must passwords be changed?", "expected": ["90 days"], "answerable": True},
    {"q": "How many days of paid sick leave do employees get per year?", "expected": ["12"], "answerable": True},
    {"q": "How many days do I have to submit an expense claim?", "expected": ["30 days"], "answerable": True},
    {"q": "What are the office hours on weekdays?", "expected": ["8 am", "8 a.m.", "8am", "8:00"], "answerable": True},
    {"q": "Who approves exceptions to the remote work policy?", "expected": ["department head"], "answerable": True},
    {"q": "What is the company dress code?", "expected": [], "answerable": False},
    {"q": "Does the company provide free lunch?", "expected": [], "answerable": False},
]

REFUSAL_MARKERS = ["don't know", "do not know", "no information", "not mentioned",
                   "does not contain", "doesn't contain", "not provided", "not specified"]


def contains_any(text, phrases):
    text = text.lower().replace("\u2019", "'")
    return any(p.lower() in text for p in phrases)


def main():
    retrieval_only = "--retrieval-only" in sys.argv
    nums = [a for a in sys.argv[1:] if not a.startswith("--")]
    top_k = int(nums[0]) if nums else rag.TOP_K
    system = rag.load_rag(top_k=top_k)
    rows = []
    for item in EVAL_SET:
        if retrieval_only:
            retrieved, answer_text = system.retrieve(item["q"]), ""
        else:
            result = system.answer(item["q"])
            retrieved, answer_text = result["retrieved"], result["answer"]
        retrieved_text = " ".join(r["text"] for r in retrieved)
        retrieval_ok = contains_any(retrieved_text, item["expected"]) if item["answerable"] else None
        if retrieval_only:
            answer_ok = None
        elif item["answerable"]:
            answer_ok = contains_any(answer_text, item["expected"])
        else:
            answer_ok = contains_any(answer_text, REFUSAL_MARKERS)
        rows.append({"question": item["q"], "answerable": item["answerable"],
                     "retrieval_ok": retrieval_ok, "answer_ok": answer_ok, "answer": answer_text})
        time.sleep(1)  # be gentle with free-tier rate limits

    def mark(v):
        return "-" if v is None else ("PASS" if v else "FAIL")

    print(f"\nconfig: top_k={top_k}, embed={rag.EMBED_MODEL}, gen={rag.GEN_MODEL}"
          + ("  [retrieval only]" if retrieval_only else ""))
    print(f"{'#':<3}{'retrieval':<11}{'answer':<8}question")
    for n, r in enumerate(rows, start=1):
        print(f"{n:<3}{mark(r['retrieval_ok']):<11}{mark(r['answer_ok']):<8}{r['question']}")

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    summary = {
        "top_k": top_k,
        "retrieval_hit": f"{sum(r['retrieval_ok'] for r in ans)}/{len(ans)}",
        "answer_correct": "skipped" if retrieval_only else f"{sum(r['answer_ok'] for r in ans)}/{len(ans)}",
        "correct_refusals": "skipped" if retrieval_only else f"{sum(r['answer_ok'] for r in unans)}/{len(unans)}",
    }
    print("\nSUMMARY:", summary)

    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    print("Saved eval_results.json (read the answers of FAIL rows to diagnose them).")


if __name__ == "__main__":
    main()
