"""Minimal RAG built from scratch: chunk -> embed -> retrieve -> prompt -> generate.

Usage:
    python rag.py "How long is parental leave?"
Or import it:
    from rag import load_rag
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
from google import genai
from google.genai import errors

EMBED_MODEL = "gemini-embedding-001"  # use the embedding model name that worked for you
GEN_MODEL = os.environ.get("GEN_MODEL", "gemini-3.5-flash")  # or set the GEN_MODEL environment variable
TOP_K = 3

DATA_PATH = Path(__file__).parent / "data" / "handbook.txt"

client = genai.Client()  # reads GEMINI_API_KEY from the environment


def with_retry(call, tries=5):
    """Retry on temporary errors (503 overloaded, 429 rate limit) with exponential backoff."""
    for attempt in range(tries):
        try:
            return call()
        except (errors.ServerError, errors.ClientError) as e:
            if getattr(e, "code", None) == 429 and "PerDay" in str(e):
                raise RuntimeError(
                    "Daily free-tier quota used up for this model. Switch GEN_MODEL to another "
                    "model (quotas are per model), use --retrieval-only, or wait for the daily reset."
                ) from e
            retryable = isinstance(e, errors.ServerError) or getattr(e, "code", None) == 429
            if not retryable or attempt == tries - 1:
                raise
            wait = 2 ** attempt * 2
            print(f"  (temporary error {getattr(e, 'code', '')}, retrying in {wait}s...)")
            time.sleep(wait)


def embed(texts, batch=50):
    out = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        result = with_retry(lambda: client.models.embed_content(model=EMBED_MODEL, contents=part))
        out.extend(e.values for e in result.embeddings)
    return np.array(out)


def chunk_by_paragraph(text):
    return [p.strip() for p in text.split("\n\n") if p.strip()]


class RAG:
    def __init__(self, text, top_k=TOP_K):
        self.top_k = top_k
        self.chunks = chunk_by_paragraph(text)
        self.vectors = embed(self.chunks)  # indexing: done once

    def retrieve(self, query):
        q = embed([query])[0]
        scores = self.vectors @ q / (np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(q))
        top = np.argsort(scores)[::-1][:self.top_k]
        return [{"index": int(i), "score": float(scores[i]), "text": self.chunks[i]} for i in top]

    def build_prompt(self, query, retrieved):
        context = "\n\n".join(f"[{n}] {r['text']}" for n, r in enumerate(retrieved, start=1))
        return f"""You are a helpful assistant answering questions about a company handbook.
Answer using ONLY the numbered sources below.
If the sources do not contain the answer, say "I don't know based on the provided documents."
After each fact, cite the source number in square brackets, like [1].

Sources:
{context}

Question: {query}
Answer:"""

    def answer(self, query):
        retrieved = self.retrieve(query)
        prompt = self.build_prompt(query, retrieved)
        response = with_retry(lambda: client.models.generate_content(model=GEN_MODEL, contents=prompt))
        return {"answer": response.text or "", "retrieved": retrieved}


def load_rag(top_k=TOP_K):
    return RAG(DATA_PATH.read_text(encoding="utf-8"), top_k)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How many days a week can I work remotely?"
    rag = load_rag()
    result = rag.answer(question)
    print("RETRIEVED:")
    for r in result["retrieved"]:
        print(f"  chunk {r['index']}  score {r['score']:.3f}  | {r['text'].splitlines()[0][:60]}")
    print("\nANSWER:\n" + result["answer"])
