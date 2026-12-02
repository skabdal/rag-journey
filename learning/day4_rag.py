"""A minimal RAG system built from scratch: chunk -> embed -> retrieve -> prompt -> generate."""
import time

import numpy as np
from google import genai
from google.genai import errors

client = genai.Client()  # reads GEMINI_API_KEY from the environment

EMBED_MODEL = "gemini-embedding-001"  # the embedding model from Day 2
GEN_MODEL = "gemini-2.5-flash"        # use the generation model name from Day 1
TOP_K = 2                             # how many chunks to retrieve


def with_retry(call, tries=5):
    """Retry on temporary errors (503 overloaded, 429 rate limit), waiting longer each time."""
    for attempt in range(tries):
        try:
            return call()
        except (errors.ServerError, errors.ClientError) as e:
            retryable = isinstance(e, errors.ServerError) or getattr(e, "code", None) == 429
            if not retryable or attempt == tries - 1:
                raise
            wait = 2 ** attempt * 2
            print(f"  (temporary error {getattr(e, 'code', '')}, retrying in {wait}s...)")
            time.sleep(wait)

# Optional: point this at your own .txt file (blank lines separate paragraphs).
DOC_PATH = None

DOC = """Zorvex Inc. Employee Handbook

1. Remote Work
Employees may work remotely up to 3 days per week. Fridays are mandatory in-office days for all teams. Exceptions require written approval from a department head. Remote employees must be reachable on the company chat between 10 am and 4 pm local time and must attend all scheduled team meetings by video.

2. Leave
Full-time employees receive 12 days of paid sick leave per year. Unused sick leave does not carry over. Parental leave is 24 weeks of fully paid leave for the primary caregiver and 8 weeks for the secondary caregiver. Parental leave can be taken at any time within the first year after the birth or adoption, and may be split into two blocks with manager approval.

3. Travel and Expenses
Business travel must be booked through the company travel portal at least 14 days in advance. The daily meal limit while travelling is $40, and alcohol is not reimbursable. Expense claims must be submitted within 30 days of the purchase, with receipts attached. Claims submitted after 30 days are rejected unless a director approves an exception.

4. IT and Security
Passwords must be changed every 90 days and must be at least 14 characters long. Multi-factor authentication is required for all company systems. A lost or stolen laptop must be reported to the security team within 2 hours of discovery. Employees must never install unapproved software on company devices, and all company laptops use full-disk encryption.

5. Holidays and Office Hours
The company observes 11 public holidays per year, listed on the intranet each January. The office is open from 8 am to 7 pm on weekdays, and the building is closed on weekends. Employees who need weekend access must request a temporary badge from the facilities team at least 2 days in advance.
"""


# ---------- Building blocks ----------
def embed(texts, batch=50):
    out = []
    for i in range(0, len(texts), batch):
        result = with_retry(lambda: client.models.embed_content(
            model=EMBED_MODEL, contents=texts[i:i + batch]))
        out.extend(e.values for e in result.embeddings)
    return np.array(out)


def chunk_by_paragraph(text):
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def cosine_scores(query_vec, matrix):
    """Cosine similarity between one vector and every row of a matrix."""
    return matrix @ query_vec / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec))


# ---------- Indexing (done once, offline) ----------
text = open(DOC_PATH, encoding="utf-8").read() if DOC_PATH else DOC
chunks = chunk_by_paragraph(text)
chunk_vectors = embed(chunks)
print(f"Indexed {len(chunks)} chunks, {chunk_vectors.shape[1]} dimensions each.\n")


# ---------- Query time ----------
def retrieve(query, k=TOP_K):
    q_vec = embed([query])[0]
    scores = cosine_scores(q_vec, chunk_vectors)
    top = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i]), chunks[i]) for i in top]


def build_prompt(query, retrieved):
    context = "\n\n".join(f"[{n}] {chunk}" for n, (_, _, chunk) in enumerate(retrieved, start=1))
    return f"""You are a helpful assistant answering questions about a company handbook.
Answer using ONLY the numbered sources below.
If the sources do not contain the answer, say "I don't know based on the provided documents."
After each fact, cite the source number in square brackets, like [1].

Sources:
{context}

Question: {query}
Answer:"""


def answer(query, k=TOP_K, show_chunks=True):
    retrieved = retrieve(query, k)
    if show_chunks:
        print("RETRIEVED:")
        for idx, score, chunk in retrieved:
            first_line = chunk.split("\n")[0][:60]
            print(f"  chunk {idx}  score {score:.3f}  | {first_line}")
    prompt = build_prompt(query, retrieved)
    response = with_retry(lambda: client.models.generate_content(
        model=GEN_MODEL, contents=prompt))
    return response.text


if __name__ == "__main__":
    demo_questions = [
        "How many days a week can I work remotely, and when must I be reachable?",
        "How long is parental leave for the secondary caregiver?",
        "What should I do if my laptop is stolen while I'm on a business trip?",
        "What is the company dress code?",  # NOT in the document on purpose
    ]
    for q in demo_questions:
        print("=" * 70)
        print("QUESTION:", q)
        print(answer(q))
        print()

    # Optional interactive mode: uncomment to ask your own questions.
    # while True:
    #     q = input("\nAsk a question (or press Enter to quit): ").strip()
    #     if not q:
    #         break
    #     print(answer(q))
