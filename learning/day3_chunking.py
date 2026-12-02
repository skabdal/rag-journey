import numpy as np
from google import genai

client = genai.Client()  # reads GEMINI_API_KEY from the environment
EMBED_MODEL = "gemini-embedding-001"  # same name you used on Day 2

# A made-up handbook. Facts are spread across sections on purpose.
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

# (question, text that must appear in a retrieved chunk for it to count as a hit)
QUESTIONS = [
    ("How long is parental leave for the primary caregiver?", "24 weeks"),
    ("How quickly must I report a lost laptop?", "2 hours"),
    ("What is the daily meal limit when travelling?", "$40"),
    ("How often do passwords have to be changed?", "90 days"),
    ("How many paid sick days do I get?", "12 days"),
]


def embed(texts, batch=50):
    out = []
    for i in range(0, len(texts), batch):
        result = client.models.embed_content(model=EMBED_MODEL, contents=texts[i:i + batch])
        out.extend(e.values for e in result.embeddings)
    return np.array(out)


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------- Chunking strategies ----------
def fixed_chunks(text, size, overlap):
    """Cut every `size` characters, stepping forward by size - overlap."""
    assert overlap < size
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def paragraph_chunks(text):
    """One chunk per blank-line-separated block (keeps sentences intact)."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


CONFIGS = {
    "fixed 200, overlap 0": fixed_chunks(DOC, 200, 0),
    "fixed 200, overlap 40": fixed_chunks(DOC, 200, 40),
    "fixed 600, overlap 100": fixed_chunks(DOC, 600, 100),
    "fixed 1500, overlap 200": fixed_chunks(DOC, 1500, 200),
    "paragraph": paragraph_chunks(DOC),
}


def evaluate(name, chunks, q_vecs, show_example=True):
    vecs = embed(chunks)
    hit1 = hit3 = 0
    for (question, key), qv in zip(QUESTIONS, q_vecs):
        scores = [cosine(qv, v) for v in vecs]
        order = np.argsort(scores)[::-1]
        top = [chunks[i] for i in order[:3]]
        hit1 += key in top[0]
        hit3 += any(key in t for t in top)
        if show_example and question == QUESTIONS[1][0]:
            print(f"\n[{name}] top chunk for: {question}")
            print("  >>", top[0].replace("\n", " ")[:300])
    avg_len = sum(len(c) for c in chunks) / len(chunks)
    return len(chunks), avg_len, hit1, hit3


if __name__ == "__main__":
    print("Document length:", len(DOC), "characters")
    q_vecs = embed([q for q, _ in QUESTIONS])

    rows = []
    for name, chunks in CONFIGS.items():
        n, avg, h1, h3 = evaluate(name, chunks, q_vecs)
        rows.append((name, n, avg, h1, h3))

    total = len(QUESTIONS)
    print("\n" + "=" * 78)
    print(f"{'config':<26}{'chunks':>8}{'avg len':>10}{'hit@1':>10}{'hit@3':>10}")
    for name, n, avg, h1, h3 in rows:
        print(f"{name:<26}{n:>8}{avg:>10.0f}{f'{h1}/{total}':>10}{f'{h3}/{total}':>10}")

    # Your turn:
    # 1. Add 2 questions of your own to QUESTIONS (with a key phrase).
    # 2. Add a config, e.g. fixed_chunks(DOC, 400, 80).
    # 3. Find a question where a config fails, then print its chunks and see why.
