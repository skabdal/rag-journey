import numpy as np
from google import genai

client = genai.Client()  # reads GEMINI_API_KEY from the environment

# Embedding model name. If you get "not found", run list_embedding_models() below
# and paste a name that supports embedContent (without the "models/" prefix).
EMBED_MODEL = "gemini-embedding-001"


def list_embedding_models():
    for m in client.models.list():
        if "embedContent" in (m.supported_actions or []):
            print(m.name)


def embed(texts):
    """Turn a list of strings into a (n, dims) numpy array."""
    result = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    return np.array([e.values for e in result.embeddings])


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


sentences = [
    "Employees may work remotely up to 3 days per week.",
    "Refunds are issued within 14 days of purchase.",
    "The office closes at 6 pm on weekdays.",
    "Our cat loves sleeping on the warm laptop.",
    "To reset your password, click 'Forgot password' on the login page.",
    "Python is a popular programming language for data science.",
    "The company offers 24 weeks of paid parental leave.",
    "Pasta should be boiled in salted water for ten minutes.",
    "Customers can return items for their money back within two weeks.",
    "Machine learning models learn patterns from data.",
]


def keyword_score(query, text):
    """Naive baseline: how many words do the query and sentence share?"""
    q = set(query.lower().replace("?", "").split())
    t = set(text.lower().replace(".", "").split())
    return len(q & t)


def search(query, doc_vectors, top_k=3):
    q_vec = embed([query])[0]
    scores = [cosine_similarity(q_vec, d) for d in doc_vectors]
    ranked = sorted(zip(scores, sentences), reverse=True)[:top_k]

    print(f"\nQUERY: {query}")
    print("  Embedding search:")
    for score, text in ranked:
        print(f"    {score:.3f}  {text}")

    kw = sorted(((keyword_score(query, s), s) for s in sentences), reverse=True)[:top_k]
    print("  Keyword overlap (baseline):")
    for score, text in kw:
        print(f"    {score}      {text}")


if __name__ == "__main__":
    # Step 1: look at one embedding
    vectors = embed(sentences)
    print("Shape:", vectors.shape)          # (10, number_of_dimensions)
    print("First 5 numbers of sentence 0:", vectors[0][:5])

    # Step 2: compare a few pairs
    print("\nremote work vs cat:", round(cosine_similarity(vectors[0], vectors[3]), 3))
    print("refunds vs returns:", round(cosine_similarity(vectors[1], vectors[8]), 3))

    # Step 3: semantic search vs keyword search
    for q in [
        "Can I work from home?",
        "How do I get my money back?",
        "I forgot my login credentials",
    ]:
        search(q, vectors)

    # Step 4 (your turn): add your own queries and sentences above and
    # see where embedding search wins and where it fails.
