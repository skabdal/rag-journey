"""Day 6: replace the numpy index with a vector database (Chroma).

Put this file in your rag-journey folder (next to rag.py) and the three .txt files in data/.
Setup:  python -m pip install chromadb
Run:    python day6_vectordb.py
"""
from pathlib import Path

import chromadb

from rag import chunk_by_paragraph, embed  # reuse your Day 4/5 building blocks

DATA_DIR = Path(__file__).parent / "data"
DB_PATH = str(Path(__file__).parent / "chroma_db")
COLLECTION = "company_docs"
YEARS = {"hr_faq_2024.txt": 2024}  # every other file defaults to 2026


def load_chunks():
    ids, docs, metas = [], [], []
    for path in sorted(DATA_DIR.glob("*.txt")):
        for n, chunk in enumerate(chunk_by_paragraph(path.read_text(encoding="utf-8"))):
            ids.append(f"{path.stem}-{n}")
            docs.append(chunk)
            metas.append({
                "source": path.name,
                "section": chunk.splitlines()[0][:60],
                "year": YEARS.get(path.name, 2026),
            })
    return ids, docs, metas


def get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)  # saved to disk in ./chroma_db
    ids, docs, metas = load_chunks()
    collection = client.get_or_create_collection(name=COLLECTION, metadata={"hnsw:space": "cosine"})
    if collection.count() != len(ids):  # first run, or documents were added/removed
        client.delete_collection(COLLECTION)
        collection = client.create_collection(name=COLLECTION, metadata={"hnsw:space": "cosine"})
        vectors = embed(docs)
        collection.add(ids=ids, documents=docs, embeddings=vectors.tolist(), metadatas=metas)
        print(f"Indexed {len(ids)} chunks from {len(set(m['source'] for m in metas))} files.")
    else:
        print(f"Loaded {collection.count()} chunks from disk (no embedding calls for the documents).")
    return collection


def search(collection, query, k=3, where=None):
    q_vec = embed([query])[0].tolist()
    res = collection.query(query_embeddings=[q_vec], n_results=k, where=where)
    print(f"\nQUERY: {query}" + (f"    filter={where}" if where else ""))
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        similarity = 1 - dist  # with the cosine space, distance = 1 - cosine similarity
        print(f"  sim {similarity:.3f} | {meta['source']} ({meta['year']}) | {meta['section']}")
    return res


if __name__ == "__main__":
    col = get_collection()

    search(col, "How many sick days do I get?")
    search(col, "How many days a week can I work from home?")
    search(col, "How many days a week can I work from home?", where={"year": {"$gte": 2026}})
    search(col, "What is the daily meal limit when travelling?")
    search(col, "How quickly must I report a lost laptop?")
    search(col, "How quickly must I report a lost laptop?", where={"source": "engineering_handbook.txt"})
    search(col, "What is the company dress code?")

    # Your turn: add 2 queries of your own, including one where two documents disagree.
    # To rebuild the database after editing a document, delete the chroma_db folder.
