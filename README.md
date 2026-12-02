# Handbook Q&A: a RAG system built from scratch

A small retrieval-augmented generation (RAG) system that answers questions about a company handbook,
with cited sources and a refusal when the answer isn't in the documents. Built without a RAG framework
to understand every moving part. [Add 1 sentence about why you built it.]

## How it works
1. **Index (once):** split the handbook into paragraph chunks and embed each chunk with `[embedding model]`.
2. **Retrieve (per question):** embed the question, rank chunks by cosine similarity, keep the top `k`.
3. **Augment:** build a prompt with instructions, numbered sources and the question.
4. **Generate:** call `[generation model]`; the answer cites sources like `[1]` or says it doesn't know.

## Setup
```
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
python -m pip install -r requirements.txt
# set your key as an environment variable (never commit it)
#   PowerShell: $env:GEMINI_API_KEY="your-key"
```

## Usage
```
python rag.py "How long is parental leave?"
python eval.py            # run the evaluation set
python eval.py 3          # same, with top_k = 3
```

## Evaluation
11 questions (9 answerable, 2 deliberately not in the document). Crude phrase-matching metrics.

| Setup | Retrieval hit | Answer correct | Correct refusals |
|---|---|---|---|
| top_k = [ ] | [ ] / 9 | [ ] / 9 | [ ] / 2 |
| top_k = [ ] | [ ] / 9 | [ ] / 9 | [ ] / 2 |

**What I learned:** [2-3 sentences: what failed, whether it was retrieval or generation, what changed the numbers.]

## Design decisions
- **Chunking:** by paragraph, because [reason]. Fixed-size chunks sometimes cut facts in half.
- **Top-k:** [your choice and why].
- **Guardrail prompt:** answers only from sources, cites them, refuses when the answer is missing.
- **Retries:** exponential backoff on 503/429 errors from the API.

## Limitations
- Tiny document and tiny evaluation set; results are indicative, not conclusive.
- Evaluation matches phrases, so a correct answer worded differently can be marked wrong.
- Similarity scores don't indicate relevance, so there is no "nothing relevant" detection beyond the prompt.
- The vector store is an in-memory array, not a vector database.

## Next steps
Vector database, hybrid search (keyword + embeddings), reranking, better evaluation (LLM-as-judge).
