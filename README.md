# Hybrid RAG Assistant

Hybrid RAG CLI over operations runbooks (`data/sample_runbook.txt`) combining BM25 lexical search, cosine vector search, Reciprocal Rank Fusion (RRF), and citation-grounded generation.

## Setup
- `uv venv`
- `.venv\Scripts\Activate.ps1`
- `uv pip install -r requirements.txt`

## Providers (.env)
- `GEMINI_API_KEY=your_key_here`
- `EMBED_PROVIDER=gemini` (or `ollama`)
- `GEN_PROVIDER=gemini` (or `ollama`)

## Run
- `python src/ingest.py`
- `python src/retrieve.py "restart Node Manager bitools status" --top-k 2`
- `python src/answer.py "How do I recover Node Manager and verify BI status?" --top-k 2`

## Evaluation

Run the retrieval benchmark:

```bash
python -m src.eval
```

Current baseline (`data/sample_runbook.txt`, `top_k=3`):
- **Recall@3:** `1.00` (2/2)
- **MRR@3:** `0.75`
