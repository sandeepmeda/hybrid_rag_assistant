from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()

INDEX_PATH = Path(os.getenv("INDEX_PATH", "artifacts/index.json"))
TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def load_index(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Index not found: {path}. Run `python src/ingest.py` first.")
    records = json.loads(path.read_text(encoding="utf-8"))
    if not records:
        raise RuntimeError(f"Index at {path} is empty.")
    return records


def bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    tokenized_docs = [tokenize(d) for d in docs]
    doc_lens = [len(t) for t in tokenized_docs]
    avgdl = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
    n_docs = len(docs)

    doc_freqs: Counter[str] = Counter()
    term_freqs: list[Counter[str]] = []
    for tokens in tokenized_docs:
        tf = Counter(tokens)
        term_freqs.append(tf)
        for term in tf:
            doc_freqs[term] += 1

    q_tokens = tokenize(query)
    scores = [0.0] * n_docs

    for term in q_tokens:
        df = doc_freqs.get(term, 0)
        if df == 0:
            continue
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for i, tf in enumerate(term_freqs):
            f = tf.get(term, 0)
            if f == 0:
                continue
            denom = f + k1 * (1.0 - b + b * (doc_lens[i] / avgdl))
            scores[i] += idf * ((f * (k1 + 1.0)) / denom)

    return scores


def embed_query(query: str, provider: str, model_name: str) -> np.ndarray:
    provider = provider.strip().lower()
    if provider == "gemini":
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is missing in .env.")
        from google import genai

        client = genai.Client()
        try:
            result = client.models.embed_content(model=model_name, contents=query)
            if not result.embeddings:
                raise RuntimeError("Gemini returned empty embeddings for query.")
            vec = np.array(result.embeddings[0].values, dtype=np.float32)
        finally:
            client.close()
        return vec

    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is missing in .env.")
        from openai import OpenAI

        client = OpenAI()
        resp = client.embeddings.create(model=model_name, input=[query])
        return np.array(resp.data[0].embedding, dtype=np.float32)

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        prompt = f"search_query: {query}" if "nomic-embed-text" in model_name.lower() else query
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{base_url}/api/embed",
                json={"model": model_name, "input": [prompt]},
            )
            resp.raise_for_status()
            payload = resp.json()
        return np.array(payload["embeddings"][0], dtype=np.float32)

    raise ValueError(f"Unsupported embedding provider in index: {provider!r}")


def cosine_scores(query_vec: np.ndarray, doc_vecs: np.ndarray) -> list[float]:
    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0.0:
        return [0.0] * len(doc_vecs)
    q_unit = query_vec / q_norm

    d_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    safe_norms = np.where(d_norms == 0.0, 1.0, d_norms)
    d_unit = doc_vecs / safe_norms

    sims = d_unit @ q_unit
    return [float(s) for s in sims]


def ranked_ids_from_scores(ids: list[str], scores: list[float]) -> list[str]:
    order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
    return [ids[i] for i in order]


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


def hybrid_retrieve(query: str, top_k: int = 3, rrf_k: int = 60) -> list[dict]:
    records = load_index(INDEX_PATH)
    ids = [r["id"] for r in records]
    texts = [r["text"] for r in records]
    doc_vecs = np.array([r["embedding"] for r in records], dtype=np.float32)

    # Match the provider/model used when building artifacts/index.json
    provider = records[0].get("embedding_provider") or os.getenv("EMBED_PROVIDER", "gemini")
    model_name = records[0].get("embedding_model") or os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")

    query_vec = embed_query(query, provider=provider, model_name=model_name)
    if query_vec.shape[0] != doc_vecs.shape[1]:
        raise ValueError(
            f"Query embedding dim ({query_vec.shape[0]}) != index dim ({doc_vecs.shape[1]}). Re-run ingest."
        )

    lex_scores = bm25_scores(query, texts)
    vec_scores = cosine_scores(query_vec, doc_vecs)

    bm25_rank = ranked_ids_from_scores(ids, lex_scores)
    vec_rank = ranked_ids_from_scores(ids, vec_scores)
    fused = rrf_fuse([bm25_rank, vec_rank], k=rrf_k)

    by_id = {r["id"]: r for r in records}
    bm25_pos = {doc_id: idx + 1 for idx, doc_id in enumerate(bm25_rank)}
    vec_pos = {doc_id: idx + 1 for idx, doc_id in enumerate(vec_rank)}

    results: list[dict] = []
    for doc_id, rrf_score in fused[:top_k]:
        rec = by_id[doc_id]
        results.append(
            {
                "id": doc_id,
                "rrf_score": round(rrf_score, 6),
                "bm25_rank": bm25_pos[doc_id],
                "vec_rank": vec_pos[doc_id],
                "text": rec["text"],
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid BM25 + Vector RRF retrieval")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--top-k", type=int, default=3, help="Number of results to return")
    args = parser.parse_args()

    hits = hybrid_retrieve(args.query, top_k=args.top_k)
    for i, hit in enumerate(hits, start=1):
        print(
            f"[{i}] {hit['id']} | rrf={hit['rrf_score']} "
            f"(bm25=#{hit['bm25_rank']}, vec=#{hit['vec_rank']})"
        )
        print(hit["text"])
        print("-" * 60)


if __name__ == "__main__":
    main()
