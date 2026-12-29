from pathlib import Path
import json
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

DATA_PATH = Path("data/sample_runbook.txt")
OUT_DIR = Path("artifacts")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[dict]:
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        piece = text[start:end].strip()
        if piece:
            chunks.append({"id": f"chunk_{idx}", "text": piece})
            idx += 1
        start += max(1, chunk_size - overlap)
    return chunks


def main() -> None:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise RuntimeError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is missing. Add it to .env before running ingest."
        )

    text = DATA_PATH.read_text(encoding="utf-8")
    chunks = chunk_text(text)
    texts = [c["text"] for c in chunks]

    model_name = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    client = genai.Client()
    try:
        result = client.models.embed_content(
            model=model_name,
            contents=texts,
        )
    finally:
        client.close()

    vectors = [emb.values for emb in result.embeddings]
    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"Expected {len(chunks)} embeddings, got {len(vectors)} (check model/aggregation behavior)."
        )

    records = [
        {
            "id": chunk["id"],
            "text": chunk["text"],
            "embedding": emb,
            "embedding_provider": "gemini",
            "embedding_model": model_name,
        }
        for chunk, emb in zip(chunks, vectors)
    ]

    out_file = OUT_DIR / "index.json"
    out_file.write_text(json.dumps(records), encoding="utf-8")
    print(f"Ingested {len(records)} chunks using gemini ({model_name}) -> {out_file}")


if __name__ == "__main__":
    main()
