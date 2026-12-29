from __future__ import annotations

import argparse
import os
from dotenv import load_dotenv
import httpx

from retrieve import hybrid_retrieve

load_dotenv()

SYSTEM_PROMPT = """You are an operations runbook assistant.
Answer strictly using the provided context chunks.
Rules:
- Cite the chunk ID inline for every factual claim, e.g. [chunk_0].
- Do not invent scripts, ports, flags, or recovery steps not present in the context.
- If the context does not contain the answer, say so clearly.
- Keep the response concise and actionable."""


def build_context(hits: list[dict]) -> str:
    blocks = []
    for h in hits:
        blocks.append(f"[{h['id']}] (rrf={h['rrf_score']})\n{h['text']}")
    return "\n\n".join(blocks)


def generate_with_gemini(prompt: str, model: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is missing in .env.")

    from google import genai

    client = genai.Client()
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config={"system_instruction": SYSTEM_PROMPT, "temperature": 0.2},
        )
        return (response.text or "").strip()
    finally:
        client.close()


def generate_with_ollama(prompt: str, model: str) -> str:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "stream": False,
                "options": {"temperature": 0.2},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        resp.raise_for_status()
        payload = resp.json()
    return (payload.get("message", {}).get("content") or "").strip()


def answer_query(query: str, top_k: int = 3) -> tuple[str, list[dict]]:
    hits = hybrid_retrieve(query, top_k=top_k)
    context = build_context(hits)
    user_prompt = f"Question:\n{query}\n\nContext:\n{context}"

    provider = os.getenv("GEN_PROVIDER", "gemini").strip().lower()
    if provider == "ollama":
        model = os.getenv("OLLAMA_GEN_MODEL", "llama3.2")
        answer = generate_with_ollama(user_prompt, model=model)
    elif provider == "gemini":
        model = os.getenv("GEMINI_GEN_MODEL", "gemini-2.5-flash")
        answer = generate_with_gemini(user_prompt, model=model)
    else:
        raise ValueError(f"Unsupported GEN_PROVIDER: {provider!r}. Use gemini or ollama.")

    return answer, hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounded hybrid RAG answerer")
    parser.add_argument("query", help="Question to answer from the runbook")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    args = parser.parse_args()

    answer, hits = answer_query(args.query, top_k=args.top_k)
    print(answer)
    print("\nSources used:", ", ".join(h["id"] for h in hits))


if __name__ == "__main__":
    main()
