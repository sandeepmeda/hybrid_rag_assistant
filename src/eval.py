from __future__ import annotations

from src.retrieve import hybrid_retrieve

EVAL_CASES = [
    {"query": "RCU schemas", "expected_chunk": "chunk_1"},
    {"query": "Node Manager status", "expected_chunk": "chunk_1"},
]


def run_eval(top_k: int = 3) -> None:
    hits_at_k = 0
    mrr_total = 0.0

    for case in EVAL_CASES:
        results = hybrid_retrieve(case["query"], top_k=top_k)
        ids = [r["id"] for r in results]

        if case["expected_chunk"] in ids:
            hits_at_k += 1
            rank = ids.index(case["expected_chunk"]) + 1
            mrr_total += 1.0 / rank
        else:
            rank = None

        print(f"query={case['query']!r} expected={case['expected_chunk']} rank={rank} top_ids={ids}")

    total = len(EVAL_CASES)
    print(f"\nRecall@{top_k}: {hits_at_k}/{total} ({hits_at_k / total:.2f})")
    print(f"MRR@{top_k}: {mrr_total / total:.2f}")


if __name__ == "__main__":
    run_eval(top_k=3)
