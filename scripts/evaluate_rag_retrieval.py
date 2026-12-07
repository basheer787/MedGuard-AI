"""Compare local RAG retrieval providers on a tiny synthetic relevance set."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.services.rag import embed_texts


CORPUS = [
    ("refund", "Refunds are processed within five business days after an approved return."),
    ("delivery", "Delivery tracking shows a package delayed in transit or not yet delivered."),
    ("payment", "A duplicate card charge is a billing issue; contact the payments team."),
    ("account", "Change an account password in profile settings using the password reset link."),
    ("defect", "For a defective headset or broken microphone, request a replacement."),
    ("returns", "Items may be returned within thirty days if they are unused and in original packaging."),
    ("support", "Customer support is available weekdays by email and live chat."),
    ("shipping", "Standard shipping usually takes three to five business days."),
]
QUERIES = [
    ("How long until my money is returned after an approved return?", "refund"),
    ("My package has not arrived and is delayed in transit.", "delivery"),
    ("The store charged my card two times.", "payment"),
    ("Where do I reset my login password?", "account"),
    ("¿Cuánto tarda en procesarse un reembolso?", "refund"),
    ("The headset microphone stopped working; can I get another one?", "defect"),
]


def evaluate(provider: str) -> dict:
    os.environ["RAG_EMBEDDING_PROVIDER"] = provider
    documents = [text for _, text in CORPUS]
    queries = [text for text, _ in QUERIES]
    vectors = np.asarray(embed_texts(documents + queries), dtype="float32")
    doc_vectors, query_vectors = vectors[:len(documents)], vectors[len(documents):]
    reciprocal_ranks, hit_at_1, hit_at_3 = [], 0, 0
    cases = []
    for index, (question, target) in enumerate(QUERIES):
        ranking = np.argsort(doc_vectors @ query_vectors[index])[::-1]
        ranked_ids = [CORPUS[int(item)][0] for item in ranking]
        rank = ranked_ids.index(target) + 1
        reciprocal_ranks.append(1 / rank)
        hit_at_1 += rank == 1
        hit_at_3 += rank <= 3
        cases.append({"question": question, "expected_source": target,
                      "rank": rank, "top_source": ranked_ids[0]})
    return {"provider": provider, "queries": len(QUERIES),
            "recall_at_1": round(hit_at_1 / len(QUERIES), 4),
            "recall_at_3": round(hit_at_3 / len(QUERIES), 4),
            "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
            "cases": cases}


def main() -> None:
    results = {
        "dataset": "hand-authored synthetic policy/support retrieval pairs",
        "limitations": "Six queries and eight short chunks only; these scores are a smoke benchmark, not a production relevance estimate.",
        "methods": [evaluate("hashing"), evaluate("sentence-transformers")],
    }
    output = ROOT / "reports/rag_retrieval_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
