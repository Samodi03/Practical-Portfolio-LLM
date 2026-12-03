import json
from pathlib import Path
from statistics import mean

from rag_pipeline import retrieve_documents


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "evaluation" / "questions.json"
RESULTS_PATH = BASE_DIR / "evaluation" / "results.json"


def is_relevant(hit, source: str, pages: set[int]) -> bool:
    metadata = hit.document.metadata
    try:
        page = int(metadata.get("page"))
    except (TypeError, ValueError):
        return False
    return metadata.get("source") == source and page in pages


def evaluate_mode(questions: list[dict], source: str, mode: str) -> dict:
    rows = []
    for item in questions:
        hits, latency_ms = retrieve_documents(item["question"], k=5, mode=mode)
        relevant_pages = set(item["supporting_pages"])
        relevant_ranks = [
            rank
            for rank, hit in enumerate(hits, start=1)
            if is_relevant(hit, source, relevant_pages)
        ]
        first_relevant_rank = min(relevant_ranks, default=None)
        rows.append(
            {
                "id": item["id"],
                "recall_at_5": int(first_relevant_rank is not None),
                "reciprocal_rank": (
                    1 / first_relevant_rank if first_relevant_rank is not None else 0
                ),
                "latency_ms": round(latency_ms, 2),
                "first_relevant_rank": first_relevant_rank,
            }
        )

    return {
        "recall_at_5": round(mean(row["recall_at_5"] for row in rows), 4),
        "mrr": round(mean(row["reciprocal_rank"] for row in rows), 4),
        "mean_retrieval_latency_ms": round(mean(row["latency_ms"] for row in rows), 2),
        "questions": rows,
    }


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    results = {
        "dataset": str(DATASET_PATH.relative_to(BASE_DIR)),
        "note": (
            "Retrieval metrics only; answer correctness requires human scoring "
            "against each reference answer."
        ),
        "modes": {
            mode: evaluate_mode(dataset["questions"], dataset["supporting_document"], mode)
            for mode in ("dense", "hybrid")
        },
    }
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
