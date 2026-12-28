import argparse
from pathlib import Path

import pandas as pd

from src.bm25 import BM25Retrieval
from src.hybrid_search import HybridSearch
from src.preprocessing import preprocess_text
from src.semantic_retrieval import SemanticRetrieval

ROOT = Path(__file__).resolve().parents[1]

def parse_relevant_doc_ids(value):
    if pd.isna(value):
        return set()
    return {
        doc_id.strip()
        for doc_id in str(value).replace(",", "|").split("|")
        if doc_id.strip()
    }

def calculate_metrics(ranked_doc_ids, relevant_doc_ids, top_k):
    ranked = ranked_doc_ids[:top_k]
    relevant = set(relevant_doc_ids)
    hits = [rank for rank, doc_id in enumerate(ranked, start=1) if doc_id in relevant]

    precision = len(hits) / top_k
    recall = len(hits) / len(relevant) if relevant else 0.0
    reciprocal_rank = 1 / hits[0] if hits else 0.0
    average_precision = (
        sum(position / rank for position, rank in enumerate(hits, start=1))
        / len(relevant)
        if relevant
        else 0.0
    )
    return {
        f"precision@{top_k}": precision,
        f"recall@{top_k}": recall,
        "mrr": reciprocal_rank,
        f"map@{top_k}": average_precision,
    }


def evaluate(dataset_path, queries_path, top_k, rrf_k=60):
    if top_k < 1:
        raise ValueError("top_k harus minimal 1.")

    dataset = pd.read_csv(dataset_path)
    queries = pd.read_csv(queries_path)
    required_query_columns = {"query_id", "query_text", "relevant_doc_ids"}
    missing_columns = required_query_columns.difference(queries.columns)
    if missing_columns:
        raise ValueError(
            f"Kolom evaluasi tidak ditemukan: {', '.join(sorted(missing_columns))}"
        )
    if queries.empty:
        raise ValueError("File evaluasi tidak memiliki query.")

    document_ids = set(dataset["doc_id"].astype(str))
    judgments = {}
    for row in queries.itertuples(index=False):
        query_id = str(row.query_id)
        query_text = str(row.query_text).strip()
        relevant_doc_ids = parse_relevant_doc_ids(row.relevant_doc_ids)
        if not query_text or not relevant_doc_ids:
            raise ValueError(
                f"Query {query_id} tidak memiliki teks atau label relevansi."
            )
        unknown_ids = relevant_doc_ids.difference(document_ids)
        if unknown_ids:
            raise ValueError(
                f"Query {query_id} berisi doc_id yang tidak ada: "
                f"{', '.join(sorted(unknown_ids))}"
            )
        judgments[query_id] = (query_text, relevant_doc_ids)

    bm25 = BM25Retrieval(dataset_path)
    semantic = SemanticRetrieval(dataset_path)
    hybrid = HybridSearch(
        dataset_path,
        bm25_retrieval=bm25,
        semantic_retrieval=semantic,
        rrf_k=rrf_k,
    )

    method_metrics = {}
    per_query_rows = []
    for query_id, (query_text, relevant_doc_ids) in judgments.items():
        clean_query = preprocess_text(query_text)
        result_sets = {
            "BM25": bm25.search(clean_query.split(), top_k=top_k),
            "Semantic Search": semantic.search(query_text, top_k=top_k),
            "Hybrid RRF": hybrid.search(query_text, top_k=top_k)["hybrid"],
        }

        for method, results in result_sets.items():
            ranked_doc_ids = [str(result["doc_id"]) for result in results]
            metrics = calculate_metrics(ranked_doc_ids, relevant_doc_ids, top_k)
            method_metrics.setdefault(method, []).append(metrics)
            per_query_rows.append(
                {
                    "query_id": query_id,
                    "query_text": query_text,
                    "method": method,
                    "relevant_doc_ids": "|".join(sorted(relevant_doc_ids)),
                    "ranked_doc_ids": "|".join(ranked_doc_ids),
                    **metrics,
                }
            )

    metric_names = list(next(iter(next(iter(method_metrics.values())))).keys())
    summary_rows = []
    for method, rows in method_metrics.items():
        summary_rows.append(
            {
                "method": method,
                **{
                    metric: sum(row[metric] for row in rows) / len(rows)
                    for metric in metric_names
                },
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(per_query_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluasi BM25, Semantic Search, dan Hybrid RRF."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "dataset_preprocessed.csv",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=ROOT / "evaluation" / "queries.csv",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()

    summary, per_query = evaluate(args.dataset, args.queries, args.top_k, args.rrf_k)
    metrics_path = ROOT / "evaluation" / "metrics.csv"
    per_query_path = ROOT / "evaluation" / "per_query_results.csv"
    summary.to_csv(metrics_path, index=False)
    per_query.to_csv(per_query_path, index=False)

    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nHasil per query: {per_query_path}")
    print(f"Ringkasan metrik: {metrics_path}")
    print("\nPeringkat Top-K per query:")
    print(per_query[["query_id", "method", "ranked_doc_ids"]].to_string(index=False))


if __name__ == "__main__":
    main()
    
    
# Default: K=5 dan rrf_k=60
# python -m evaluation.evaluate

# Custom K dan rrf_k
# python -m evaluation.evaluate --top-k 10 --rrf-k 60