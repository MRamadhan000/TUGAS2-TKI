# evaluation/evaluate_hybrid.py
# Opsi 1: Hybrid Search (BM25 + Semantic Search) dengan RRF
# RRF(d) = sum( 1 / (k + rank_i(d)) )
#
# Jalankan: python -m evaluation.evaluate_hybrid --top-k 5 --rrf-k 60

import argparse
import sys
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console(record=True)

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def load_data(dataset_path, queries_path):
    dataset = pd.read_csv(dataset_path, dtype={"doc_id": str})
    queries = pd.read_csv(queries_path)

    for name, df, required in (
        ("dataset", dataset, {"doc_id", "title", "content"}),
        ("queries", queries, {"query_id", "query_text", "relevant_doc_ids"}),
    ):
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Kolom {name} tidak ditemukan: {missing}")

    queries["relevant_doc_ids"] = queries["relevant_doc_ids"].apply(
        lambda value: set()
        if pd.isna(value)
        else {x.strip() for x in str(value).replace(",", "|").split("|") if x.strip()}
    )

    dataset_ids = set(dataset["doc_id"])
    for _, row in queries.iterrows():
        relevant = row["relevant_doc_ids"]
        if not relevant:
            raise ValueError(f"Query {row['query_id']} belum memiliki dokumen relevan.")
        if relevant - dataset_ids:
            raise ValueError(
                f"Query {row['query_id']} punya ID tidak dikenal: {relevant - dataset_ids}"
            )

    return dataset, queries


def build_systems(dataset_path):
    from bm25 import BM25Retrieval
    from semantic_retrieval import SemanticRetrieval

    try:
        from preprocessing import preprocess_text
    except ImportError:
        from preprocess import preprocess_text

    bm25 = BM25Retrieval(str(dataset_path))
    semantic = SemanticRetrieval(str(dataset_path))

    methods = {
        "BM25": lambda q, k: bm25.search(preprocess_text(q).split(), top_k=k),
        "Semantic Search": lambda q, k: semantic.search(q, top_k=k),
    }
    return bm25, semantic, methods


def calculate_metrics(ranked_ids, relevant, top_k):
    hits = [
        rank
        for rank, doc_id in enumerate(ranked_ids[:top_k], start=1)
        if doc_id in relevant
    ]
    ap = sum(n / rank for n, rank in enumerate(hits, start=1))

    return {
        f"precision@{top_k}": len(hits) / top_k,
        f"recall@{top_k}": len(hits) / len(relevant),
        "mrr": 1 / hits[0] if hits else 0.0,
        f"map@{top_k}": ap / min(len(relevant), top_k),
    }


def run_evaluation(queries, methods, top_k):
    rows = []
    for _, row in queries.iterrows():
        for name, search in methods.items():
            results = search(str(row["query_text"]), top_k)
            ids = [str(item["doc_id"]) for item in results][:top_k]
            rows.append({
                "query_id": str(row["query_id"]),
                "query_text": str(row["query_text"]),
                "method": name,
                "ranked_doc_ids": "|".join(ids),
                **calculate_metrics(ids, row["relevant_doc_ids"], top_k),
            })

    results_df = pd.DataFrame(rows)
    metrics = [f"precision@{top_k}", f"recall@{top_k}", "mrr", f"map@{top_k}"]
    summary_df = (
        results_df.groupby("method", sort=False)[metrics].mean().reset_index()
    )
    return results_df, summary_df


def show_summary(summary_df, top_k, title):
    table = Table(title=title)
    table.add_column("Metode", style="cyan")
    metrics = list(summary_df.columns[1:])
    for name in (f"Precision@{top_k}", f"Recall@{top_k}", "MRR", f"MAP@{top_k}"):
        table.add_column(name, justify="center")

    for _, row in summary_df.iterrows():
        table.add_row(row["method"], *[f"{row[m]:.4f}" for m in metrics])
    console.print(table)

    for metric in metrics:
        best = summary_df[metric].max()
        winners = summary_df.loc[summary_df[metric] == best, "method"]
        console.print(f"- {metric} tertinggi: [bold]{', '.join(winners)}[/bold] ({best:.4f})")


def show_rrf(hybrid, queries, top_k, count):
    for _, row in queries.head(count).iterrows():
        query = str(row["query_text"])
        table = Table(title=f"{row['query_id']}: {escape(query)}")
        for name in ("Rank", "Doc ID", "Judul", "Rank BM25", "Rank Semantic", "Skor RRF", "Relevan"):
            table.add_column(name)

        for rank, item in enumerate(hybrid.search(query, top_k=top_k)["hybrid"], start=1):
            table.add_row(
                str(rank),
                item["doc_id"],
                escape(str(item["title"])),
                str(item["bm25_rank"] or "-"),
                str(item["semantic_rank"] or "-"),
                f"{item['score']:.6f}",
                "✓" if item["doc_id"] in row["relevant_doc_ids"] else "",
            )
        console.print(table)


def save_outputs(results_df, summary_df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_dir / "per_query_results.csv", index=False)
    summary_df.to_csv(output_dir / "metrics.csv", index=False)
    console.print(f"\n[green]Hasil disimpan ke:[/green] {output_dir}")
    console.save_text(str(output_dir / "evaluation_output.txt"))


def parse_args():
    parser = argparse.ArgumentParser(description="Hybrid Search vs BM25 vs Semantic Search")
    parser.add_argument("--dataset", default=str(ROOT / "data" / "dataset_preprocessed.csv"))
    parser.add_argument("--queries", default=str(ROOT / "evaluation" / "queries.csv"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--examples", type=int, default=2)
    parser.add_argument("--output", default=str(ROOT / "evaluation" / "results" / "hybrid"))
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k harus lebih besar dari 0.")
    if args.examples < 0:
        parser.error("--examples tidak boleh negatif.")
    return args


def main():
    args = parse_args()
    dataset, queries = load_data(args.dataset, args.queries)
    bm25, semantic, methods = build_systems(args.dataset)

    from hybrid_search import HybridSearch

    hybrid = HybridSearch(
        args.dataset, bm25_retrieval=bm25, semantic_retrieval=semantic, rrf_k=args.rrf_k
    )
    methods["Hybrid (RRF)"] = lambda q, k: hybrid.search(q, top_k=k)["hybrid"]

    results_df, summary_df = run_evaluation(queries, methods, args.top_k)

    console.rule("OPSI 1: HYBRID SEARCH (RRF)")
    console.print(f"RRF(d) = Σ 1 / (k + rank_i(d)), dengan k = {args.rrf_k}")
    show_rrf(hybrid, queries, args.top_k, args.examples)
    show_summary(summary_df, args.top_k, f"Perbandingan 3 Metode ({len(queries)} query)")

    save_outputs(results_df, summary_df, args.output)


if __name__ == "__main__":
    main()