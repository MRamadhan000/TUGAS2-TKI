# evaluation/evaluate.py
# Poin 3: Perbandingan dengan Metode Klasik (BM25 vs Semantic Search)
# Poin 4: Evaluasi Precision@K, Recall@K, MRR, MAP@K
#
# Jalankan: python -m evaluation.evaluate-semantic-classic.py --top-k 5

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


# ============================================================
# MEMBACA DATA
# ============================================================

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


# ============================================================
# METODE RETRIEVAL
# ============================================================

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


# ============================================================
# METRIK
# ============================================================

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


# ============================================================
# TAMPILAN
# ============================================================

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


def show_examples(results_df, dataset, queries, top_k, count):
    """Menampilkan query dengan hasil BM25 dan Semantic yang paling berbeda."""
    documents = dataset.set_index("doc_id")
    ids = {
        (r["query_id"], r["method"]): r["ranked_doc_ids"].split("|")
        if r["ranked_doc_ids"] else []
        for _, r in results_df.iterrows()
    }

    def difference(row):
        query_id = str(row["query_id"])
        return len(set(ids[query_id, "BM25"]) ^ set(ids[query_id, "Semantic Search"]))

    ordered = sorted((row for _, row in queries.iterrows()), key=difference, reverse=True)

    for row in ordered[:count]:
        query_id, query = str(row["query_id"]), str(row["query_text"])
        relevant = row["relevant_doc_ids"]
        bm25_ids = ids[query_id, "BM25"]
        semantic_ids = ids[query_id, "Semantic Search"]

        console.print(f"\n[bold yellow]Query {query_id}:[/bold yellow] {escape(query)}")

        table = Table(title=f"Urutan Top-{top_k} (✓ = relevan)", show_lines=True)
        table.add_column("Rank", justify="center")
        table.add_column("BM25")
        table.add_column("Semantic Search")

        def cell(doc_ids, i):
            if i >= len(doc_ids):
                return "-"
            doc_id = doc_ids[i]
            mark = " [green]✓[/green]" if doc_id in relevant else ""
            return f"{doc_id}{mark}\n{escape(str(documents.loc[doc_id, 'title']))}"

        for i in range(max(len(bm25_ids), len(semantic_ids))):
            table.add_row(str(i + 1), cell(bm25_ids, i), cell(semantic_ids, i))
        console.print(table)

        # Bahan analisis penyebab: seberapa banyak kata query muncul di dokumen
        words = set(query.lower().split())
        for name, own, other in (
            ("BM25", bm25_ids, semantic_ids),
            ("Semantic Search", semantic_ids, bm25_ids),
        ):
            console.print(
                f"Relevan ditemukan {name}: {len(set(own) & relevant)} dari {len(relevant)}"
            )
            for doc_id in [d for d in own if d not in other]:
                text = f"{documents.loc[doc_id, 'title']} {documents.loc[doc_id, 'content']}".lower()
                found = sum(word in text for word in words)
                console.print(
                    f"  - hanya di {name}: {doc_id}, memuat {found}/{len(words)} kata query"
                )

    console.print(
        "\nKemungkinan penyebab: BM25 bergantung pada kecocokan kata, sedangkan "
        "Semantic Search membandingkan makna lewat embedding. Cek isi dokumen di atas "
        "untuk memastikan penyebab pada tiap query."
    )


def save_outputs(results_df, summary_df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_dir / "per_query_results.csv", index=False)
    summary_df.to_csv(output_dir / "metrics.csv", index=False)
    console.print(f"\n[green]Hasil disimpan ke:[/green] {output_dir}")
    console.save_text(str(output_dir / "evaluation_output.txt"))


def parse_args(description, output_name):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", default=str(ROOT / "data" / "dataset_preprocessed.csv"))
    parser.add_argument("--queries", default=str(ROOT / "evaluation" / "queries.csv"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--examples", type=int, default=2)
    parser.add_argument("--output", default=str(ROOT / "evaluation" / "results" / output_name))
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k harus lebih besar dari 0.")
    if args.examples < 0:
        parser.error("--examples tidak boleh negatif.")
    return args


def main():
    args = parse_args("BM25 vs Semantic Search", "klasik")
    dataset, queries = load_data(args.dataset, args.queries)
    _, _, methods = build_systems(args.dataset)
    results_df, summary_df = run_evaluation(queries, methods, args.top_k)

    console.rule("3. PERBANDINGAN DENGAN METODE KLASIK")
    show_examples(results_df, dataset, queries, args.top_k, args.examples)

    console.rule("4. EVALUASI HASIL PENCARIAN")
    show_summary(summary_df, args.top_k, f"BM25 vs Semantic Search ({len(queries)} query)")

    save_outputs(results_df, summary_df, args.output)


if __name__ == "__main__":
    main()