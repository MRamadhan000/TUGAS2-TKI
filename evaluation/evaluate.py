# evaluate.py
# Perbandingan BM25, Semantic Search, dan Hybrid Search
# Metrik: Precision@K, Recall@K, MRR, dan MAP@K

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

# record=True: semua console.print direkam agar bisa disimpan ke .txt
console = Console(record=True)

# ============================================================
# 1. PATH DAN KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ============================================================
# 2. IMPORT MODUL RETRIEVAL
# ============================================================

def load_modules():
    """
    Mengimpor modul BM25, Semantic Search, Hybrid Search,
    dan fungsi preprocessing.

    Sesuaikan bagian import jika nama file atau lokasi modul
    di proyekmu berbeda.
    """

    try:
        from bm25 import BM25Retrieval
        from semantic_retrieval import SemanticRetrieval
        from hybrid_search import HybridSearch

        # Sesuaikan lokasi import preprocess_text dengan proyekmu.
        try:
            from preprocessing import preprocess_text
        except ImportError:
            from preprocess import preprocess_text

        return (
            BM25Retrieval,
            SemanticRetrieval,
            HybridSearch,
            preprocess_text,
        )

    except ImportError as error:
        console.print(
            f"[bold red]Gagal mengimpor modul:[/bold red] {error}"
        )
        console.print(
            "Periksa nama file dan lokasi modul di folder src."
        )
        raise


# ============================================================
# 3. MEMBACA RELEVANCE JUDGMENTS
# ============================================================

def parse_relevant_doc_ids(value):
    """
    Mengubah daftar ID dokumen relevan menjadi set.

    Format yang didukung:
    D001|D002|D003
    D001,D002,D003
    """

    if pd.isna(value):
        return set()

    value = str(value).strip()

    if not value:
        return set()

    if "|" in value:
        parts = value.split("|")
    else:
        parts = value.split(",")

    return {
        item.strip()
        for item in parts
        if item.strip()
    }


# ============================================================
# 4. MENGHITUNG METRIK EVALUASI
# ============================================================

def calculate_metrics(ranked_doc_ids, relevant_doc_ids, top_k):
    """
    Menghitung:
    - Precision@K
    - Recall@K
    - MRR
    - MAP@K

    AP@K menggunakan denominator min(jumlah dokumen relevan, K).
    """

    relevant = set(relevant_doc_ids)
    ranked = ranked_doc_ids[:top_k]

    if top_k <= 0:
        raise ValueError("top_k harus lebih besar dari 0.")

    if not relevant:
        return {
            f"precision@{top_k}": 0.0,
            f"recall@{top_k}": 0.0,
            "mrr": 0.0,
            f"map@{top_k}": 0.0,
        }

    # Posisi dokumen relevan pada hasil ranking.
    hits = [
        rank
        for rank, doc_id in enumerate(ranked, start=1)
        if doc_id in relevant
    ]

    # Precision@K
    precision = len(hits) / top_k

    # Recall@K
    recall = len(hits) / len(relevant)

    # Mean Reciprocal Rank untuk satu query.
    reciprocal_rank = 1 / hits[0] if hits else 0.0

    # Average Precision@K.
    denominator = min(len(relevant), top_k)

    ap = (
        sum(
            position / rank
            for position, rank in enumerate(hits, start=1)
        ) / denominator
        if denominator > 0
        else 0.0
    )

    return {
        f"precision@{top_k}": precision,
        f"recall@{top_k}": recall,
        "mrr": reciprocal_rank,
        f"map@{top_k}": ap,
    }


# ============================================================
# 5. NORMALISASI HASIL SEARCH
# ============================================================

def extract_doc_ids(results):
    """
    Mengambil doc_id dari hasil pencarian.

    Mendukung hasil berupa:
    - list of dictionary
    - dictionary yang memiliki key 'results'
    """

    if results is None:
        return []

    if isinstance(results, dict):
        results = results.get("results", [])

    doc_ids = []

    for result in results:
        if isinstance(result, dict):
            doc_id = result.get("doc_id")

            if doc_id is not None:
                doc_ids.append(str(doc_id))

    return doc_ids


# ============================================================
# 6. MEMBACA DATASET
# ============================================================

def load_dataset(dataset_path):
    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    required_columns = {
        "doc_id",
        "title",
        "content",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Kolom dataset tidak ditemukan: {missing}"
        )

    df["doc_id"] = df["doc_id"].astype(str)

    return df


def load_queries(queries_path, dataset):
    queries_path = Path(queries_path)

    if not queries_path.exists():
        raise FileNotFoundError(
            f"File query tidak ditemukan: {queries_path}"
        )

    queries = pd.read_csv(queries_path)

    required_columns = {
        "query_id",
        "query_text",
        "relevant_doc_ids",
    }

    missing = required_columns - set(queries.columns)

    if missing:
        raise ValueError(
            f"Kolom query tidak ditemukan: {missing}"
        )

    dataset_ids = set(dataset["doc_id"])

    queries["relevant_doc_ids"] = queries[
        "relevant_doc_ids"
    ].apply(parse_relevant_doc_ids)

    for index, row in queries.iterrows():

        relevant_ids = row["relevant_doc_ids"]

        if not relevant_ids:
            raise ValueError(
                f"Query {row['query_id']} belum memiliki "
                "dokumen relevan."
            )

        invalid_ids = relevant_ids - dataset_ids

        if invalid_ids:
            raise ValueError(
                f"ID dokumen berikut tidak ada di dataset "
                f"untuk query {row['query_id']}: {invalid_ids}"
            )

    return queries


# ============================================================
# 7. MEMBANGUN SISTEM RETRIEVAL
# ============================================================

def build_retrieval_systems(
    dataset_path,
    BM25Retrieval,
    SemanticRetrieval,
    HybridSearch,
    rrf_k,
):
    console.print("\n[bold cyan]Membangun sistem retrieval...[/bold cyan]")

    start_time = time.time()

    bm25 = BM25Retrieval(str(dataset_path))
    semantic = SemanticRetrieval(str(dataset_path))

    hybrid = HybridSearch(
        dataset_path=str(dataset_path),
        bm25_retrieval=bm25,
        semantic_retrieval=semantic,
        rrf_k=rrf_k,
    )

    elapsed = time.time() - start_time

    console.print(
        f"[green]Sistem retrieval berhasil dibangun "
        f"({elapsed:.2f} detik).[/green]"
    )

    return bm25, semantic, hybrid


# ============================================================
# 8. MENJALANKAN EVALUASI
# ============================================================

def evaluate(
    dataset_path,
    queries_path,
    top_k=5,
    rrf_k=60,
):
    dataset = load_dataset(dataset_path)

    queries = load_queries(
        queries_path,
        dataset,
    )

    (
        BM25Retrieval,
        SemanticRetrieval,
        HybridSearch,
        preprocess_text,
    ) = load_modules()

    bm25, semantic, hybrid = build_retrieval_systems(
        dataset_path,
        BM25Retrieval,
        SemanticRetrieval,
        HybridSearch,
        rrf_k,
    )

    all_results = []

    console.print(
        f"\n[bold cyan]Memulai evaluasi "
        f"{len(queries)} query dengan Top-{top_k}...[/bold cyan]"
    )

    for _, row in queries.iterrows():

        query_id = str(row["query_id"])
        query_text = str(row["query_text"])
        relevant_ids = row["relevant_doc_ids"]

        console.print(
            f"\n[bold yellow]Evaluasi {query_id}:[/bold yellow] "
            f"{query_text}"
        )

        # ----------------------------------------------------
        # BM25
        # ----------------------------------------------------

        clean_query = preprocess_text(query_text)

        bm25_results = bm25.search(
            clean_query.split(),
            top_k=top_k,
        )

        bm25_ids = extract_doc_ids(bm25_results)

        # ----------------------------------------------------
        # Semantic Search
        # ----------------------------------------------------

        semantic_results = semantic.search(
            query_text,
            top_k=top_k,
        )

        semantic_ids = extract_doc_ids(semantic_results)

        # ----------------------------------------------------
        # Hybrid Search
        # ----------------------------------------------------

        hybrid_results = hybrid.search(
            query_text,
            top_k=top_k,
        )

        hybrid_ids = extract_doc_ids(
            hybrid_results["hybrid"]
        )

        # ----------------------------------------------------
        # Menghitung metrik setiap metode
        # ----------------------------------------------------

        methods = {
            "BM25": bm25_ids,
            "Semantic Search": semantic_ids,
            "Hybrid Search": hybrid_ids,
        }

        for method_name, ranked_ids in methods.items():

            metrics = calculate_metrics(
                ranked_doc_ids=ranked_ids,
                relevant_doc_ids=relevant_ids,
                top_k=top_k,
            )

            result_row = {
                "query_id": query_id,
                "query_text": query_text,
                "method": method_name,
                "ranked_doc_ids": "|".join(ranked_ids),
                **metrics,
            }

            all_results.append(result_row)

    results_df = pd.DataFrame(all_results)

    metric_columns = [
        f"precision@{top_k}",
        f"recall@{top_k}",
        "mrr",
        f"map@{top_k}",
    ]

    # Rata-rata metrik seluruh query untuk setiap metode.
    summary_df = (
        results_df
        .groupby("method")[metric_columns]
        .mean()
        .reset_index()
    )

    return results_df, summary_df, dataset


# ============================================================
# 9. MENAMPILKAN TABEL EVALUASI
# ============================================================

def show_evaluation(summary_df, top_k):
    console.print(
        "\n[bold cyan]HASIL EVALUASI KESELURUHAN[/bold cyan]"
    )

    table = Table(
        title=f"Perbandingan Metrik Retrieval (Top-{top_k})"
    )

    table.add_column("Metode", style="cyan")
    table.add_column("Precision@K", justify="center")
    table.add_column("Recall@K", justify="center")
    table.add_column("MRR", justify="center")
    table.add_column("MAP@K", justify="center")

    for _, row in summary_df.iterrows():

        table.add_row(
            str(row["method"]),
            f"{row[f'precision@{top_k}']:.4f}",
            f"{row[f'recall@{top_k}']:.4f}",
            f"{row['mrr']:.4f}",
            f"{row[f'map@{top_k}']:.4f}",
        )

    console.print(table)


# ============================================================
# 10. MEMBANDINGKAN RANKING DOKUMEN
# ============================================================

def ranking_of(doc_ids):
    if not doc_ids:
        return "-"

    return " > ".join(doc_ids)


def get_document_information(dataset):
    documents = {}

    for _, row in dataset.iterrows():

        documents[str(row["doc_id"])] = {
            "title": str(row["title"]),
            "content": str(row["content"]),
        }

    return documents


def explain_difference(
    bm25_ids,
    semantic_ids,
    documents,
):
    """
    Penjelasan sederhana berdasarkan perbedaan ranking
    dan kecocokan kata pada judul serta isi dokumen.
    """

    bm25_set = set(bm25_ids)
    semantic_set = set(semantic_ids)

    bm25_only = bm25_set - semantic_set
    semantic_only = semantic_set - bm25_set

    explanations = []

    if bm25_only:
        explanations.append(
            "BM25 menghasilkan beberapa dokumen yang tidak "
            "muncul pada hasil Semantic Search. Hal ini dapat "
            "terjadi karena BM25 mempertimbangkan kecocokan "
            "istilah atau kata secara leksikal."
        )

    if semantic_only:
        explanations.append(
            "Semantic Search menghasilkan beberapa dokumen "
            "yang tidak muncul pada hasil BM25. Hal ini dapat "
            "terjadi karena representasi embedding dapat "
            "menangkap kemiripan makna atau konteks."
        )

    if not explanations:
        explanations.append(
            "Kedua metode menghasilkan kumpulan dokumen "
            "yang sama pada Top-K. Perbedaan masih dapat "
            "terjadi pada urutan ranking."
        )

    return explanations


def show_comparison(
    results_df,
    dataset,
    top_k,
    number_of_examples=2,
):
    console.print(
        "\n[bold cyan]PERBANDINGAN HASIL PENCARIAN[/bold cyan]"
    )

    documents = get_document_information(dataset)

    query_ids = results_df["query_id"].unique()

    example_count = min(
        number_of_examples,
        len(query_ids),
    )

    for query_id in query_ids[:example_count]:

        query_results = results_df[
            results_df["query_id"] == query_id
        ]

        if query_results.empty:
            continue

        query_text = query_results.iloc[0]["query_text"]

        console.print(
            f"\n[bold yellow]Query {query_id}:[/bold yellow] "
            f"{query_text}"
        )

        table = Table(
            title=f"Perbandingan Ranking Top-{top_k}"
        )

        table.add_column("Metode", style="cyan")
        table.add_column("Ranking Dokumen")

        rankings = {}

        for _, row in query_results.iterrows():

            method = row["method"]

            doc_ids = (
                row["ranked_doc_ids"].split("|")
                if row["ranked_doc_ids"]
                else []
            )

            rankings[method] = doc_ids

            table.add_row(
                method,
                ranking_of(doc_ids),
            )

        console.print(table)

        bm25_ids = rankings.get("BM25", [])
        semantic_ids = rankings.get("Semantic Search", [])
        hybrid_ids = rankings.get("Hybrid Search", [])

        explanations = explain_difference(
            bm25_ids,
            semantic_ids,
            documents,
        )

        console.print("[bold]Analisis perbedaan:[/bold]")

        for explanation in explanations:
            console.print(f"- {explanation}")

        # Tampilkan judul dokumen yang berbeda.
        different_ids = (
            set(bm25_ids) ^ set(semantic_ids)
        )

        if different_ids:

            detail_table = Table(
                title="Dokumen yang Berbeda pada BM25 dan Semantic"
            )

            detail_table.add_column("Doc ID")
            detail_table.add_column("Judul")

            for doc_id in sorted(different_ids):

                info = documents.get(doc_id)

                if info:
                    detail_table.add_row(
                        doc_id,
                        info["title"],
                    )

            console.print(detail_table)

        if hybrid_ids:
            console.print(
                "\n[bold]Catatan Hybrid Search:[/bold] "
                "Hybrid Search menggabungkan ranking BM25 "
                "dan Semantic Search menggunakan Reciprocal "
                "Rank Fusion (RRF)."
            )


# ============================================================
# 11. MENYIMPAN HASIL EVALUASI
# ============================================================

def save_results(
    results_df,
    summary_df,
    output_dir,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    detail_path = output_dir / "per_query_results.csv"
    summary_path = output_dir / "metrics.csv"

    results_df.to_csv(
        detail_path,
        index=False,
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    console.print(
        "\n[green]Hasil evaluasi berhasil disimpan:[/green]"
    )

    console.print(f"- {detail_path}")
    console.print(f"- {summary_path}")


# ============================================================
# 12. MAIN PROGRAM
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluasi BM25, Semantic Search, "
            "dan Hybrid Search."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=str(
            ROOT / "data" / "dataset_preprocessed.csv"
        ),
        help="Path dataset dokumen.",
    )

    parser.add_argument(
        "--queries",
        type=str,
        default=str(
            ROOT / "evaluation" / "queries.csv"
        ),
        help="Path file query dan relevance judgments.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Jumlah hasil pencarian yang dievaluasi.",
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="Konstanta RRF.",
    )

    parser.add_argument(
        "--examples",
        type=int,
        default=2,
        help="Jumlah query untuk contoh perbandingan.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT / "evaluation" / "results"),
        help="Folder penyimpanan hasil evaluasi.",
    )

    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k harus lebih besar dari 0.")

    if args.examples < 0:
        parser.error("--examples tidak boleh negatif.")

    console.print(
        "\n[bold green]INFORMATION RETRIEVAL EVALUATION[/bold green]"
    )

    console.print("Metode: BM25, Semantic Search, Hybrid Search")
    console.print(f"Top-K: {args.top_k}")
    console.print(f"RRF K: {args.rrf_k}")

    start_time = time.time()

    # Menjalankan evaluasi.
    results_df, summary_df, dataset = evaluate(
        dataset_path=args.dataset,
        queries_path=args.queries,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
    )

    # Menampilkan metrik keseluruhan.
    show_evaluation(
        summary_df,
        args.top_k,
    )

    # Menampilkan contoh perbedaan hasil.
    show_comparison(
        results_df=results_df,
        dataset=dataset,
        top_k=args.top_k,
        number_of_examples=args.examples,
    )

    # Menyimpan hasil.
    save_results(
        results_df=results_df,
        summary_df=summary_df,
        output_dir=args.output,
    )

    elapsed = time.time() - start_time

    console.print(
        f"\n[bold green]Evaluasi selesai "
        f"dalam {elapsed:.2f} detik.[/bold green]"
    )

    # Simpan seluruh output terminal ke file txt.
    log_path = Path(args.output) / "evaluation_output.txt"
    console.print(f"[green]Output terminal disimpan ke:[/green] {log_path}")
    console.save_text(str(log_path))


if __name__ == "__main__":
    main()


# Default: K=5 dan rrf_k=60
# python -m evaluation.evaluate

# Custom K dan rrf_k
# python -m evaluation.evaluate --top-k 10 --rrf-k 60