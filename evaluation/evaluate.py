import argparse
import io
import os
import sys
import time
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

# Harus diatur sebelum transformers/TensorFlow di-import
os.environ.setdefault("USE_TF", "0")  # hanya pakai PyTorch, startup lebih cepat
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pandas as pd
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
CLASSIC = "BM25"
SEMANTIC = "Semantic Search"
console = Console(file=sys.stdout)


@contextmanager
def spinner(text):
    """Animasi spinner + penghitung waktu selama sebuah proses berjalan."""
    start = time.time()
    with Progress(SpinnerColumn("dots", style="cyan"),
                  TextColumn("{task.description}"), TimeElapsedColumn(),
                  console=console, transient=True, redirect_stdout=False) as progress:
        progress.add_task(text, total=None)
        yield
    console.print(f"[green]✔[/green] {text} [dim]({time.time() - start:.1f} detik)[/dim]")


def quiet(function, *args, **kwargs):
    """Menjalankan fungsi tanpa output terminal bawaannya (error tetap muncul)."""
    with redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def make_table(title, *columns):
    table = Table(title=title, box=box.ROUNDED, header_style="bold cyan",
                  title_style="bold", title_justify="left")
    for name, justify in columns:
        table.add_column(name, justify=justify, overflow="fold")
    return table


def section(title):
    console.print()
    console.rule(f"[bold yellow]{title}", align="left")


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


def load_modules():
    """Import modul berat di sini supaya spinner sudah tampil saat memuatnya."""
    global BM25Retrieval, HybridSearch, SemanticRetrieval, preprocess_text
    with spinner("Memuat library (PyTorch, Transformers)"):
        from src.bm25 import BM25Retrieval
        from src.hybrid_search import HybridSearch
        from src.preprocessing import preprocess_text
        from src.semantic_retrieval import SemanticRetrieval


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

    with spinner("Menyiapkan BM25"):
        bm25 = quiet(BM25Retrieval, dataset_path)
    with spinner("Menyiapkan Semantic Search (muat model + encoding dokumen)"):
        semantic = quiet(SemanticRetrieval, dataset_path)
    with spinner("Menyiapkan Hybrid RRF"):
        hybrid = quiet(
            HybridSearch,
            dataset_path,
            bm25_retrieval=bm25,
            semantic_retrieval=semantic,
            rrf_k=rrf_k,
        )

    method_metrics = {}
    per_query_rows = []
    for query_id, (query_text, relevant_doc_ids) in judgments.items():
        with spinner(f"Mencari query {escape(query_id)}"):
            clean_query = preprocess_text(query_text)
            result_sets = {
                CLASSIC: quiet(bm25.search, clean_query.split(), top_k=top_k),
                SEMANTIC: quiet(semantic.search, query_text, top_k=top_k),
                "Hybrid RRF": quiet(hybrid.search, query_text, top_k=top_k)["hybrid"],
            }

        for method, results in result_sets.items():
            ranked_doc_ids = [str(result["doc_id"]) for result in results][:top_k]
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


# ---------------- Tampilan poin 3 ----------------

def load_documents(dataset_path):
    """Peta doc_id -> (judul, teks). Preprocessing dilakukan nanti, seperlunya."""
    dataset = pd.read_csv(dataset_path).fillna("")
    documents = {}
    for row in dataset.to_dict("records"):
        title = str(row.get("title", ""))
        text = f"{title} {row.get('content', '')}"
        documents[str(row["doc_id"])] = (title, text)
    return documents


def ranking_of(per_query, query_id, method):
    row = per_query[(per_query.query_id == query_id) & (per_query.method == method)].iloc[0]
    return row, [d for d in row.ranked_doc_ids.split("|") if d]


def explain(query_text, relevant, classic_ids, semantic_ids, documents):
    """Penjelasan berdasarkan kecocokan kata antara query dan dokumen."""
    terms = set(preprocess_text(query_text).split())
    groups = [
        (set(semantic_ids) - set(classic_ids), "Semantic Search",
         "kemungkinan karena kemiripan makna (sinonim/parafrase)"),
        (set(classic_ids) - set(semantic_ids), "BM25",
         "kemungkinan karena bobot kata yang persis sama; embedding bisa kurang peka "
         "pada istilah spesifik, atau kata itu berada di luar 128 token pertama"),
    ]
    notes = []
    for only_ids, method, reason in groups:
        for doc_id in sorted(only_ids & relevant):
            # hanya dokumen yang dijelaskan yang di-preprocessing (bisa lambat)
            words = set(preprocess_text(documents[doc_id][1]).split())
            shared = sorted(terms & words)
            overlap = f"{len(shared)}/{len(terms)} kata query cocok"
            if shared:
                overlap += f" ({', '.join(shared)})"
            if method == "Semantic Search" and len(shared) == len(terms):
                cause = ("kata query lengkap ada di dokumen, jadi BM25 kemungkinan kalah "
                         "oleh dokumen lain dengan frekuensi/bobot kata lebih tinggi")
            else:
                cause = reason
            notes.append(f"{doc_id} (relevan) hanya ditemukan {method}: "
                         f"{overlap}; {cause}.")
    if not notes:
        if set(classic_ids) == set(semantic_ids):
            notes.append("Dokumennya sama, hanya urutannya berbeda: BM25 menilai frekuensi "
                         "dan kelangkaan kata, sedangkan Semantic Search menilai "
                         "kedekatan makna.")
        else:
            notes.append("Perbedaan hanya pada dokumen tidak relevan atau urutan: cara "
                         "penilaian kedua metode berbeda (kata vs makna).")
    return notes


def show_comparison(per_query, documents, top_k, examples):
    section("3. PERBANDINGAN DENGAN METODE KLASIK (BM25 vs Semantic Search)")
    console.print("Koleksi dokumen dan query yang digunakan sama untuk kedua metode.")

    ap = f"map@{top_k}"
    overview = make_table(
        "Ringkasan per Query", ("Query", "left"), ("Teks Query", "left"),
        ("Relevan ditemukan\nBM25", "right"), ("Relevan ditemukan\nSemantic", "right"),
        ("AP BM25", "right"), ("AP Semantic", "right"), ("Lebih baik", "left"),
    )
    differences = []
    wins = {CLASSIC: 0, SEMANTIC: 0, "Seri": 0}
    for query_id in per_query.query_id.unique():
        c_row, c_ids = ranking_of(per_query, query_id, CLASSIC)
        s_row, s_ids = ranking_of(per_query, query_id, SEMANTIC)
        relevant = set(c_row.relevant_doc_ids.split("|"))
        gap = s_row[ap] - c_row[ap]
        winner = "Seri" if abs(gap) < 1e-9 else (SEMANTIC if gap > 0 else CLASSIC)
        wins[winner] += 1
        overview.add_row(
            escape(query_id), escape(c_row.query_text),
            f"{len(relevant & set(c_ids))}/{len(relevant)}",
            f"{len(relevant & set(s_ids))}/{len(relevant)}",
            f"{c_row[ap]:.4f}", f"{s_row[ap]:.4f}", winner,
        )
        if c_ids != s_ids:
            score = (abs(gap), len(set(c_ids) ^ set(s_ids)))
            differences.append((score, query_id, c_row.query_text, relevant, c_ids, s_ids))
    console.print(overview)

    differences.sort(key=lambda item: item[0], reverse=True)
    if len(differences) < 2:
        console.print("[red]Query dengan hasil berbeda kurang dari 2. "
                      "Tambahkan query di queries.csv.[/red]")

    def cell(ids, position, relevant):
        if position >= len(ids):
            return "-"
        doc_id = ids[position]
        mark = "[green]✔[/green]" if doc_id in relevant else "[red]✘[/red]"
        title = documents.get(doc_id, ("", ""))[0]
        return f"{mark} {escape(doc_id)} - {escape(title[:45])}"

    for number, (_, query_id, text, relevant, c_ids, s_ids) in enumerate(
            differences[:examples], start=1):
        console.print()
        table = make_table(
            f"Contoh {number} — {escape(query_id)}: “{escape(text)}”",
            ("Rank", "right"), ("BM25", "left"), ("Semantic Search", "left"),
        )
        for position in range(max(len(c_ids), len(s_ids))):
            table.add_row(str(position + 1), cell(c_ids, position, relevant),
                          cell(s_ids, position, relevant))
        console.print(table)
        console.print(f"Dokumen relevan: {escape(', '.join(sorted(relevant)))}")
        console.print("[bold]Kemungkinan penyebab:[/bold]")
        for note in explain(text, relevant, c_ids, s_ids, documents):
            console.print(f"  • {escape(note)}")
    return wins


# ---------------- Tampilan poin 4 ----------------

def show_evaluation(summary, wins, top_k):
    section(f"4. EVALUASI HASIL PENCARIAN (K={top_k}, sama untuk semua metode)")
    metrics = [f"precision@{top_k}", f"recall@{top_k}", "mrr", f"map@{top_k}"]
    labels = [f"Precision@{top_k}", f"Recall@{top_k}", f"MRR@{top_k}", f"MAP@{top_k}"]

    table = make_table("Nilai Rata-rata Seluruh Query", ("Metode", "left"),
                       *[(label, "right") for label in labels])
    best = summary[metrics].max()
    for _, row in summary.iterrows():
        values = [
            f"[bold green]{row[m]:.4f}[/bold green]" if abs(row[m] - best[m]) < 1e-9
            else f"{row[m]:.4f}"
            for m in metrics
        ]
        table.add_row(row["method"], *values)
    console.print(table)
    console.print("[dim]Hijau = nilai tertinggi pada metrik tersebut.[/dim]")

    console.print("\n[bold]Kesimpulan[/bold]")
    for metric, label in zip(metrics, labels):
        winners = summary.loc[(summary[metric] - best[metric]).abs() < 1e-9, "method"]
        console.print(f"  • {label}: tertinggi {', '.join(winners)} ({best[metric]:.4f})")

    total = sum(wins.values())
    console.print(
        f"  • Berdasarkan AP per query (BM25 vs Semantic): BM25 unggul {wins[CLASSIC]}, "
        f"Semantic unggul {wins[SEMANTIC]}, seri {wins['Seri']} dari {total} query."
    )
    console.print(
        "  • Hasil ini hanya berlaku untuk dataset, query, dan label relevansi yang "
        "digunakan; tidak berarti satu metode selalu lebih baik."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluasi BM25, Semantic Search, dan Hybrid RRF."
    )
    parser.add_argument("--dataset", type=Path,
                        default=ROOT / "data" / "dataset_preprocessed.csv")
    parser.add_argument("--queries", type=Path,
                        default=ROOT / "evaluation" / "queries.csv")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--examples", type=int, default=2,
                        help="jumlah contoh query yang hasilnya berbeda")
    args = parser.parse_args()

    load_modules()
    summary, per_query = evaluate(args.dataset, args.queries, args.top_k, args.rrf_k)
    metrics_path = ROOT / "evaluation" / "metrics.csv"
    per_query_path = ROOT / "evaluation" / "per_query_results.csv"
    summary.to_csv(metrics_path, index=False)
    per_query.to_csv(per_query_path, index=False)

    with spinner("Menyusun perbandingan hasil"):
        documents = load_documents(args.dataset)
    wins = show_comparison(per_query, documents, args.top_k, args.examples)
    show_evaluation(summary, wins, args.top_k)

    console.print(f"\nHasil per query : {escape(str(per_query_path))}")
    console.print(f"Ringkasan metrik: {escape(str(metrics_path))}")


if __name__ == "__main__":
    main()


# Default: K=5 dan rrf_k=60
# python -m evaluation.evaluate

# Custom K dan rrf_k
# python -m evaluation.evaluate --top-k 10 --rrf-k 60