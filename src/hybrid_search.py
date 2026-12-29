import argparse
from pathlib import Path

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

if __package__:
    from src.bm25 import BM25Retrieval
    from src.preprocessing import preprocess_text
    from src.semantic_retrieval import SemanticRetrieval
else:
    from bm25 import BM25Retrieval
    from preprocessing import preprocess_text
    from semantic_retrieval import SemanticRetrieval

console = Console()

# Sesuaikan kalau lokasi dataset kamu berbeda
DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "data" / "dataset_preprocessed.csv"


class HybridSearch:
    def __init__(
        self,
        dataset_path,
        bm25_retrieval=None,
        semantic_retrieval=None,
        rrf_k=60,
        candidate_k=20,
    ):
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.bm25 = bm25_retrieval or BM25Retrieval(dataset_path)
        self.semantic = semantic_retrieval or SemanticRetrieval(dataset_path)

    def search(self, query, top_k=5):
        if top_k < 1:
            raise ValueError("top_k harus minimal 1.")
        if not query.strip():
            raise ValueError("Query tidak boleh kosong.")

        # Ambil kandidat lebih banyak dari top_k agar irisan peringkat lebih baik
        pool_k = max(top_k, self.candidate_k)
        clean_query = preprocess_text(query)

        bm25_results = self.bm25.search(clean_query.split(), top_k=pool_k)
        semantic_results = self.semantic.search(query, top_k=pool_k)

        rrf_scores = {}
        doc_info = {}

        # Proses hasil dari kedua metode
        for method_name, results in [
            ("bm25", bm25_results),
            ("semantic", semantic_results),
        ]:
            for rank, item in enumerate(results, start=1):
                doc_id = str(item["doc_id"])
                contribution = 1.0 / (self.rrf_k + rank)
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + contribution

                if doc_id not in doc_info:
                    doc_info[doc_id] = {
                        "doc_id": doc_id,
                        "title": item["title"],
                        "url": item.get("url", ""),
                        "snippet": item.get("snippet", ""),
                        "bm25_rank": None,
                        "semantic_rank": None,
                    }

                if method_name == "bm25":
                    doc_info[doc_id]["bm25_rank"] = rank
                else:
                    doc_info[doc_id]["semantic_rank"] = rank

        # Urutkan berdasarkan skor RRF tertinggi
        ranked_doc_ids = sorted(
            rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True
        )[:top_k]

        hybrid_results = []
        for doc_id in ranked_doc_ids:
            entry = doc_info[doc_id].copy()
            entry["score"] = rrf_scores[doc_id]
            hybrid_results.append(entry)

        return {
            "bm25": bm25_results[:top_k],
            "semantic": semantic_results[:top_k],
            "hybrid": hybrid_results,
        }


def _format_score(score):
    return "-" if score is None else f"{float(score):.4f}"


def print_method_table(title, results, color):
    table = Table(title=title, box=box.ROUNDED, header_style=f"bold {color}", expand=True)
    table.add_column("Rank", justify="center", width=6)
    table.add_column("Doc ID", justify="center", width=8)
    table.add_column("Judul", ratio=1, overflow="fold")
    table.add_column("Skor", justify="right", width=10)

    for rank, item in enumerate(results, start=1):
        table.add_row(
            str(rank),
            escape(str(item["doc_id"])),
            escape(str(item["title"])),
            _format_score(item.get("score")),
        )

    console.print(table)


def print_hybrid_table(results):
    table = Table(
        title="Hybrid Search (RRF)",
        box=box.HEAVY_HEAD,
        header_style="bold green",
        show_lines=True,
        expand=True,
    )
    table.add_column("Rank", justify="center", width=6)
    table.add_column("Doc ID", justify="center", width=8)
    table.add_column("Judul / Snippet", ratio=1, overflow="fold")
    table.add_column("BM25", justify="center", width=6)
    table.add_column("Sem.", justify="center", width=6)
    table.add_column("Skor RRF", justify="right", width=10)

    for rank, item in enumerate(results, start=1):
        detail = f"[bold]{escape(str(item['title']))}[/bold]"
        if item["snippet"]:
            detail += f"\n[dim]{escape(str(item['snippet']))}[/dim]"
        if item["url"]:
            detail += f"\n[blue]{escape(str(item['url']))}[/blue]"

        table.add_row(
            str(rank),
            escape(item["doc_id"]),
            detail,
            str(item["bm25_rank"] or "-"),
            str(item["semantic_rank"] or "-"),
            f"{item['score']:.6f}",
        )

    console.print(table)


def print_results(query, results, rrf_k):
    console.print(
        Panel(
            f"Query : [bold yellow]{escape(query)}[/bold yellow]\nRRF k : {rrf_k}",
            title="HYBRID SEARCH",
            border_style="cyan",
        )
    )
    print_method_table("BM25", results["bm25"], "magenta")
    print_method_table("Semantic Search", results["semantic"], "cyan")
    print_hybrid_table(results["hybrid"])


def main():
    parser = argparse.ArgumentParser(description="Hybrid Search BM25 + Semantic (RRF)")
    parser.add_argument("query", nargs="*", help="Query pencarian")
    parser.add_argument("--data", default=str(DEFAULT_DATASET), help="Path dataset CSV")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if not Path(args.data).is_file():
        console.print(f"[bold red]Dataset tidak ditemukan:[/bold red] {escape(args.data)}")
        console.print("Pakai opsi [cyan]--data path/ke/file.csv[/cyan]")
        return

    with console.status("Memuat model dan dataset..."):
        engine = HybridSearch(args.data)

    query = " ".join(args.query).strip()
    interactive = not query

    while True:
        if interactive:
            query = console.input("\n[bold]Query[/bold] (kosongkan untuk keluar): ").strip()
            if not query:
                break

        try:
            with console.status("Mencari..."):
                results = engine.search(query, top_k=args.top_k)
            print_results(query, results, engine.rrf_k)
        except ValueError as error:
            console.print(f"[bold red]Error:[/bold red] {escape(str(error))}")

        if not interactive:
            break


if __name__ == "__main__":
    main()