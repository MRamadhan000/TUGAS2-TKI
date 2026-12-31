import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import track
from rich.table import Table

from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging


# ============================================================
# KONFIGURASI
# ============================================================

DEFAULT_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

DEFAULT_CACHE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "semantic_embeddings.npy"
)

PREVIEW_ROWS = 3       # Jumlah dokumen yang ditampilkan
PREVIEW_DIMS = 8       # Jumlah angka embedding yang ditampilkan

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

console = Console()


# ============================================================
# FUNGSI BANTUAN TAMPILAN
# ============================================================

def make_table(title, *columns):
    """Membuat tabel Rich."""
    table = Table(
        title=title,
        box=box.ROUNDED,
        header_style="bold cyan",
        title_style="bold",
        title_justify="left"
    )

    for name, justify in columns:
        table.add_column(
            name,
            justify=justify,
            overflow="fold"
        )

    return table


def step(number, text):
    console.print()
    console.rule(
        f"[bold yellow]TAHAP {number} • {text}",
        align="left"
    )


def short(text, limit):
    """Memotong teks agar tabel tidak terlalu panjang."""
    text = " ".join(str(text).split())

    if len(text) > limit:
        text = text[:limit].rstrip() + "..."

    return escape(text)


def preview_vector(vector):
    """Menampilkan beberapa angka pertama dari embedding."""
    values = ", ".join(
        f"{v:+.4f}" for v in vector[:PREVIEW_DIMS]
    )

    return escape(f"[{values}, ...]")


def note_preview(total):
    if total > PREVIEW_ROWS:
        console.print(
            f"[dim]Menampilkan {PREVIEW_ROWS} "
            f"dari {total} dokumen.[/dim]"
        )


# ============================================================
# CLASS SEMANTIC RETRIEVAL
# ============================================================

class SemanticRetrieval:

    def __init__(
        self,
        csv_path,
        model_name=DEFAULT_MODEL,
        batch_size=16,
        cache_path=DEFAULT_CACHE,
        rebuild=False
    ):

        if batch_size < 1:
            raise ValueError(
                "batch_size harus minimal 1."
            )

        # Membaca dataset
        self.df = pd.read_csv(csv_path)

        # Validasi kolom
        missing = {"title", "content"}.difference(
            self.df.columns
        )

        if missing:
            raise ValueError(
                f"Kolom dataset tidak ditemukan: "
                f"{', '.join(sorted(missing))}"
            )

        if self.df.empty:
            raise ValueError(
                "Dataset tidak memiliki dokumen."
            )

        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_path = Path(cache_path)
        self.rebuild = rebuild

        # Memilih GPU jika tersedia
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Memuat tokenizer dan model Transformer
        t0 = time.time()

        with console.status(
            "Memuat tokenizer dan model Transformer..."
        ):
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name
            )

            self.model = AutoModel.from_pretrained(
                model_name
            ).to(self.device)

            self.model.eval()

        load_time = time.time() - t0

        # Informasi sistem
        info = make_table(
            "Informasi Sistem",
            ("Item", "left"),
            ("Nilai", "left")
        )

        info.add_row("Dataset", escape(str(csv_path)))
        info.add_row("Total dokumen", str(len(self.df)))
        info.add_row("Model", model_name)
        info.add_row("Device", str(self.device))
        info.add_row("Batch size", str(batch_size))
        info.add_row("Cache embedding", escape(str(self.cache_path)))
        info.add_row(
            "Waktu muat model",
            f"{load_time:.2f} detik"
        )

        console.print(info)

        # Memuat atau membuat embedding semua dokumen
        self._embed_documents()

    # --------------------------------------------------------
    # MENGAMBIL ID DOKUMEN
    # --------------------------------------------------------

    def _doc_id(self, idx):

        value = self.df.iloc[idx].get("doc_id")

        return (
            f"D{idx + 1}"
            if pd.isna(value)
            else str(value)
        )

    # --------------------------------------------------------
    # MENGAMBIL JUDUL DOKUMEN
    # --------------------------------------------------------

    def _title(self, idx):

        return str(
            self.df["title"]
            .fillna("(tanpa judul)")
            .iloc[idx]
        )

    # --------------------------------------------------------
    # PROSES TEXT MENJADI EMBEDDING
    # --------------------------------------------------------

    def _encode(self, texts, description=None):

        starts = range(
            0,
            len(texts),
            self.batch_size
        )

        if description:
            starts = track(
                starts,
                description=description,
                console=console
            )

        batches = []

        for start in starts:

            # Tokenisasi teks
            encoded = self.tokenizer(
                texts[start:start + self.batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )

            encoded = {
                name: tensor.to(self.device)
                for name, tensor in encoded.items()
            }

            # Forward pass Transformer
            with torch.inference_mode():

                output = self.model(**encoded)

                # Attention mask untuk mean pooling
                mask = (
                    encoded["attention_mask"]
                    .unsqueeze(-1)
                    .to(output.last_hidden_state.dtype)
                )

                pooled = (
                    output.last_hidden_state * mask
                ).sum(dim=1)

                pooled = pooled / mask.sum(
                    dim=1
                ).clamp(min=1e-9)

                # Normalisasi vektor
                normalized = F.normalize(
                    pooled,
                    p=2,
                    dim=1
                )

                batches.append(
                    normalized.cpu().numpy()
                )

        return np.concatenate(
            batches,
            axis=0
        )

    # ========================================================
    # TAHAP 1: EMBEDDING DOKUMEN (DENGAN CACHE .npy)
    # ========================================================

    def _embed_documents(self):

        step(
            1,
            "Ubah dokumen menjadi embedding (vektor)"
        )

        # Cek apakah cache lokal sudah ada dan tidak dipaksa rebuild
        if self.cache_path.exists() and not self.rebuild:
            cached = np.load(self.cache_path)

            if cached.shape[0] == len(self.df):
                self.document_embeddings = cached
                rows, dims = cached.shape
                console.print(
                    f"[green]✔ Embedding dimuat dari cache: "
                    f"{escape(str(self.cache_path))} "
                    f"({rows} dokumen × {dims} dimensi)[/green]"
                )
                return

            console.print(
                "[yellow]! Jumlah dokumen di cache berbeda dengan dataset. "
                "Membuat ulang embedding...[/yellow]"
            )

        documents = (
            self.df["content"]
            .fillna("")
            .astype(str)
            .tolist()
        )

        t0 = time.time()

        self.document_embeddings = self._encode(
            documents,
            "Encoding dokumen"
        )

        elapsed = time.time() - t0

        # Simpan ke file lokal .npy
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.cache_path, self.document_embeddings)

        # Tampilkan hanya beberapa embedding
        table = make_table(
            "Hasil Embedding Dokumen",
            ("Doc ID", "left"),
            ("Judul", "left"),
            ("Dimensi", "right"),
            (
                f"{PREVIEW_DIMS} Nilai Pertama",
                "left"
            ),
            ("Norm", "right")
        )

        for i, vec in enumerate(
            self.document_embeddings[:PREVIEW_ROWS]
        ):

            table.add_row(
                escape(self._doc_id(i)),
                short(self._title(i), 40),
                str(vec.size),
                preview_vector(vec),
                f"{np.linalg.norm(vec):.4f}"
            )

        console.print(table)

        note_preview(len(documents))

        rows, dims = self.document_embeddings.shape

        console.print(
            f"[green]✔ Matriks embedding: "
            f"{rows} dokumen × {dims} dimensi "
            f"({elapsed:.2f} detik) • disimpan ke "
            f"{escape(str(self.cache_path))}[/green]"
        )

    # ========================================================
    # PENCARIAN SEMANTIC SEARCH
    # ========================================================

    def search(self, query, top_k=5):

        if top_k < 1:
            raise ValueError(
                "top_k harus minimal 1."
            )

        if not query.strip():
            raise ValueError(
                "Query tidak boleh kosong."
            )

        top_k = min(
            top_k,
            len(self.df)
        )

        t0 = time.time()

        console.print()

        console.print(
            Panel(
                escape(query),
                title="QUERY PENGGUNA",
                border_style="magenta",
                expand=False
            )
        )

        # ====================================================
        # TAHAP 2: EMBEDDING QUERY
        # ====================================================

        step(
            2,
            "Ubah query menjadi embedding"
        )

        query_vec = self._encode([query])[0]

        table = make_table(
            "Embedding Query",
            ("Item", "left"),
            ("Nilai", "left")
        )

        table.add_row(
            "Model",
            self.model_name
        )

        table.add_row(
            "Dimensi",
            str(query_vec.size)
        )

        table.add_row(
            f"{PREVIEW_DIMS} nilai pertama",
            preview_vector(query_vec)
        )

        table.add_row(
            "Norm",
            f"{np.linalg.norm(query_vec):.4f}"
        )

        console.print(table)

        # ====================================================
        # TAHAP 3: COSINE SIMILARITY
        # ====================================================

        step(
            3,
            "Hitung cosine similarity query dan dokumen"
        )

        console.print(
            "cos(q, d) = (q · d) / (‖q‖ × ‖d‖)"
        )

        dots = (
            self.document_embeddings @ query_vec
        )

        doc_norms = np.linalg.norm(
            self.document_embeddings,
            axis=1
        )

        query_norm = np.linalg.norm(
            query_vec
        )

        scores = dots / np.clip(
            doc_norms * query_norm,
            1e-9,
            None
        )

        table = make_table(
            "Perhitungan Cosine Similarity",
            ("Doc ID", "left"),
            ("Judul", "left"),
            ("q · d", "right"),
            ("‖q‖", "right"),
            ("‖d‖", "right"),
            ("Cosine", "right")
        )

        for i in range(
            min(PREVIEW_ROWS, len(scores))
        ):

            table.add_row(
                escape(self._doc_id(i)),
                short(self._title(i), 40),
                f"{dots[i]:.4f}",
                f"{query_norm:.4f}",
                f"{doc_norms[i]:.4f}",
                f"{scores[i]:.4f}"
            )

        console.print(table)

        note_preview(len(scores))

        console.print(
            f"[green]✔ Skor min={scores.min():.4f} "
            f"| max={scores.max():.4f} "
            f"| rata-rata={scores.mean():.4f}[/green]"
        )

        # ====================================================
        # TAHAP 4: RANKING DOKUMEN
        # ====================================================

        step(
            4,
            "Urutkan dokumen dari skor tertinggi"
        )

        order = np.argsort(
            -scores,
            kind="stable"
        )

        table = make_table(
            "Peringkat Kemiripan",
            ("Rank", "right"),
            ("Posisi Awal", "right"),
            ("Doc ID", "left"),
            ("Judul", "left"),
            ("Skor", "right")
        )

        for rank, idx in enumerate(
            order[:max(PREVIEW_ROWS, top_k)],
            start=1
        ):

            table.add_row(
                str(rank),
                str(idx + 1),
                escape(self._doc_id(idx)),
                short(self._title(idx), 50),
                f"{scores[idx]:.4f}",
                style=(
                    "bold green"
                    if rank <= top_k
                    else None
                )
            )

        console.print(table)

        console.print(
            f"[dim]Baris hijau = masuk Top-{top_k}.[/dim]"
        )

        # ====================================================
        # TAHAP 5: HASIL TOP-K
        # ====================================================

        step(
            5,
            f"Tampilkan Top-{top_k} dokumen"
        )

        table = make_table(
            f"Hasil Top-{top_k}",
            ("Rank", "right"),
            ("Doc ID", "left"),
            ("Judul & Cuplikan", "left"),
            ("Skor", "right"),
            ("Visual", "left")
        )

        table.show_lines = True

        results = []

        for rank, idx in enumerate(
            order[:top_k],
            start=1
        ):

            row = self.df.iloc[idx]

            url = (
                ""
                if pd.isna(row.get("url", ""))
                else str(row.get("url", ""))
            )

            content = (
                ""
                if pd.isna(row["content"])
                else str(row["content"])
            )

            item = {
                "doc_id": self._doc_id(idx),
                "title": self._title(idx),
                "url": url,
                "score": float(scores[idx]),
                "snippet": (
                    content[:200]
                    + (
                        "..."
                        if len(content) > 200
                        else ""
                    )
                )
            }

            results.append(item)

            detail = (
                f"[bold]{escape(item['title'])}[/bold]\n"
                f"[dim]{short(content, 140)}[/dim]"
            )

            if url:
                detail += (
                    f"\n[blue]{escape(url)}[/blue]"
                )

            bar = "█" * round(
                max(item["score"], 0) * 15
            )

            table.add_row(
                str(rank),
                escape(item["doc_id"]),
                detail,
                f"{item['score']:.4f}",
                f"[green]{bar}[/green]"
            )

        console.print(table)

        console.print(
            f"[green]✔ Pencarian selesai dalam "
            f"{time.time() - t0:.4f} detik[/green]"
        )

        return results


# ============================================================
# PROGRAM UTAMA
# ============================================================

if __name__ == "__main__":

    dataset_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "dataset_preprocessed.csv"
    )

    retriever = SemanticRetrieval(
        dataset_path,
        batch_size=16
    )

    hasil = retriever.search(
        "kecerdasan buatan dan machine learning",
        top_k=5
    )