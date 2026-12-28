import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

class SemanticRetrieval:
    def __init__(self, csv_path, model_name=DEFAULT_MODEL, batch_size=16):
        if batch_size < 1:
            raise ValueError("batch_size harus minimal 1.")

        print(f"[INFO] Membaca dataset dari: {csv_path}")
        self.df = pd.read_csv(csv_path)
        required_columns = {"title", "content"}
        missing_columns = required_columns.difference(self.df.columns)
        if missing_columns:
            raise ValueError(
                f"Kolom dataset tidak ditemukan: {', '.join(sorted(missing_columns))}"
            )
        if self.df.empty:
            raise ValueError("Dataset tidak memiliki dokumen.")
        print(f"[INFO] Dataset berhasil dimuat. Total dokumen: {len(self.df)}")

        self.model_name = model_name
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Device yang digunakan: {self.device}")

        print(f"[INFO] Memuat tokenizer & model: {model_name}")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        print(f"[INFO] Model siap dalam {time.time() - t0:.2f} detik")

        self.documents = self.df["content"].fillna("").astype(str).tolist()
        print(f"[INFO] Mulai membuat embedding untuk {len(self.documents)} dokumen...")
        t1 = time.time()
        self.document_embeddings = self._encode(self.documents, label="dokumen")
        print(
            f"[INFO] Selesai encoding dokumen dalam {time.time() - t1:.2f} detik | "
            f"Shape embedding: {self.document_embeddings.shape}"
        )

    def _encode(self, texts, label="teks"):
        batches = []
        total = len(texts)
        total_batches = (total + self.batch_size - 1) // self.batch_size

        for batch_idx, start in enumerate(range(0, total, self.batch_size), start=1):
            end = min(start + self.batch_size, total)
            print(
                f"  [ENCODE:{label}] Batch {batch_idx}/{total_batches} "
                f"(indeks {start}..{end - 1})"
            )

            encoded = self.tokenizer(
                texts[start:end],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}

            with torch.inference_mode():
                output = self.model(**encoded)
                mask = encoded["attention_mask"].unsqueeze(-1).to(
                    output.last_hidden_state.dtype
                )
                pooled = (output.last_hidden_state * mask).sum(dim=1)
                pooled = pooled / mask.sum(dim=1).clamp(min=1e-9)
                normalized = F.normalize(pooled, p=2, dim=1).cpu().numpy()
                batches.append(normalized)

        return np.concatenate(batches, axis=0)

    def search(self, query, top_k=10):
        if top_k < 1:
            raise ValueError("top_k harus minimal 1.")
        if not query.strip():
            raise ValueError("Query tidak boleh kosong.")

        print(f"\n[SEARCH] Query: '{query}' (top_k={top_k})")
        t0 = time.time()

        query_embedding = self._encode([query], label="query")[0]
        print(f"  [SEARCH] Shape query_embedding: {query_embedding.shape}")

        scores = self.document_embeddings @ query_embedding
        print(
            f"  [SEARCH] Skor cosine similarity dihitung | "
            f"min={scores.min():.4f}, max={scores.max():.4f}"
        )

        top_indices = np.argsort(scores)[::-1][:top_k]
        print(f"  [SEARCH] Indeks top-{top_k}: {top_indices.tolist()}")

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            row = self.df.iloc[idx]
            item = {
                "doc_id": row.get("doc_id", f"D{idx + 1}"),
                "title": row["title"],
                "url": row.get("url", ""),
                "score": float(scores[idx]),
                "snippet": str(row["content"])[:200] + "...",
            }
            results.append(item)
            print(
                f"  #{rank} | {item['doc_id']} | score={item['score']:.4f} | {item['title']}"
            )

        print(f"[SEARCH] Selesai dalam {time.time() - t0:.4f} detik")
        return results


if __name__ == "__main__":
    dataset_path = (
        Path(__file__).resolve().parents[1] / "data" / "dataset_teknologi.csv"
    )
    retriever = SemanticRetrieval(dataset_path, batch_size=16)
    hasil = retriever.search("kecerdasan buatan dan machine learning", top_k=5)