from src.bm25 import BM25Retrieval
from src.preprocessing import preprocess_text
from src.semantic_retrieval import SemanticRetrieval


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