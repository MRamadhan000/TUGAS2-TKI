from src.preprocessing import preprocess_text
from src.tfidf_retrieval import TFIDFRetrieval
from src.bm25 import BM25Retrieval
from src.semantic_retrieval import SemanticRetrieval
from src.hybrid_search import HybridSearch

class SearchEngine:
    def __init__(self, csv_path):
        self.tfidf = TFIDFRetrieval(csv_path)
        self.bm25 = BM25Retrieval(csv_path)
        self.semantic = SemanticRetrieval(csv_path)
        self.hybrid = HybridSearch(
            csv_path,
            bm25_retrieval=self.bm25,
            semantic_retrieval=self.semantic,
        )
        
    def search(self, query, method="TF-IDF + Cosine", top_k=10):
        clean_q = preprocess_text(query)
        if method == "TF-IDF + Cosine":
            results = self.tfidf.search(clean_q, top_k=top_k)
        elif method == "BM25":
            results = self.bm25.search(clean_q.split(), top_k=top_k)
        elif method == "Semantic Search":
            results = self.semantic.search(query, top_k=top_k)
        elif method == "Hybrid (BM25 + Semantic)":
            results = self.hybrid.search(query, top_k=top_k)["hybrid"]
        else:
            raise ValueError(f"Metode pencarian tidak dikenal: {method}")
        return clean_q, results