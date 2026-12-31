import math
import pickle
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd


class BM25Retrieval:
    def __init__(self, csv_path, k1=1.2, b=0.75, index_path="data/bm25_index.pkl", rebuild=False):
        self.csv_path = csv_path
        self.index_path = Path(index_path)
        self.df = pd.read_csv(csv_path)
        self.k1 = k1
        self.b = b

        # Jika file indeks lokal sudah ada dan tidak dipaksa rebuild, langsung muat
        if self.index_path.exists() and not rebuild:
            self._load_index()
        else:
            self._build_index()
            self._save_index()

    def _build_index(self):
        # 3. Membentuk korpus dokumen (tokenisasi)
        self.corpus = [str(text).split() for text in self.df['clean_content'].fillna('')]

        # 4. Panjang dokumen & rata-rata (avgdl)
        self.doc_len = [len(doc) for doc in self.corpus]
        self.avgdl = float(np.mean(self.doc_len)) if len(self.doc_len) > 0 else 0.0
        self.N = len(self.corpus)

        # 5. Document Frequency (DF)
        self.doc_freqs = Counter()
        for doc in self.corpus:
            for word in set(doc):
                self.doc_freqs[word] += 1

        # 6. Inverse Document Frequency (IDF)
        self.idf = {}
        for word, freq in self.doc_freqs.items():
            self.idf[word] = math.log(1 + (self.N - freq + 0.5) / (freq + 0.5))

    def _save_index(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "corpus": self.corpus,
            "doc_len": self.doc_len,
            "avgdl": self.avgdl,
            "N": self.N,
            "doc_freqs": self.doc_freqs,
            "idf": self.idf,
        }
        with open(self.index_path, "wb") as f:
            pickle.dump(data, f)

    def _load_index(self):
        with open(self.index_path, "rb") as f:
            data = pickle.load(f)
        self.corpus = data["corpus"]
        self.doc_len = data["doc_len"]
        self.avgdl = data["avgdl"]
        self.N = data["N"]
        self.doc_freqs = data["doc_freqs"]
        self.idf = data["idf"]

    def search(self, query_tokens, top_k=10):
        scores = np.zeros(self.N)

        for term in query_tokens:
            if term not in self.idf:
                continue

            idf_val = self.idf[term]
            for idx, doc in enumerate(self.corpus):
                tf = doc.count(term)
                if tf > 0:
                    dl = self.doc_len[idx]
                    numerator = tf * (self.k1 + 1)
                    denominator = tf + self.k1 * (1 - self.b + self.b * (dl / self.avgdl))
                    scores[idx] += idf_val * (numerator / denominator)

        top_indices = scores.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "doc_id": self.df.iloc[idx].get('doc_id', f"D{idx+1}"),
                    "title": self.df.iloc[idx]['title'],
                    "url": self.df.iloc[idx]['url'],
                    "score": float(scores[idx]),
                    "snippet": str(self.df.iloc[idx]['content'])[:200] + "..."
                })

        return results