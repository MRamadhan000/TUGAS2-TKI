# Mesin Pencari Teknologi — Tugas 3 Temu Kembali Informasi

Proyek ini membandingkan pencarian leksikal klasik dengan pencarian semantik berbasis Transformer, mengevaluasinya pada query berlabel relevansi, dan menyediakan prototipe Streamlit.

## Isi proyek

| File | Fungsi |
|---|---|
| `data/dataset_teknologi.csv` | Dataset sumber dari Tugas 1. |
| `data/dataset_preprocessed.csv` | Dataset siap pencarian dengan kolom `clean_content`. |
| `src/preprocessing.py` | Normalisasi, stopword removal, dan stemming bahasa Indonesia. |
| `src/bm25.py` | Retrieval Okapi BM25. |
| `src/tfidf_retrieval.py` | Baseline TF-IDF + cosine similarity. |
| `src/semantic_retrieval.py` | Embedding dokumen/query dengan Transformer dan cosine similarity. |
| `src/hybrid_search.py` | Penggabungan BM25 dan Semantic Search memakai RRF serta CLI perbandingan. |
| `src/search_engine.py` | Pemilihan metode pencarian untuk prototipe. |
| `evaluation/queries.csv` | Sepuluh query dan dokumen relevan yang dinilai. |
| `evaluation/evaluate.py` | Menghitung metrik di K yang sama untuk seluruh metode. |
| `evaluation/metrics.csv` | Ringkasan hasil evaluasi terakhir. |
| `evaluation/per_query_results.csv` | Peringkat dan metrik setiap metode untuk setiap query. |
| `app.py` | Antarmuka pencarian Streamlit. |

## 1. Dataset

Dataset memuat **334 dokumen** dengan kolom `doc_id`, `title`, `url`, `content`, `crawl_date`, dan `clean_content` (kolom terakhir ada di dataset hasil preprocessing). Pemeriksaan dataset menemukan 334 `doc_id` unik, tanpa `content` atau `clean_content` kosong, dan tanpa teks duplikat pada kedua kolom tersebut.

`doc_id` dipakai untuk menghubungkan hasil pencarian dengan label relevansi di `evaluation/queries.csv`. CSV menyimpan daftar ID relevan, tetapi tidak mencatat siapa yang menilai atau protokol penilaiannya. Sebelum mengumpulkan laporan, verifikasi label secara manual dan jelaskan kriterianya. Kriteria yang konsisten untuk dipakai: dokumen relevan jika isi utamanya membahas topik query; penyebutan istilah secara kebetulan saja tidak cukup. Gunakan label yang sama untuk seluruh metode.

## 2. Semantic Search berbasis Transformer

Model yang digunakan adalah [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2). Model ini dipilih karena menghasilkan embedding kalimat multibahasa berdimensi 384 dan dirancang untuk kemiripan semantik. Dukungan multibahasanya sesuai untuk query dan dokumen berbahasa Indonesia.

Implementasi di `src/semantic_retrieval.py`:

1. Memuat teks dokumen asli (`content`) dan tokenizer/model yang sama.
2. Membentuk embedding dengan Transformer dan mean pooling yang memperhitungkan attention mask; teks dipotong sampai 128 token. Karena itu, bagian dokumen setelah batas tersebut tidak ikut direpresentasikan.
3. Menormalisasi vektor dokumen dan query, lalu menghitung cosine similarity melalui dot product.
4. Mengurutkan semua dokumen berdasarkan skor dan mengembalikan Top-K beserta ID, judul, URL, snippet, dan skor.

Embedding korpus dihitung satu kali per instance pencarian. Prototipe menyimpan instance tersebut dengan cache resource Streamlit. Model diunduh dari Hugging Face saat pertama kali dijalankan dan kemudian menggunakan cache lokal.

## 3. Menyiapkan dan menjalankan

Gunakan Python 3.10 atau lebih baru dan jalankan perintah berikut dari direktori utama proyek. Di Windows PowerShell:

```powershell
py -3 --version
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika `py -3` tidak tersedia, gunakan `python` untuk membuat virtual environment. Bila aktivasi PowerShell ditolak oleh execution policy, buka Command Prompt lalu aktifkan dengan `.venv\Scripts\activate.bat`.

### Perintah yang dijalankan untuk setiap tugas

Jalankan perintah dari folder utama proyek. Instalasi dependensi di atas cukup dilakukan satu kali; setiap kali membuka terminal baru, aktifkan kembali environment:

```powershell
.venv\Scripts\activate
```

| Tugas | Yang dijalankan |
|---|---|
| **Tugas 1 — pengumpulan data** | Tidak ada perintah crawling di repository ini. Dataset Tugas 1 sudah disediakan di `data/dataset_teknologi.csv`; gunakan file tersebut. |
| **Tugas 2 — metode klasik** | Jalankan preprocessing bila perlu membuat ulang dataset bersih, lalu buat inverted index. Setelah itu jalankan aplikasi dan pilih **BM25** atau **TF-IDF + Cosine**. |
| **Tugas 3 — Semantic Search dan evaluasi** | Jalankan evaluasi dengan `python -m evaluation.evaluate --top-k 5`, kemudian jalankan aplikasi dan pilih **Semantic Search**. Untuk pengayaan, jalankan perbandingan Hybrid RRF dari terminal. |

Perintah lengkap untuk Tugas 2:

```powershell
python src/preprocessing.py
python src/indexing.py
streamlit run app.py
```

Jika `data/dataset_preprocessed.csv` sudah ada dan tidak berubah, preprocessing boleh dilewati. `src/boolean_retrieval.py` berisi kelas pencarian Boolean, tetapi belum memiliki perintah CLI atau pilihan di aplikasi Streamlit.

Perintah lengkap untuk Tugas 3:

```powershell
python -m evaluation.evaluate --top-k 5
streamlit run app.py
```

Untuk pengayaan Hybrid (opsional):

```powershell
python -m src.hybrid_search "keamanan siber" --top-k 5
```

Pastikan kedua CSV berikut tersedia sebelum menjalankan aplikasi atau evaluasi:

- `data/dataset_teknologi.csv` — koleksi sumber.
- `data/dataset_preprocessed.csv` — koleksi dengan kolom `clean_content`, dipakai semua metode.

Dataset hasil preprocessing sudah disertakan. Hanya jika file itu tidak ada atau ingin dibuat ulang dari sumber, jalankan:

```powershell
python src/preprocessing.py
```

Proses tersebut menghapus baris dengan teks kosong dan duplikat, lalu membuat `clean_content`. Aplikasi pencarian saat ini membaca CSV preprocessed secara langsung; pembuatan `index/inverted_index.json` bukan prasyarat untuk Semantic Search, BM25, TF-IDF, maupun Hybrid.

### Prototipe web

```powershell
streamlit run app.py
```

Biarkan terminal berjalan dan buka alamat yang ditampilkan Streamlit (umumnya `http://localhost:8501`) di browser. Pilih **Semantic Search** untuk pencarian Transformer. Prototipe juga menyediakan BM25, TF-IDF + Cosine, dan Hybrid (BM25 + Semantic). Jumlah hasil dimulai dari 5; setiap kartu menampilkan judul, ID dokumen, snippet, skor, dan—untuk Hybrid—peringkat dari masing-masing metode. Memuat model memerlukan internet pada pemakaian pertama dan dapat memerlukan waktu; setelah model masuk cache lokal, pemakaian berikutnya tidak perlu mengunduh ulang.

### Perbandingan Hybrid dari terminal

```powershell
python src/hybrid_search.py "keamanan siber" --top-k 5
```

Perintah tersebut menampilkan hasil BM25, Semantic Search, dan Hybrid secara berurutan. Alternatif sebagai modul:

```powershell
python -m src.hybrid_search "keamanan siber" --top-k 5
```

## 4. Hybrid Search dengan RRF

Hybrid menggabungkan peringkat BM25 dan Transformer Semantic Search, bukan mencampur skor mentah yang skalanya berbeda. Dengan `k=60`, skor dokumen dihitung sebagai:

```text
RRF(d) = 1 / (k + rank_BM25(d)) + 1 / (k + rank_Semantic(d))
```

Dokumen yang tidak muncul di salah satu daftar tidak mendapat kontribusi dari daftar tersebut. Peringkat dimulai dari 1. `src/hybrid_search.py` mengembalikan hasil BM25, Semantic, dan Hybrid agar urutannya dapat dibandingkan.

## 5. Evaluasi

Jalankan evaluasi dengan nilai K yang sama untuk semua metode:

```powershell
python -m evaluation.evaluate --top-k 5
```

Skrip menulis ulang ringkasan ke `evaluation/metrics.csv` dan hasil per query ke `evaluation/per_query_results.csv`. Evaluasi meliputi BM25, TF-IDF + Cosine, Semantic Search, dan Hybrid RRF. Periksa file `queries.csv` terlebih dahulu: setiap query harus memiliki teks dan sekurangnya satu `doc_id` relevan yang benar-benar ada di dataset. Jalankan kembali evaluasi setelah mengubah query, label, dataset, atau kode retrieval; angka di tabel berikut adalah hasil tersimpan untuk 10 query, K=5.

| Metrik | Perhitungan |
|---|---|
| Precision@K | Jumlah dokumen relevan pada Top-K dibagi K. |
| Recall@K | Jumlah dokumen relevan pada Top-K dibagi seluruh dokumen relevan untuk query itu. |
| MRR | Rata-rata kebalikan peringkat dokumen relevan pertama. |
| MAP@K | Rata-rata precision pada posisi dokumen relevan di Top-K, dibagi jumlah seluruh dokumen relevan query tersebut, lalu dirata-ratakan antar-query. |

### Hasil pada 10 query, K=5

| Metode | Precision@5 | Recall@5 | MRR | MAP@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.5000 | 0.4750 | **0.9500** | 0.4448 |
| TF-IDF + Cosine | 0.4600 | 0.4200 | 0.7750 | 0.3270 |
| Semantic Search | 0.5000 | 0.3700 | 0.7500 | 0.3464 |
| Hybrid RRF | **0.5600** | **0.5633** | 0.9000 | **0.4759** |

Pada kumpulan query dan label ini, Hybrid memperoleh Precision@5, Recall@5, dan MAP@5 tertinggi, sedangkan BM25 memperoleh MRR tertinggi. Semantic Search memiliki Precision@5 yang sama dengan BM25, tetapi Recall@5 dan MRR lebih rendah. Hasil ini hanya berlaku untuk dataset, query, dan label yang diuji—bukan bukti bahwa satu metode selalu lebih unggul.

### Contoh perbedaan urutan

1. **Query: “sejarah kecerdasan buatan”**
   - BM25: `D4 → D39 → D23 → D46 → D12`
   - Semantic: `D2 → D18 → D4 → D34 → D15`
   Label relevan: `D2`, `D39`. Semantic menempatkan *Sejarah kecerdasan buatan* (`D2`) di posisi pertama, sementara BM25 menempatkan *Musim dingin kecerdasan buatan* (`D39`) di posisi kedua. BM25 memberi bobot berdasarkan kecocokan term dan frekuensinya; embedding dapat mengurutkan dokumen berdasarkan kedekatan makna konteks.

2. **Query: “kecerdasan buatan generatif”**
   - BM25: `D3 → D52 → D27 → D6 → D140`
   - Semantic: `D15 → D5 → D29 → D18 → D2`
   Label relevan: `D3`, `D49`. BM25 menempatkan *Kecerdasan buatan generatif* (`D3`) di posisi pertama; Semantic tidak menempatkan kedua dokumen berlabel relevan di Top-5. Kemungkinan penyebabnya, embedding untuk query singkat ini lebih dekat ke konteks umum kecerdasan buatan daripada subtopik generatif yang dimaksud.

## Catatan

- Hasil Transformer dapat berbeda sedikit bergantung pada versi pustaka, perangkat, dan konfigurasi runtime.
- Model membutuhkan akses internet saat unduhan pertamanya; setelah itu file model disimpan di cache Hugging Face lokal.
- Untuk kesimpulan evaluasi yang lebih kuat, perluas jumlah query dan tinjau label relevansi bersama penilai/domain expert.
- `python -m compileall -q app.py src evaluation` dapat dipakai untuk pemeriksaan sintaks dasar. Hentikan server Streamlit dengan `Ctrl+C` di terminalnya.
