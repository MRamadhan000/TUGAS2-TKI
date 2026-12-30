# Eksperimen dan Evaluasi Sistem Information Retrieval

Dokumentasi ini menjelaskan dua eksperimen utama sistem Information Retrieval:

1. **Eksperimen 1: Classic Search (BM25) dan Semantic Search**
2. **Eksperimen 2: Hybrid Search (RRF)**

Kedua eksperimen menggunakan Top-K = 5 dan dievaluasi dengan Precision@5, Recall@5, Mean Reciprocal Rank (MRR), dan Mean Average Precision (MAP@5) pada 10 query.

## Alur Sistem

### Gambaran Umum

```mermaid
flowchart TD
    A[data/dataset_teknologi.csv] --> B[Preprocessing]
    B --> C[data/dataset_preprocessed.csv]
    C -->|clean_content| D[Indeks BM25]
    C -->|content| E[Embedding dokumen MiniLM]
    Q[Query pengguna] --> P[preprocess_text + split]
    Q --> S[Embedding query]
    P --> D
    E --> F[Cosine similarity]
    S --> F
    D --> R1[Peringkat BM25]
    F --> R2[Peringkat Semantic]
    R1 --> H[Fusi RRF]
    R2 --> H
    H --> T[Top-K Hybrid]
```

### Struktur File Utama

```text
.
├── app.py                          # aplikasi Streamlit
├── data/
│   ├── dataset_teknologi.csv       # data mentah
│   └── dataset_preprocessed.csv    # hasil preprocessing
├── src/
│   ├── preprocessing.py            # pembersihan teks
│   ├── bm25.py                     # Classic Search
│   ├── semantic_retrieval.py       # Semantic Search
│   └── hybrid_search.py            # fusi RRF
└── evaluation/
    ├── queries.csv                 # query dan dokumen relevan
    ├── evaluate-semantic-classic.py
    ├── evaluate_hybrid.py
    └── results/
```

### Tahap 1: Preprocessing

Data mentah dibaca, lalu baris dengan `content` kosong atau duplikat dibuang. Setiap teks diproses berurutan:

1. Case folding.
2. Hapus URL, email, dan mention; tanda `#` pada hashtag dilepas.
3. Hapus angka dan simbol, lalu rapikan spasi.
4. Stopword removal (Sastrawi).
5. Stemming bahasa Indonesia (Sastrawi).

Hasilnya disimpan di kolom `clean_content`.

```bash
python src/preprocessing.py
```

### Tahap 2A: Classic Search (BM25)

1. Korpus dibentuk dari `clean_content`.
2. Panjang dokumen, rata-rata panjang (`avgdl`), DF, dan IDF dihitung.
3. Query diproses dengan `preprocess_text`, lalu dipecah menjadi token.
4. Skor tiap dokumen dihitung dengan `k1 = 1.2` dan `b = 0.75`.
5. Dokumen diurutkan; hanya skor di atas 0 yang dikembalikan, sehingga hasil bisa kurang dari Top-K.

### Tahap 2B: Semantic Search

1. Model `paraphrase-multilingual-MiniLM-L12-v2` dimuat (GPU jika tersedia).
2. Kolom `content` (teks asli) di-encode dengan mean pooling dan normalisasi L2. Teks dipotong pada 128 token, jadi bagian akhir dokumen panjang tidak ikut terwakili.
3. Query di-encode dengan cara yang sama, tanpa preprocessing.
4. Cosine similarity dihitung, lalu dokumen diurutkan.
5. Minimal lima hasil dikembalikan, selama jumlah dokumen mencukupi.

Embedding dokumen dibuat ulang setiap kali class `SemanticRetrieval` diinisialisasi.

### Tahap 3: Hybrid Search (RRF)

Diimplementasikan di `src/hybrid_search.py` (class `HybridSearch`).

1. Jumlah kandidat: `pool_k = max(top_k, candidate_k)`, dengan `candidate_k = 20`.
2. BM25 menerima query hasil preprocessing; Semantic Search menerima query asli. Masing-masing mengambil `pool_k` kandidat.
3. Setiap dokumen mendapat kontribusi `1 / (rrf_k + rank)` dari tiap daftar yang memuatnya. Jika hanya muncul di satu daftar, ia hanya mendapat satu kontribusi.
4. Dokumen diurutkan berdasarkan jumlah skor, lalu diambil Top-K. Jika skor sama, urutan masuk dipertahankan (BM25 diproses lebih dulu).
5. Hasil dikembalikan sebagai `bm25`, `semantic`, dan `hybrid`, lengkap dengan `bm25_rank` dan `semantic_rank`.

```text
RRF(d) = Σ 1 / (rrf_k + rank_i(d)), rrf_k default = 60
```

Dengan `rrf_k = 60` dan 20 kandidat, dokumen yang muncul di kedua daftar selalu mengalahkan dokumen yang hanya ada di satu daftar. Skor terendah untuk dua daftar adalah 2/80 = 0.0250, sedangkan skor tertinggi untuk satu daftar adalah 1/61 = 0.0164.

Bisa juga dijalankan lewat terminal:

```bash
python -m src.hybrid_search "kecerdasan buatan" --top-k 5
```

Tanpa query, program masuk ke mode interaktif.

### Tahap 4: Evaluasi

1. Baca dataset dan `evaluation/queries.csv` (`query_id`, `query_text`, `relevant_doc_ids`).
2. Validasi bahwa setiap query punya dokumen relevan yang ada di dataset.
3. Jalankan setiap query pada tiap metode.
4. Hitung Precision@K, Recall@K, MRR, dan MAP@K, lalu rata-ratakan.
5. Simpan `per_query_results.csv`, `metrics.csv`, dan `evaluation_output.txt`.

### Tahap 5: Aplikasi Streamlit (`app.py`)

```mermaid
flowchart TD
    A[Aplikasi dibuka] --> B[Muat BM25, model, dan embedding - di-cache]
    B --> C[Pilih mode, Top-K, dan rrf_k]
    C --> D[Masukkan query, klik Cari]
    D --> E{Query kosong?}
    E -->|Ya| W[Tampilkan peringatan]
    E -->|Tidak| F[Preprocessing query untuk BM25]
    F --> M{Mode}
    M -->|BM25| G[BM25 search]
    M -->|Semantic| H[Semantic search]
    M -->|Hybrid atau Bandingkan| I[HybridSearch]
    G --> R[Kartu hasil, skor, sorotan kata]
    H --> R
    I --> R
```

- **Mode:** Bandingkan 3 Metode (default), Hybrid, Semantic, atau BM25.
- **Pengaturan:** Top-K 5 sampai 20 (default 5) dan `rrf_k` 10 sampai 100 (default 60, kelipatan 5).
- **Cache:** sistem dasar dimuat sekali dengan `st.cache_resource`; objek Hybrid di-cache per nilai `rrf_k`.
- **Info query:** menampilkan teks asli untuk Semantic dan token hasil preprocessing untuk BM25.
- **Kartu hasil:** judul, ID, skor atau peringkat, cuplikan dengan sorotan kata, dan tautan sumber jika ada. Kartu Semantic dan Hybrid juga menampilkan teks yang dibaca model (maks. 128 token).
- **Analisis perbandingan:** irisan dan hasil eksklusif tiap metode, rincian rumus RRF, serta tabel peringkat berdampingan.
- **Evaluasi offline:** `metrics.csv` dari `evaluation/results/klasik` dan `hybrid` ditampilkan jika file tersedia.

## 1. Menjalankan Eksperimen

### 1.0 Persiapan

```bash
pip install pandas numpy torch transformers rich streamlit Sastrawi
python src/preprocessing.py
```

Jalankan semua perintah dari folder utama proyek. Model Semantic diunduh otomatis saat pertama kali dipakai.

### 1.1 Eksperimen 1: BM25 dan Semantic Search

```bash
python -m evaluation.evaluate-semantic-classic --top-k 5
```

Hasil tersimpan di `evaluation/results/klasik`.

- **BM25 (Classic Search):** lexical matching, mencocokkan istilah query dengan istilah dalam dokumen.
- **Semantic Search:** memakai embedding untuk menemukan dokumen berdasarkan kemiripan makna.

### 1.2 Eksperimen 2: Hybrid Search (RRF)

```bash
python -m evaluation.evaluate_hybrid --top-k 5 --rrf-k 60
```

Hasil tersimpan di `evaluation/results/hybrid`. Hybrid Search menggabungkan peringkat BM25 dan Semantic Search dengan **Reciprocal Rank Fusion (RRF)**. `--rrf-k 60` adalah konstanta dalam perhitungan skor fusi.

### 1.3 Menjalankan Aplikasi Streamlit

```bash
streamlit run app.py
```

### 1.4 Menjalankan Aplikasi dengan Docker

Bangun image dan jalankan container dari folder utama proyek:

```bash
docker build -t tki-streamlit .
docker run --rm -p 8501:8501 tki-streamlit
```

Buka `http://localhost:8501` di browser. Model Semantic akan diunduh saat pertama kali aplikasi dijalankan, sehingga container membutuhkan akses internet.

## 2. Metrik Evaluasi

- **Precision@5:** proporsi dokumen relevan di antara lima dokumen teratas.
- **Recall@5:** proporsi seluruh dokumen relevan yang ditemukan dalam lima teratas.
- **MRR:** rata-rata kebalikan peringkat dokumen relevan pertama.
- **MAP@5:** rata-rata Average Precision pada lima peringkat teratas; memperhatikan posisi dokumen relevan.

Nilai berada pada rentang 0 sampai 1, semakin tinggi semakin baik.

### Query Uji dan Ground Truth

File `evaluation/queries.csv` berisi 10 query. Recall@5 maksimum adalah nilai tertinggi yang mungkin dicapai dengan lima hasil.

| ID | Query | Jumlah relevan | Recall@5 maksimum | Dokumen relevan |
|---|---|---:|---:|---|
| Q1 | sejarah kecerdasan buatan | 2 | 1.00 | D2, D39 |
| Q2 | kecerdasan buatan generatif | 2 | 1.00 | D3, D49 |
| Q3 | keamanan siber | 25 | 0.20 | D202, D266, D267, D268, D269, D270, D271, D272, D273, D274, D275, D276, D277, D279, D282, D283, D286, D288, D289, D290, D291, D292, D293, D294, D306 |
| Q4 | komputasi awan | 10 | 0.50 | D111, D302, D303, D306, D307, D308, D309, D314, D315, D320 |
| Q5 | pembelajaran mesin | 20 | 0.25 | D38, D81, D83, D85, D86, D90, D91, D96, D97, D99, D100, D105, D107, D110, D112, D115, D116, D137, D138, D145 |
| Q6 | robotika | 15 | 0.33 | D157, D158, D159, D162, D163, D164, D167, D170, D173, D178, D180, D181, D185, D187, D191 |
| Q7 | komputer kuantum | 2 | 1.00 | D100, D225 |
| Q8 | internet untuk segala | 1 | 1.00 | D242 |
| Q9 | jaringan saraf tiruan | 3 | 1.00 | D137, D138, D145 |
| Q10 | regulasi kecerdasan buatan | 4 | 1.00 | D17, D20, D37, D43 |

Rata-rata Recall@5 maksimum untuk 10 query adalah **0.7283**, jadi Recall@5 sistem sebaiknya dibandingkan dengan angka ini, bukan dengan 1.0.

## 3. Eksperimen 1: Classic Search dan Semantic Search

### 3.1 Hasil Rata-rata

| Metode | Precision@5 | Recall@5 | MRR | MAP@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.5000 | 0.4750 | 0.9500 | 0.6777 |
| Semantic Search | 0.5000 | 0.3700 | 0.7500 | 0.6181 |

### 3.2 Hasil per Query

**Precision@5**

| Query | BM25 | Semantic |
|---|---:|---:|
| Q1 sejarah kecerdasan buatan | 0.2 | 0.2 |
| Q2 kecerdasan buatan generatif | 0.2 | 0 |
| Q3 keamanan siber | 1 | 1 |
| Q4 komputasi awan | 1 | 1 |
| Q5 pembelajaran mesin | 0.8 | 1 |
| Q6 robotika | 0.8 | 1 |
| Q7 komputer kuantum | 0.4 | 0 |
| Q8 internet untuk segala | 0.2 | 0.2 |
| Q9 jaringan saraf tiruan | 0.2 | 0.4 |
| Q10 regulasi kecerdasan buatan | 0.2 | 0.2 |

**Recall@5**

| Query | BM25 | Semantic |
|---|---:|---:|
| Q1 sejarah kecerdasan buatan | 0.5 | 0.5 |
| Q2 kecerdasan buatan generatif | 0.5 | 0 |
| Q3 keamanan siber | 0.2 | 0.2 |
| Q4 komputasi awan | 0.5 | 0.5 |
| Q5 pembelajaran mesin | 0.2 | 0.25 |
| Q6 robotika | 0.2667 | 0.3333 |
| Q7 komputer kuantum | 1 | 0 |
| Q8 internet untuk segala | 1 | 1 |
| Q9 jaringan saraf tiruan | 0.3333 | 0.6667 |
| Q10 regulasi kecerdasan buatan | 0.25 | 0.25 |

**MRR**

| Query | BM25 | Semantic |
|---|---:|---:|
| Q1 sejarah kecerdasan buatan | 0.5 | 1 |
| Q2 kecerdasan buatan generatif | 1 | 0 |
| Q3 keamanan siber | 1 | 1 |
| Q4 komputasi awan | 1 | 1 |
| Q5 pembelajaran mesin | 1 | 1 |
| Q6 robotika | 1 | 1 |
| Q7 komputer kuantum | 1 | 0 |
| Q8 internet untuk segala | 1 | 1 |
| Q9 jaringan saraf tiruan | 1 | 1 |
| Q10 regulasi kecerdasan buatan | 1 | 0.5 |

**MAP@5**

| Query | BM25 | Semantic |
|---|---:|---:|
| Q1 sejarah kecerdasan buatan | 0.25 | 0.5 |
| Q2 kecerdasan buatan generatif | 0.5 | 0 |
| Q3 keamanan siber | 1 | 1 |
| Q4 komputasi awan | 1 | 1 |
| Q5 pembelajaran mesin | 0.8 | 1 |
| Q6 robotika | 0.6433 | 1 |
| Q7 komputer kuantum | 1 | 0 |
| Q8 internet untuk segala | 1 | 1 |
| Q9 jaringan saraf tiruan | 0.3333 | 0.5556 |
| Q10 regulasi kecerdasan buatan | 0.25 | 0.125 |

### 3.3 Dokumen yang Dikembalikan

| Query | Metode | Lima dokumen teratas |
|---|---|---|
| Q1 | BM25 | D4, D39, D23, D46, D12 |
| Q1 | Semantic | D2, D18, D4, D34, D15 |
| Q2 | BM25 | D3, D52, D27, D6, D140 |
| Q2 | Semantic | D15, D5, D29, D18, D2 |
| Q3 | BM25 | D266, D291, D273, D269, D272 |
| Q3 | Semantic | D202, D274, D269, D267, D306 |
| Q4 | BM25 | D315, D307, D308, D302, D303 |
| Q4 | Semantic | D302, D315, D308, D320, D309 |
| Q5 | BM25 | D38, D100, D99, D116, D84 |
| Q5 | Semantic | D97, D38, D86, D105, D83 |
| Q6 | BM25 | D162, D165, D157, D159, D180 |
| Q6 | Semantic | D157, D191, D164, D180, D185 |
| Q7 | BM25 | D225, D100, D120, D321, D325 |
| Q7 | Semantic | D214, D201, D233, D205, D192 |
| Q8 | BM25 | D242, D238, D252, D114, D14 |
| Q8 | Semantic | D242, D247, D237, D254, D232 |
| Q9 | BM25 | D137, D80, D154, D57, D45 |
| Q9 | Semantic | D138, D57, D145, D104, D131 |
| Q10 | BM25 | D17, D276, D24, D62, D77 |
| Q10 | Semantic | D40, D17, D29, D15, D18 |

### 3.4 Interpretasi

- **Precision@5 sama (0.50)**, tetapi polanya berbeda. BM25 lebih unggul pada Q2 dan Q7, sedangkan Semantic Search lebih unggul pada Q5, Q6, dan Q9.
- **Semantic Search gagal total pada Q2 (kecerdasan buatan generatif) dan Q7 (komputer kuantum)**: tidak ada dokumen relevan di lima teratas. Dua query ini sangat menurunkan rata-ratanya.
- **BM25 sangat konsisten di peringkat pertama**: MRR 1.0 pada 9 dari 10 query. Hanya Q1 yang dokumen relevan pertamanya berada di peringkat 2.
- **Semantic Search menaruh dokumen relevan lebih awal pada Q1** (MAP@5 0.50 berbanding 0.25).

Kesimpulan: secara rata-rata BM25 lebih baik pada Recall@5, MRR, dan MAP@5, tetapi Semantic Search lebih baik pada sebagian query. Keduanya saling melengkapi.

## 4. Eksperimen 2: Hybrid Search (RRF)

RRF memberi skor berdasarkan posisi peringkat, sehingga dokumen yang berperingkat baik pada kedua metode cenderung naik.

### 4.1 Hasil Rata-rata

| Metode | Precision@5 | Recall@5 | MRR | MAP@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.5000 | 0.4750 | **0.9500** | 0.6777 |
| Semantic Search | 0.5000 | 0.3700 | 0.7500 | 0.6181 |
| Hybrid (RRF) | **0.5800** | **0.5533** | 0.9000 | **0.7339** |

### 4.2 Hasil per Query

**Precision@5**

| Query | BM25 | Semantic | Hybrid |
|---|---:|---:|---:|
| Q1 sejarah kecerdasan buatan | 0.2 | 0.2 | 0.4 |
| Q2 kecerdasan buatan generatif | 0.2 | 0 | 0.2 |
| Q3 keamanan siber | 1 | 1 | 1 |
| Q4 komputasi awan | 1 | 1 | 1 |
| Q5 pembelajaran mesin | 0.8 | 1 | 1 |
| Q6 robotika | 0.8 | 1 | 1 |
| Q7 komputer kuantum | 0.4 | 0 | 0.2 |
| Q8 internet untuk segala | 0.2 | 0.2 | 0.2 |
| Q9 jaringan saraf tiruan | 0.2 | 0.4 | 0.6 |
| Q10 regulasi kecerdasan buatan | 0.2 | 0.2 | 0.2 |

**Recall@5**

| Query | BM25 | Semantic | Hybrid |
|---|---:|---:|---:|
| Q1 sejarah kecerdasan buatan | 0.5 | 0.5 | 1 |
| Q2 kecerdasan buatan generatif | 0.5 | 0 | 0.5 |
| Q3 keamanan siber | 0.2 | 0.2 | 0.2 |
| Q4 komputasi awan | 0.5 | 0.5 | 0.5 |
| Q5 pembelajaran mesin | 0.2 | 0.25 | 0.25 |
| Q6 robotika | 0.2667 | 0.3333 | 0.3333 |
| Q7 komputer kuantum | 1 | 0 | 0.5 |
| Q8 internet untuk segala | 1 | 1 | 1 |
| Q9 jaringan saraf tiruan | 0.3333 | 0.6667 | 1 |
| Q10 regulasi kecerdasan buatan | 0.25 | 0.25 | 0.25 |

**MRR**

| Query | BM25 | Semantic | Hybrid |
|---|---:|---:|---:|
| Q1 sejarah kecerdasan buatan | 0.5 | 1 | 0.5 |
| Q2 kecerdasan buatan generatif | 1 | 0 | 1 |
| Q3 keamanan siber | 1 | 1 | 1 |
| Q4 komputasi awan | 1 | 1 | 1 |
| Q5 pembelajaran mesin | 1 | 1 | 1 |
| Q6 robotika | 1 | 1 | 1 |
| Q7 komputer kuantum | 1 | 0 | 1 |
| Q8 internet untuk segala | 1 | 1 | 1 |
| Q9 jaringan saraf tiruan | 1 | 1 | 0.5 |
| Q10 regulasi kecerdasan buatan | 1 | 0.5 | 1 |

**MAP@5**

| Query | BM25 | Semantic | Hybrid |
|---|---:|---:|---:|
| Q1 sejarah kecerdasan buatan | 0.25 | 0.5 | 0.45 |
| Q2 kecerdasan buatan generatif | 0.5 | 0 | 0.5 |
| Q3 keamanan siber | 1 | 1 | 1 |
| Q4 komputasi awan | 1 | 1 | 1 |
| Q5 pembelajaran mesin | 0.8 | 1 | 1 |
| Q6 robotika | 0.6433 | 1 | 1 |
| Q7 komputer kuantum | 1 | 0 | 0.5 |
| Q8 internet untuk segala | 1 | 1 | 1 |
| Q9 jaringan saraf tiruan | 0.3333 | 0.5556 | 0.6389 |
| Q10 regulasi kecerdasan buatan | 0.25 | 0.125 | 0.25 |

### 4.3 Dokumen yang Dikembalikan Hybrid

| Query | Metode | Lima dokumen teratas |
|---|---|---|
| Q1 | Hybrid | D4, D39, D18, D34, D2 |
| Q2 | Hybrid | D3, D1, D11, D28, D8 |
| Q3 | Hybrid | D269, D272, D291, D274, D266 |
| Q4 | Hybrid | D315, D302, D308, D307, D320 |
| Q5 | Hybrid | D38, D100, D99, D83, D105 |
| Q6 | Hybrid | D157, D162, D180, D191, D164 |
| Q7 | Hybrid | D225, D192, D205, D200, D193 |
| Q8 | Hybrid | D242, D114, D238, D247, D252 |
| Q9 | Hybrid | D57, D137, D138, D145, D154 |
| Q10 | Hybrid | D17, D29, D40, D276, D24 |

### 4.4 Interpretasi per Query

| Query | Interpretasi |
|---|---|
| Q1 | Hybrid menemukan semua dokumen relevan (Recall 1.0), lebih baik dari kedua metode tunggal. MAP@5 (0.45) masih di bawah Semantic (0.50). |
| Q2 | Hybrid menyamai BM25 dan menutup kegagalan Semantic. |
| Q3 | Ketiganya sempurna pada Precision, MRR, dan MAP. Recall 0.20 adalah batas maksimum karena dokumen relevan jauh lebih dari lima. |
| Q4 | Ketiganya sama. Recall 0.50 juga sudah maksimum untuk lima hasil. |
| Q5 | Hybrid menyamai Semantic dan lebih baik dari BM25. |
| Q6 | Hybrid menyamai Semantic dan lebih baik dari BM25. |
| Q7 | Hybrid **turun** dibanding BM25: Recall dari 1.0 ke 0.5 dan MAP@5 dari 1.0 ke 0.5. D100 (peringkat 2 di BM25) tergeser oleh dokumen yang muncul di kedua daftar kandidat. |
| Q8 | Ketiganya sempurna pada Recall, MRR, dan MAP. Precision 0.20 adalah batas maksimum karena hanya ada satu dokumen relevan. |
| Q9 | Hybrid paling banyak menemukan dokumen relevan (Recall 1.0), tetapi MRR turun ke 0.5 karena peringkat pertama tidak relevan. |
| Q10 | Hybrid sama dengan BM25. Ketiga metode hanya menemukan satu dari empat dokumen relevan. |

### 4.5 Interpretasi Keseluruhan

- Dibanding BM25, rata-rata Hybrid naik 0.08 pada Precision@5, sekitar 0.078 pada Recall@5, dan 0.056 pada MAP@5.
- MRR Hybrid (0.90) lebih rendah dari BM25 (0.95) karena Q9. Pada Q1 keduanya sama-sama 0.5.
- Parameter `candidate_k` dan `rrf_k` memengaruhi hasil fusi, sehingga layak diuji dengan beberapa nilai.
- Hybrid tidak selalu menang di setiap query. Q7 menunjukkan bahwa RRF dapat menurunkan hasil ketika salah satu metode sama sekali meleset.
- Precision@5 dan Recall@5 harus dibaca bersama jumlah dokumen relevan tiap query. Nilai rendah pada Q3 (Recall) dan Q8 (Precision) bukan berarti sistem gagal.
- Q10 perlu dianalisis lebih lanjut karena semua metode lemah.

## 5. Kesimpulan Akhir

1. BM25 lebih baik daripada Semantic Search pada Recall@5, MRR, dan MAP@5, dengan Precision@5 yang sama.
2. Hybrid (RRF) terbaik pada Precision@5 (0.58), Recall@5 (0.5533), dan MAP@5 (0.7339).
3. BM25 tetap terbaik pada MRR (0.95).

Berdasarkan dataset, 10 query, dan konfigurasi ini, Hybrid Search adalah pendekatan yang paling menjanjikan. Karena jumlah query masih sedikit, kesimpulan ini belum bisa digeneralisasi.

## 6. Ringkasan Perintah

| Kebutuhan | Perintah |
|---|---|
| Eksperimen 1 | `python -m evaluation.evaluate-semantic-classic --top-k 5` |
| Eksperimen 2 | `python -m evaluation.evaluate_hybrid --top-k 5 --rrf-k 60` |
| Aplikasi Streamlit | `streamlit run app.py` |

Lokasi hasil: `evaluation/results/klasik` (Eksperimen 1) dan `evaluation/results/hybrid` (Eksperimen 2).