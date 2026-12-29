import html
import re
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

# Pastikan ROOT proyek dan folder src bisa diimpor dari mana pun app dijalankan
ROOT = Path(__file__).resolve().parent
for path in (ROOT, ROOT / ""):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

DATASET = ROOT / "data" / "dataset_preprocessed.csv"
KLASIK_METRICS_PATH = ROOT / "evaluation" / "results" / "klasik" / "metrics.csv"
HYBRID_METRICS_PATH = ROOT / "evaluation" / "results" / "hybrid" / "metrics.csv"

st.set_page_config(
    page_title="Pencarian Dokumen: BM25, Semantic & Hybrid (RRF)",
    page_icon="🔎",
    layout="wide",
)

# ============================================================
# TEMA & GAYA UI (Kontras tinggi, aman di mode terang/gelap)
# ============================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.hero-box {
    background: linear-gradient(135deg, #FAF7F2 0%, #F3ECE0 100%);
    border: 1px solid #E2D8C8;
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
    color: #1C1917;
}
.hero-title {
    font-family: 'Lora', Georgia, serif;
    font-size: 1.95rem;
    font-weight: 700;
    color: #1C1917;
    margin: 0 0 0.35rem 0;
    line-height: 1.25;
}
.hero-sub {
    color: #57534E;
    font-size: 0.96rem;
    margin: 0;
    line-height: 1.55;
}

.method-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.15rem;
}
@media (max-width: 900px) {
    .method-grid { grid-template-columns: 1fr; }
}
.method-card {
    background: #FFFFFF;
    border: 1px solid #E7E5E4;
    border-top: 4px solid #78716C;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    color: #1C1917;
}
.method-card.bm25 { border-top-color: #B45309; }
.method-card.semantic { border-top-color: #1D4ED8; }
.method-card.hybrid { border-top-color: #0F766E; }
.method-card-title {
    font-weight: 700;
    font-size: 0.94rem;
    margin-bottom: 0.25rem;
    color: #1C1917;
}
.method-card-desc {
    font-size: 0.83rem;
    color: #57534E;
    line-height: 1.45;
    margin: 0;
}

.insight-box {
    background: #FAF7F2;
    border: 1px solid #E2D8C8;
    border-left: 4px solid #0F766E;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.75rem 0 1rem 0;
    color: #1C1917;
    font-size: 0.92rem;
    line-height: 1.55;
}

.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
    margin: 0.35rem 0 0.55rem 0;
}
.badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.01em;
}
.badge-bm25 { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.badge-semantic { background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; }
.badge-hybrid { background: #CCFBF1; color: #115E59; border: 1px solid #5EEAD4; }
.badge-neutral { background: #F5F5F4; color: #44403C; border: 1px solid #D6D3D1; }

.formula-box {
    background: #F5F5F4;
    border: 1px solid #E7E5E4;
    border-radius: 8px;
    padding: 0.45rem 0.7rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.78rem;
    color: #292524;
    margin: 0.45rem 0 0.55rem 0;
    overflow-x: auto;
}

.score-bar-track {
    width: 100%;
    height: 8px;
    background: #E7E5E4;
    border-radius: 999px;
    overflow: hidden;
    margin: 0.3rem 0 0.55rem 0;
}
.score-bar-fill {
    height: 100%;
    border-radius: 999px;
}

.snippet-text {
    font-size: 0.89rem;
    line-height: 1.55;
    margin: 0.35rem 0 0.5rem 0;
}
.snippet-text mark {
    background: #FDE68A;
    color: #1C1917;
    padding: 0.05rem 0.22rem;
    border-radius: 4px;
    font-weight: 600;
}

.col-header {
    padding: 0.65rem 0.9rem;
    border-radius: 10px;
    font-weight: 700;
    font-size: 0.95rem;
    margin-bottom: 0.65rem;
}
.col-bm25 { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.col-semantic { background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; }
.col-hybrid { background: #CCFBF1; color: #115E59; border: 1px solid #5EEAD4; }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# MEMUAT SISTEM & DATA (CACHED)
# ============================================================

@st.cache_resource(show_spinner="Memuat BM25, model Semantic, dan embedding dokumen...")
def load_base_systems():
    from src.bm25 import BM25Retrieval
    from src.preprocessing import preprocess_text
    from src.semantic_retrieval import SemanticRetrieval

    bm25 = BM25Retrieval(str(DATASET))
    semantic = SemanticRetrieval(str(DATASET))
    positions = {str(semantic._doc_id(i)): i for i in range(len(semantic.df))}
    return bm25, semantic, preprocess_text, positions


@st.cache_resource(show_spinner=False)
def load_hybrid(_bm25, _semantic, rrf_k):
    from src.hybrid_search import HybridSearch

    return HybridSearch(
        str(DATASET),
        bm25_retrieval=_bm25,
        semantic_retrieval=_semantic,
        rrf_k=rrf_k,
    )


def load_offline_metrics():
    """Membaca hasil evaluasi offline dari evaluation/results jika tersedia."""
    frames = []
    for label, path in (
        ("Klasik (evaluate.py)", KLASIK_METRICS_PATH),
        ("Hybrid (evaluate_hybrid.py)", HYBRID_METRICS_PATH),
    ):
        if path.exists():
            try:
                df = pd.read_csv(path)
                df.insert(0, "Sumber", label)
                frames.append(df)
            except Exception:
                continue
    return frames


# ============================================================
# HELPER TEKS & INTERPRETASI
# ============================================================

def clean_str(value):
    return "" if value is None or pd.isna(value) else str(value)


def get_doc_meta(semantic_df, positions, item):
    """Mengambil title, content, dan url secara aman untuk semua metode."""
    doc_id = str(item["doc_id"])
    idx = positions.get(doc_id)
    if idx is not None:
        row = semantic_df.iloc[idx]
        title = clean_str(item.get("title") or row.get("title")) or f"Dokumen {doc_id}"
        content = clean_str(row.get("content"))
        url = clean_str(item.get("url") or (row.get("url") if "url" in row.index else ""))
    else:
        title = clean_str(item.get("title")) or f"Dokumen {doc_id}"
        content = clean_str(item.get("content"))
        url = clean_str(item.get("url"))
    return doc_id, title, content, url


def highlight_safe(text, terms):
    """Menandai kata yang cocok persis tanpa merusak HTML escaping."""
    words = sorted({w for w in terms if len(w) > 1}, key=len, reverse=True)
    if not words:
        return html.escape(text)
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)
    parts = []
    last = 0
    for match in pattern.finditer(text):
        parts.append(html.escape(text[last : match.start()]))
        parts.append(f"<mark>{html.escape(match.group(0))}</mark>")
        last = match.end()
    parts.append(html.escape(text[last:]))
    return "".join(parts)


def count_term_hits(text, terms):
    lower_text = text.lower()
    unique_terms = [t.lower() for t in dict.fromkeys(terms) if t.strip()]
    found = [t for t in unique_terms if re.search(r"\b" + re.escape(t) + r"\b", lower_text)]
    return len(found), len(unique_terms), found


def model_text(retriever, content):
    """Bagian teks yang benar-benar dibaca model Transformer (maksimal 128 token)."""
    if not content.strip():
        return "(Konten kosong)"
    ids = retriever.tokenizer(content, truncation=True, max_length=128)["input_ids"]
    return retriever.tokenizer.decode(ids, skip_special_tokens=True)


def semantic_interpretation(score):
    """Panduan heuristik kualitatif untuk cosine similarity embedding multibahasa."""
    if score >= 0.65:
        return "Sangat dekat secara makna"
    if score >= 0.45:
        return "Cukup relevan secara makna"
    if score >= 0.25:
        return "Keterkaitan lemah"
    return "Jauh secara makna"


def rrf_details(item, rrf_k):
    """Menghasilkan rincian perhitungan RRF dan asal kontribusi dokumen."""
    b_rank = item.get("bm25_rank")
    s_rank = item.get("semantic_rank")
    terms, values = [], []
    if b_rank:
        terms.append(f"1/({rrf_k}+{b_rank})")
        values.append(f"{1 / (rrf_k + b_rank):.6f}")
    if s_rank:
        terms.append(f"1/({rrf_k}+{s_rank})")
        values.append(f"{1 / (rrf_k + s_rank):.6f}")

    if b_rank and s_rank:
        source, badge_cls = "Konsensus (BM25 + Semantic)", "badge-hybrid"
    elif b_rank:
        source, badge_cls = "Eksklusif BM25", "badge-bm25"
    elif s_rank:
        source, badge_cls = "Eksklusif Semantic", "badge-semantic"
    else:
        source, badge_cls = "Sumber tidak tercatat", "badge-neutral"

    score = float(item.get("score", 0.0))
    formula_str = " + ".join(terms) if terms else "-"
    calc_str = f"{' + '.join(values)} = {score:.6f}" if values else f"{score:.6f}"
    return source, badge_cls, formula_str, calc_str


def render_score_bar(fraction, color):
    pct = max(0.0, min(fraction * 100.0, 100.0))
    st.markdown(
        f'<div class="score-bar-track"><div class="score-bar-fill" '
        f'style="width:{pct:.1f}%; background:{color};"></div></div>',
        unsafe_allow_html=True,
    )


# ============================================================
# RENDER KARTU HASIL PER METODE
# ============================================================

def render_bm25_card(rank, item, max_score, raw_terms, bm25_tokens, semantic_df, positions, compact=False):
    doc_id, title, content, url = get_doc_meta(semantic_df, positions, item)
    score = float(item.get("score", 0.0))
    full_text = f"{title} {content}"
    hit_count, total_terms, found_terms = count_term_hits(full_text, bm25_tokens or raw_terms)
    preview_len = 220 if compact else 350
    preview = content[:preview_len] + ("..." if len(content) > preview_len else "")
    ratio = (score / max_score) if max_score > 0 else 0.0

    with st.container(border=True):
        st.markdown(f"**{rank}. {html.escape(title)}**")
        st.markdown(
            f'<div class="badge-row">'
            f'<span class="badge badge-neutral">ID: {html.escape(doc_id)}</span>'
            f'<span class="badge badge-bm25">Skor BM25: {score:.4f}</span>'
            f'<span class="badge badge-neutral">Cocok: {hit_count}/{total_terms} token</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        render_score_bar(ratio, "#D97706")
        st.markdown(
            f'<div class="snippet-text">{highlight_safe(preview, bm25_tokens or raw_terms)}</div>',
            unsafe_allow_html=True,
        )
        if not compact:
            found_label = ", ".join(found_terms) if found_terms else "tidak ada kecocokan persis"
            st.caption(
                f"Skala BM25 relatif terhadap dokumen #1 ({ratio * 100:.0f}%). "
                f"Token cocok: {found_label}."
            )
        if url.startswith("http"):
            st.link_button("Buka sumber", url)


def render_semantic_card(rank, item, raw_terms, semantic_retriever, semantic_df, positions, compact=False):
    doc_id, title, content, url = get_doc_meta(semantic_df, positions, item)
    score = float(item.get("score", 0.0))
    interp = semantic_interpretation(score)
    preview_len = 220 if compact else 350
    preview = content[:preview_len] + ("..." if len(content) > preview_len else "")

    with st.container(border=True):
        st.markdown(f"**{rank}. {html.escape(title)}**")
        st.markdown(
            f'<div class="badge-row">'
            f'<span class="badge badge-neutral">ID: {html.escape(doc_id)}</span>'
            f'<span class="badge badge-semantic">Cosine: {score:.4f}</span>'
            f'<span class="badge badge-neutral">{html.escape(interp)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        render_score_bar(max(score, 0.0), "#2563EB")
        st.markdown(
            f'<div class="snippet-text">{highlight_safe(preview, raw_terms)}</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Teks yang dibaca model (maks. 128 token)"):
            st.write(model_text(semantic_retriever, content))
        if url.startswith("http"):
            st.link_button("Buka sumber", url)


def render_hybrid_card(rank, item, max_score, rrf_k, raw_terms, bm25_tokens, semantic_retriever, semantic_df, positions, compact=False):
    doc_id, title, content, url = get_doc_meta(semantic_df, positions, item)
    score = float(item.get("score", 0.0))
    b_rank = item.get("bm25_rank")
    s_rank = item.get("semantic_rank")
    source, badge_cls, formula_str, calc_str = rrf_details(item, rrf_k)
    preview_len = 220 if compact else 350
    preview = content[:preview_len] + ("..." if len(content) > preview_len else "")
    ratio = (score / max_score) if max_score > 0 else 0.0

    with st.container(border=True):
        st.markdown(f"**{rank}. {html.escape(title)}**")
        st.markdown(
            f'<div class="badge-row">'
            f'<span class="badge badge-neutral">ID: {html.escape(doc_id)}</span>'
            f'<span class="badge {badge_cls}">{html.escape(source)}</span>'
            f'<span class="badge badge-bm25">BM25: #{b_rank if b_rank else "-"}</span>'
            f'<span class="badge badge-semantic">Semantic: #{s_rank if s_rank else "-"}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        render_score_bar(ratio, "#0D9488")
        st.markdown(
            f'<div class="formula-box">RRF = {html.escape(formula_str)} &rarr; {html.escape(calc_str)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="snippet-text">{highlight_safe(preview, set(raw_terms) | set(bm25_tokens))}</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Teks yang dibaca model Semantic"):
            st.write(model_text(semantic_retriever, content))
        if url.startswith("http"):
            st.link_button("Buka sumber", url)


# ============================================================
# PANEL ANALISIS & TABEL PERBANDINGAN
# ============================================================

def render_comparison_summary(bm25_res, sem_res, hyb_res, top_k, rrf_k, bm25_tokens):
    bm25_ids = {str(x["doc_id"]) for x in bm25_res[:top_k]}
    sem_ids = {str(x["doc_id"]) for x in sem_res[:top_k]}
    overlap = bm25_ids & sem_ids
    only_bm25 = bm25_ids - sem_ids
    only_sem = sem_ids - bm25_ids
    consensus_in_hyb = sum(
        1 for x in hyb_res[:top_k] if x.get("bm25_rank") and x.get("semantic_rank")
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Irisan BM25 ∩ Semantic (Top-{top_k})", f"{len(overlap)} dok")
    c2.metric("Eksklusif BM25", f"{len(only_bm25)} dok")
    c3.metric("Eksklusif Semantic", f"{len(only_sem)} dok")
    c4.metric(f"Konsensus di Top-{top_k} Hybrid", f"{consensus_in_hyb}/{len(hyb_res[:top_k])}")

    # Narasi interpretasi dinamis
    messages = []
    if not bm25_tokens:
        messages.append(
            "**Catatan BM25:** Semua kata pada query terhapus oleh *preprocessing* "
            "(mis. stopword/simbol), sehingga BM25 tidak punya token untuk dicocokkan "
            "dan peringkat bergantung pada Semantic Search."
        )
    elif len(overlap) == 0:
        messages.append(
            f"**Hasil sangat berbeda:** Tidak ada dokumen yang sama di Top-{top_k} BM25 dan Semantic. "
            "Ini biasanya terjadi saat dokumen relevan memakai sinonim/parafrase (unggulan Semantic) "
            "atau query sangat spesifik pada istilah teknis (unggulan BM25)."
        )
    elif len(overlap) >= max(1, top_k // 2 + 1):
        messages.append(
            f"**Kesepakatan tinggi:** {len(overlap)} dari {top_k} dokumen muncul di BM25 maupun Semantic. "
            "Artinya dokumen relevan memiliki kecocokan kata sekaligus kedekatan makna yang kuat."
        )
    else:
        messages.append(
            f"**Saling melengkapi:** BM25 dan Semantic sepakat pada {len(overlap)} dokumen, "
            f"sementara masing-masing menemukan {len(only_bm25)} dan {len(only_sem)} dokumen berbeda "
            "yang kemudian digabung oleh RRF."
        )

    if hyb_res:
        top1 = hyb_res[0]
        b_r, s_r = top1.get("bm25_rank"), top1.get("semantic_rank")
        title_1 = html.escape(clean_str(top1.get("title")))
        if b_r and s_r:
            messages.append(
                f"**Juara Hybrid (#1):** *{title_1}* unggul (skor RRF `{float(top1['score']):.6f}`) "
                f"karena didukung kedua metode sekaligus (BM25 #{b_r}, Semantic #{s_r})."
            )
        elif b_r:
            messages.append(
                f"**Juara Hybrid (#1):** *{title_1}* unggul (skor RRF `{float(top1['score']):.6f}`) "
                f"terutama dari peringkat BM25 (#{b_r}) meski tidak masuk kandidat teratas Semantic."
            )
        elif s_r:
            messages.append(
                f"**Juara Hybrid (#1):** *{title_1}* unggul (skor RRF `{float(top1['score']):.6f}`) "
                f"terutama dari peringkat Semantic (#{s_r}) meski tidak masuk kandidat teratas BM25."
            )

    max_rrf_possible = 2.0 / (rrf_k + 1)
    messages.append(
        f"**Batas atas teoritis RRF (k={rrf_k}):** `{max_rrf_possible:.6f}` "
        "(tercapai jika satu dokumen meraih peringkat #1 di BM25 sekaligus #1 di Semantic)."
    )

    st.markdown(
        '<div class="insight-box">' + "<br>".join(messages) + "</div>",
        unsafe_allow_html=True,
    )


def render_rank_table(bm25_res, sem_res, hyb_res, top_k, rrf_k, semantic_df, positions):
    rows = []
    for rank, item in enumerate(hyb_res[:top_k], start=1):
        doc_id, title, _, _ = get_doc_meta(semantic_df, positions, item)
        source, _, formula_str, _ = rrf_details(item, rrf_k)
        rows.append(
            {
                "Rank Hybrid": rank,
                "Doc ID": doc_id,
                "Judul Dokumen": title,
                "Asal Temuan": source,
                "Rank BM25": item.get("bm25_rank") if item.get("bm25_rank") else "-",
                "Rank Semantic": item.get("semantic_rank") if item.get("semantic_rank") else "-",
                "Rumus RRF": formula_str,
                "Skor RRF": round(float(item.get("score", 0.0)), 6),
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Lihat tabel perbandingan peringkat Top-K berdampingan"):
        side_rows = []
        for i in range(top_k):
            def fmt(res):
                if i >= len(res):
                    return "-"
                d_id, d_title, _, _ = get_doc_meta(semantic_df, positions, res[i])
                short = d_title[:48] + ("..." if len(d_title) > 48 else "")
                return f"[{d_id}] {short}"

            side_rows.append(
                {
                    "Rank": i + 1,
                    "BM25 (Klasik)": fmt(bm25_res),
                    "Semantic (Transformer)": fmt(sem_res),
                    "Hybrid (RRF)": fmt(hyb_res),
                }
            )
        st.dataframe(pd.DataFrame(side_rows), use_container_width=True, hide_index=True)


# ============================================================
# ANTARMUKA UTAMA
# ============================================================

st.markdown(
    """
<div class="hero-box">
  <div class="hero-title">Eksplorasi Pencarian Dokumen: Klasik, Semantik &amp; Hybrid</div>
  <p class="hero-sub">
    Bandingkan cara kerja pencocokan kata persis (<b>BM25</b>), pemahaman makna berbasis embedding
    (<b>Semantic Search</b>), dan penggabungan peringkat (<b>Hybrid RRF</b>) secara langsung pada
    satu query — lengkap dengan rincian skor dan interpretasi hasil.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

try:
    bm25_ret, semantic_ret, preprocess_text, doc_positions = load_base_systems()
except Exception as error:
    st.error(f"Gagal memuat sistem retrieval: {error}")
    st.stop()

# Sidebar Kontrol
with st.sidebar:
    st.header("Pengaturan Pencarian")
    mode = st.radio(
        "Pendekatan / Mode Tampilan",
        [
            "Bandingkan 3 Metode",
            "Hybrid Search (RRF)",
            "Semantic Search (Transformer)",
            "BM25 (Klasik)",
        ],
        index=0,
    )
    top_k = st.slider("Jumlah hasil (Top-K)", min_value=5, max_value=20, value=5)
    rrf_k = st.slider(
        "Konstanta RRF (k)",
        min_value=10,
        max_value=100,
        value=60,
        step=5,
        help="Semakin kecil k, semakin dominan dokumen di peringkat paling atas. Nilai standar: 60.",
    )

    st.divider()
    st.markdown("**Info Sistem**")
    st.caption(f"Total dokumen: **{len(semantic_ret.df)}**")
    st.caption(f"Model Semantic: **{semantic_ret.model_name.split('/')[-1]}**")
    st.caption(f"Dataset: `{DATASET.name}`")

    st.divider()
    st.markdown("**Catatan Skala Skor**")
    st.caption(
        "Skor mentah BM25, Cosine Similarity (-1 s.d. 1), dan RRF memiliki rentang berbeda "
        "sehingga **tidak boleh dibandingkan langsung sebagai angka yang setara**. "
        "Gunakan **urutan peringkat** untuk membandingkan ketiga metode."
    )

# Kartu penjelasan singkat 3 metode
st.markdown(
    """
<div class="method-grid">
  <div class="method-card bm25">
    <div class="method-card-title">1. Klasik — Okapi BM25</div>
    <p class="method-card-desc">Menghitung kecocokan token persis berdasarkan frekuensi kata (TF), kelangkaan kata (IDF), dan panjang dokumen. Cepat dan akurat untuk istilah teknis spesifik.</p>
  </div>
  <div class="method-card semantic">
    <div class="method-card-title">2. Semantik — Transformer</div>
    <p class="method-card-desc">Mengubah query dan dokumen menjadi vektor embedding lalu mengukur <i>cosine similarity</i>. Mampu menangkap sinonim dan konteks meski kata tidak sama persis.</p>
  </div>
  <div class="method-card hybrid">
    <div class="method-card-title">3. Pengayaan — Hybrid (RRF)</div>
    <p class="method-card-desc">Menggabungkan peringkat BM25 dan Semantic lewat rumus <code>&Sigma; 1 / (k + rank)</code>. Dokumen yang kuat di kedua metode naik ke puncak tanpa terganggu perbedaan skala skor.</p>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# Form Pencarian
with st.form("search_form"):
    col_q, col_btn = st.columns([5, 1])
    with col_q:
        query = st.text_input(
            "Query pencarian",
            placeholder="Contoh: sejarah kecerdasan buatan / cara kerja jaringan saraf tiruan",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Cari", type="primary", use_container_width=True)

if submitted:
    if not query.strip():
        st.warning("Ketik query terlebih dahulu.")
        st.stop()

    raw_terms = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    processed_str = str(preprocess_text(query) or "")
    bm25_tokens = processed_str.split()

    start = time.time()
    bm25_res, sem_res, hyb_res = [], [], []
    with st.spinner("Menjalankan pencarian..."):
        if mode == "BM25 (Klasik)":
            bm25_res = bm25_ret.search(bm25_tokens, top_k=top_k) if bm25_tokens else []
            elapsed_label = f"BM25 selesai dalam {time.time() - start:.3f} detik"
        elif mode == "Semantic Search (Transformer)":
            sem_res = semantic_ret.search(query, top_k=top_k)
            elapsed_label = f"Semantic Search selesai dalam {time.time() - start:.3f} detik"
        else:
            hybrid_engine = load_hybrid(bm25_ret, semantic_ret, rrf_k)
            out = hybrid_engine.search(query, top_k=top_k)
            bm25_res = out.get("bm25", [])[:top_k]
            sem_res = out.get("semantic", [])[:top_k]
            hyb_res = out.get("hybrid", [])[:top_k]
            elapsed_label = f"Total eksekusi (BM25 + Semantic + RRF) dalam {time.time() - start:.3f} detik"

    # Info Query & Tokenisasi
    st.caption(elapsed_label)
    with st.container(border=True):
        q1, q2 = st.columns(2)
        with q1:
            st.markdown("**Input ke Semantic Search (teks asli):**")
            st.code(query, language=None)
        with q2:
            st.markdown("**Token ke BM25 (setelah preprocessing):**")
            st.code(" | ".join(bm25_tokens) if bm25_tokens else "(kosong)", language=None)

    max_bm25 = max((float(x.get("score", 0.0)) for x in bm25_res), default=0.0)
    max_hyb = max((float(x.get("score", 0.0)) for x in hyb_res), default=0.0)

    # Tampilan per Mode
    if mode == "Bandingkan 3 Metode":
        st.subheader("Ringkasan & Interpretasi Perbandingan")
        render_comparison_summary(bm25_res, sem_res, hyb_res, top_k, rrf_k, bm25_tokens)

        tab_cards, tab_table = st.tabs(["Perbandingan Berdampingan", "Tabel Analisis RRF & Rank"])
        with tab_cards:
            c_bm25, c_sem, c_hyb = st.columns(3)
            with c_bm25:
                st.markdown('<div class="col-header col-bm25">BM25 (Klasik)</div>', unsafe_allow_html=True)
                if not bm25_res:
                    st.info("Tidak ada hasil BM25 untuk token query ini.")
                for rank, item in enumerate(bm25_res, start=1):
                    render_bm25_card(
                        rank, item, max_bm25, raw_terms, bm25_tokens,
                        semantic_ret.df, doc_positions, compact=True,
                    )

            with c_sem:
                st.markdown('<div class="col-header col-semantic">Semantic (Transformer)</div>', unsafe_allow_html=True)
                if not sem_res:
                    st.info("Tidak ada hasil Semantic.")
                for rank, item in enumerate(sem_res, start=1):
                    render_semantic_card(
                        rank, item, raw_terms, semantic_ret,
                        semantic_ret.df, doc_positions, compact=True,
                    )

            with c_hyb:
                st.markdown(f'<div class="col-header col-hybrid">Hybrid RRF (k={rrf_k})</div>', unsafe_allow_html=True)
                if not hyb_res:
                    st.info("Tidak ada hasil Hybrid.")
                for rank, item in enumerate(hyb_res, start=1):
                    render_hybrid_card(
                        rank, item, max_hyb, rrf_k, raw_terms, bm25_tokens,
                        semantic_ret, semantic_ret.df, doc_positions, compact=True,
                    )

        with tab_table:
            st.markdown(f"**Rincian Perhitungan RRF Top-{top_k}**")
            render_rank_table(bm25_res, sem_res, hyb_res, top_k, rrf_k, semantic_ret.df, doc_positions)

    elif mode == "Hybrid Search (RRF)":
        st.subheader(f"Top-{len(hyb_res)} Hybrid Search (RRF, k={rrf_k})")
        render_comparison_summary(bm25_res, sem_res, hyb_res, top_k, rrf_k, bm25_tokens)
        st.caption(
            "Skor RRF dihitung dari posisi peringkat dokumen di BM25 dan Semantic: "
            f"`RRF(d) = Σ 1 / ({rrf_k} + rank_i(d))`. Semakin tinggi skor, semakin kuat konsensusnya."
        )
        for rank, item in enumerate(hyb_res, start=1):
            render_hybrid_card(
                rank, item, max_hyb, rrf_k, raw_terms, bm25_tokens,
                semantic_ret, semantic_ret.df, doc_positions, compact=False,
            )

    elif mode == "Semantic Search (Transformer)":
        st.subheader(f"Top-{len(sem_res)} Semantic Search")
        st.caption(
            "Peringkat ditentukan oleh kedekatan vektor embedding (cosine similarity), "
            "bukan oleh jumlah kata yang disorot. Bar menampilkan nilai similarity pada skala 0–1."
        )
        for rank, item in enumerate(sem_res, start=1):
            render_semantic_card(
                rank, item, raw_terms, semantic_ret,
                semantic_ret.df, doc_positions, compact=False,
            )

    else:  # BM25 (Klasik)
        st.subheader(f"Top-{len(bm25_res)} BM25 (Klasik)")
        st.caption(
            "Peringkat ditentukan oleh kecocokan token hasil preprocessing (TF, IDF, dan normalisasi panjang dokumen). "
            "Bar menampilkan kekuatan relatif terhadap dokumen peringkat #1, bukan persentase."
        )
        if not bm25_tokens:
            st.warning("Tidak ada token tersisa setelah preprocessing query.")
        for rank, item in enumerate(bm25_res, start=1):
            render_bm25_card(
                rank, item, max_bm25, raw_terms, bm25_tokens,
                semantic_ret.df, doc_positions, compact=False,
            )

    st.caption(
        "Sorotan kuning hanya menandai kecocokan kata persis di cuplikan teks. "
        "Pada Semantic Search, dokumen tanpa sorotan tetap bisa berperingkat tinggi karena kemiripan makna."
    )

# ============================================================
# RINGKASAN EVALUASI OFFLINE (OTOMATIS JIKA FILE CSV ADA)
# ============================================================

offline_frames = load_offline_metrics()
if offline_frames:
    st.divider()
    with st.expander("Ringkasan Metrik Evaluasi Offline (dari evaluation/results/)"):
        for df in offline_frames:
            st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(
            "Data di atas dibaca langsung dari output skrip evaluasi (`metrics.csv`), "
            "bukan dihitung ulang dari query tunggal di atas."
        )