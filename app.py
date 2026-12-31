import base64
import html
import re
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET = ROOT / "data" / "dataset_preprocessed.csv"
COLORS = {"bm25": "#D97706", "semantic": "#2563EB", "hybrid": "#0D9488"}
LABELS = {"bm25": "BM25", "semantic": "Semantic", "hybrid": "Hybrid RRF"}

st.set_page_config(page_title="Pencarian Dokumen", page_icon="🔎", layout="wide")

st.markdown("""
<style>
.block-container { max-width:1280px; padding-top:2.5rem; }
.bento { display:grid; grid-template-columns:2fr 1fr 1fr; gap:.85rem; margin-bottom:.85rem; }
.tile { background:#fff; color:#1C1917; border:1px solid #E7E5E4; border-radius:18px; padding:1rem 1.2rem; min-width:0; }
.tile.main { grid-row:span 2; background:#134E4A; border-color:#134E4A; display:flex; flex-direction:column; justify-content:center; }
.tile.main h1 { color:#fff; font-size:1.9rem; padding:0; margin:0 0 .5rem; }
.tile.main p { color:#CCFBF1; margin:0; }
.tile:not(.main) { display:flex; align-items:center; gap:.9rem; box-shadow:0 2px 10px rgba(19,78,74,.07); }
.tile:not(.main) > div { min-width:0; }
.icon { flex:none; width:48px; height:48px; border-radius:14px; display:flex; align-items:center; justify-content:center; }
.icon img { width:26px; height:26px; }
.tile.main .icon { background:rgba(255,255,255,.14); margin-bottom:.9rem; }
.kpi-value.small { font-size:1rem; line-height:1.35; }
.kpi-label { font-size:.82rem; color:#57534E; }
.kpi-value { font-size:1.65rem; font-weight:700; overflow-wrap:anywhere; }
[data-testid="stMetric"] { background:#fff; border:1px solid #E7E5E4; border-radius:16px; padding:.8rem 1rem; }
[data-testid="stMetric"] * { color:#1C1917 !important; }
.head { color:#fff; border-radius:10px; padding:.6rem .9rem; font-weight:700; margin-bottom:.6rem; }
.badge { display:inline-block; background:#F5F5F4; color:#292524; border-radius:999px; padding:.18rem .55rem; margin:0 .3rem .3rem 0; font-size:.75rem; font-weight:600; }
.bar { height:8px; background:#E7E5E4; border-radius:99px; overflow:hidden; margin:.3rem 0 .55rem; }
.bar div { height:100%; }
mark { background:#FDE68A; color:#1C1917; border-radius:4px; }
@media (max-width:800px) { .bento { grid-template-columns:1fr 1fr; } .tile.main { grid-column:span 2; grid-row:auto; } }
.filter-title { display:flex; align-items:center; gap:.7rem; font-weight:700; font-size:1.05rem; }
.filter-title .icon { width:38px; height:38px; border-radius:11px; }
.filter-title img { width:20px; height:20px; }
@media (max-width:1000px) {
  .block-container { padding-left:1rem; padding-right:1rem; }
  [data-testid="stHorizontalBlock"] { flex-wrap:wrap !important; }
  [data-testid="stColumn"], [data-testid="column"] { flex:1 1 calc(50% - 1rem) !important; min-width:calc(50% - 1rem) !important; }
  [data-testid="stForm"] [data-testid="stColumn"], [data-testid="stForm"] [data-testid="column"] { flex-basis:100% !important; min-width:100% !important; }
  .tile.main h1 { font-size:1.5rem; }
  .kpi-value { font-size:1.35rem; }
}
@media (max-width:640px) {
  [data-testid="stColumn"], [data-testid="column"] { flex-basis:100% !important; min-width:100% !important; }
  [data-testid="stFormSubmitButton"] button { width:100%; }
}
@media (max-width:520px) { .bento { grid-template-columns:1fr; } .tile.main { grid-column:auto; } }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model dan dokumen...")
def load_base():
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

    return HybridSearch(str(DATASET), bm25_retrieval=_bm25,
                        semantic_retrieval=_semantic, rrf_k=rrf_k)


def text_of(value):
    return "" if value is None or pd.isna(value) else str(value)


def doc_meta(item):
    doc_id = str(item["doc_id"])
    idx = positions.get(doc_id)
    row = docs.iloc[idx] if idx is not None else {}
    title = text_of(item.get("title") or row.get("title")) or f"Dokumen {doc_id}"
    content = text_of(row.get("content") if idx is not None else item.get("content"))
    url = text_of(item.get("url") or row.get("url"))
    return doc_id, title, content, url


def highlight(text, terms):
    words = sorted({w for w in terms if len(w) > 1}, key=len, reverse=True)
    if not words:
        return html.escape(text)
    pattern = r"\b(" + "|".join(map(re.escape, words)) + r")\b"
    parts = re.split(pattern, text, flags=re.IGNORECASE)
    return "".join(f"<mark>{html.escape(p)}</mark>" if i % 2 else html.escape(p)
                   for i, p in enumerate(parts))


def rrf_parts(item, k):
    b, s = item.get("bm25_rank"), item.get("semantic_rank")
    source = "Konsensus" if b and s else "Hanya BM25" if b else "Hanya Semantic" if s else "-"
    formula = " + ".join(f"1/({k}+{r})" for r in (b, s) if r) or "-"
    return b, s, source, formula


def cards(results, method, terms, k, compact):
    if not results:
        st.info(f"Tidak ada hasil {LABELS[method]}.")
        return
    top = max(float(x.get("score", 0)) for x in results)
    for rank, item in enumerate(results, 1):
        doc_id, title, content, url = doc_meta(item)
        score = float(item.get("score", 0))
        badges = [f"ID: {doc_id}", f"Skor: {score:.4f}"]
        ratio = score / top if top > 0 else 0
        if method == "bm25":
            full = f"{title} {content}".lower()
            unique = set(terms)
            hits = sum(bool(re.search(r"\b" + re.escape(t) + r"\b", full)) for t in unique)
            badges.append(f"Cocok: {hits}/{len(unique)} token")
        elif method == "semantic":
            ratio = score
            badges.append("Sangat dekat" if score >= .65 else "Cukup relevan" if score >= .45
                          else "Lemah" if score >= .25 else "Jauh")
        else:
            b, s, source, _ = rrf_parts(item, k)
            badges = [f"ID: {doc_id}", source, f"BM25 #{b or '-'}", f"Semantic #{s or '-'}"]
        limit = 220 if compact else 350
        preview = content[:limit] + ("..." if len(content) > limit else "")
        with st.container(border=True):
            st.markdown(f"**{rank}. {html.escape(title)}**")
            st.markdown(
                "".join(f'<span class="badge">{html.escape(x)}</span>' for x in badges)
                + f'<div class="bar"><div style="width:{max(0, min(ratio, 1)) * 100:.1f}%;'
                + f'background:{COLORS[method]}"></div></div><p>{highlight(preview, terms)}</p>',
                unsafe_allow_html=True,
            )
            if method != "bm25":
                with st.expander("Teks yang dibaca model (maks. 128 token)"):
                    tok = semantic.tokenizer
                    ids = tok(content, truncation=True, max_length=128)["input_ids"]
                    st.write(tok.decode(ids, skip_special_tokens=True) or "(Konten kosong)")
            if url.startswith("http"):
                st.link_button("Buka sumber", url)


ICONS = {
    "time": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "score": '<path d="m12 3 3 6 6 .8-4.5 4.2 1.2 6-5.7-3-5.7 3 1.2-6L3 9.800l6-.8z"/>',
    "token": '<path d="M3 3h8l10 10-8 8L3 11zM8 8h.01"/>',
    "both": '<circle cx="9" cy="12" r="6"/><circle cx="15" cy="12" r="6"/>',
    "meaning": '<path d="M12 4a6 6 0 0 0-3 11v3h6v-3a6 6 0 0 0-3-11M9 21h6"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
    "filter": '<path d="M3 5h18l-7 8v6l-4-2v-4z"/>',
    "method": '<path d="m12 3 9 5-9 5-9-5zM3 13l9 5 9-5"/>',
    "top": '<path d="M9 6h12M9 12h12M9 18h12M3 6h1M3 12h1M3 18h1"/>',
    "rrf": '<path d="M4 7h5c5 0 5 10 11 10M4 17h5c5 0 5-10 11-10M17 4l3 3-3 3M17 14l3 3-3 3"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-4-4M8 9h6M8 12h4"/>',
    "docs": '<path d="M8 3h8l4 4v10H8zM16 3v4h4M5 7v14h11M11 11h6M11 14h6"/>',
    "average": '<path d="M4 20V11M10 20V5M16 20v-6M22 20V8"/><path d="M2 9h21" stroke-dasharray="2 3"/>',
    "words": '<path d="M4 7V5h16v2M12 5v14M9 19h6"/>',
    "model": '<rect x="6" y="6" width="12" height="12" rx="3"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/><circle cx="12" cy="12" r="2"/>',
}


def uri(name, color):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" '
           f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def icon(name, color, background=""):
    style = f' style="background:{background}"' if background else ""
    return f'<div class="icon"{style}><img alt="" src="{uri(name, color)}"></div>'


def tile(label, value, name, color, background, size=""):
    return (f'<div class="tile">{icon(name, color, background)}<div>'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value {size}">{html.escape(str(value))}</div></div></div>')


try:
    bm25, semantic, preprocess_text, positions = load_base()
except Exception as error:
    st.error(f"Gagal memuat sistem retrieval: {error}")
    st.stop()

# ---------- KPI BENTO ----------
docs = semantic.df
words = docs["content"].fillna("").astype(str).str.split().str.len()
st.markdown(
    '<div class="bento"><div class="tile main">' + icon("search", "#FFFFFF")
    + '<h1>Pencarian Dokumen</h1>'
    '<p>Bandingkan BM25, Semantic Search, dan Hybrid RRF dari satu query.</p></div>'
    + tile("Total dokumen", f"{len(docs):,}", "docs", "#0F766E", "#CCFBF1")
    + tile("Rata-rata kata per dokumen", f"{words.mean():,.0f}", "average", "#B45309", "#FEF3C7")
    + tile("Total kata", f"{int(words.sum()):,}", "words", "#1D4ED8", "#DBEAFE")
    + tile("Model semantic", semantic.model_name.split("/")[-1], "model", "#7E22CE", "#F3E8FF", "small")
    + "</div>", unsafe_allow_html=True)

# ---------- FILTER ----------
with st.container(border=True):
    st.markdown(f"""<style>
    [data-testid="stForm"] [data-testid="stTextInput"] input {{ padding-left:2.6rem;
        background:url("{uri('search', '#0F766E')}") no-repeat .8rem center / 18px; }}
    [data-testid="stFormSubmitButton"] button::before {{ content:""; width:18px; height:18px;
        margin-right:.45rem; background:url("{uri('search', '#FFFFFF')}") center / contain no-repeat; }}
    </style>""", unsafe_allow_html=True)
    st.markdown(f'<div class="filter-title">{icon("filter", "#0F766E", "#CCFBF1")}<span>Filter pencarian</span></div>',
                unsafe_allow_html=True)
    f1, f2, f3 = st.columns([2, 1, 1])
    mode = f1.selectbox(f"![]({uri('method', '#0F766E')}) Metode", ["Bandingkan 3 Metode", "Hybrid Search (RRF)",
                                   "Semantic Search", "BM25"])
    top_k = f2.number_input(f"![]({uri('top', '#B45309')}) Jumlah hasil (Top-K)", min_value=5, max_value=20, value=5, step=1)
    rrf_k = f3.number_input(f"![]({uri('rrf', '#7E22CE')}) Konstanta RRF (k)", min_value=10, max_value=100, value=60, step=1)
    with st.form("search", border=False):
        c1, c2 = st.columns([5, 1])
        typed = c1.text_input("Query", placeholder="Contoh: sejarah kecerdasan buatan",
                              label_visibility="collapsed")
        submitted = c2.form_submit_button("Cari", type="primary", use_container_width=True)

if submitted:
    st.session_state["query"] = typed.strip()
query = st.session_state.get("query", "")

# ---------- HASIL ----------
if query:
    tokens = str(preprocess_text(query) or "").split()
    terms = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    res = {"bm25": [], "semantic": [], "hybrid": []}
    start = time.time()
    with st.spinner("Mencari..."):
        if mode == "BM25":
            res["bm25"] = bm25.search(tokens, top_k=top_k) if tokens else []
        elif mode == "Semantic Search":
            res["semantic"] = semantic.search(query, top_k=top_k)
        else:
            out = load_hybrid(bm25, semantic, rrf_k).search(query, top_k=top_k)
            res = {m: out.get(m, [])[:top_k] for m in res}
    elapsed = time.time() - start
    shown = res["hybrid"] or res["semantic"] or res["bm25"]

    st.subheader(f"Hasil pencarian: {query}")

    def label(name, color, text):
        return f"![]({uri(name, color)}) {text}"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(label("time", "#0F766E", "Waktu"), f"{elapsed:.3f} dtk")
    k2.metric(label("docs", "#1D4ED8", "Dokumen ditampilkan"), len(shown))
    k3.metric(label("score", "#B45309", "Skor teratas"), f"{float(shown[0].get('score', 0)):.4f}" if shown else "-")
    k4.metric(label("token", "#7E22CE", "Token BM25"), len(tokens))
    st.caption("Kata kunci yang dicari BM25 (setelah preprocessing): " + (", ".join(tokens) or "(kosong)"))
    marks = {"bm25": tokens or terms, "semantic": terms, "hybrid": set(terms) | set(tokens)}

    if mode in ("BM25", "Semantic Search"):
        method = "bm25" if mode == "BM25" else "semantic"
        cards(res[method], method, marks[method], rrf_k, False)
    else:
        ids_b = {str(x["doc_id"]) for x in res["bm25"]}
        ids_s = {str(x["doc_id"]) for x in res["semantic"]}
        both = sum(bool(x.get("bm25_rank") and x.get("semantic_rank")) for x in res["hybrid"])
        n = len(res["hybrid"])
        info = [
            ("Sama-sama ditemukan", len(ids_b & ids_s),
             f"Dokumen yang muncul di Top-{top_k} BM25 sekaligus Top-{top_k} Semantic."),
            ("Hanya di BM25", len(ids_b - ids_s),
             f"Masuk Top-{top_k} BM25 (cocok kata) tetapi tidak masuk Top-{top_k} Semantic."),
            ("Hanya di Semantic", len(ids_s - ids_b),
             f"Masuk Top-{top_k} Semantic (mirip makna) tetapi tidak masuk Top-{top_k} BM25."),
            ("Hybrid didukung keduanya", f"{both}/{n}",
             f"{both} dari {n} hasil Hybrid punya peringkat dari BM25 dan Semantic. "
             f"Peringkatnya bisa berada di luar Top-{top_k}."),
        ]
        styles = [("both", "#0F766E"), ("words", "#B45309"), ("meaning", "#1D4ED8"), ("check", "#15803D")]
        for col, (title, value, desc), (name, color) in zip(st.columns(4), info, styles):
            col.metric(label(name, color, title), value)
            col.caption(desc)
        note = ("BM25 dan Semantic tidak punya dokumen yang sama."
                if not ids_b & ids_s else
                "Kedua metode banyak sepakat." if len(ids_b & ids_s) > top_k // 2 else
                "Kedua metode saling melengkapi.")
        st.info(f"{note} Skor RRF maksimum (k={rrf_k}): {2 / (rrf_k + 1):.6f}")

        if mode == "Hybrid Search (RRF)":
            cards(res["hybrid"], "hybrid", marks["hybrid"], rrf_k, False)
        else:
            tab1, tab2 = st.tabs(["Berdampingan", "Tabel RRF & Rank"])
            with tab1:
                for col, method in zip(st.columns(3), res):
                    with col:
                        st.markdown(f'<div class="head" style="background:{COLORS[method]}">'
                                    f'{LABELS[method]}</div>', unsafe_allow_html=True)
                        cards(res[method], method, marks[method], rrf_k, True)
            with tab2:
                rows = []
                for rank, item in enumerate(res["hybrid"], 1):
                    doc_id, title, _, _ = doc_meta(item)
                    br, sr, source, formula = rrf_parts(item, rrf_k)
                    rows.append({"Rank": rank, "Doc ID": doc_id, "Judul": title,
                                 "Asal": source, "Rank BM25": str(br or "-"),
                                 "Rank Semantic": str(sr or "-"), "Rumus": formula,
                                 "Skor RRF": round(float(item.get("score", 0)), 6)})
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)