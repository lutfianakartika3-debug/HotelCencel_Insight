"""
app.py — Dashboard Prediksi Pembatalan Reservasi Hotel
======================================================
FP Data Mining & Visualisasi — KNN vs Decision Tree vs Random Forest

Jalankan lokal :  streamlit run app.py
Struktur halaman (sidebar):
    1. Overview              ringkasan KPI, tren, risiko, papan peringkat model
    2. Data & Preprocessing  audit kualitas data + log pembersihan + unduh data bersih
    3. EDA                   distribusi, kategorikal, korelasi, boxplot, tren waktu
    4. Modeling              metrik, ROC, confusion matrix, feature importance, cek leakage
    5. Prediksi              form prediksi satu reservasi
    6. Rekomendasi           insight bisnis + kebijakan threshold
"""
import json
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.tree import export_text

from src import pipeline as P

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "Hotel_Reservations.csv"
ART = ROOT / "artifacts"

# ----------------------------------------------------------------------------- #
# TEMA WARNA (divalidasi colorblind-safe; teks tetap memakai warna tinta, bukan warna seri)
# ----------------------------------------------------------------------------- #
PURPLE, PURPLE_SOFT, LAVENDER = "#7C3AED", "#A78BFA", "#EDE9FE"
GREEN, AMBER, PINK, BLUE = "#10B981", "#F59E0B", "#EC4899", "#3B82F6"
INK, INK_MUTED, GRID = "#1E1B4B", "#6B7280", "rgba(124,58,237,0.08)"
STATUS_COLORS = {"Canceled": PURPLE, "Not_Canceled": GREEN}
MODEL_COLORS = {"Random Forest": PURPLE, "Decision Tree": GREEN, "KNN": AMBER}
CAT_SEQ = [PURPLE, GREEN, AMBER, PINK, BLUE]

st.set_page_config(page_title="Hotelytics — Cancellation Dashboard", page_icon="🏨",
                   layout="wide", initial_sidebar_state="expanded")


def html(s: str):
    """Render HTML tanpa indentasi (indentasi 4 spasi dianggap code block oleh markdown)."""
    st.markdown("\n".join(line.strip() for line in dedent(s).splitlines()), unsafe_allow_html=True)


# ----------------------------------------------------------------------------- #
# CSS — gaya glassmorphism lavender seperti template
# ----------------------------------------------------------------------------- #
html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, p, label, span, div {font-family:'Inter',sans-serif;}
[data-testid="stAppViewContainer"]{
  background: radial-gradient(1200px 500px at 85% -10%, #E9D5FF 0%, transparent 60%),
              radial-gradient(900px 500px at -10% 30%, #EDE9FE 0%, transparent 55%),
              linear-gradient(180deg,#F8F5FF 0%,#F5F3FF 50%,#FAF8FF 100%);}
[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.4rem;padding-bottom:3rem;max-width:1400px;}
[data-testid="stSidebar"]{background:rgba(255,255,255,0.72);backdrop-filter:blur(14px);
  border-right:1px solid rgba(124,58,237,0.10);}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:9px 14px;border-radius:12px;margin-bottom:4px;
  transition:all .15s;width:100%;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#F3EEFF;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#EDE4FF;color:#5B21B6;font-weight:600;}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child{display:none;}
h1,h2,h3,.serif{font-family:'DM Serif Display',serif !important;color:#1E1B4B;font-weight:400 !important;}
/* kartu kaca: semua container dengan key diawali "card" */
[class*="st-key-card"]{background:rgba(255,255,255,0.78);border:1px solid rgba(255,255,255,0.9) !important;
  border-radius:18px;box-shadow:0 8px 30px rgba(91,33,182,0.07);padding:18px 20px 8px 20px;backdrop-filter:blur(10px);}
.hero{position:relative;overflow:hidden;border-radius:22px;padding:28px 32px;margin-bottom:18px;
  background:linear-gradient(120deg,rgba(255,255,255,.85) 0%,rgba(237,233,254,.85) 55%,rgba(221,214,254,.9) 100%);
  border:1px solid rgba(255,255,255,.9);box-shadow:0 10px 40px rgba(91,33,182,.08);}
.hero h1{font-size:2.3rem;margin:0 0 4px 0;}
.hero p{color:#4B5563;margin:0;font-size:.95rem;}
.hero svg{position:absolute;right:24px;bottom:-6px;opacity:.95;}
.pill{display:inline-block;padding:7px 14px;border-radius:999px;font-size:.82rem;font-weight:600;margin:14px 8px 0 0;}
.pill.primary{background:#7C3AED;color:#fff;box-shadow:0 6px 16px rgba(124,58,237,.3);}
.pill.ghost{background:#fff;color:#1E1B4B;border:1px solid #E5E0F5;}
.kpi{background:rgba(255,255,255,.82);border:1px solid #fff;border-radius:18px;padding:16px 18px;
  box-shadow:0 8px 30px rgba(91,33,182,.07);display:flex;gap:14px;align-items:flex-start;min-height:118px;}
.kpi .ic{width:44px;height:44px;border-radius:14px;background:#F1EAFE;display:flex;align-items:center;justify-content:center;flex:none;}
.kpi .lbl{font-size:.8rem;color:#6B7280;font-weight:500;}
.kpi .val{font-size:1.7rem;font-weight:700;color:#1E1B4B;line-height:1.2;}
.kpi .dl{font-size:.75rem;color:#6B7280;margin-top:2px;}
.up{color:#047857;font-weight:600;} .down{color:#B91C1C;font-weight:600;}
.sec-title{font-family:'DM Serif Display',serif;font-size:1.35rem;color:#1E1B4B;margin:2px 0 6px 0;}
.sec-sub{font-size:.8rem;color:#6B7280;margin-top:-4px;margin-bottom:6px;}
.col-card{background:#FBF9FF;border:1px solid #EFE9FC;border-radius:14px;padding:12px 12px 10px;}
.col-head{display:flex;justify-content:space-between;align-items:center;font-weight:600;font-size:.86rem;color:#1E1B4B;}
.badge{background:#EDE4FF;color:#5B21B6;border-radius:999px;padding:2px 8px;font-size:.72rem;font-weight:700;}
.mini{background:#fff;border-left:3px solid #A78BFA;border-radius:10px;padding:8px 10px;margin-top:8px;font-size:.78rem;color:#374151;}
.mini b{color:#1E1B4B;}
.bar{height:7px;border-radius:99px;background:#EEE9FB;overflow:hidden;margin-top:6px;}
.bar > span{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#A78BFA,#7C3AED);}
.tag{padding:3px 9px;border-radius:999px;font-size:.72rem;font-weight:700;}
.tag.hot{background:#FCE7F3;color:#9D174D;} .tag.warm{background:#FEF3C7;color:#92400E;} .tag.cool{background:#D1FAE5;color:#065F46;}
.rank{display:flex;align-items:center;gap:12px;padding:9px 0;border-bottom:1px dashed #EEE9FB;}
.rank .no{width:26px;height:26px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:.8rem;}
.reco{background:#fff;border:1px solid #EFE9FC;border-radius:16px;padding:16px 18px;margin-bottom:12px;}
.reco h4{margin:0 0 6px 0;font-family:'DM Serif Display',serif;font-weight:400;color:#1E1B4B;font-size:1.1rem;}
.reco p{margin:0;color:#374151;font-size:.88rem;line-height:1.5;}
.brand{font-family:'DM Serif Display',serif;font-size:1.45rem;color:#1E1B4B;padding:4px 6px 14px 6px;}
.stTabs [data-baseweb="tab"]{border-radius:10px;padding:6px 14px;}
.stTabs [aria-selected="true"]{background:#EDE4FF;color:#5B21B6;}
div.stButton > button, div.stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button{
  background:#7C3AED;color:#fff;border-radius:12px;border:none;font-weight:600;padding:.5rem 1.1rem;}
div.stButton > button:hover, div.stDownloadButton > button:hover{background:#6D28D9;color:#fff;}
</style>
""")

ICONS = {
    "cal": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" stroke-width="1.8" stroke-linecap="round"><rect x="3" y="5" width="18" height="16" rx="3"/><path d="M8 3v4M16 3v4M3 10h18"/></svg>',
    "x": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M9 9l6 6M15 9l-6 6"/></svg>',
    "clock": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    "tag": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12V4h8l10 10-8 8z"/><circle cx="7.5" cy="8.5" r="1.3"/></svg>',
}

HOTEL_SVG = """<svg width="300" height="130" viewBox="0 0 300 130" xmlns="http://www.w3.org/2000/svg">
<defs><linearGradient id="g1" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#C4B5FD"/><stop offset="1" stop-color="#8B5CF6"/></linearGradient>
<linearGradient id="g2" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#EDE9FE"/><stop offset="1" stop-color="#C4B5FD"/></linearGradient></defs>
<ellipse cx="160" cy="128" rx="150" ry="10" fill="#DDD6FE" opacity=".6"/>
<rect x="70" y="30" width="120" height="98" rx="6" fill="url(#g1)"/>
<rect x="190" y="58" width="80" height="70" rx="6" fill="url(#g2)"/>
<g fill="#F5F3FF" opacity=".9">
<rect x="84" y="44" width="16" height="12" rx="2"/><rect x="108" y="44" width="16" height="12" rx="2"/><rect x="132" y="44" width="16" height="12" rx="2"/><rect x="156" y="44" width="16" height="12" rx="2"/>
<rect x="84" y="66" width="16" height="12" rx="2"/><rect x="108" y="66" width="16" height="12" rx="2"/><rect x="132" y="66" width="16" height="12" rx="2"/><rect x="156" y="66" width="16" height="12" rx="2"/>
<rect x="84" y="88" width="16" height="12" rx="2"/><rect x="156" y="88" width="16" height="12" rx="2"/><rect x="116" y="96" width="24" height="32" rx="3"/></g>
<g fill="#A78BFA" opacity=".8"><rect x="204" y="72" width="14" height="10" rx="2"/><rect x="226" y="72" width="14" height="10" rx="2"/><rect x="248" y="72" width="14" height="10" rx="2"/>
<rect x="204" y="92" width="14" height="10" rx="2"/><rect x="226" y="92" width="14" height="10" rx="2"/><rect x="248" y="92" width="14" height="10" rx="2"/></g>
<circle cx="40" cy="104" r="20" fill="#C4B5FD" opacity=".8"/><rect x="38" y="104" width="4" height="24" fill="#8B5CF6"/>
<circle cx="285" cy="110" r="12" fill="#A7F3D0" opacity=".9"/></svg>"""


# ----------------------------------------------------------------------------- #
# Helper visual
# ----------------------------------------------------------------------------- #
def style(fig, h=320, legend=True):
    fig.update_layout(
        height=h, margin=dict(l=8, r=8, t=30, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", color=INK, size=12),
        hoverlabel=dict(bgcolor="white", bordercolor="#DDD6FE", font=dict(color=INK)),
        showlegend=legend, legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"),
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, linecolor="#E5E0F5", tickfont=dict(color=INK_MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK_MUTED))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def table(df, **kw):
    st.dataframe(df, width="stretch", hide_index=True, **kw)


def section(title, sub=None):
    html(f'<div class="sec-title">{title}</div>' + (f'<div class="sec-sub">{sub}</div>' if sub else ""))


def sparkline(values, color=PURPLE, w=110, h=34):
    v = np.asarray(values, float)
    if len(v) < 2 or np.ptp(v) == 0:
        return ""
    x = np.linspace(2, w - 2, len(v))
    y = h - 3 - (v - v.min()) / np.ptp(v) * (h - 6)
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    return (f'<svg width="{w}" height="{h}" style="margin-left:auto"><polyline points="{pts}" fill="none" '
            f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>')


def kpi(col, icon, label, value, delta_html, spark=""):
    col.markdown(
        f'<div class="kpi"><div class="ic">{ICONS[icon]}</div><div style="flex:1">'
        f'<div class="lbl">{label}</div><div class="val">{value}</div><div class="dl">{delta_html}</div></div>'
        f'{spark}</div>', unsafe_allow_html=True)


def delta(cur, prev, good_when_up=True, pct=True, unit=""):
    if prev == 0 or pd.isna(prev):
        return "—"
    diff = (cur - prev) / prev * 100 if pct else (cur - prev)
    up = diff >= 0
    cls = "up" if up == good_when_up else "down"
    arrow = "▲" if up else "▼"
    txt = f"{abs(diff):.1f}%" if pct else f"{abs(diff):.1f}{unit}"
    return f'<span class="{cls}">{arrow} {txt}</span> vs 2017'


def fmt_int(x):
    return f"{x:,.0f}".replace(",", ".")


def fmt_pct(x, d=1):
    return f"{x*100:.{d}f}%".replace(".", ",")


# ----------------------------------------------------------------------------- #
# DATA & MODEL (di-cache agar tidak dihitung ulang tiap klik)
# ----------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Membaca & membersihkan data…")
def load_all(file_bytes: bytes | None):
    import io
    src = io.BytesIO(file_bytes) if file_bytes is not None else DATA_PATH
    raw = P.load_data(src)
    audit = P.audit_data(raw)
    clean, log = P.clean_data(raw)
    d = P.add_features(clean)
    return raw, audit, clean, pd.DataFrame(log), d


def load_params():
    f = ART / "best_params.json"
    if f.exists():
        return json.loads(f.read_text()), True
    return P.DEFAULT_PARAMS, False


@st.cache_resource(show_spinner="Melatih KNN, Decision Tree & Random Forest…")
def train_cached(_d, data_sig, split, num, cat, params_json):
    return P.train_and_evaluate(_d, list(num), list(cat), split, json.loads(params_json))


# ----------------------------------------------------------------------------- #
# SIDEBAR
# ----------------------------------------------------------------------------- #
with st.sidebar:
    html('<div class="brand">🏨 Hotelytics</div>')
    page = st.radio("Menu", [
        ":material/space_dashboard: Overview",
        ":material/cleaning_services: Data & Preprocessing",
        ":material/query_stats: EDA",
        ":material/model_training: Modeling",
        ":material/online_prediction: Prediksi",
        ":material/lightbulb: Rekomendasi",
    ], label_visibility="collapsed")
    st.divider()
    with st.expander(":material/tune: Pengaturan analisis", expanded=False):
        up = st.file_uploader("Ganti dataset (CSV)", type="csv")
        split_label = st.selectbox("Skema split train-test", [
            "Group-based 80:20 (anti-leakage)", "Random stratified 80:20", "Temporal 80:20"])
        use_eng = st.toggle("Tambahkan fitur turunan", value=False,
                            help="total_nights, total_guests, weekend_ratio, price_per_guest, arrival_weekday")
        all_feats = P.NUMERIC_RAW + P.CATEGORICAL + (P.ENGINEERED if use_eng else [])
        excluded = st.multiselect("Keluarkan fitur", all_feats, default=[])
    html('<div style="font-size:.72rem;color:#6B7280;padding:10px 6px">FP Data Mining & Visualisasi<br>'
         'KNN · Decision Tree · Random Forest</div>')

SPLIT = {"Group-based 80:20 (anti-leakage)": "group", "Random stratified 80:20": "random",
         "Temporal 80:20": "temporal"}[split_label]

raw, audit, clean, log_df, d = load_all(up.getvalue() if up else None)
data_sig = f"{len(d)}-{int(d['lead_time'].sum())}-{up.name if up else 'default'}"
NUM, CAT = P.feature_lists(use_eng, excluded)
params, tuned = load_params()
results, split_info = train_cached(d, data_sig, SPLIT, tuple(NUM), tuple(CAT), json.dumps(params, default=str))
mt = P.metrics_table(results)
BEST = P.best_model_name(results)
ins = P.business_insights(d)
FEATS = NUM + CAT


def hero(title, subtitle, pills=()):
    p = "".join(f'<span class="pill {k}">{t}</span>' for k, t in pills)
    html(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{p}{HOTEL_SVG}</div>')


# ============================================================================= #
# 1. OVERVIEW
# ============================================================================= #
if page.endswith("Overview"):
    hero("Selamat datang di Hotelytics",
         "Ringkasan reservasi, pola pembatalan, dan performa model prediksi pada INN Hotels Group (2017–2018).",
         [("primary", f"🏆 Model terbaik: {BEST}"),
          ("ghost", f"F1 {results[BEST].metrics['F1-Score']:.3f} · AUC {results[BEST].metrics['ROC-AUC']:.3f}")])

    y17, y18 = d[d.arrival_year == 2017], d[d.arrival_year == 2018]
    monthly = (d.groupby(d["arrival_dt"].dt.to_period("M"))
               .agg(total=("target", "size"), canceled=("target", "sum"),
                    lead=("lead_time", "mean"), price=("avg_price_per_room", "mean")).reset_index())
    monthly["arrival_dt"] = monthly["arrival_dt"].dt.to_timestamp()
    monthly["rate"] = monthly["canceled"] / monthly["total"]

    c = st.columns(4)
    kpi(c[0], "cal", "Total Reservasi", fmt_int(len(d)),
        delta(len(y18), len(y17)), sparkline(monthly["total"]))
    kpi(c[1], "x", "Tingkat Pembatalan", fmt_pct(d.target.mean()),
        delta(y18.target.mean(), y17.target.mean(), good_when_up=False), sparkline(monthly["rate"], PINK))
    kpi(c[2], "clock", "Rata-rata Lead Time", f"{d.lead_time.mean():.0f} hari",
        delta(y18.lead_time.mean(), y17.lead_time.mean(), good_when_up=False), sparkline(monthly["lead"], AMBER))
    kpi(c[3], "tag", "Rata-rata Harga Kamar", f"€{d.avg_price_per_room.mean():.1f}",
        delta(y18.avg_price_per_room.mean(), y17.avg_price_per_room.mean()), sparkline(monthly["price"], GREEN))
    st.write("")

    a, b = st.columns([1.65, 1])
    with a.container(key="card_trend"):
        section("Tren Reservasi & Pembatalan", "Jumlah reservasi per bulan kedatangan")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly.arrival_dt, y=monthly.total, name="Total reservasi",
                                 mode="lines+markers", line=dict(color=PURPLE, width=2, shape="spline"),
                                 marker=dict(size=7, line=dict(color="white", width=2)),
                                 fill="tozeroy", fillcolor="rgba(124,58,237,0.10)",
                                 hovertemplate="%{x|%b %Y}<br>Total: %{y:,}<extra></extra>"))
        fig.add_trace(go.Scatter(x=monthly.arrival_dt, y=monthly.canceled, name="Dibatalkan",
                                 mode="lines+markers", line=dict(color=PINK, width=2, shape="spline"),
                                 marker=dict(size=7, line=dict(color="white", width=2)),
                                 hovertemplate="%{x|%b %Y}<br>Dibatalkan: %{y:,}<extra></extra>"))
        fig.update_layout(hovermode="x unified")
        show(style(fig, 300))
    with b.container(key="card_donut"):
        section("Segmen Pasar", "Komposisi reservasi per market segment")
        seg = d["market_segment_type"].value_counts()
        fig = go.Figure(go.Pie(labels=seg.index, values=seg.values, hole=0.68, sort=False,
                               marker=dict(colors=CAT_SEQ, line=dict(color="white", width=2)),
                               textinfo="none",
                               hovertemplate="%{label}<br>%{value:,} (%{percent})<extra></extra>"))
        fig.add_annotation(text=f"<b>{fmt_int(len(d))}</b><br><span style='font-size:11px'>reservasi</span>",
                           showarrow=False, font=dict(size=20, color=INK))
        fig = style(fig, 300)
        fig.update_layout(legend=dict(orientation="v", y=0.5, x=1.02))
        show(fig)

    # --- "Pipeline" kanban: lead-time bucket
    with st.container(key="card_pipeline"):
        section("Pipeline Risiko Berdasarkan Lead Time",
                "Semakin jauh jarak pemesanan dengan kedatangan, semakin tinggi peluang batal")
        lead = ins["lead"]
        cols = st.columns(len(lead))
        tmp = d.assign(bucket=pd.cut(d.lead_time, P.LEAD_BINS, labels=P.LEAD_LABELS))
        for i, row in lead.iterrows():
            ex = tmp[tmp.bucket == row["lead_time"]]
            top_seg = ex.market_segment_type.value_counts().index[0]
            cols[i].markdown(
                f'<div class="col-card"><div class="col-head">{row["lead_time"]}'
                f'<span class="badge">{fmt_int(row["n"])}</span></div>'
                f'<div style="font-size:1.25rem;font-weight:700;color:#1E1B4B;margin-top:6px">{fmt_pct(row["cancel_rate"])}</div>'
                f'<div style="font-size:.72rem;color:#6B7280">tingkat pembatalan</div>'
                f'<div class="bar"><span style="width:{row["cancel_rate"]*100:.0f}%"></span></div>'
                f'<div class="mini">Harga rata-rata <b>€{ex.avg_price_per_room.mean():.0f}</b></div>'
                f'<div class="mini">Segmen dominan <b>{top_seg}</b></div></div>', unsafe_allow_html=True)
        st.write("")

    a, b = st.columns([1.65, 1])
    with a.container(key="card_risk"):
        section("Reservasi Berisiko Tinggi", f"Data uji dengan probabilitas batal tertinggi menurut {BEST}")
        te = split_info["test_index"]
        risk = d.iloc[te][["lead_time", "market_segment_type", "room_type_reserved", "avg_price_per_room",
                           "no_of_special_requests", "booking_status"]].copy()
        risk["Prob. batal"] = results[BEST].extra["prob"]
        risk = risk.sort_values("Prob. batal", ascending=False).head(8)
        rows = ""
        for _, r in risk.iterrows():
            p = r["Prob. batal"]
            tag = "hot" if p >= .8 else "warm" if p >= .5 else "cool"
            rows += (f"<tr><td>{r.market_segment_type}</td><td>{r.room_type_reserved}</td><td>{r.lead_time} hari</td>"
                     f"<td>€{r.avg_price_per_room:.0f}</td><td>{r.no_of_special_requests}</td>"
                     f'<td><span class="tag {tag}">{p*100:.0f}%</span></td><td>{r.booking_status}</td></tr>')
        html(f"""<table style="width:100%;font-size:.82rem;border-collapse:collapse">
        <tr style="color:#6B7280;text-align:left"><th>Segmen</th><th>Kamar</th><th>Lead</th><th>Harga</th>
        <th>Req.</th><th>Prob.</th><th>Aktual</th></tr>{rows}</table>""")
        st.write("")
    with b.container(key="card_month"):
        section("Pembatalan per Bulan", "Tingkat pembatalan menurut bulan kedatangan")
        m = ins["month"]
        fig = go.Figure(go.Bar(x=m.arrival_month, y=m.cancel_rate,
                               marker=dict(color=m.cancel_rate, colorscale=[[0, "#DDD6FE"], [1, PURPLE]],
                                           cornerradius=4),
                               hovertemplate="Bulan %{x}<br>Batal: %{y:.1%}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)),
                         ticktext=["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"])
        show(style(fig, 285, legend=False))

    with st.container(key="card_leader"):
        section("Papan Peringkat Model", "Diurutkan berdasarkan F1-Score kelas Canceled pada data uji")
        ranks = mt.sort_values("F1-Score", ascending=False).reset_index(drop=True)
        medal = ["#FDE68A", "#E5E7EB", "#FED7AA"]
        rows = ""
        for i, r in ranks.iterrows():
            rows += (f'<div class="rank"><div class="no" style="background:{medal[i]}">{i+1}</div>'
                     f'<div style="width:150px;font-weight:600">{r.Model}</div>'
                     f'<div style="width:240px;font-size:.78rem;color:#6B7280">Acc {r.Accuracy:.3f} · Prec {r.Precision:.3f} · Rec {r.Recall:.3f}</div>'
                     f'<div style="flex:1" class="bar"><span style="width:{r["F1-Score"]*100:.0f}%"></span></div>'
                     f'<div style="width:70px;text-align:right;font-weight:700">{r["F1-Score"]:.3f}</div></div>')
        html(rows)
        st.write("")

# ============================================================================= #
# 2. DATA & PREPROCESSING
# ============================================================================= #
elif page.endswith("Preprocessing"):
    hero("Data & Preprocessing", "Audit kualitas data mentah dan setiap langkah pembersihan yang diterapkan.")
    c = st.columns(4)
    kpi(c[0], "cal", "Baris mentah", fmt_int(audit["n_rows"]), f'{audit["n_cols"]} kolom')
    kpi(c[1], "x", "Missing value", fmt_int(audit["missing_total"]), "seluruh kolom")
    kpi(c[2], "tag", "Baris fitur kembar", fmt_int(audit["duplicate_feature_rows"]),
        "ditangani via group-based split")
    kpi(c[3], "clock", "Baris bersih", fmt_int(len(clean)),
        f'<span class="down">−{fmt_int(audit["n_rows"]-len(clean))}</span> baris dihapus')
    st.write("")

    with st.container(key="card_log"):
        section("Log Pembersihan Data", "Urutan langkah preprocessing (src/pipeline.py → clean_data)")
        table(log_df)
        html("""<div class="sec-sub" style="margin-top:6px">
        <b>Catatan leakage:</b> baris dengan nilai fitur identik tidak dihapus karena Booking_ID-nya berbeda
        (reservasi berbeda). Agar baris kembar tidak muncul sekaligus di data latih dan uji, pembagian data
        memakai <i>GroupShuffleSplit</i>. Scaler & one-hot encoder berada di dalam <i>Pipeline</i> sehingga
        hanya di-fit pada data latih.</div>""")

    a, b = st.columns(2)
    with a.container(key="card_anom"):
        section("Temuan Anomali", "Hasil audit sebelum pembersihan")
        an = pd.DataFrame({
            "Pemeriksaan": ["Tanggal kedatangan tidak valid", "Reservasi 0 malam", "Reservasi 0 tamu",
                            "Jumlah anak > 3", "Harga kamar = 0", "Outlier harga (IQR)",
                            "Baris duplikat penuh", "Baris fitur kembar"],
            "Jumlah": [audit["invalid_dates"], audit["zero_nights"], audit["zero_guests"], audit["children_gt3"],
                       audit["price_zero"], audit["price_outliers_iqr"], audit["duplicate_full_rows"],
                       audit["duplicate_feature_rows"]],
            "Tindakan": ["Dihapus", "Dihapus", "Dihapus", "Capping ke 3",
                         "Dipertahankan (segmen Complementary/promo)", "Dipertahankan (harga nyata)",
                         "Ditangani group split", "Ditangani group split"]})
        table(an)
    with b.container(key="card_balance"):
        section("Distribusi Kelas Target", "Ketidakseimbangan kelas sedang (≈ 1 : 2)")
        vc = clean["booking_status"].value_counts()
        fig = go.Figure(go.Bar(x=vc.index, y=vc.values, marker=dict(
            color=[STATUS_COLORS[k] for k in vc.index], cornerradius=4),
            text=[f"{v:,} ({v/vc.sum():.1%})" for v in vc.values], textposition="outside",
            textfont=dict(color=INK), hovertemplate="%{x}: %{y:,}<extra></extra>"))
        fig.update_yaxes(range=[0, vc.max() * 1.2])
        show(style(fig, 300, legend=False))

    a, b = st.columns(2)
    with a.container(key="card_types"):
        section("Tipe Data & Statistik Deskriptif")
        desc = clean[P.NUMERIC_RAW].describe().T.round(2).reset_index().rename(columns={"index": "Variabel"})
        table(desc, height=320)
    with b.container(key="card_prep"):
        section("Transformasi untuk Pemodelan")
        table(pd.DataFrame({
            "Komponen": ["Fitur numerik", "Fitur kategorikal", "Target", "Split", "Validasi silang"],
            "KNN": ["StandardScaler", "One-Hot Encoding", "Canceled = 1", split_label, "GridSearchCV 3-fold"],
            "Decision Tree / RF": ["Tanpa scaling", "One-Hot Encoding", "Canceled = 1", split_label,
                                   "GridSearchCV 3-fold"]}))
        st.caption(f"Fitur yang dipakai ({len(FEATS)}): " + ", ".join(FEATS))
        out = clean.drop(columns=["target"])
        st.download_button("⬇ Unduh data bersih (CSV)", out.to_csv(index=False).encode(),
                           "hotel_reservations_clean.csv", "text/csv")
        xl = ART / "hotel_clean.xlsx"
        if xl.exists():
            st.download_button("⬇ Unduh data bersih (Excel)", xl.read_bytes(), "hotel_reservations_clean.xlsx")

    with st.container(key="card_preview"):
        section("Pratinjau Data Bersih")
        table(clean.head(50), height=300)

# ============================================================================= #
# 3. EDA
# ============================================================================= #
elif page == ":material/query_stats: EDA":
    hero("Exploratory Data Analysis", "Pola-pola yang membedakan reservasi batal dan tidak batal.")
    t1, t2, t3, t4, t5 = st.tabs(["Distribusi numerik", "Variabel kategorikal", "Korelasi",
                                  "Boxplot", "Tren waktu"])
    num_opts = P.NUMERIC_RAW + P.ENGINEERED

    with t1, st.container(key="card_eda1"):
        v = st.selectbox("Pilih variabel", num_opts, index=num_opts.index("lead_time"))
        fig = px.histogram(d, x=v, color="booking_status", barmode="overlay", nbins=50, opacity=0.65,
                           color_discrete_map=STATUS_COLORS, labels={"booking_status": "Status"})
        show(style(fig, 380))
        s = d.groupby("booking_status")[v].describe().round(2).reset_index()
        table(s)

    with t2, st.container(key="card_eda2"):
        cat_opts = P.CATEGORICAL + ["no_of_special_requests", "required_car_parking_space", "repeated_guest",
                                    "no_of_adults", "no_of_children", "arrival_month", "arrival_weekday"]
        v = st.selectbox("Pilih variabel", cat_opts)
        g = P.cancel_rate_by(d, v)
        g[v] = g[v].astype(str)
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Bar(x=g[v], y=g["n"], marker=dict(color=PURPLE_SOFT, cornerradius=4),
                                   hovertemplate="%{x}: %{y:,} reservasi<extra></extra>"))
            fig.update_layout(title=dict(text="Jumlah reservasi", font=dict(size=13)))
            show(style(fig, 330, legend=False))
        with b:
            fig = go.Figure(go.Bar(x=g[v], y=g["cancel_rate"], marker=dict(color=PURPLE, cornerradius=4),
                                   text=[f"{x:.0%}" for x in g.cancel_rate], textposition="outside",
                                   textfont=dict(color=INK),
                                   hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
            fig.add_hline(y=d.target.mean(), line_dash="dot", line_color=INK_MUTED,
                          annotation_text="rata-rata", annotation_font_color=INK_MUTED)
            fig.update_yaxes(tickformat=".0%", range=[0, max(g.cancel_rate.max() * 1.25, .1)])
            fig.update_layout(title=dict(text="Tingkat pembatalan", font=dict(size=13)))
            show(style(fig, 330, legend=False))
        table(g.assign(cancel_rate=(g.cancel_rate * 100).round(1)).rename(columns={"cancel_rate": "cancel_rate (%)"}))

    with t3, st.container(key="card_eda3"):
        method = st.radio("Metode korelasi", ["spearman", "pearson"], horizontal=True)
        cols = P.NUMERIC_RAW + ["target"]
        corr = d[cols].corr(method=method).round(2)
        fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, zmin=-1, zmax=1,
                                   colorscale=[[0, "#0D9488"], [0.5, "#F3F4F6"], [1, PURPLE]],
                                   text=corr.values, texttemplate="%{text:.2f}", textfont=dict(size=9),
                                   hovertemplate="%{x} × %{y}: %{z:.2f}<extra></extra>"))
        show(style(fig, 600, legend=False))
        tc = corr["target"].drop("target").sort_values(key=abs, ascending=False).head(5)
        st.caption("Korelasi terkuat dengan pembatalan: " +
                   ", ".join(f"{k} ({v:+.2f})" for k, v in tc.items()))

    with t4, st.container(key="card_eda4"):
        v = st.selectbox("Variabel numerik", num_opts, index=num_opts.index("avg_price_per_room"), key="box")
        fig = px.box(d, x="booking_status", y=v, color="booking_status", color_discrete_map=STATUS_COLORS,
                     points=False, labels={"booking_status": "Status"})
        show(style(fig, 400, legend=False))

    with t5, st.container(key="card_eda5"):
        w = (d.groupby([d.arrival_dt.dt.to_period("M"), "booking_status"]).size()
             .rename("n").reset_index())
        w["arrival_dt"] = w["arrival_dt"].dt.to_timestamp()
        fig = px.line(w, x="arrival_dt", y="n", color="booking_status", markers=True,
                      color_discrete_map=STATUS_COLORS, labels={"arrival_dt": "Bulan", "n": "Reservasi"})
        fig.update_traces(line=dict(width=2), marker=dict(size=7))
        show(style(fig, 380))
        wk = P.cancel_rate_by(d, "arrival_weekday")
        wk["hari"] = wk.arrival_weekday.map(dict(enumerate(["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"])))
        fig = go.Figure(go.Bar(x=wk.hari, y=wk.cancel_rate, marker=dict(color=PURPLE_SOFT, cornerradius=4),
                               hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(title=dict(text="Tingkat pembatalan menurut hari kedatangan", font=dict(size=13)))
        show(style(fig, 280, legend=False))

# ============================================================================= #
# 4. MODELING
# ============================================================================= #
elif page.endswith("Modeling"):
    hero("Modeling & Evaluasi", f"Perbandingan KNN, Decision Tree, dan Random Forest — split: {split_label}.",
         [("primary", f"Train {fmt_int(split_info['n_train'])} · Test {fmt_int(split_info['n_test'])}"),
          ("ghost", "Parameter: hasil tuning (train.py)" if tuned else "Parameter: default (jalankan train.py)")])

    c = st.columns(3)
    for col, name in zip(c, P.MODEL_NAMES):
        m = results[name].metrics
        crown = " 🏆" if name == BEST else ""
        col.markdown(
            f'<div class="kpi" style="flex-direction:column;gap:4px"><div class="lbl">{name}{crown}</div>'
            f'<div class="val">F1 {m["F1-Score"]:.3f}</div>'
            f'<div class="dl">Acc {m["Accuracy"]:.3f} · Prec {m["Precision"]:.3f} · Rec {m["Recall"]:.3f} · '
            f'AUC {m["ROC-AUC"]:.3f}</div>'
            f'<div class="bar" style="width:100%"><span style="width:{m["F1-Score"]*100:.0f}%"></span></div></div>',
            unsafe_allow_html=True)
    st.write("")

    with st.container(key="card_metrics"):
        section("Tabel Metrik Evaluasi", "Kelas positif = Canceled · threshold 0,5")
        table(mt.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                                     color="#EDE4FF").format(precision=4))

    a, b = st.columns(2)
    with a.container(key="card_bar"):
        section("Perbandingan Metrik")
        long = mt.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
        fig = px.bar(long, x="variable", y="value", color="Model", barmode="group",
                     color_discrete_map=MODEL_COLORS, labels={"variable": "", "value": "Skor"})
        fig.update_traces(marker_cornerradius=4, hovertemplate="%{x}: %{y:.3f}<extra></extra>")
        fig.update_yaxes(range=[0.5, 1])
        show(style(fig, 360))
    with b.container(key="card_roc"):
        section("Kurva ROC")
        fig = go.Figure()
        for name, r in results.items():
            fpr, tpr = r.roc
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=MODEL_COLORS[name], width=2),
                                     name=f"{name} (AUC {r.metrics['ROC-AUC']:.3f})",
                                     hovertemplate="FPR %{x:.2f} · TPR %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#D1D5DB", dash="dot"),
                                 showlegend=False, hoverinfo="skip"))
        fig.update_xaxes(title="False Positive Rate")
        fig.update_yaxes(title="True Positive Rate")
        show(style(fig, 360))

    with st.container(key="card_cm"):
        section("Confusion Matrix", "Baris = aktual, kolom = prediksi")
        cc = st.columns(3)
        lab = ["Not_Canceled", "Canceled"]
        for col, name in zip(cc, P.MODEL_NAMES):
            cm = results[name].cm
            pct = cm / cm.sum(axis=1, keepdims=True)
            txt = [[f"{cm[i, j]:,}<br>({pct[i, j]:.0%})" for j in range(2)] for i in range(2)]
            fig = go.Figure(go.Heatmap(z=pct, x=lab, y=lab, text=txt, texttemplate="%{text}",
                                       colorscale=[[0, "#F5F3FF"], [1, PURPLE]], showscale=False,
                                       textfont=dict(size=13), hovertemplate="Aktual %{y} → Prediksi %{x}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title=dict(text=name, font=dict(size=13)))
            with col:
                show(style(fig, 280, legend=False))

    a, b = st.columns(2)
    with a.container(key="card_imp"):
        section("Feature Importance", "Mean decrease in impurity")
        which = st.radio("Model", ["Random Forest", "Decision Tree"], horizontal=True, key="imp")
        imp = results[which].importance.head(12).iloc[::-1]
        fig = go.Figure(go.Bar(x=imp.importance, y=imp.feature, orientation="h",
                               marker=dict(color=PURPLE if which == "Random Forest" else GREEN, cornerradius=4),
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        show(style(fig, 400, legend=False))
    with b.container(key="card_fit"):
        section("Cek Overfitting", "Akurasi latih vs uji — selisih besar = overfitting")
        fit = mt[["Model", "Train Accuracy", "Accuracy"]].rename(columns={"Accuracy": "Test Accuracy"})
        fl = fit.melt(id_vars="Model")
        fig = px.bar(fl, x="Model", y="value", color="variable", barmode="group",
                     color_discrete_map={"Train Accuracy": PURPLE_SOFT, "Test Accuracy": PURPLE},
                     labels={"value": "Akurasi", "variable": ""})
        fig.update_traces(marker_cornerradius=4, hovertemplate="%{x}: %{y:.3f}<extra></extra>")
        fig.update_yaxes(range=[0.5, 1.02])
        show(style(fig, 330))
        fit["Gap"] = (fit["Train Accuracy"] - fit["Test Accuracy"]).round(4)
        table(fit.round(4))

    with st.container(key="card_leak"):
        section("Cek Data Leakage: Group Split vs Random Split",
                "Random split membiarkan baris fitur kembar masuk ke train & test sekaligus")
        res_g, _ = train_cached(d, data_sig, "group", tuple(NUM), tuple(CAT), json.dumps(params, default=str))
        res_r, _ = train_cached(d, data_sig, "random", tuple(NUM), tuple(CAT), json.dumps(params, default=str))
        lk = pd.DataFrame([{"Model": n, "Group split": res_g[n].metrics["F1-Score"],
                            "Random split": res_r[n].metrics["F1-Score"]} for n in P.MODEL_NAMES])
        lk["Selisih (inflasi)"] = lk["Random split"] - lk["Group split"]
        a, b = st.columns([1.3, 1])
        with a:
            fig = px.bar(lk.melt(id_vars="Model", value_vars=["Group split", "Random split"]),
                         x="Model", y="value", color="variable", barmode="group",
                         color_discrete_map={"Group split": PURPLE, "Random split": AMBER},
                         labels={"value": "F1-Score", "variable": ""})
            fig.update_traces(marker_cornerradius=4, hovertemplate="%{x}: %{y:.3f}<extra></extra>")
            fig.update_yaxes(range=[0.5, 1])
            show(style(fig, 300))
        with b:
            table(lk.round(4))
            st.caption("Selisih positif menunjukkan skor random split terlalu optimistis. "
                       "Skor group split lebih jujur untuk dilaporkan.")

    a, b = st.columns(2)
    with a.container(key="card_tree"):
        section("Aturan Decision Tree", "3 level teratas")
        dt = results["Decision Tree"].model
        names = P._feature_names(dt)
        st.code(export_text(dt.named_steps["clf"], feature_names=names, max_depth=3, decimals=1), language="text")
    with b.container(key="card_tune"):
        section("Hasil Hyperparameter Tuning")
        rep = ART / "tuning_report.json"
        if rep.exists():
            R = json.loads(rep.read_text())
            st.caption(f"GridSearchCV · {R['folds']}-fold · skor F1 · split {R['split']}")
            table(pd.DataFrame([{"Model": k, "Best CV F1": round(v["best_cv_f1"], 4),
                                 "Parameter terbaik": ", ".join(f"{p.replace('clf__','')}={x}" for p, x in v["best_params"].items()),
                                 "Waktu (s)": v["seconds"]} for k, v in R["results"].items()]))
            pick = st.selectbox("Lihat 10 kombinasi teratas", list(R["results"]))
            cv = pd.DataFrame(R["results"][pick]["cv_table"])
            cv["params"] = cv["params"].astype(str).str.replace("clf__", "")
            table(cv.round(4))
        else:
            st.info("Belum ada hasil tuning. Jalankan `python train.py` lalu muat ulang dashboard.")

# ============================================================================= #
# 5. PREDIKSI
# ============================================================================= #
elif page.endswith("Prediksi"):
    hero("Prediksi Pembatalan", "Masukkan detail reservasi untuk memperkirakan peluang pembatalan.")
    with st.container(key="card_form"):
        with st.form("pred"):
            c = st.columns(4)
            adults = c[0].number_input("Jumlah dewasa", 1, 4, 2)
            children = c[1].number_input("Jumlah anak", 0, 3, 0)
            wkend = c[2].number_input("Malam akhir pekan", 0, 7, 1)
            wk = c[3].number_input("Malam hari kerja", 0, 17, 2)
            c = st.columns(4)
            meal = c[0].selectbox("Paket makan", sorted(d.type_of_meal_plan.unique()))
            room = c[1].selectbox("Tipe kamar", sorted(d.room_type_reserved.unique()))
            seg = c[2].selectbox("Segmen pasar", sorted(d.market_segment_type.unique()),
                                 index=sorted(d.market_segment_type.unique()).index("Online"))
            arr = c[3].date_input("Tanggal kedatangan", pd.Timestamp("2018-07-15"),
                                  min_value=pd.Timestamp("2017-07-01"), max_value=pd.Timestamp("2018-12-31"))
            c = st.columns(4)
            lead = c[0].slider("Lead time (hari)", 0, 443, 85)
            price = c[1].number_input("Harga rata-rata/kamar (€)", 0.0, 540.0, 103.0, step=1.0)
            req = c[2].slider("Permintaan khusus", 0, 5, 0)
            park = c[3].selectbox("Butuh parkir", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
            c = st.columns(4)
            repg = c[0].selectbox("Tamu berulang", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
            pcan = c[1].number_input("Pembatalan sebelumnya", 0, 13, 0)
            pnot = c[2].number_input("Reservasi sukses sebelumnya", 0, 58, 0)
            mdl = c[3].selectbox("Model", P.MODEL_NAMES, index=P.MODEL_NAMES.index(BEST))
            go_btn = st.form_submit_button("Prediksi sekarang")

    if go_btn:
        if wkend + wk == 0:
            st.error("Total malam menginap harus lebih dari 0.")
        else:
            row = pd.DataFrame([{
                "no_of_adults": adults, "no_of_children": children, "no_of_weekend_nights": wkend,
                "no_of_week_nights": wk, "type_of_meal_plan": meal, "required_car_parking_space": park,
                "room_type_reserved": room, "lead_time": lead, "arrival_year": arr.year,
                "arrival_month": arr.month, "arrival_date": arr.day, "market_segment_type": seg,
                "repeated_guest": repg, "no_of_previous_cancellations": pcan,
                "no_of_previous_bookings_not_canceled": pnot, "avg_price_per_room": price,
                "no_of_special_requests": req}])
            row = P.add_features(row)
            probs = {n: float(results[n].model.predict_proba(row[FEATS])[:, 1][0]) for n in P.MODEL_NAMES}
            p = probs[mdl]
            level, tag, act = (("Tinggi", "hot", "Minta deposit / kebijakan non-refundable, kirim konfirmasi ulang H-7, "
                                "pertimbangkan overbooking terukur.") if p >= .7 else
                               ("Sedang", "warm", "Kirim pengingat & tawarkan upgrade/add-on untuk meningkatkan komitmen.")
                               if p >= .4 else
                               ("Rendah", "cool", "Perlakuan standar; fokus pada pengalaman menginap."))
            a, b = st.columns([1, 1.3])
            with a.container(key="card_gauge"):
                section("Hasil Prediksi", mdl)
                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(size=40, color=INK)),
                    gauge=dict(axis=dict(range=[0, 100], tickcolor=INK_MUTED), bar=dict(color=PURPLE, thickness=0.3),
                               bgcolor="#F5F3FF", borderwidth=0,
                               steps=[dict(range=[0, 40], color="#ECFDF5"), dict(range=[40, 70], color="#FEF9C3"),
                                      dict(range=[70, 100], color="#FCE7F3")])))
                show(style(fig, 250, legend=False))
                html(f'<div style="text-align:center">Risiko <span class="tag {tag}">{level}</span></div>'
                     f'<div class="mini" style="margin-top:12px"><b>Tindakan disarankan:</b> {act}</div>')
                st.write("")
            with b.container(key="card_allm"):
                section("Perbandingan Antarmodel")
                pm = pd.DataFrame({"Model": list(probs), "Prob": list(probs.values())})
                fig = go.Figure(go.Bar(x=pm.Prob, y=pm.Model, orientation="h",
                                       marker=dict(color=[MODEL_COLORS[m] for m in pm.Model], cornerradius=4),
                                       text=[f"{x:.0%}" for x in pm.Prob], textposition="outside",
                                       textfont=dict(color=INK), hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
                fig.update_xaxes(range=[0, 1.1], tickformat=".0%")
                show(style(fig, 250, legend=False))
                st.caption("Probabilitas berbeda antarmodel karena cara belajar yang berbeda: "
                           "KNN membandingkan tetangga terdekat, Decision Tree memakai aturan bercabang, "
                           "Random Forest merata-ratakan banyak pohon.")

# ============================================================================= #
# 6. REKOMENDASI
# ============================================================================= #
else:
    hero("Rekomendasi", "Insight bisnis dari data dan model, plus kebijakan threshold untuk operasional hotel.")
    lead, reqs, segm, park, rep = ins["lead"], ins["requests"], ins["segment"], ins["parking"], ins["repeated"]
    price = ins["price"]
    imp = results["Random Forest"].importance
    top3 = ", ".join(imp.feature.head(3))

    c = st.columns(4)
    kpi(c[0], "x", "Reservasi batal", fmt_int(d.target.sum()), fmt_pct(d.target.mean()) + " dari total")
    kpi(c[1], "cal", "Room-night hilang", fmt_int(ins["lost_room_nights"]), "akibat pembatalan")
    kpi(c[2], "tag", "Estimasi pendapatan hilang", f"€{ins['lost_revenue_est']/1e6:.2f} jt",
        "harga × malam reservasi batal")
    kpi(c[3], "clock", "Model rekomendasi", BEST, f"F1 {results[BEST].metrics['F1-Score']:.3f}")
    st.write("")

    lt_hi, lt_lo = lead.iloc[-1], lead.iloc[0]
    r0 = reqs.loc[reqs.no_of_special_requests == 0, "cancel_rate"].iloc[0]
    r2 = reqs.loc[reqs.no_of_special_requests >= 2, ["cancel_rate", "n"]]
    r2 = (r2.cancel_rate * r2.n).sum() / r2.n.sum()
    s_top = segm.iloc[0]
    rep1 = rep.loc[rep.repeated_guest == 1, "cancel_rate"].iloc[0]
    rep0 = rep.loc[rep.repeated_guest == 0, "cancel_rate"].iloc[0]
    pk1 = park.loc[park.required_car_parking_space == 1, "cancel_rate"].iloc[0]
    pk0 = park.loc[park.required_car_parking_space == 0, "cancel_rate"].iloc[0]

    recos = [
        ("1. Kebijakan deposit berbasis lead time",
         f"Reservasi dengan lead time {lt_hi.lead_time} batal {fmt_pct(lt_hi.cancel_rate)}, "
         f"dibanding {fmt_pct(lt_lo.cancel_rate)} untuk {lt_lo.lead_time}. Terapkan deposit bertahap atau tarif "
         f"non-refundable yang lebih menarik untuk pemesanan jauh hari, serta konfirmasi ulang otomatis."),
        ("2. Dorong permintaan khusus & personalisasi",
         f"Tamu tanpa permintaan khusus batal {fmt_pct(r0)}, sedangkan tamu dengan ≥2 permintaan hanya "
         f"{fmt_pct(r2)}. Tawarkan opsi personalisasi (preferensi kamar, add-on) saat booking untuk meningkatkan "
         f"keterikatan tamu."),
        (f"3. Kendalikan kanal {s_top.market_segment_type}",
         f"Segmen {s_top.market_segment_type} memiliki tingkat pembatalan tertinggi ({fmt_pct(s_top.cancel_rate)}, "
         f"{fmt_int(s_top.n)} reservasi). Perketat syarat pembatalan gratis di OTA dan arahkan tamu ke kanal "
         f"direct booking dengan benefit eksklusif."),
        ("4. Program loyalitas tamu berulang",
         f"Tamu berulang batal hanya {fmt_pct(rep1)} vs {fmt_pct(rep0)} tamu baru; tamu yang memesan parkir batal "
         f"{fmt_pct(pk1)} vs {fmt_pct(pk0)}. Perkuat program loyalitas dan gunakan sinyal komitmen ini dalam skor risiko."),
        ("5. Overbooking terukur dengan model prediksi",
         f"Gunakan {BEST} untuk memberi skor risiko setiap reservasi baru. Variabel paling berpengaruh: {top3}. "
         f"Kamar dengan probabilitas batal tinggi dapat dijadikan dasar kuota overbooking harian."),
        ("6. Penetapan harga dinamis",
         f"Tingkat pembatalan per kuartil harga: " +
         ", ".join(f"{r.price_band} {fmt_pct(r.cancel_rate)}" for _, r in price.iterrows()) +
         ". Kombinasikan harga dan kebijakan pembatalan, bukan hanya harga, untuk segmen dengan risiko tinggi."),
    ]
    a, b = st.columns(2)
    for i, (h, p_) in enumerate(recos):
        (a if i % 2 == 0 else b).markdown(f'<div class="reco"><h4>{h}</h4><p>{p_}</p></div>',
                                          unsafe_allow_html=True)

    with st.container(key="card_thr"):
        section("Simulasi Threshold Keputusan",
                "Geser threshold untuk menyeimbangkan precision (salah tuduh) dan recall (batal yang tertangkap)")
        mdl = st.selectbox("Model", P.MODEL_NAMES, index=P.MODEL_NAMES.index(BEST), key="thrm")
        prob, yt = results[mdl].extra["prob"], results[mdl].extra["y_test"]
        thr = st.slider("Threshold", 0.1, 0.9, 0.5, 0.05)
        grid = np.round(np.arange(0.1, 0.91, 0.05), 2)
        curve = pd.DataFrame({"Threshold": grid,
                              "Precision": [precision_score(yt, prob >= t, zero_division=0) for t in grid],
                              "Recall": [recall_score(yt, prob >= t) for t in grid],
                              "F1": [f1_score(yt, prob >= t) for t in grid]})
        a, b = st.columns([1.6, 1])
        with a:
            fig = go.Figure()
            for k, col in [("Precision", PURPLE), ("Recall", GREEN), ("F1", AMBER)]:
                fig.add_trace(go.Scatter(x=curve.Threshold, y=curve[k], name=k, mode="lines+markers",
                                         line=dict(color=col, width=2), marker=dict(size=7),
                                         hovertemplate=f"{k}: %{{y:.3f}}<extra></extra>"))
            fig.add_vline(x=thr, line_dash="dot", line_color=INK_MUTED)
            fig.update_layout(hovermode="x unified")
            show(style(fig, 320))
        with b:
            pr = prob >= thr
            tp, fp = int((pr & (yt == 1)).sum()), int((pr & (yt == 0)).sum())
            fn = int((~pr & (yt == 1)).sum())
            html(f"""<div class="mini"><b>{fmt_int(tp)}</b> pembatalan tertangkap dengan benar</div>
            <div class="mini"><b>{fmt_int(fn)}</b> pembatalan lolos (tidak terdeteksi)</div>
            <div class="mini"><b>{fmt_int(fp)}</b> tamu setia salah ditandai berisiko</div>
            <div class="mini">Precision <b>{precision_score(yt, pr, zero_division=0):.3f}</b> ·
            Recall <b>{recall_score(yt, pr):.3f}</b> · F1 <b>{f1_score(yt, pr):.3f}</b></div>""")
            st.caption("Threshold rendah cocok untuk tindakan murah (email pengingat); threshold tinggi "
                       "untuk tindakan berisiko (overbooking).")
