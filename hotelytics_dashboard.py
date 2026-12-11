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

try:                                   # struktur proyek: src/pipeline.py
    from src import pipeline as P
except ModuleNotFoundError:            # struktur repo: pipeline.py sejajar app.py
    import pipeline as P

ROOT = Path(__file__).parent
# Cari dataset di beberapa lokasi/nama yang umum dipakai
_DATA_CANDIDATES = [ROOT / "Hotel Reservations.csv", ROOT / "Hotel_Reservations.csv",
                    ROOT / "data" / "Hotel_Reservations.csv", ROOT / "data" / "Hotel Reservations.csv"]
DATA_PATH = next((p for p in _DATA_CANDIDATES if p.exists()), _DATA_CANDIDATES[0])
KAGGLE_URL = "https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset"
ART = ROOT / "artifacts"

# ----------------------------------------------------------------------------- #
# TEMA WARNA (divalidasi colorblind-safe; teks tetap memakai warna tinta, bukan warna seri)
# ----------------------------------------------------------------------------- #
ACCENT, ACCENT_SOFT, ACCENT_BG = "#2563EB", "#93C5FD", "#EFF6FF"   # biru dashboard
GREEN, AMBER, RED, GRAY = "#0F9D78", "#F59E0B", "#E05252", "#94A3B8"
INK, INK_MUTED, GRID = "#172B4D", "#64748B", "#E8EEF5"
STATUS_COLORS = {"Canceled": RED, "Not_Canceled": GREEN}
MODEL_COLORS = {"Random Forest": ACCENT, "Decision Tree": GREEN, "KNN": AMBER}
CAT_SEQ = [ACCENT, RED, GREEN, AMBER, GRAY]

st.set_page_config(page_title="Hotelytics — Cancellation Dashboard", page_icon="🏨",
                   layout="wide", initial_sidebar_state="expanded")


def html(s: str):
    """Render HTML tanpa indentasi (indentasi 4 spasi dianggap code block oleh markdown)."""
    st.markdown("\n".join(line.strip() for line in dedent(s).splitlines()), unsafe_allow_html=True)


# ----------------------------------------------------------------------------- #
# CSS — tampilan dashboard analitik modern, bersih, dan responsif
# ----------------------------------------------------------------------------- #
html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stMarkdown, p, label, li {font-family:'Inter',sans-serif;}
[data-testid="stAppViewContainer"]{background:#F4F7FB;}
[data-testid="stHeader"]{background:rgba(244,247,251,.92);}
.block-container{padding-top:2.1rem;padding-bottom:3rem;max-width:1450px;}
[data-testid="stSidebar"]{background:#FFFFFF;border-right:1px solid #E5EAF1;}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:10px 12px;border-radius:10px;margin:3px 0;width:100%;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#F1F5F9;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#EAF1FF;color:#1D4ED8;font-weight:700;}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child{display:none;}
h1,h2,h3{font-family:'Inter',sans-serif !important;color:#172B4D;font-weight:750 !important;}
[class*="st-key-card"]{background:#FFFFFF;border:1px solid #E5EAF1 !important;border-radius:16px;
  box-shadow:0 4px 16px rgba(23,43,77,.045);padding:18px 20px 12px 20px;}
.hero{display:flex;align-items:center;justify-content:space-between;gap:24px;border-radius:18px;padding:25px 28px;margin-bottom:20px;
  background:linear-gradient(115deg,#102A56 0%,#1D4ED8 68%,#3185D8 100%);border:0;box-shadow:0 10px 26px rgba(37,99,235,.14);overflow:hidden;}
.hero-copy{flex:1;min-width:0;}
.hero h1{font-size:1.72rem;margin:0 0 8px 0;line-height:1.25;color:#FFFFFF !important;}
.hero p{color:#E5EEFF;margin:0;font-size:.93rem;line-height:1.65;max-width:850px;}
.hero-art{width:210px;min-width:180px;height:132px;object-fit:cover;border-radius:14px;opacity:.96;box-shadow:0 8px 22px rgba(0,0,0,.16);}
.pill{display:inline-block;padding:5px 11px;border-radius:999px;font-size:.76rem;font-weight:650;margin:13px 7px 0 0;
  background:rgba(255,255,255,.14);color:#FFFFFF;border:1px solid rgba(255,255,255,.24);}
.pill.primary{background:#FFFFFF;color:#1D4ED8;border-color:#FFFFFF;}
.kpi{background:#FFFFFF;border:1px solid #E5EAF1;border-radius:15px;padding:17px 18px;
  display:flex;gap:13px;align-items:flex-start;min-height:112px;height:100%;box-shadow:0 3px 12px rgba(23,43,77,.035);}
.kpi .ic{width:40px;height:40px;border-radius:12px;background:#EFF6FF;display:flex;align-items:center;justify-content:center;flex:none;}
.kpi .lbl{font-size:.79rem;color:#64748B;font-weight:600;margin-bottom:4px;}
.kpi .val{font-size:1.55rem;font-weight:800;color:#172B4D;line-height:1.25;overflow-wrap:anywhere;}
.kpi .dl{font-size:.74rem;color:#64748B;margin-top:4px;line-height:1.45;}
.up{color:#07845D;font-weight:700;} .down{color:#C2413A;font-weight:700;}
.sec-title{font-size:1.04rem;font-weight:750;color:#172B4D;margin:2px 0 4px 0;}
.sec-sub{font-size:.81rem;color:#64748B;margin-bottom:9px;line-height:1.5;}
.col-card{background:#F8FAFD;border:1px solid #E5EAF1;border-radius:12px;padding:13px 14px;min-height:215px;}
.col-head{font-weight:700;font-size:.84rem;color:#172B4D;white-space:nowrap;}
.col-n{font-size:.73rem;color:#64748B;margin-top:3px;}
.mini{background:#F8FAFC;border:1px solid #E8EEF5;border-radius:9px;padding:8px 10px;margin-top:8px;font-size:.78rem;color:#475569;}
.mini b{color:#172B4D;}
.bar{height:7px;border-radius:99px;background:#E8EEF5;overflow:hidden;margin-top:7px;}
.bar > span{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#2563EB,#38BDF8);}
.tag{padding:3px 9px;border-radius:999px;font-size:.73rem;font-weight:750;}
.tag.hot{background:#FEECEC;color:#B42318;} .tag.warm{background:#FFF4D6;color:#975A00;} .tag.cool{background:#DDF7EE;color:#087653;}
.rank{display:flex;align-items:center;gap:12px;padding:10px 0;border-bottom:1px solid #EEF2F7;}
.rank .no{width:27px;height:27px;border-radius:9px;display:flex;align-items:center;justify-content:center;font-weight:750;font-size:.8rem;background:#EFF6FF;color:#1D4ED8;}
.reco{background:#FFFFFF;border:1px solid #E5EAF1;border-radius:13px;padding:15px 17px;margin-bottom:12px;box-shadow:0 3px 10px rgba(23,43,77,.025);}
.reco h4{margin:0 0 6px 0;font-weight:750;color:#172B4D;font-size:.94rem;}
.reco p{margin:0;color:#475569;font-size:.85rem;line-height:1.65;}
.note{background:#EFF6FF;border:1px solid #D8E7FF;border-left:4px solid #3B82F6;border-radius:10px;padding:10px 13px;font-size:.82rem;color:#334155;line-height:1.6;margin-top:7px;}
.brand{font-size:1.28rem;font-weight:800;color:#172B4D;padding:5px 6px 16px 6px;letter-spacing:-.4px;}
.stTabs [data-baseweb="tab"]{border-radius:9px;padding:7px 14px;font-weight:600;}
.stTabs [aria-selected="true"]{background:#EAF1FF;color:#1D4ED8;}
div.stButton > button, div.stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button{
  background:#2563EB;color:#fff;border-radius:10px;border:none;font-weight:700;padding:.55rem 1.1rem;}
div.stButton > button:hover, div.stDownloadButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover{background:#1D4ED8;color:#fff;}
table.simple{width:100%;font-size:.81rem;border-collapse:collapse;}
table.simple th{color:#64748B;text-align:left;font-weight:700;padding:7px 6px;border-bottom:1px solid #E5EAF1;}
table.simple td{padding:8px 6px;border-bottom:1px solid #F0F3F8;color:#334155;}
[data-testid="stExpander"]{border:1px solid #E5EAF1;border-radius:12px;background:#FFFFFF;}
@media(max-width:800px){.hero{padding:20px;}.hero-art{display:none;}.hero h1{font-size:1.4rem;}}
</style>
""")

ICONS = {
    "cal": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#4B5563" stroke-width="1.8" stroke-linecap="round"><rect x="3" y="5" width="18" height="16" rx="3"/><path d="M8 3v4M16 3v4M3 10h18"/></svg>',
    "x": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#4B5563" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M9 9l6 6M15 9l-6 6"/></svg>',
    "clock": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#4B5563" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
    "tag": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#4B5563" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12V4h8l10 10-8 8z"/><circle cx="7.5" cy="8.5" r="1.3"/></svg>',
}




# ----------------------------------------------------------------------------- #
# Helper visual
# ----------------------------------------------------------------------------- #
def style(fig, h=320, legend=True):
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", color=INK, size=12),
        hoverlabel=dict(bgcolor="white", bordercolor="#D6E6F2", font=dict(color=INK)),
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)",
                                       title_text=""),
        bargap=0.25,
    )
    # automargin=True: ruang untuk angka sumbu dibuat otomatis (sebelumnya angka terpotong jadi "0")
    fig.update_xaxes(showgrid=False, linecolor="#D1D5DB", tickfont=dict(color=INK_MUTED), automargin=True,
                     title_standoff=10)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK_MUTED), automargin=True,
                     title_standoff=10, separatethousands=True)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def table(df, **kw):
    st.dataframe(df, width="stretch", hide_index=True, **kw)


def section(title, sub=None):
    html(f'<div class="sec-title">{title}</div>' + (f'<div class="sec-sub">{sub}</div>' if sub else ""))


def sparkline(values, color=ACCENT, w=90, h=34):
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
    return f'<span class="{cls}">{arrow} {txt}</span> dibanding 2017'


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


# Label bahasa Indonesia untuk nama kolom
VAR_LABELS = {
    "lead_time": "Jarak hari pesan → datang (lead time)",
    "avg_price_per_room": "Harga kamar per malam (€)",
    "no_of_adults": "Jumlah tamu dewasa",
    "no_of_children": "Jumlah tamu anak",
    "no_of_weekend_nights": "Malam akhir pekan",
    "no_of_week_nights": "Malam hari kerja",
    "required_car_parking_space": "Butuh tempat parkir",
    "arrival_year": "Tahun kedatangan",
    "arrival_month": "Bulan kedatangan",
    "arrival_date": "Tanggal kedatangan",
    "repeated_guest": "Tamu langganan",
    "no_of_previous_cancellations": "Riwayat pembatalan sebelumnya",
    "no_of_previous_bookings_not_canceled": "Riwayat menginap sebelumnya",
    "no_of_special_requests": "Jumlah permintaan khusus",
    "type_of_meal_plan": "Paket makan",
    "room_type_reserved": "Tipe kamar",
    "market_segment_type": "Asal pemesanan",
    "total_nights": "Total malam menginap",
    "total_guests": "Total tamu",
    "weekend_ratio": "Porsi malam akhir pekan",
    "price_per_guest": "Harga per tamu (€)",
    "arrival_weekday": "Hari kedatangan",
    "target": "Status batal",
}


# ----------------------------------------------------------------------------- #
# SIDEBAR
# ----------------------------------------------------------------------------- #
with st.sidebar:
    html('<div class="brand">🏨 Hotelytics <span style="display:block;font-size:.72rem;color:#64748B;font-weight:500;margin-top:3px;letter-spacing:0">Hotel Booking Analytics</span></div>')
    page = st.radio("Menu", [
        ":material/space_dashboard: Ringkasan",
        ":material/cleaning_services: Kualitas Data",
        ":material/query_stats: Eksplorasi Data",
        ":material/model_training: Evaluasi Model",
        ":material/online_prediction: Simulasi Prediksi",
        ":material/lightbulb: Rekomendasi",
    ], label_visibility="collapsed")
    st.divider()
    with st.expander(":material/tune: Pengaturan lanjutan", expanded=False):
        up = st.file_uploader("Pakai data lain (CSV)", type="csv")
        split_label = st.selectbox("Cara membagi data latih & uji", [
            "Aman: reservasi kembar tidak terpisah", "Acak biasa", "Berdasarkan waktu"],
            help="80% data untuk melatih model, 20% untuk menguji")
        use_eng = st.toggle("Tambahkan kolom hitungan", value=False,
                            help="Total malam, total tamu, porsi malam akhir pekan, harga per tamu, hari kedatangan")
        all_feats = P.NUMERIC_RAW + P.CATEGORICAL + (P.ENGINEERED if use_eng else [])
        excluded = st.multiselect("Kolom yang tidak dipakai model", all_feats, default=[],
                                  format_func=lambda c_: VAR_LABELS.get(c_, c_))
    html('<div style="font-size:.74rem;color:#6B7280;padding:10px 6px;line-height:1.5">Final Project Data Mining & Visualisasi<br>'
         'Metode: KNN · Decision Tree · Random Forest</div>')

SPLIT = {"Aman: reservasi kembar tidak terpisah": "group", "Acak biasa": "random",
         "Berdasarkan waktu": "temporal"}[split_label]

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
    image_url = ("https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=640&q=85")
    html(f'''<div class="hero"><div class="hero-copy"><h1>{title}</h1><p>{subtitle}</p>{p}</div>
    <img class="hero-art" src="{image_url}" alt="Hotel modern dengan kolam renang" loading="lazy"></div>''')


# ============================================================================= #
# Label bahasa Indonesia untuk nama kolom (supaya mudah dipahami pembaca awam)
# ============================================================================= #
STATUS_ID = {"Canceled": "Batal", "Not_Canceled": "Tidak batal"}
STATUS_COLORS_ID = {"Batal": RED, "Tidak batal": GREEN}
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
d["Status"] = d["booking_status"].map(STATUS_ID)


def lbl(col: str) -> str:
    return VAR_LABELS.get(col, col)


def pretty_feature(name: str) -> str:
    """Ubah nama fitur hasil one-hot (mis. market_segment_type_Online) jadi label yang mudah dibaca."""
    for c_ in P.CATEGORICAL:
        if name.startswith(c_ + "_"):
            return f"{lbl(c_)}: {name[len(c_) + 1:]}"
    return lbl(name)


def note(text: str):
    html(f'<div class="note">💡 <b>Cara membaca:</b> {text}</div>')


# ============================================================================= #
# 1. RINGKASAN
# ============================================================================= #
if page.endswith("Ringkasan"):
    hero("Ringkasan Pembatalan Reservasi Hotel",
         f"Dashboard ini menganalisis {fmt_int(len(d))} reservasi hotel tahun 2017–2018 untuk menjawab satu pertanyaan: "
         "reservasi seperti apa yang cenderung dibatalkan, dan bisakah kita menebaknya sejak awal?",
         [("primary", f"Model paling akurat: {BEST}"),
          ("", f"Tepat menebak {results[BEST].metrics['Accuracy']:.0%} reservasi di data uji")])

    y17, y18 = d[d.arrival_year == 2017], d[d.arrival_year == 2018]
    monthly = (d.groupby(d["arrival_dt"].dt.to_period("M"))
               .agg(total=("target", "size"), canceled=("target", "sum"),
                    lead=("lead_time", "mean"), price=("avg_price_per_room", "mean")).reset_index())
    monthly["arrival_dt"] = monthly["arrival_dt"].dt.to_timestamp()
    monthly["rate"] = monthly["canceled"] / monthly["total"]

    c = st.columns(4)
    kpi(c[0], "cal", "Total reservasi", fmt_int(len(d)), delta(len(y18), len(y17)), sparkline(monthly["total"]))
    kpi(c[1], "x", "Reservasi yang batal", fmt_pct(d.target.mean()),
        delta(y18.target.mean(), y17.target.mean(), good_when_up=False), sparkline(monthly["rate"], RED))
    kpi(c[2], "clock", "Rata-rata dipesan", f"{d.lead_time.mean():.0f} hari sebelumnya",
        delta(y18.lead_time.mean(), y17.lead_time.mean(), good_when_up=False))
    kpi(c[3], "tag", "Rata-rata harga kamar", f"€{d.avg_price_per_room.mean():.0f}/malam",
        delta(y18.avg_price_per_room.mean(), y17.avg_price_per_room.mean()))
    st.write("")

    a, b = st.columns([1.65, 1])
    with a.container(key="card_trend"):
        section("Jumlah reservasi setiap bulan", "Garis biru = semua reservasi, garis merah = yang dibatalkan")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly.arrival_dt, y=monthly.total, name="Semua reservasi",
                                 mode="lines+markers", line=dict(color=ACCENT, width=2),
                                 marker=dict(size=6), hovertemplate="%{x|%b %Y}: %{y:,} reservasi<extra></extra>"))
        fig.add_trace(go.Scatter(x=monthly.arrival_dt, y=monthly.canceled, name="Dibatalkan",
                                 mode="lines+markers", line=dict(color=RED, width=2),
                                 marker=dict(size=6), hovertemplate="%{x|%b %Y}: %{y:,} batal<extra></extra>"))
        fig.update_layout(hovermode="x unified")
        fig.update_yaxes(title="Jumlah reservasi")
        fig.update_xaxes(dtick="M2", tickformat="%b %Y")
        show(style(fig, 310))
    with b.container(key="card_donut"):
        section("Dari mana reservasi berasal?", "Porsi reservasi menurut asal pemesanan")
        seg = d["market_segment_type"].value_counts()
        fig = go.Figure(go.Pie(labels=seg.index, values=seg.values, hole=0.6, sort=False,
                               marker=dict(colors=CAT_SEQ, line=dict(color="white", width=2)),
                               textinfo="percent", textposition="outside", textfont=dict(color=INK, size=11),
                               hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>"))
        fig = style(fig, 310)
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.05, x=0.5, xanchor="center"),
                          margin=dict(l=10, r=10, t=20, b=10))
        show(fig)
        st.caption("Online = situs/aplikasi pemesanan, Offline = agen perjalanan, Corporate = perusahaan, "
                   "Complementary = kamar gratis, Aviation = kru maskapai.")

    with st.container(key="card_pipeline"):
        section("Makin jauh hari memesan, makin sering batal",
                "Reservasi dikelompokkan berdasarkan berapa hari sebelum kedatangan kamar dipesan")
        lead = ins["lead"]
        cols = st.columns(len(lead))
        tmp = d.assign(bucket=pd.cut(d.lead_time, P.LEAD_BINS, labels=P.LEAD_LABELS))
        for i, row in lead.iterrows():
            ex = tmp[tmp.bucket == row["lead_time"]]
            top_seg = ex.market_segment_type.value_counts().index[0]
            cols[i].markdown(
                f'<div class="col-card"><div class="col-head">Dipesan {row["lead_time"]} sebelumnya</div>'
                f'<div class="col-n">{fmt_int(row["n"])} reservasi</div>'
                f'<div style="font-size:1.45rem;font-weight:700;color:#111827;margin-top:10px">{fmt_pct(row["cancel_rate"])}</div>'
                f'<div style="font-size:.76rem;color:#6B7280">batal</div>'
                f'<div class="bar"><span style="width:{row["cancel_rate"]*100:.0f}%"></span></div>'
                f'<div class="mini">Harga rata-rata <b>€{ex.avg_price_per_room.mean():.0f}</b></div>'
                f'<div class="mini">Paling banyak dari <b>{top_seg}</b></div></div>', unsafe_allow_html=True)
        st.write("")

    a, b = st.columns([1.65, 1])
    with a.container(key="card_risk"):
        section("Contoh reservasi yang paling mungkin batal",
                f"Diambil dari data uji; peluang batal dihitung oleh model {BEST}")
        te = split_info["test_index"]
        risk = d.iloc[te][["lead_time", "market_segment_type", "avg_price_per_room",
                           "no_of_special_requests", "Status"]].copy()
        risk["prob"] = results[BEST].extra["prob"]
        risk = risk.sort_values("prob", ascending=False).head(8)
        rows = ""
        for _, r in risk.iterrows():
            p = r["prob"]
            tag = "hot" if p >= .8 else "warm" if p >= .5 else "cool"
            rows += (f"<tr><td>{r.lead_time} hari</td><td>{r.market_segment_type}</td>"
                     f"<td>€{r.avg_price_per_room:.0f}</td><td>{r.no_of_special_requests}</td>"
                     f'<td><span class="tag {tag}">{p*100:.0f}%</span></td><td>{r.Status}</td></tr>')
        html(f"""<table class="simple"><tr><th>Dipesan sebelumnya</th><th>Asal pemesanan</th><th>Harga/malam</th>
        <th>Permintaan khusus</th><th>Peluang batal</th><th>Kenyataannya</th></tr>{rows}</table>""")
        st.write("")
    with b.container(key="card_month"):
        section("Bulan dengan pembatalan tertinggi", "Persentase reservasi yang batal menurut bulan kedatangan")
        m = ins["month"]
        fig = go.Figure(go.Bar(x=[BULAN[i - 1] for i in m.arrival_month], y=m.cancel_rate,
                               marker=dict(color=ACCENT, cornerradius=3),
                               hovertemplate="%{x}: %{y:.1%} batal<extra></extra>"))
        fig.update_yaxes(tickformat=".0%", title="Persentase batal")
        show(style(fig, 300, legend=False))

    with st.container(key="card_leader"):
        section("Model mana yang paling bagus menebak?",
                "Diurutkan dari skor F1 tertinggi (gabungan ketepatan dan kemampuan mendeteksi pembatalan)")
        ranks = mt.sort_values("F1-Score", ascending=False).reset_index(drop=True)
        rows = ""
        for i, r in ranks.iterrows():
            rows += (f'<div class="rank"><div class="no">{i+1}</div>'
                     f'<div style="width:150px;font-weight:600">{r.Model}</div>'
                     f'<div style="width:260px;font-size:.8rem;color:#6B7280">Tebakan benar {r.Accuracy:.0%} · '
                     f'Pembatalan terdeteksi {r.Recall:.0%}</div>'
                     f'<div style="flex:1" class="bar"><span style="width:{r["F1-Score"]*100:.0f}%"></span></div>'
                     f'<div style="width:80px;text-align:right;font-weight:700">F1 {r["F1-Score"]:.2f}</div></div>')
        html(rows)
        st.write("")

# ============================================================================= #
# 2. DATA & PEMBERSIHAN
# ============================================================================= #
elif page.endswith("Kualitas Data"):
    hero("Data & Pembersihan",
         "Sebelum dianalisis, data diperiksa dulu: apakah ada yang kosong, ganda, atau tidak masuk akal? "
         "Data yang bermasalah diperbaiki atau dibuang supaya hasil analisis bisa dipercaya.")
    c = st.columns(4)
    kpi(c[0], "cal", "Data awal", fmt_int(audit["n_rows"]) + " baris", f'{audit["n_cols"]} kolom informasi')
    kpi(c[1], "x", "Data kosong", fmt_int(audit["missing_total"]), "tidak ada nilai yang hilang" if audit["missing_total"] == 0 else "nilai yang hilang")
    kpi(c[2], "tag", "Data dengan isi kembar", fmt_int(audit["duplicate_feature_rows"]),
        "tetap dipakai, tapi dijaga saat pembagian data")
    kpi(c[3], "clock", "Data siap dianalisis", fmt_int(len(clean)) + " baris",
        f'<span class="down">−{fmt_int(audit["n_rows"]-len(clean))}</span> baris dibuang')
    st.write("")

    with st.container(key="card_log"):
        section("Langkah pembersihan data", "Urutan perbaikan yang dilakukan beserta alasannya")
        table(log_df.rename(columns={"Baris sebelum": "Jumlah baris sebelum", "Baris sesudah": "Jumlah baris sesudah",
                                     "Baris terdampak": "Baris yang terkena"}))
        html("""<div class="note">💡 <b>Kenapa data kembar tidak dihapus?</b> Ada ribuan reservasi yang isinya persis
        sama, tapi kode bookingnya berbeda, artinya memang reservasi yang berbeda. Supaya model tidak "menyontek",
        reservasi kembar selalu ditempatkan di kelompok yang sama: semuanya di data latih, atau semuanya di data uji.</div>""")
        st.write("")

    a, b = st.columns(2)
    with a.container(key="card_anom"):
        section("Hal-hal janggal yang ditemukan")
        an = pd.DataFrame({
            "Temuan": ["Tanggal tidak ada di kalender (29 Feb 2018)", "Menginap 0 malam", "Tidak ada tamu",
                       "Jumlah anak lebih dari 3", "Harga kamar 0", "Harga jauh di atas/bawah umumnya",
                       "Baris yang sama persis", "Baris dengan isi kembar"],
            "Jumlah": [audit["invalid_dates"], audit["zero_nights"], audit["zero_guests"], audit["children_gt3"],
                       audit["price_zero"], audit["price_outliers_iqr"], audit["duplicate_full_rows"],
                       audit["duplicate_feature_rows"]],
            "Yang dilakukan": ["Dibuang", "Dibuang", "Dibuang (jika ada)", "Dibatasi jadi 3",
                               "Tetap dipakai (kamar gratis/promo)", "Tetap dipakai (harga asli)",
                               "Dijaga saat pembagian data", "Dijaga saat pembagian data"]})
        table(an)
    with b.container(key="card_balance"):
        section("Perbandingan reservasi batal dan tidak batal")
        vc = d["Status"].value_counts()
        fig = go.Figure(go.Bar(x=vc.index, y=vc.values, marker=dict(
            color=[STATUS_COLORS_ID[k] for k in vc.index], cornerradius=3),
            text=[f"{v:,} ({v/vc.sum():.0%})".replace(",", ".") for v in vc.values], textposition="outside",
            textfont=dict(color=INK), hovertemplate="%{x}: %{y:,}<extra></extra>", width=0.5))
        fig.update_yaxes(range=[0, vc.max() * 1.2], title="Jumlah reservasi")
        show(style(fig, 290, legend=False))
        note("kira-kira 1 dari 3 reservasi dibatalkan. Karena jumlahnya tidak seimbang, model dinilai dengan "
             "skor F1, bukan hanya persentase tebakan benar.")

    a, b = st.columns(2)
    with a.container(key="card_types"):
        section("Ringkasan angka setiap kolom")
        desc = clean[P.NUMERIC_RAW].describe().T[["mean", "min", "50%", "max"]].round(1)
        desc.index = [lbl(i) for i in desc.index]
        desc = desc.reset_index().rename(columns={"index": "Kolom", "mean": "Rata-rata", "min": "Terkecil",
                                                  "50%": "Nilai tengah", "max": "Terbesar"})
        table(desc, height=360)
    with b.container(key="card_prep"):
        section("Persiapan sebelum dimasukkan ke model")
        table(pd.DataFrame({
            "Langkah": ["Kolom angka", "Kolom kategori (teks)", "Yang ditebak", "Pembagian data", "Pemilihan setelan"],
            "Penjelasan": ["Untuk KNN diseragamkan skalanya; untuk pohon keputusan dibiarkan apa adanya",
                           "Diubah menjadi kolom 0/1 agar bisa dibaca model",
                           "Batal = 1, Tidak batal = 0",
                           "80% untuk melatih model, 20% untuk menguji",
                           "Mencoba beberapa setelan lalu memilih yang skornya terbaik"]}))
        st.caption(f"Kolom yang dipakai model ({len(FEATS)}): " + ", ".join(lbl(f) for f in FEATS))
        out = clean.drop(columns=["target"])
        st.download_button("⬇ Unduh data bersih (CSV)", out.to_csv(index=False).encode(),
                           "hotel_reservations_clean.csv", "text/csv")
        xl = ART / "hotel_clean.xlsx"
        if xl.exists():
            st.download_button("⬇ Unduh data bersih (Excel)", xl.read_bytes(), "hotel_reservations_clean.xlsx")

    with st.expander("Lihat contoh 50 baris data bersih"):
        table(clean.head(50).drop(columns=["target"]).rename(columns=VAR_LABELS), height=320)

# ============================================================================= #
# 3. EKSPLORASI DATA (EDA)
# ============================================================================= #
elif page.endswith("Eksplorasi Data"):
    hero("Eksplorasi Data",
         "Di sini kita mencari pola: apa saja yang berbeda antara reservasi yang batal dan yang tidak? "
         "Pilih kolom yang ingin dilihat pada setiap tab.")
    note("Grafik menunjukkan pola dan hubungan dalam data, bukan bukti bahwa suatu faktor menyebabkan pembatalan.")
    t1, t2, t3, t4, t5 = st.tabs(["Sebaran angka", "Perbandingan kategori", "Hubungan antar kolom",
                                  "Batal vs tidak batal", "Pola waktu"])
    num_opts = P.NUMERIC_RAW + P.ENGINEERED

    with t1, st.container(key="card_eda1"):
        v = st.selectbox("Pilih kolom", num_opts, index=num_opts.index("lead_time"), format_func=lbl)
        fig = px.histogram(d, x=v, color="Status", barmode="overlay", nbins=50, opacity=0.7,
                           color_discrete_map=STATUS_COLORS_ID, labels={v: lbl(v)})
        fig.update_yaxes(title="Jumlah reservasi")
        show(style(fig, 380))
        note("setiap batang menunjukkan berapa reservasi yang memiliki nilai tersebut. Bandingkan bentuk warna merah "
             "(batal) dan hijau (tidak batal); jika bentuknya berbeda, kolom ini membantu membedakan keduanya.")
        s_ = d.groupby("Status")[v].agg(["count", "mean", "median", "min", "max"]).round(1).reset_index()
        table(s_.rename(columns={"count": "Jumlah", "mean": "Rata-rata", "median": "Nilai tengah",
                                 "min": "Terkecil", "max": "Terbesar"}))

    with t2, st.container(key="card_eda2"):
        cat_opts = P.CATEGORICAL + ["no_of_special_requests", "required_car_parking_space", "repeated_guest",
                                    "no_of_adults", "no_of_children", "arrival_month", "arrival_weekday"]
        v = st.selectbox("Pilih kolom", cat_opts, format_func=lbl)
        g = P.cancel_rate_by(d, v)
        if v == "arrival_month":
            g[v] = g[v].map(lambda x: BULAN[x - 1])
        elif v == "arrival_weekday":
            g[v] = g[v].map(dict(enumerate(["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"])))
        elif v in ("required_car_parking_space", "repeated_guest"):
            g[v] = g[v].map({0: "Tidak", 1: "Ya"})
        g[v] = g[v].astype(str)
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Bar(x=g[v], y=g["n"], marker=dict(color=ACCENT_SOFT, cornerradius=3),
                                   hovertemplate="%{x}: %{y:,} reservasi<extra></extra>"))
            fig.update_layout(title=dict(text="Berapa banyak reservasinya?", font=dict(size=13)))
            fig.update_yaxes(title="Jumlah reservasi")
            show(style(fig, 330, legend=False))
        with b:
            fig = go.Figure(go.Bar(x=g[v], y=g["cancel_rate"], marker=dict(color=RED, cornerradius=3),
                                   text=[f"{x:.0%}" for x in g.cancel_rate], textposition="outside",
                                   textfont=dict(color=INK), hovertemplate="%{x}: %{y:.1%} batal<extra></extra>"))
            fig.add_hline(y=d.target.mean(), line_dash="dot", line_color=INK_MUTED,
                          annotation_text="rata-rata semua", annotation_font_color=INK_MUTED)
            fig.update_yaxes(tickformat=".0%", range=[0, max(g.cancel_rate.max() * 1.25, .1)], title="Persentase batal")
            fig.update_layout(title=dict(text="Berapa persen yang batal?", font=dict(size=13)))
            show(style(fig, 330, legend=False))
        note("batang yang lebih tinggi dari garis titik-titik berarti kelompok itu lebih sering batal dibanding rata-rata.")

    with t3, st.container(key="card_eda3"):
        cols_ = P.NUMERIC_RAW + ["target"]
        corr = d[cols_].corr(method="spearman").round(2)
        names_ = [lbl(c_) for c_ in corr.columns]
        fig = go.Figure(go.Heatmap(z=corr.values, x=names_, y=names_, zmin=-1, zmax=1,
                                   colorscale=[[0, RED], [0.5, "#F3F4F6"], [1, ACCENT]],
                                   text=corr.values, texttemplate="%{text:.2f}", textfont=dict(size=9),
                                   hovertemplate="%{x} × %{y}: %{z:.2f}<extra></extra>"))
        fig.update_xaxes(tickangle=-40)
        show(style(fig, 650, legend=False))
        tc = corr["target"].drop("target").sort_values(key=abs, ascending=False).head(4)
        note("angka mendekati 1 (biru) berarti dua kolom naik bersama; mendekati −1 (merah) berarti yang satu naik, "
             "yang lain turun; mendekati 0 berarti tidak berhubungan. Kolom yang paling berhubungan dengan pembatalan: " +
             ", ".join(f"<b>{lbl(k)}</b> ({v:+.2f})" for k, v in tc.items()) + ".")

    with t4, st.container(key="card_eda4"):
        v = st.selectbox("Pilih kolom angka", num_opts, index=num_opts.index("avg_price_per_room"), key="box",
                         format_func=lbl)
        fig = px.box(d, x="Status", y=v, color="Status", color_discrete_map=STATUS_COLORS_ID, points=False,
                     labels={v: lbl(v), "Status": ""})
        show(style(fig, 400, legend=False))
        note("garis di tengah kotak adalah nilai tengah; kotak mencakup separuh data di bagian tengah. "
             "Jika kotak merah lebih tinggi, reservasi yang batal cenderung punya nilai lebih besar.")

    with t5, st.container(key="card_eda5"):
        w = (d.groupby([d.arrival_dt.dt.to_period("M"), "Status"]).size().rename("n").reset_index())
        w["arrival_dt"] = w["arrival_dt"].dt.to_timestamp()
        fig = px.line(w, x="arrival_dt", y="n", color="Status", markers=True,
                      color_discrete_map=STATUS_COLORS_ID, labels={"arrival_dt": "Bulan kedatangan", "n": "Jumlah reservasi"})
        fig.update_traces(line=dict(width=2), marker=dict(size=6))
        show(style(fig, 360))
        wk = P.cancel_rate_by(d, "arrival_weekday")
        wk["hari"] = wk.arrival_weekday.map(dict(enumerate(["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"])))
        fig = go.Figure(go.Bar(x=wk.hari, y=wk.cancel_rate, marker=dict(color=ACCENT, cornerradius=3),
                               text=[f"{x:.0%}" for x in wk.cancel_rate], textposition="outside",
                               textfont=dict(color=INK), hovertemplate="%{x}: %{y:.1%} batal<extra></extra>"))
        fig.update_yaxes(tickformat=".0%", title="Persentase batal", range=[0, wk.cancel_rate.max() * 1.25])
        fig.update_layout(title=dict(text="Persentase batal menurut hari kedatangan", font=dict(size=13)))
        show(style(fig, 290, legend=False))

# ============================================================================= #
# 4. PERBANDINGAN MODEL
# ============================================================================= #
elif page.endswith("Evaluasi Model"):
    hero("Perbandingan Model",
         "Tiga metode dilatih untuk menebak apakah sebuah reservasi akan batal. Model belajar dari "
         f"{fmt_int(split_info['n_train'])} reservasi (data latih), lalu diuji pada {fmt_int(split_info['n_test'])} "
         "reservasi lain yang belum pernah dilihatnya (data uji).",
         [("primary", f"Terbaik: {BEST}"),
          ("", "Setelan model: hasil pencarian otomatis" if tuned else "Setelan model: bawaan")])

    html("""<div class="note" style="margin-bottom:14px">
    <b>KNN</b> menebak dengan melihat reservasi lain yang paling mirip. &nbsp;·&nbsp;
    <b>Decision Tree</b> menebak lewat serangkaian pertanyaan ya/tidak. &nbsp;·&nbsp;
    <b>Random Forest</b> menggabungkan ratusan Decision Tree lalu mengambil suara terbanyak.</div>""")

    c = st.columns(3)
    for col, name in zip(c, P.MODEL_NAMES):
        m = results[name].metrics
        crown = " — terbaik" if name == BEST else ""
        col.markdown(
            f'<div class="kpi" style="flex-direction:column;gap:4px"><div class="lbl">{name}{crown}</div>'
            f'<div class="val">F1 {m["F1-Score"]:.2f}</div>'
            f'<div class="dl">Tebakan benar {m["Accuracy"]:.0%} · Pembatalan terdeteksi {m["Recall"]:.0%}</div>'
            f'<div class="bar" style="width:100%"><span style="width:{m["F1-Score"]*100:.0f}%"></span></div></div>',
            unsafe_allow_html=True)
    st.write("")

    with st.container(key="card_metrics"):
        section("Nilai setiap model", "Semakin mendekati 1, semakin baik")
        show_mt = mt.rename(columns={"Accuracy": "Akurasi", "Precision": "Presisi", "F1-Score": "F1",
                                     "ROC-AUC": "AUC", "Train Accuracy": "Akurasi data latih",
                                     "Waktu latih (detik)": "Waktu latih (detik)"})
        table(show_mt.style.highlight_max(subset=["Akurasi", "Presisi", "Recall", "F1", "AUC"],
                                          color="#EAF2F8").format(precision=3))
        table(pd.DataFrame({
            "Nilai": ["Akurasi", "Presisi", "Recall", "F1", "AUC"],
            "Artinya": ["Dari semua tebakan, berapa persen yang benar",
                        "Dari reservasi yang ditebak batal, berapa persen yang memang batal (jarang salah tuduh)",
                        "Dari reservasi yang benar-benar batal, berapa persen yang berhasil terdeteksi (jarang kecolongan)",
                        "Gabungan presisi dan recall; dipakai untuk memilih model terbaik",
                        "Kemampuan membedakan batal dan tidak batal (1 = sempurna, 0,5 = seperti menebak acak)"]}))

    a, b = st.columns(2)
    with a.container(key="card_bar"):
        section("Perbandingan nilai antar model")
        long = mt.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
        long["variable"] = long["variable"].map({"Accuracy": "Akurasi", "Precision": "Presisi", "Recall": "Recall",
                                                 "F1-Score": "F1", "ROC-AUC": "AUC"})
        fig = px.bar(long, x="variable", y="value", color="Model", barmode="group",
                     color_discrete_map=MODEL_COLORS, labels={"variable": "", "value": "Nilai"})
        fig.update_traces(marker_cornerradius=3, hovertemplate="%{x}: %{y:.3f}<extra></extra>")
        fig.update_yaxes(range=[0.5, 1])
        show(style(fig, 360))
    with b.container(key="card_roc"):
        section("Kurva ROC", "Kurva yang makin menempel ke pojok kiri atas = model makin baik")
        fig = go.Figure()
        for name, r in results.items():
            fpr, tpr = r.roc
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=MODEL_COLORS[name], width=2),
                                     name=f"{name} (AUC {r.metrics['ROC-AUC']:.2f})",
                                     hovertemplate="Salah tuduh %{x:.0%} · Terdeteksi %{y:.0%}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#D1D5DB", dash="dot"),
                                 showlegend=False, hoverinfo="skip"))
        fig.update_xaxes(title="Tidak batal tapi ditebak batal", tickformat=".0%")
        fig.update_yaxes(title="Batal dan berhasil terdeteksi", tickformat=".0%")
        show(style(fig, 360))

    with st.container(key="card_cm"):
        section("Tebakan model vs kenyataan (confusion matrix)",
                "Kotak kiri atas dan kanan bawah = tebakan benar; dua kotak lainnya = tebakan salah")
        cc = st.columns(3)
        lab = ["Tidak batal", "Batal"]
        for col, name in zip(cc, P.MODEL_NAMES):
            cm = results[name].cm
            pct = cm / cm.sum(axis=1, keepdims=True)
            txt = [[f"{cm[i, j]:,}".replace(",", ".") + f"<br>({pct[i, j]:.0%})" for j in range(2)] for i in range(2)]
            fig = go.Figure(go.Heatmap(z=pct, x=lab, y=lab, text=txt, texttemplate="%{text}",
                                       colorscale=[[0, "#F1F6FA"], [1, ACCENT]], showscale=False,
                                       textfont=dict(size=13),
                                       hovertemplate="Kenyataan %{y} → ditebak %{x}<extra></extra>"))
            fig.update_yaxes(autorange="reversed", title="Kenyataan")
            fig.update_xaxes(title="Tebakan model", side="bottom")
            fig.update_layout(title=dict(text=name, font=dict(size=13)))
            with col:
                show(style(fig, 290, legend=False))

    a, b = st.columns(2)
    with a.container(key="card_imp"):
        section("Faktor yang paling berpengaruh", "Semakin panjang batang, semakin sering faktor itu dipakai model")
        which = st.radio("Model", ["Random Forest", "Decision Tree"], horizontal=True, key="imp")
        imp = results[which].importance.head(10).iloc[::-1]
        fig = go.Figure(go.Bar(x=imp.importance, y=[pretty_feature(f) for f in imp.feature], orientation="h",
                               marker=dict(color=ACCENT, cornerradius=3),
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_xaxes(title="Tingkat pengaruh")
        show(style(fig, 400, legend=False))
    with b.container(key="card_fit"):
        section("Apakah model cuma menghafal?",
                "Jika nilai di data latih jauh lebih tinggi daripada di data uji, model terlalu menghafal (overfitting)")
        fit = mt[["Model", "Train Accuracy", "Accuracy"]].rename(
            columns={"Train Accuracy": "Data latih", "Accuracy": "Data uji"})
        fl = fit.melt(id_vars="Model")
        fig = px.bar(fl, x="Model", y="value", color="variable", barmode="group",
                     color_discrete_map={"Data latih": ACCENT_SOFT, "Data uji": ACCENT},
                     labels={"value": "Akurasi", "variable": ""})
        fig.update_traces(marker_cornerradius=3, hovertemplate="%{x}: %{y:.1%}<extra></extra>")
        fig.update_yaxes(range=[0.5, 1.02], tickformat=".0%")
        show(style(fig, 320))
        fit["Selisih"] = (fit["Data latih"] - fit["Data uji"])
        table(fit.round(3))

    with st.container(key="card_leak"):
        section("Kenapa cara membagi data penting?",
                "Jika reservasi kembar ikut masuk ke data uji, model seolah-olah sudah melihat soal ujiannya")
        res_g, _ = train_cached(d, data_sig, "group", tuple(NUM), tuple(CAT), json.dumps(params, default=str))
        res_r, _ = train_cached(d, data_sig, "random", tuple(NUM), tuple(CAT), json.dumps(params, default=str))
        lk = pd.DataFrame([{"Model": n, "Dibagi aman (dipakai)": res_g[n].metrics["F1-Score"],
                            "Dibagi acak biasa": res_r[n].metrics["F1-Score"]} for n in P.MODEL_NAMES])
        lk["Kelebihan semu"] = lk["Dibagi acak biasa"] - lk["Dibagi aman (dipakai)"]
        a, b = st.columns([1.3, 1])
        with a:
            fig = px.bar(lk.melt(id_vars="Model", value_vars=["Dibagi aman (dipakai)", "Dibagi acak biasa"]),
                         x="Model", y="value", color="variable", barmode="group",
                         color_discrete_map={"Dibagi aman (dipakai)": ACCENT, "Dibagi acak biasa": AMBER},
                         labels={"value": "Nilai F1", "variable": ""})
            fig.update_traces(marker_cornerradius=3, hovertemplate="%{x}: %{y:.3f}<extra></extra>")
            fig.update_yaxes(range=[0.5, 1])
            show(style(fig, 300))
        with b:
            table(lk.round(3))
            note("pembagian acak biasa membuat nilai terlihat lebih tinggi dari kenyataan. Dashboard ini memakai "
                 "pembagian yang aman, sehingga nilainya lebih jujur.")


# ============================================================================= #
# 5. COBA PREDIKSI
# ============================================================================= #
elif page.endswith("Simulasi Prediksi"):
    hero("Coba Prediksi",
         "Isi detail sebuah reservasi, lalu lihat seberapa besar kemungkinan reservasi itu dibatalkan "
         "beserta saran tindakannya.")
    with st.container(key="card_form"):
        with st.form("pred"):
            section("Detail tamu & menginap")
            c = st.columns(4)
            adults = c[0].number_input("Jumlah tamu dewasa", 1, 4, 2)
            children = c[1].number_input("Jumlah tamu anak", 0, 3, 0)
            wkend = c[2].number_input("Malam akhir pekan (Sab–Min)", 0, 7, 1)
            wk = c[3].number_input("Malam hari kerja (Sen–Jum)", 0, 17, 2)
            c = st.columns(4)
            meal = c[0].selectbox("Paket makan", sorted(d.type_of_meal_plan.unique()))
            room = c[1].selectbox("Tipe kamar", sorted(d.room_type_reserved.unique()))
            seg = c[2].selectbox("Asal pemesanan", sorted(d.market_segment_type.unique()),
                                 index=sorted(d.market_segment_type.unique()).index("Online"))
            arr = c[3].date_input("Tanggal kedatangan", pd.Timestamp("2018-07-15"),
                                  min_value=pd.Timestamp("2017-07-01"), max_value=pd.Timestamp("2018-12-31"))
            section("Detail pemesanan")
            c = st.columns(4)
            lead = c[0].slider("Dipesan berapa hari sebelum datang?", 0, 443, 85)
            price = c[1].number_input("Harga kamar per malam (€)", 0.0, 540.0, 103.0, step=1.0)
            req = c[2].slider("Jumlah permintaan khusus", 0, 5, 0, help="Mis. lantai tinggi, kasur tambahan, pemandangan")
            park = c[3].selectbox("Butuh tempat parkir?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
            c = st.columns(4)
            repg = c[0].selectbox("Pernah menginap di sini?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
            pcan = c[1].number_input("Berapa kali pernah membatalkan?", 0, 13, 0)
            pnot = c[2].number_input("Berapa kali pernah menginap?", 0, 58, 0)
            mdl = c[3].selectbox("Model yang dipakai", P.MODEL_NAMES, index=P.MODEL_NAMES.index(BEST))
            go_btn = st.form_submit_button("Hitung peluang batal")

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
            level, tag, act = (("Tinggi", "hot", "Minta uang muka atau tawarkan tarif tidak bisa dibatalkan, "
                                "kirim konfirmasi ulang seminggu sebelum kedatangan.") if p >= .7 else
                               ("Sedang", "warm", "Kirim pengingat dan tawarkan tambahan layanan agar tamu lebih yakin.")
                               if p >= .4 else
                               ("Rendah", "cool", "Tidak perlu tindakan khusus; fokus memberi pelayanan yang baik."))
            a, b = st.columns([1, 1.3])
            with a.container(key="card_gauge"):
                section("Peluang reservasi ini batal", f"Menurut model {mdl}")
                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(size=40, color=INK)),
                    gauge=dict(axis=dict(range=[0, 100], tickcolor=INK_MUTED), bar=dict(color=INK, thickness=0.25),
                               bgcolor="#FFFFFF", borderwidth=0,
                               steps=[dict(range=[0, 40], color="#E7F6F3"), dict(range=[40, 70], color="#FEF3E2"),
                                      dict(range=[70, 100], color="#FDECEA")])))
                show(style(fig, 250, legend=False))
                html(f'<div style="text-align:center">Risiko <span class="tag {tag}">{level}</span></div>'
                     f'<div class="note" style="margin-top:12px"><b>Saran:</b> {act}</div>')
                st.write("")
            with b.container(key="card_allm"):
                section("Hasil dari ketiga model")
                pm = pd.DataFrame({"Model": list(probs), "Prob": list(probs.values())})
                fig = go.Figure(go.Bar(x=pm.Prob, y=pm.Model, orientation="h",
                                       marker=dict(color=[MODEL_COLORS[m] for m in pm.Model], cornerradius=3),
                                       text=[f"{x:.0%}" for x in pm.Prob], textposition="outside",
                                       textfont=dict(color=INK), hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
                fig.update_xaxes(range=[0, 1.1], tickformat=".0%", title="Peluang batal")
                show(style(fig, 250, legend=False))
                st.caption("Hasilnya bisa berbeda karena tiap model belajar dengan cara yang berbeda.")

# ============================================================================= #
# 6. REKOMENDASI
# ============================================================================= #
else:
    hero("Rekomendasi",
         "Saran praktis untuk hotel berdasarkan temuan dari data, ditambah simulasi untuk menentukan "
         "kapan sebuah reservasi perlu ditindaklanjuti.")
    note("Rekomendasi disusun dari pola data historis. Uji coba kebijakan dalam skala kecil terlebih dahulu; hubungan statistik tidak otomatis berarti sebab-akibat.")
    lead, reqs, segm, park, rep = ins["lead"], ins["requests"], ins["segment"], ins["parking"], ins["repeated"]
    price = ins["price"]
    imp = results["Random Forest"].importance
    top3 = ", ".join(pretty_feature(f).lower() for f in imp.feature.head(3))

    c = st.columns(4)
    kpi(c[0], "x", "Reservasi yang batal", fmt_int(d.target.sum()), fmt_pct(d.target.mean()) + " dari semua reservasi")
    kpi(c[1], "cal", "Malam kamar yang hilang", fmt_int(ins["lost_room_nights"]), "karena pembatalan")
    kpi(c[2], "tag", "Perkiraan pendapatan hilang", f"€{ins['lost_revenue_est']/1e6:.1f} juta".replace(".", ","),
        "harga × jumlah malam yang batal")
    kpi(c[3], "clock", "Model yang disarankan", BEST, f"F1 {results[BEST].metrics['F1-Score']:.2f}")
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
        ("1. Minta uang muka untuk pemesanan jauh hari",
         f"Reservasi yang dipesan {lt_hi.lead_time} sebelumnya batal {fmt_pct(lt_hi.cancel_rate)}, sedangkan yang "
         f"dipesan {lt_lo.lead_time} sebelumnya hanya {fmt_pct(lt_lo.cancel_rate)}. Uang muka bertahap dan "
         "pengingat otomatis menjelang kedatangan dapat menekan pembatalan."),
        ("2. Ajak tamu menyampaikan kebutuhannya",
         f"Tamu tanpa permintaan khusus batal {fmt_pct(r0)}, sedangkan tamu dengan 2 permintaan atau lebih hanya "
         f"{fmt_pct(r2)}. Tamu yang sudah menyampaikan kebutuhannya cenderung lebih serius."),
        (f"3. Perhatikan pemesanan dari {s_top.market_segment_type}",
         f"Reservasi dari {s_top.market_segment_type} paling sering batal ({fmt_pct(s_top.cancel_rate)} dari "
         f"{fmt_int(s_top.n)} reservasi). Beri keuntungan lebih untuk pemesanan langsung ke hotel dan batasi "
         "pembatalan gratis di situs pemesanan."),
        ("4. Rawat tamu langganan",
         f"Tamu langganan hampir tidak pernah batal ({fmt_pct(rep1)}, dibanding {fmt_pct(rep0)} untuk tamu baru). "
         f"Tamu yang meminta parkir juga jarang batal ({fmt_pct(pk1)} vs {fmt_pct(pk0)}). "
         "Program loyalitas sederhana layak dicoba."),
        ("5. Tandai reservasi berisiko sejak awal",
         f"Gunakan model {BEST} untuk memberi tanda pada reservasi baru yang berisiko batal. Faktor yang paling "
         f"berpengaruh: {top3}."),
        ("6. Atur harga bersama aturan pembatalan",
         "Persentase batal menurut tingkat harga: " +
         ", ".join(f"{r.price_band} {fmt_pct(r.cancel_rate)}" for _, r in price.iterrows()) +
         ". Kamar kelas harga menengah ke atas lebih sering dibatalkan daripada yang termurah, jadi aturan "
         "pembatalan untuk kamar-kamar ini perlu lebih jelas."),
    ]
    a, b = st.columns(2)
    for i, (h, p_) in enumerate(recos):
        (a if i % 2 == 0 else b).markdown(f'<div class="reco"><h4>{h}</h4><p>{p_}</p></div>',
                                          unsafe_allow_html=True)

    with st.container(key="card_thr"):
        section("Kapan sebuah reservasi dianggap berisiko?",
                "Geser batas peluang batal untuk melihat dampaknya pada data uji")
        c = st.columns(2)
        mdl = c[0].selectbox("Model", P.MODEL_NAMES, index=P.MODEL_NAMES.index(BEST), key="thrm")
        thr_pct = c[1].slider("Anggap berisiko jika peluang batal di atas (%)", 10, 90, 50, 5)
        thr = thr_pct / 100
        prob, yt = results[mdl].extra["prob"], results[mdl].extra["y_test"]
        grid = np.round(np.arange(0.1, 0.91, 0.05), 2)
        curve = pd.DataFrame({"Batas": grid,
                              "Presisi": [precision_score(yt, prob >= t, zero_division=0) for t in grid],
                              "Recall": [recall_score(yt, prob >= t) for t in grid],
                              "F1": [f1_score(yt, prob >= t) for t in grid]})
        a, b = st.columns([1.6, 1])
        with a:
            fig = go.Figure()
            for k, col in [("Presisi", ACCENT), ("Recall", RED), ("F1", INK_MUTED)]:
                fig.add_trace(go.Scatter(x=curve.Batas, y=curve[k], name=k, mode="lines+markers",
                                         line=dict(color=col, width=2), marker=dict(size=6),
                                         hovertemplate=f"{k}: %{{y:.0%}}<extra></extra>"))
            fig.add_vline(x=thr, line_dash="dot", line_color=INK_MUTED)
            fig.update_layout(hovermode="x unified")
            fig.update_xaxes(title="Batas peluang batal", tickformat=".0%")
            fig.update_yaxes(tickformat=".0%")
            show(style(fig, 320))
        with b:
            pr = prob >= thr
            tp, fp = int((pr & (yt == 1)).sum()), int((pr & (yt == 0)).sum())
            fn = int((~pr & (yt == 1)).sum())
            html(f"""<div class="mini"><b>{fmt_int(tp)}</b> pembatalan berhasil ditandai</div>
            <div class="mini"><b>{fmt_int(fn)}</b> pembatalan tidak terdeteksi</div>
            <div class="mini"><b>{fmt_int(fp)}</b> tamu yang sebenarnya datang ikut ditandai berisiko</div>""")
            note("batas rendah cocok untuk tindakan ringan seperti email pengingat (lebih banyak yang terjaring). "
                 "Batas tinggi cocok untuk tindakan berat seperti overbooking (lebih sedikit salah tandai).")
