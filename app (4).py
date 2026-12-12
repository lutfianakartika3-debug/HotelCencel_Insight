"""
app.py — Hotelytics
Identifying Key Determinants of Hotel Booking Cancellation
Using Tree-Based Models and K-Nearest Neighbors

Jalankan lokal:  streamlit run app.py

Seluruh preprocessing, split, model, dan metrik berasal dari pipeline.py.
File ini hanya menampilkan hasilnya (tidak ada angka evaluasi yang ditulis manual).
"""
import io
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.tree import export_text

import pipeline as P

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "Hotel Reservations.csv"
ART = ROOT / "artifacts"
HERO = ROOT / "assets" / "hotel.jpg"  # opsional: foto hotel milik sendiri / bebas lisensi
KAGGLE_URL = "https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset"

NAVY, BLUE, ORANGE, GREEN, RED = "#14315C", "#2A78D6", "#EB6834", "#1BAF7A", "#C0392B"
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
MODEL_COLORS = {"KNN": GREEN, "Decision Tree": ORANGE, "Random Forest": BLUE}
STATUS_LABEL = {"Not_Canceled": "Tidak dibatalkan", "Canceled": "Dibatalkan"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

VARIABLES = {
    "Booking_ID": "Kode unik reservasi",
    "no_of_adults": "Jumlah tamu dewasa",
    "no_of_children": "Jumlah anak",
    "no_of_weekend_nights": "Jumlah malam akhir pekan",
    "no_of_week_nights": "Jumlah malam hari kerja",
    "type_of_meal_plan": "Paket makan",
    "required_car_parking_space": "Butuh tempat parkir (0 = tidak, 1 = ya)",
    "room_type_reserved": "Tipe kamar",
    "lead_time": "Jarak hari antara pemesanan dan kedatangan",
    "arrival_year": "Tahun kedatangan",
    "arrival_month": "Bulan kedatangan",
    "arrival_date": "Tanggal kedatangan",
    "market_segment_type": "Segmen pasar (kanal pemesanan)",
    "repeated_guest": "Tamu berulang (0 = tidak, 1 = ya)",
    "no_of_previous_cancellations": "Jumlah pembatalan sebelumnya",
    "no_of_previous_bookings_not_canceled": "Jumlah reservasi sebelumnya yang tidak dibatalkan",
    "avg_price_per_room": "Harga rata-rata kamar per malam (mata uang tidak disebutkan)",
    "no_of_special_requests": "Jumlah permintaan khusus",
    "booking_status": "Target: Canceled / Not_Canceled",
}

st.set_page_config(page_title="Hotelytics", layout="wide")

# --------------------------------------------------------------------------- #
# WARNA KOTAK — ubah kode warna di sini. Format tiap kotak: (latar, garis kiri)
# --------------------------------------------------------------------------- #
WARNA_ANGKA = [("#E3EEFC", "#2A78D6"),   # kolom 1: biru
               ("#FDE8E2", "#C0392B"),   # kolom 2: merah
               ("#E3F5EC", "#1E8E5A"),   # kolom 3: hijau
               ("#FFF1DB", "#D98324")]   # kolom 4: oranye
WARNA_TEKS = {"box_latar": ("#FFFFFF", "#14315C"),    # Latar belakang
              "box_tujuan": ("#FFFFFF", "#2A78D6"),   # Tujuan analisis
              "box_temuan": ("#FFF8E8", "#D98324")}   # Temuan utama

css = """
[data-testid="stMetric"] {border-radius: 10px; padding: 14px 16px; border-left: 5px solid #2A78D6;
                          background: #E3EEFC;}
[data-testid="stForm"] {background: #FFFFFF; border-radius: 10px;}
"""
for i, (latar, garis) in enumerate(WARNA_ANGKA, start=1):
    css += (f'[data-testid="stColumn"]:nth-of-type({i}) [data-testid="stMetric"] '
            f'{{background: {latar}; border-left-color: {garis};}}\n')
for key, (latar, garis) in WARNA_TEKS.items():
    css += (f'.st-key-{key} {{background: {latar}; border-left: 5px solid {garis}; '
            f'border-radius: 10px; padding: 16px 20px;}}\n')
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Format angka (gaya Indonesia) dan helper grafik
# --------------------------------------------------------------------------- #
def num(x, d=0):
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x, d=1):
    return num(x * 100, d) + "%"


def new_fig(w=7.0, h=3.6, ncols=1):
    fig = Figure(figsize=(w, h), dpi=130, layout="constrained")
    axes = fig.subplots(1, ncols)
    for ax in np.atleast_1d(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        ax.set_axisbelow(True)
    return fig, axes


def labels(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=8.5, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=8.5, color=MUTED)


def show(fig):
    st.pyplot(fig)


def note(text):
    """Interpretasi singkat di bawah grafik."""
    st.markdown(f"**Interpretasi.** {text}")


def rate_bar(names, rates, counts, title, xlabel, average):
    """Cancellation rate per kategori, batang horizontal + garis rata-rata."""
    fig, ax = new_fig(7, 0.45 * len(names) + 1.3)
    y = np.arange(len(names))
    ax.barh(y, rates, color=BLUE, height=0.65)
    ax.set_yticks(y, [str(n) for n in names])
    ax.invert_yaxis()
    ax.axvline(average, color=MUTED, linestyle=":", linewidth=1)
    for i, (r, n) in enumerate(zip(rates, counts)):
        ax.text(r + 0.008, i, f"{pct(r)}  (n={num(n)})", va="center", fontsize=8, color=INK, zorder=3,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlim(0, max(rates) * 1.35 + 0.02)
    ax.xaxis.set_major_formatter(lambda v, _: pct(v, 0))
    labels(ax, title, xlabel + f"  (garis titik = rata-rata {pct(average)})")
    return fig


# --------------------------------------------------------------------------- #
# Data dan model (di-cache)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Membaca dan membersihkan data…")
def load_all():
    raw = P.load_data(DATA_PATH)
    audit = P.audit_data(raw)
    clean, log = P.clean_data(raw)
    return raw, audit, clean, pd.DataFrame(log), P.add_features(clean)


def load_json(name, fallback=None):
    f = ART / name
    return json.loads(f.read_text()) if f.exists() else fallback


@st.cache_resource(show_spinner="Melatih KNN, Decision Tree, dan Random Forest…")
def train(split):
    d = load_all()[4]
    n_cols, c_cols = P.feature_lists(use_engineered=False)
    params = load_json("best_params.json", P.DEFAULT_PARAMS)
    return P.train_and_evaluate(d, n_cols, c_cols, split, params)


@st.cache_data(show_spinner="Menyiapkan file Excel…")
def excel_bytes():
    buf = io.BytesIO()
    load_all()[2].drop(columns="target").to_excel(buf, index=False)
    return buf.getvalue()


if not DATA_PATH.exists():
    st.error(f"Dataset tidak ditemukan: letakkan '{DATA_PATH.name}' satu folder dengan app.py.")
    st.stop()

raw, audit, clean, log_df, d = load_all()
results, split_info = train("group")
metrics = P.metrics_table(results)
BEST = P.best_model_name(results)
NUM, CAT = P.feature_lists(use_engineered=False)
FEATURES = NUM + CAT
RATE = float(d["target"].mean())
N_CANCEL = int(d["target"].sum())
ins = P.business_insights(d)


def importance_by_variable(name):
    """Gabungkan kolom one-hot kembali ke variabel asalnya (dijumlahkan)."""
    imp = results[name].importance
    if imp is None:
        return None
    origin = imp["feature"].map(lambda f: next((c for c in CAT if f.startswith(c + "_")), f))
    return imp.groupby(origin)["importance"].sum().sort_values(ascending=False)


def importance_chart(name, top=10):
    s = importance_by_variable(name).head(top)
    fig, ax = new_fig(7, 0.38 * len(s) + 1.2)
    y = np.arange(len(s))
    ax.barh(y, s.values, color=MODEL_COLORS[name], height=0.65)
    ax.set_yticks(y, s.index)
    ax.invert_yaxis()
    for i, v in enumerate(s.values):
        ax.text(v + 0.004, i, num(v, 3), va="center", fontsize=8, color=INK)
    ax.set_xlim(0, s.max() * 1.18)
    labels(ax, f"Feature importance — {name}", "Mean decrease in impurity (total = 1)")
    return fig


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
PAGES = ["Overview", "Informasi Dataset", "Hasil Analisis", "Prediksi Pembatalan",
         "Insight & Rekomendasi"]
with st.sidebar:
    st.title("Hotelytics")
    st.caption("Analisis pembatalan reservasi hotel")
    page = st.radio("Menu", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption("Final Project Data Mining dan Visualisasi\n\nKNN · Decision Tree · Random Forest")


# =========================================================================== #
# A. OVERVIEW
# =========================================================================== #
def page_overview():
    st.title("Hotelytics")
    st.markdown("**Identifying Key Determinants of Hotel Booking Cancellation Using Tree-Based "
                "Models and K-Nearest Neighbors**")
    if HERO.exists():
        st.image(str(HERO))

    left, right = st.columns([3, 2])
    with left.container(key="box_latar"):
        st.subheader("Latar belakang")
        st.markdown(
            "Reservasi yang dibatalkan membuat kamar berisiko tidak terjual dan menyulitkan hotel "
            "merencanakan okupansi, harga, dan tenaga kerja. Bila reservasi berisiko batal dapat "
            "dikenali sejak awal, hotel bisa menindaklanjutinya sebelum tanggal kedatangan.")
    with right.container(key="box_tujuan"):
        st.subheader("Tujuan analisis")
        st.markdown(
            "1. Mengenali karakteristik reservasi yang dibatalkan.\n"
            "2. Membandingkan KNN, Decision Tree, dan Random Forest.\n"
            "3. Menentukan faktor utama yang berkaitan dengan pembatalan.\n"
            "4. Menerapkan model untuk memprediksi reservasi baru.")

    st.subheader("Ringkasan data")
    c = st.columns(4)
    c[0].metric("Total reservasi", num(len(d)))
    c[1].metric("Dibatalkan", num(N_CANCEL))
    c[2].metric("Tidak dibatalkan", num(len(d) - N_CANCEL))
    c[3].metric("Cancellation rate", pct(RATE))
    st.caption(f"Dihitung setelah preprocessing. Data mentah berisi {num(len(raw))} reservasi; "
               f"{num(len(raw) - len(d))} baris dikeluarkan.")

    lead, seg, req = ins["lead"], ins["segment"], ins["requests"]
    imp = importance_by_variable("Random Forest")
    m = results[BEST].metrics
    zero_req = req.loc[req["no_of_special_requests"] == 0, "cancel_rate"].iloc[0]
    with st.container(key="box_temuan"):
        st.subheader("Temuan utama")
        st.markdown(
            f"- **Lead time** paling berpengaruh. Tingkat batal {pct(lead['cancel_rate'].iloc[0])} untuk "
            f"pemesanan 0–7 hari dan {pct(lead['cancel_rate'].iloc[-1])} untuk lebih dari 180 hari.\n"
            f"- Segmen **{seg['market_segment_type'].iloc[0]}** memiliki tingkat batal tertinggi "
            f"({pct(seg['cancel_rate'].iloc[0])}).\n"
            f"- Reservasi **tanpa permintaan khusus** batal {pct(zero_req)}.\n"
            f"- Model terbaik **{BEST}**: F1-Score {num(m['F1-Score'], 3)}, recall {num(m['Recall'], 3)}, "
            f"precision {num(m['Precision'], 3)} pada data uji.\n"
            f"- Tiga variabel terpenting menurut Random Forest: {', '.join(f'`{v}`' for v in imp.index[:3])}.")


# =========================================================================== #
# B. INFORMASI DATASET
# =========================================================================== #
def page_dataset():
    st.title("Informasi Dataset")
    st.markdown(f"Sumber: [Hotel Reservations Classification Dataset — Kaggle]({KAGGLE_URL})")
    st.markdown("Setiap baris adalah satu reservasi hotel, berisi komposisi tamu, lama menginap, "
                "kamar, harga, kanal pemesanan, riwayat tamu, dan status akhirnya.")
    c = st.columns(4)
    c[0].metric("Observasi mentah", num(len(raw)))
    c[1].metric("Kolom", num(raw.shape[1]))
    c[2].metric("Variabel prediktor", num(len(FEATURES)))
    c[3].metric("Target", "booking_status")

    t1, t2, t3, t4 = st.tabs(["Variabel & statistik", "Kualitas data", "Preprocessing & fitur",
                              "Data bersih"])
    with t1:
        st.subheader("Penjelasan variabel dan tipe data")
        st.dataframe(pd.DataFrame({
            "Variabel": list(raw.columns),
            "Tipe data": [str(t) for t in raw.dtypes],
            "Peran": ["Identitas" if c == "Booking_ID" else "Target" if c == P.TARGET
                      else "Prediktor" for c in raw.columns],
            "Keterangan": [VARIABLES.get(c, "") for c in raw.columns]}), hide_index=True)
        st.subheader("Summary statistics — numerik (data mentah)")
        st.dataframe(raw[P.NUMERIC_RAW].describe().T.round(2))
        st.subheader("Summary statistics — kategorikal (data mentah)")
        st.dataframe(raw[P.CATEGORICAL + [P.TARGET]].describe().T.astype(str))

    with t2:
        c = st.columns(3)
        c[0].metric("Missing value", num(audit["missing_total"]))
        c[1].metric("Duplikat (tanpa Booking_ID)", num(audit["duplicate_full_rows"]))
        c[2].metric("Baris dengan fitur kembar", num(audit["duplicate_feature_rows"]))
        st.markdown(
            "Baris kembar **tidak dihapus**: Booking_ID-nya berbeda sehingga dianggap reservasi "
            "berbeda. Agar tidak muncul sekaligus di data latih dan uji, pembagian data memakai "
            "*group split* (baris dengan fitur identik selalu berada di sisi yang sama).")
        st.subheader("Penanganan data tidak valid")
        st.dataframe(pd.DataFrame({
            "Pemeriksaan": ["Tanggal kedatangan tidak valid", "Reservasi 0 malam", "Reservasi 0 tamu",
                            "Jumlah anak lebih dari 3", "Harga kamar 0", "Outlier harga (aturan IQR)"],
            "Jumlah baris": [audit["invalid_dates"], audit["zero_nights"], audit["zero_guests"],
                             audit["children_gt3"], audit["price_zero"], audit["price_outliers_iqr"]],
            "Tindakan": ["Dihapus", "Dihapus", "Dihapus", "Nilai dibatasi menjadi 3",
                         "Dipertahankan", "Dipertahankan"]}), hide_index=True)

    with t3:
        st.subheader("Tahapan preprocessing")
        st.dataframe(log_df, hide_index=True)
        st.subheader("Feature selection dan feature extraction")
        st.markdown(
            f"- **Seleksi:** `Booking_ID` dibuang karena hanya identitas. Seluruh {len(FEATURES)} "
            f"prediktor lainnya dipakai; penelitian ini **tidak** menerapkan seleksi fitur statistik.\n"
            f"- **Transformasi:** {len(CAT)} variabel kategorikal diubah dengan One-Hot Encoding. "
            f"{len(NUM)} variabel numerik distandarkan (StandardScaler) untuk KNN saja.\n"
            f"- **Ekstraksi:** fitur turunan (total malam, total tamu, dan lainnya) tersedia di "
            f"`pipeline.py` tetapi **tidak dipakai** pada model yang dilaporkan.\n"
            f"- Encoder dan scaler berada di dalam `Pipeline`, sehingga hanya dipelajari dari data latih.")
        st.subheader("Pembagian data")
        st.markdown(
            f"Group split sekitar 80:20 (random_state = {P.RANDOM_STATE}): "
            f"**{num(split_info['n_train'])}** data latih (batal {pct(split_info['cancel_rate_train'])}) "
            f"dan **{num(split_info['n_test'])}** data uji (batal {pct(split_info['cancel_rate_test'])}).")

    with t4:
        c = st.columns(4)
        c[0].metric("Baris setelah preprocessing", num(len(clean)))
        c[1].metric("Baris dikeluarkan", num(len(raw) - len(clean)))
        c[2].metric("Dibatalkan", num(N_CANCEL))
        c[3].metric("Cancellation rate", pct(RATE))
        st.dataframe(clean.drop(columns="target").head(50), hide_index=True)
        a, b = st.columns(2)
        a.download_button("Unduh data bersih (Excel)", excel_bytes(), "hotel_reservations_clean.xlsx")
        b.download_button("Unduh data bersih (CSV)",
                          clean.drop(columns="target").to_csv(index=False).encode(),
                          "hotel_reservations_clean.csv", "text/csv")


# =========================================================================== #
# C. HASIL ANALISIS
# =========================================================================== #
def eda():
    a, b = st.columns(2)
    with a:
        counts = [len(d) - N_CANCEL, N_CANCEL]
        fig, ax = new_fig(5, 3.6)
        ax.bar(["Tidak dibatalkan", "Dibatalkan"], counts, color=[BLUE, ORANGE], width=0.6)
        for i, v in enumerate(counts):
            ax.text(i, v, f"{num(v)} ({pct(v / len(d))})", ha="center", va="bottom", fontsize=8.5)
        ax.set_ylim(0, max(counts) * 1.12)
        labels(ax, "Distribusi status reservasi", "Status", "Jumlah reservasi")
        show(fig)
        note(f"Sekitar {pct(RATE)} reservasi dibatalkan. Kelas tidak seimbang, sehingga precision, "
             f"recall, dan F1 dilaporkan bersama accuracy.")
    with b:
        fig, ax = new_fig(5, 3.6)
        bins = np.arange(0, d["lead_time"].max() + 15, 15)
        for status, color in [("Not_Canceled", BLUE), ("Canceled", ORANGE)]:
            ax.hist(d.loc[d[P.TARGET] == status, "lead_time"], bins=bins, color=color, alpha=0.6,
                    label=STATUS_LABEL[status])
        ax.legend(frameon=False, fontsize=8)
        labels(ax, "Sebaran lead time", "Lead time (hari)", "Jumlah reservasi")
        show(fig)
        med = d.groupby(P.TARGET)["lead_time"].median()
        note(f"Median lead time reservasi yang dibatalkan {num(med['Canceled'])} hari, "
             f"yang tidak dibatalkan {num(med['Not_Canceled'])} hari.")

    lead = ins["lead"]
    show(rate_bar(lead["lead_time"].astype(str), lead["cancel_rate"], lead["n"],
                  "Cancellation rate menurut lead time", "Cancellation rate", RATE))
    note(f"Tingkat batal naik dari {pct(lead['cancel_rate'].iloc[0])} (0–7 hari) menjadi "
         f"{pct(lead['cancel_rate'].iloc[-1])} (lebih dari 180 hari). Semakin jauh pemesanan, "
         f"semakin sering reservasi dibatalkan.")

    seg = ins["segment"]
    show(rate_bar(seg["market_segment_type"], seg["cancel_rate"], seg["n"],
                  "Cancellation rate menurut market segment", "Cancellation rate", RATE))
    online = seg.set_index("market_segment_type")
    note(f"{seg['market_segment_type'].iloc[0]} tertinggi ({pct(seg['cancel_rate'].iloc[0])}) dan "
         f"menyumbang {pct(online.loc['Online', 'n'] / len(d))} reservasi lewat kanal Online. "
         f"Segmen dengan n kecil (misalnya Aviation) perlu dibaca hati-hati.")

    st.subheader("Harga kamar dan pembatalan")
    a, b = st.columns(2)
    price = ins["price"]
    with a:
        show(rate_bar(price["price_band"].astype(str), price["cancel_rate"], price["n"],
                      "Cancellation rate per kuartil harga", "Cancellation rate", RATE))
    with b:
        fig, ax = new_fig(5, 3.1)
        groups = [d.loc[d[P.TARGET] == s, "avg_price_per_room"] for s in ("Not_Canceled", "Canceled")]
        box = ax.boxplot(groups, tick_labels=["Tidak dibatalkan", "Dibatalkan"], patch_artist=True,
                         showfliers=False, widths=0.5, medianprops=dict(color=INK))
        for patch, color in zip(box["boxes"], [BLUE, ORANGE]):
            patch.set(facecolor=color, alpha=0.6, edgecolor=color)
        labels(ax, "Sebaran harga (tanpa titik outlier)", "Status", "Harga rata-rata per malam")
        show(fig)
    med = d.groupby(P.TARGET)["avg_price_per_room"].median()
    note(f"Median harga reservasi batal {num(med['Canceled'])}, tidak batal "
         f"{num(med['Not_Canceled'])}. Hubungannya tidak lurus: kuartil Q3 "
         f"({pct(price['cancel_rate'].iloc[2])}) lebih tinggi daripada kuartil termahal "
         f"({pct(price['cancel_rate'].iloc[3])}).")

    st.subheader("Karakteristik reservasi dibatalkan dan tidak dibatalkan")
    cols = ["lead_time", "avg_price_per_room", "no_of_special_requests", "no_of_week_nights",
            "no_of_weekend_nights", "no_of_adults", "repeated_guest", "required_car_parking_space"]
    profile = d.groupby(P.TARGET)[cols].mean().T.rename(columns=STATUS_LABEL)
    profile.index.name = "Rata-rata"
    st.dataframe(profile.round(3))
    note("Reservasi yang dibatalkan rata-rata dipesan jauh lebih awal, sedikit lebih mahal, lebih "
         "jarang memiliki permintaan khusus, dan hampir tidak pernah berasal dari tamu berulang.")

    st.subheader("Variabel penting lainnya")
    options = {"Jumlah permintaan khusus": "no_of_special_requests", "Bulan kedatangan": "arrival_month",
               "Tahun kedatangan": "arrival_year", "Tamu berulang": "repeated_guest",
               "Butuh parkir": "required_car_parking_space", "Tipe kamar": "room_type_reserved",
               "Paket makan": "type_of_meal_plan"}
    choice = st.selectbox("Pilih variabel", list(options))
    col = options[choice]
    g = P.cancel_rate_by(d, col)
    names = g[col].astype(str)
    if col == "arrival_month":
        names = [MONTHS[int(m) - 1] for m in g[col]]
    elif col in ("repeated_guest", "required_car_parking_space"):
        names = ["Ya" if v else "Tidak" for v in g[col]]
    show(rate_bar(names, g["cancel_rate"], g["n"], f"Cancellation rate menurut {choice.lower()}",
                  "Cancellation rate", RATE))
    reliable = g[g["n"] >= 30]
    hi, lo = reliable["cancel_rate"].idxmax(), reliable["cancel_rate"].idxmin()
    label_of = dict(zip(g.index, names))
    note(f"Di antara kategori dengan minimal 30 reservasi, tertinggi **{label_of[hi]}** "
         f"({pct(g.loc[hi, 'cancel_rate'])}) dan terendah **{label_of[lo]}** "
         f"({pct(g.loc[lo, 'cancel_rate'])}).")

    st.subheader("Korelasi dengan pembatalan")
    corr = d[P.NUMERIC_RAW + ["target"]].corr(method="spearman")["target"].drop("target")
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
    fig, ax = new_fig(7, 4.8)
    y = np.arange(len(corr))
    ax.barh(y, corr.values, color=[ORANGE if v > 0 else BLUE for v in corr.values], height=0.65)
    ax.set_yticks(y, corr.index)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, linewidth=0.8)
    labels(ax, "Korelasi Spearman terhadap target",
           "Koefisien (oranye = searah dengan pembatalan, biru = berlawanan)")
    show(fig)
    note("Korelasi terkuat: " + ", ".join(f"`{k}` ({num(v, 2)})" for k, v in corr.head(3).items())
         + ". Korelasi menunjukkan hubungan, bukan sebab-akibat.")


def modeling():
    st.subheader("Algoritma dan alasan pemilihan")
    st.dataframe(pd.DataFrame({
        "Algoritma": P.MODEL_NAMES,
        "Cara kerja": ["Memutuskan berdasarkan k reservasi latih yang paling mirip",
                       "Memecah data dengan aturan bercabang",
                       "Menggabungkan banyak pohon keputusan dari sampel acak"],
        "Alasan dipilih": ["Pembanding berbasis jarak yang sederhana",
                           "Aturannya mudah dibaca dan menangkap hubungan non-linear",
                           "Umumnya lebih stabil daripada satu pohon"]}), hide_index=True)

    tuning = load_json("tuning_report.json")
    params = load_json("best_params.json", P.DEFAULT_PARAMS)
    st.subheader("Parameter model")
    st.dataframe(pd.DataFrame([{
        "Model": n,
        "Parameter": ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in params[n].items()),
        "F1 validasi silang": num(tuning["results"][n]["best_cv_f1"], 4) if tuning else "-"}
        for n in P.MODEL_NAMES]), hide_index=True)
    st.caption("Dipilih dengan GridSearchCV 3-fold (GroupKFold) pada data latih, skor F1 (train.py).")

    st.subheader("Perbandingan hasil pada data uji")
    cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    table = metrics[["Model"] + cols].copy()
    for c in cols:
        table[c] = table[c].map(lambda v: num(v, 4))
    st.dataframe(table, hide_index=True)
    st.caption(f"Kelas positif = Canceled, threshold 0,5, data uji {num(split_info['n_test'])} baris.")

    a, b = st.columns(2)
    with a:
        fig, ax = new_fig(6, 3.8)
        x = np.arange(4)
        for i, name in enumerate(P.MODEL_NAMES):
            vals = [results[name].metrics[c] for c in cols[:4]]
            ax.bar(x + (i - 1) * 0.27, vals, width=0.25, color=MODEL_COLORS[name], label=name)
        ax.set_xticks(x, cols[:4])
        ax.set_ylim(0, 1.18)
        ax.legend(frameon=False, fontsize=8, ncols=3, loc="upper left")
        labels(ax, "Perbandingan metrik", "Metrik", "Skor")
        show(fig)
    with b:
        fig, ax = new_fig(6, 3.8)
        for name, r in results.items():
            ax.plot(*r.roc, color=MODEL_COLORS[name], linewidth=1.8,
                    label=f"{name} (AUC {num(r.metrics['ROC-AUC'], 3)})")
        ax.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        labels(ax, "Kurva ROC", "False Positive Rate", "True Positive Rate")
        show(fig)

    st.subheader("Confusion matrix")
    short = ["Tidak batal", "Batal"]
    for column, name in zip(st.columns(3), P.MODEL_NAMES):
        cm = results[name].cm
        share = cm / cm.sum(axis=1, keepdims=True)
        fig, ax = new_fig(3.6, 3.2)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{num(cm[i, j])}\n({pct(share[i, j])})", ha="center", va="center",
                        fontsize=9, color="white" if share[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1], short)
        ax.set_yticks([0, 1], short)
        labels(ax, name, "Prediksi", "Aktual")
        with column:
            show(fig)

    st.subheader("Classification report")
    for tab, name in zip(st.tabs(P.MODEL_NAMES), P.MODEL_NAMES):
        r = results[name]
        report = classification_report(r.extra["y_test"], (r.extra["prob"] >= 0.5).astype(int),
                                       target_names=["Not_Canceled", "Canceled"], output_dict=True)
        rows = [{"Kelas": k, "Precision": num(v["precision"], 4), "Recall": num(v["recall"], 4),
                 "F1-Score": num(v["f1-score"], 4), "Support": num(v["support"])}
                for k, v in report.items() if isinstance(v, dict)]
        tab.dataframe(pd.DataFrame(rows), hide_index=True)

    st.subheader("Feature importance")
    st.markdown("KNN tidak menghasilkan feature importance. Untuk model pohon dipakai *mean decrease "
                "in impurity*; ukuran ini cenderung menguntungkan variabel dengan banyak nilai unik.")
    a, b = st.columns(2)
    with a:
        show(importance_chart("Random Forest"))
    with b:
        show(importance_chart("Decision Tree"))
    with st.expander("Aturan Decision Tree (3 tingkat teratas)"):
        tree = results["Decision Tree"].model
        names = [f.split("__", 1)[1] for f in tree.named_steps["prep"].get_feature_names_out()]
        st.code(export_text(tree.named_steps["clf"], feature_names=names, max_depth=3, decimals=1),
                language="text")

    st.subheader("Ketahanan hasil: cara membagi data")
    rows = []
    for split, title in [("group", "Group (utama)"), ("random", "Random stratified"),
                         ("temporal", "Temporal")]:
        res = train(split)[0]
        rows.append({"Split": title, **{n: num(res[n].metrics["F1-Score"], 4) for n in P.MODEL_NAMES}})
    st.caption("F1-Score kelas Canceled")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    note("Random split memberi skor lebih tinggi karena baris kembar dapat berada di data latih dan "
         "uji sekaligus. Temporal split (melatih data lama, menguji data baru) memberi skor lebih "
         "rendah, sehingga kinerja pada periode mendatang perlu dipantau.")

    st.subheader("Interpretasi model terbaik")
    best = results[BEST]
    tn, fp, fn, tp = best.cm.ravel()
    gap = best.metrics["Train Accuracy"] - best.metrics["Accuracy"]
    st.success(
        f"**{BEST}** memiliki F1-Score tertinggi ({num(best.metrics['F1-Score'], 3)}). Dari "
        f"{num(tp + fn)} pembatalan pada data uji, {num(tp)} terdeteksi ({pct(tp / (tp + fn))}) dan "
        f"{num(fn)} lolos. Dari {num(tp + fp)} reservasi yang ditandai berisiko, "
        f"{pct(tp / (tp + fp))} benar dibatalkan.")
    st.markdown(f"Akurasi latih {pct(best.metrics['Train Accuracy'])} dan akurasi uji "
                f"{pct(best.metrics['Accuracy'])} (selisih {num(gap * 100, 1)} poin persentase), "
                f"yang menunjukkan sebagian overfitting.")


def page_analysis():
    st.title("Hasil Analisis")
    t1, t2 = st.tabs(["Exploratory Data Analysis", "Modeling & Evaluation"])
    with t1:
        eda()
    with t2:
        modeling()


# =========================================================================== #
# D. PREDIKSI
# =========================================================================== #
def page_predict():
    st.title("Prediksi Pembatalan")
    st.markdown("Isi karakteristik reservasi. Data diproses dengan pipeline yang sama seperti saat "
                "pelatihan.")
    first, last = d["arrival_dt"].min().date(), d["arrival_dt"].max().date()
    meals, rooms, segments = (sorted(d[c].unique()) for c in
                              ("type_of_meal_plan", "room_type_reserved", "market_segment_type"))

    def limit(col):
        return int(d[col].max())

    with st.form("prediction"):
        st.subheader("Jadwal dan durasi")
        c = st.columns(4)
        arrival = c[0].date_input("Tanggal kedatangan", date(2018, 7, 15), min_value=first, max_value=last)
        lead = c[1].number_input("Lead time (hari)", 0, limit("lead_time"), 60)
        weekend = c[2].number_input("Malam akhir pekan", 0, limit("no_of_weekend_nights"), 1)
        week = c[3].number_input("Malam hari kerja", 0, limit("no_of_week_nights"), 2)
        st.subheader("Tamu")
        c = st.columns(4)
        adults = c[0].number_input("Dewasa", 0, limit("no_of_adults"), 2)
        children = c[1].number_input("Anak", 0, limit("no_of_children"), 0)
        repeated = c[2].selectbox("Tamu berulang", ["Tidak", "Ya"])
        requests = c[3].number_input("Permintaan khusus", 0, limit("no_of_special_requests"), 0)
        st.subheader("Kamar dan layanan")
        c = st.columns(4)
        room = c[0].selectbox("Tipe kamar", rooms)
        meal = c[1].selectbox("Paket makan", meals)
        price = c[2].number_input("Harga rata-rata per malam", 0.0,
                                  float(d["avg_price_per_room"].max()), 100.0, step=1.0)
        parking = c[3].selectbox("Butuh parkir", ["Tidak", "Ya"])
        st.subheader("Pemesanan dan riwayat")
        c = st.columns(4)
        segment = c[0].selectbox("Segmen pasar", segments, index=segments.index("Online"))
        prev_cancel = c[1].number_input("Pembatalan sebelumnya", 0,
                                        limit("no_of_previous_cancellations"), 0)
        prev_ok = c[2].number_input("Reservasi tidak batal sebelumnya", 0,
                                    limit("no_of_previous_bookings_not_canceled"), 0)
        model_name = c[3].selectbox("Model", P.MODEL_NAMES, index=P.MODEL_NAMES.index(BEST))
        submitted = st.form_submit_button("Prediksi", type="primary")

    if not submitted:
        return
    if weekend + week == 0:
        st.error("Total malam menginap harus lebih dari 0.")
        return
    if adults + children == 0:
        st.error("Jumlah tamu harus lebih dari 0.")
        return

    row = pd.DataFrame([{
        "no_of_adults": adults, "no_of_children": children, "no_of_weekend_nights": weekend,
        "no_of_week_nights": week, "type_of_meal_plan": meal,
        "required_car_parking_space": int(parking == "Ya"), "room_type_reserved": room,
        "lead_time": lead, "arrival_year": arrival.year, "arrival_month": arrival.month,
        "arrival_date": arrival.day, "market_segment_type": segment,
        "repeated_guest": int(repeated == "Ya"), "no_of_previous_cancellations": prev_cancel,
        "no_of_previous_bookings_not_canceled": prev_ok, "avg_price_per_room": price,
        "no_of_special_requests": requests}])
    probs = {n: float(results[n].model.predict_proba(row[FEATURES])[0, 1]) for n in P.MODEL_NAMES}
    p = probs[model_name]

    st.divider()
    a, b = st.columns(2)
    a.metric("Prediksi status", "Dibatalkan" if p >= 0.5 else "Tidak dibatalkan")
    b.metric(f"Probabilitas batal ({model_name})", pct(p))
    st.progress(min(max(p, 0.0), 1.0))

    lead_group = P.LEAD_LABELS[int(np.searchsorted(P.LEAD_BINS[1:], lead))]
    lead_rate = ins["lead"].set_index("lead_time").loc[lead_group, "cancel_rate"]
    seg_rate = ins["segment"].set_index("market_segment_type").loc[segment, "cancel_rate"]
    text = (f"Model memperkirakan peluang batal {pct(p)}, "
            f"{'di atas' if p > RATE else 'di bawah'} rata-rata data ({pct(RATE)}). "
            f"Secara historis, reservasi dengan lead time {lead_group} batal {pct(lead_rate)} dan "
            f"segmen {segment} batal {pct(seg_rate)}.")
    (st.warning if p >= 0.5 else st.info)(text)
    st.dataframe(pd.DataFrame({"Model": list(probs),
                               "Probabilitas batal": [pct(v) for v in probs.values()],
                               "Prediksi": ["Dibatalkan" if v >= 0.5 else "Tidak dibatalkan"
                                            for v in probs.values()]}), hide_index=True)
    st.caption("Prediksi adalah perkiraan statistik, bukan kepastian. Model hanya mempelajari "
               f"kedatangan {first:%b %Y} – {last:%b %Y}. Jumlah permintaan khusus bisa berubah "
               "setelah pemesanan, jadi isikan yang sudah diketahui.")


# =========================================================================== #
# E. INSIGHT & REKOMENDASI
# =========================================================================== #
def page_insight():
    st.title("Insight & Rekomendasi")
    lead, seg, req = ins["lead"], ins["segment"], ins["requests"]
    rep = ins["repeated"].set_index("repeated_guest")["cancel_rate"]
    park = ins["parking"].set_index("required_car_parking_space")["cancel_rate"]
    req0 = req.loc[req["no_of_special_requests"] == 0, "cancel_rate"].iloc[0]
    some = req[req["no_of_special_requests"] >= 1]
    req1 = float((some["cancel_rate"] * some["n"]).sum() / some["n"].sum())
    month = ins["month"].sort_values("cancel_rate", ascending=False)
    segs = seg.set_index("market_segment_type")
    imp = importance_by_variable("Random Forest")

    st.subheader("Faktor utama")
    a, b = st.columns(2)
    with a:
        show(importance_chart("Random Forest", top=6))
    with b:
        st.markdown(
            f"- `{imp.index[0]}` berkontribusi paling besar ({num(imp.iloc[0], 3)}).\n"
            f"- Disusul `{imp.index[1]}` ({num(imp.iloc[1], 3)}) dan `{imp.index[2]}` "
            f"({num(imp.iloc[2], 3)}).\n"
            f"- Importance menunjukkan seberapa sering variabel membantu model memisahkan kelas. "
            f"Ukuran ini tidak menunjukkan arah pengaruh maupun sebab-akibat; arahnya dibaca dari EDA.")

    st.subheader("Temuan penting dari EDA")
    st.markdown(
        f"- Lead time lebih dari 180 hari: batal {pct(lead['cancel_rate'].iloc[-1])}; 0–7 hari: "
        f"{pct(lead['cancel_rate'].iloc[0])}.\n"
        f"- Online {pct(segs.loc['Online', 'cancel_rate'])}, Offline "
        f"{pct(segs.loc['Offline', 'cancel_rate'])}, Corporate "
        f"{pct(segs.loc['Corporate', 'cancel_rate'])}.\n"
        f"- Tanpa permintaan khusus {pct(req0)}, minimal satu permintaan {pct(req1)}.\n"
        f"- Tamu berulang {pct(rep[1])}, tamu baru {pct(rep[0])}.\n"
        f"- Butuh parkir {pct(park[1])}, tidak {pct(park[0])}.")

    st.subheader("Hasil evaluasi model")
    m = results[BEST].metrics
    st.markdown(
        f"**{BEST}** terbaik dengan accuracy {pct(m['Accuracy'])}, precision {pct(m['Precision'])}, "
        f"recall {pct(m['Recall'])}, F1-Score {num(m['F1-Score'], 3)}. Artinya sekitar "
        f"{pct(1 - m['Recall'], 0)} pembatalan masih tidak terdeteksi, sehingga skor model dipakai "
        f"sebagai alat bantu prioritas, bukan keputusan otomatis.")

    st.subheader("Implikasi")
    c = st.columns(3)
    c[0].metric("Reservasi dibatalkan", num(N_CANCEL))
    c[1].metric("Malam-kamar dibatalkan", num(ins["lost_room_nights"]))
    c[2].metric("Nilai reservasi dibatalkan", num(ins["lost_revenue_est"]))
    st.caption("Nilai = harga rata-rata × jumlah malam. Bukan kerugian bersih, karena kamar bisa "
               "terjual kembali; mata uang tidak disebutkan pada dataset.")

    st.subheader("Rekomendasi")
    top = ", ".join(MONTHS[int(v) - 1] for v in month["arrival_month"].head(3))
    st.dataframe(pd.DataFrame([
        ["Konfirmasi ulang dan uang muka bertahap untuk pemesanan jauh hari",
         f"Lead time >180 hari batal {pct(lead['cancel_rate'].iloc[-1])}",
         "Bisa menurunkan minat memesan; uji pada sebagian reservasi dulu"],
        ["Tinjau syarat pembatalan gratis pada kanal Online",
         f"Online batal {pct(segs.loc['Online', 'cancel_rate'])} dan mencakup "
         f"{pct(segs.loc['Online', 'n'] / len(d))} reservasi",
         "Aturan kanal pihak ketiga perlu diperiksa"],
        ["Ajak tamu mengisi preferensi sebelum kedatangan",
         f"Tanpa permintaan khusus batal {pct(req0)} dibanding {pct(req1)}",
         "Hanya asosiasi; belum tentu permintaan yang mencegah batal"],
        ["Pertahankan tamu berulang lewat program loyalitas",
         f"Tamu berulang batal {pct(rep[1])} dibanding {pct(rep[0])}",
         "Jumlah tamu berulang relatif kecil"],
        ["Siapkan rencana penjualan ulang kamar pada bulan dengan tingkat batal tinggi",
         f"Tertinggi: {top}",
         "Data hanya Jul 2017 – Des 2018; pola musiman belum teruji"],
        [f"Gunakan skor {BEST} untuk memprioritaskan tindak lanjut",
         f"Precision {pct(m['Precision'])}, recall {pct(m['Recall'])}",
         "Pantau ulang kinerja pada data baru"],
    ], columns=["Rekomendasi", "Dasar dari data", "Catatan"]), hide_index=True)
    st.caption("Rekomendasi adalah usulan berdasarkan asosiasi pada data; dampaknya belum diuji.")

    with st.expander("Eksplorasi threshold (tambahan, tidak mengubah hasil evaluasi utama)"):
        st.markdown("Threshold rendah menangkap lebih banyak pembatalan, tetapi lebih banyak salah "
                    "tandai. Angka dihitung pada data uji, jadi hanya gambaran dan bukan pemilihan "
                    "threshold.")
        thr = st.slider("Threshold", 0.1, 0.9, 0.5, 0.05)
        y, pred = results[BEST].extra["y_test"], results[BEST].extra["prob"] >= thr
        c = st.columns(3)
        c[0].metric("Precision", num(precision_score(y, pred, zero_division=0), 3))
        c[1].metric("Recall", num(recall_score(y, pred), 3))
        c[2].metric("F1-Score", num(f1_score(y, pred), 3))


{PAGES[0]: page_overview, PAGES[1]: page_dataset, PAGES[2]: page_analysis,
 PAGES[3]: page_predict, PAGES[4]: page_insight}[page]()
