import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.inspection import permutation_importance
from pathlib import Path

# -------------------- Page setup & theme --------------------
st.set_page_config(
    page_title="Hotelytics | Reservation Analytics",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
:root {
  --ink: #29233b;
  --muted: #777184;
  --purple: #7962a8;
  --purple-soft: #eee9f6;
  --line: #e6e1ed;
}
html, body, [class*="css"] {
  font-family: "Arial", "Helvetica Neue", sans-serif;
  color: var(--ink);
}
.stApp { background: #f7f6f9; }
[data-testid="stSidebar"] {
  background: #f0edf5;
  border-right: 1px solid #e3deea;
}
[data-testid="stSidebar"] * { color: #302a3d; }
.block-container {
  padding-top: 1.6rem;
  padding-bottom: 2rem;
  max-width: 1450px;
}
h1, h2, h3 { color: #29233b !important; letter-spacing: -0.02em; }
h1 { font-size: 2rem !important; font-weight: 650 !important; }
h2 { font-size: 1.35rem !important; font-weight: 650 !important; }
h3 { font-size: 1.08rem !important; font-weight: 650 !important; }
[data-testid="stMetric"] {
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 13px 15px;
  box-shadow: none;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: .82rem; }
[data-testid="stMetricValue"] { color: var(--ink) !important; font-weight: 650; }
[data-testid="stMetricDelta"] { font-size: .78rem; }
.stButton button, .stDownloadButton button {
  background: #7962a8;
  color: #fff;
  border: 1px solid #7962a8;
  border-radius: 7px;
}
.stButton button:hover, .stDownloadButton button:hover {
  background: #66518f;
  color: #fff;
  border-color: #66518f;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
  color: #66518f;
  border-bottom-color: #7962a8;
}
[data-testid="stDataFrame"] {
  border: 1px solid var(--line);
  border-radius: 8px;
}
hr { border-color: var(--line); }
</style>
""", unsafe_allow_html=True)

PURPLE = ["#7962a8", "#b7a8cf", "#d9d2e5", "#6d9b87", "#c69a62", "#93899f"]

def money(x):
    return f"${x:,.2f}"

@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        uploaded_file.seek(0)
        header = uploaded_file.readline().decode("utf-8-sig", errors="replace")
        uploaded_file.seek(0)
        delimiter = ";" if header.count(";") > header.count(",") else ","
        data = pd.read_csv(uploaded_file, sep=delimiter, encoding="utf-8-sig")
    else:
        candidates = [Path("Hotel Reservations.csv"), Path("data/Hotel Reservations.csv")]
        file_path = next((p for p in candidates if p.exists()), None)
        if file_path is None:
            return None
        with file_path.open("r", encoding="utf-8-sig") as f:
            header = f.readline()
        delimiter = ";" if header.count(";") > header.count(",") else ","
        data = pd.read_csv(file_path, sep=delimiter, encoding="utf-8-sig")
    data.columns = [c.strip() for c in data.columns]
    return data

@st.cache_resource
def train_models(data):
    target = "booking_status"
    X = data.drop(columns=[target, "Booking_ID"], errors="ignore").copy()
    y = data[target].astype(str).str.strip()
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = X.select_dtypes(include=np.number).columns.tolist()

    numeric_pipe_knn = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor_knn = ColumnTransformer([
        ("num", numeric_pipe_knn, numeric),
        ("cat", categorical_pipe, categorical)
    ])
    numeric_pipe_tree = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    preprocessor_tree = ColumnTransformer([
        ("num", numeric_pipe_tree, numeric),
        ("cat", categorical_pipe, categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "KNN": Pipeline([
            ("prep", preprocessor_knn),
            ("model", KNeighborsClassifier(n_neighbors=7, weights="distance"))
        ]),
        "Decision Tree": Pipeline([
            ("prep", preprocessor_tree),
            ("model", DecisionTreeClassifier(
                max_depth=12, min_samples_leaf=8, class_weight="balanced",
                random_state=42
            ))
        ]),
        "Random Forest": Pipeline([
            ("prep", preprocessor_tree),
            ("model", RandomForestClassifier(
                n_estimators=250, max_depth=16, min_samples_leaf=4,
                class_weight="balanced_subsample", n_jobs=-1, random_state=42
            ))
        ])
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        try:
            proba = model.predict_proba(X_test)[:, list(model.classes_).index("Canceled")]
            auc = roc_auc_score((y_test == "Canceled").astype(int), proba)
        except Exception:
            auc = np.nan
        results[name] = {
            "model": model,
            "prediction": pred,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, pos_label="Canceled", zero_division=0),
            "recall": recall_score(y_test, pred, pos_label="Canceled", zero_division=0),
            "f1": f1_score(y_test, pred, pos_label="Canceled", zero_division=0),
            "auc": auc,
            "matrix": confusion_matrix(y_test, pred, labels=["Not_Canceled", "Canceled"]),
            "report": classification_report(y_test, pred, zero_division=0, output_dict=True)
        }
    return X, y, X_train, X_test, y_train, y_test, results, numeric, categorical

# -------------------- Sidebar --------------------
with st.sidebar:
    st.markdown("## Hotelytics")
    st.caption("Hotel reservation analysis")
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Data & Preprocessing", "EDA", "Modeling", "Prediction"],
        label_visibility="visible"
    )
    st.divider()
    st.markdown("**Final Project**")
    st.caption("Hotel Reservation Cancellation")
    st.caption("KNN · Decision Tree · Random Forest")
    uploaded = st.file_uploader("Upload dataset CSV", type=["csv"], help="Upload Hotel Reservations.csv jika file belum tersedia di folder aplikasi.")

data = load_data(uploaded)

if data is None:
    st.markdown("# Hotelytics")
    st.warning("Dataset belum ditemukan. Letakkan **Hotel Reservations.csv** satu folder dengan app.py, atau unggah melalui panel kiri.")
    st.stop()

required = {"booking_status"}
if not required.issubset(data.columns):
    st.error("Kolom target booking_status tidak ditemukan. Periksa file dataset.")
    st.stop()

if "Booking_ID" in data.columns:
    data = data.drop_duplicates(subset=["Booking_ID"])
else:
    data = data.drop_duplicates()

if data["booking_status"].isna().any():
    data = data.dropna(subset=["booking_status"])

# -------------------- Header --------------------
st.caption("FINAL PROJECT  /  HOTEL RESERVATION CANCELLATION")
st.title("Hotel Reservation Dashboard")
st.write("Analisis data reservasi dan perbandingan model untuk mengidentifikasi potensi pembatalan.")

n = len(data)
canceled = int((data["booking_status"].astype(str).str.strip() == "Canceled").sum())
not_canceled = int((data["booking_status"].astype(str).str.strip() == "Not_Canceled").sum())
cancel_rate = canceled / n if n else 0

if page == "Overview":
    st.markdown("### Ringkasan data")
    a,b,c,d = st.columns(4)
    a.metric("Total Reservasi", f"{n:,}")
    b.metric("Reservasi Dibatalkan", f"{canceled:,}")
    c.metric("Tidak Dibatalkan", f"{not_canceled:,}")
    d.metric("Tingkat Pembatalan", f"{cancel_rate:.1%}")
    st.caption("Ringkasan dihitung langsung dari dataset yang dimuat.")
    st.divider()
    left, right = st.columns([1.55,1])
    with left:
        st.subheader("Jumlah reservasi per bulan kedatangan")
        if "arrival_month" in data.columns:
            month_order = ["January","February","March","April","May","June","July","August","September","October","November","December"]
            month_map = {i+1:m for i,m in enumerate(month_order)}
            temp = data.copy()
            temp["Bulan"] = temp["arrival_month"].map(month_map).fillna(temp["arrival_month"].astype(str))
            order = [month_map[i] for i in range(1,13) if (temp["Bulan"] == month_map[i]).any()]
            trend = temp.groupby(["Bulan","booking_status"]).size().reset_index(name="Jumlah")
            fig = px.line(trend, x="Bulan", y="Jumlah", color="booking_status", markers=True,
                          category_orders={"Bulan":order}, color_discrete_sequence=[PURPLE[0],PURPLE[3]])
            fig.update_layout(height=340, margin=dict(l=10,r=10,t=20,b=10), plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Kolom arrival_month tidak tersedia.")
    with right:
        st.subheader("Status reservasi")
        status = pd.DataFrame({"Status":["Dibatalkan","Tidak Dibatalkan"],"Jumlah":[canceled,not_canceled]})
        fig = px.pie(status, names="Status", values="Jumlah", hole=.66,
                     color="Status", color_discrete_map={"Dibatalkan":PURPLE[0],"Tidak Dibatalkan":PURPLE[2]})
        fig.update_traces(textposition="inside", textinfo="percent", sort=False)
        fig.update_layout(height=340, margin=dict(l=5,r=5,t=20,b=5), paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    st.divider()
    l,r = st.columns(2)
    with l:
        st.subheader("Status berdasarkan Segmen Pasar")
        if "market_segment_type" in data.columns:
            seg = data.groupby(["market_segment_type","booking_status"]).size().reset_index(name="Jumlah")
            fig = px.bar(seg, x="market_segment_type", y="Jumlah", color="booking_status", barmode="group",
                         color_discrete_sequence=[PURPLE[0],PURPLE[3]], labels={"market_segment_type":"Segmen Pasar"})
            fig.update_layout(height=320, margin=dict(l=5,r=5,t=15,b=5), plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
            st.plotly_chart(fig, use_container_width=True)
    with r:
        st.subheader("Distribusi Lead Time")
        if "lead_time" in data.columns:
            fig = px.histogram(data, x="lead_time", color="booking_status", nbins=35, barmode="overlay",
                               opacity=.72, color_discrete_sequence=[PURPLE[0],PURPLE[3]],
                               labels={"lead_time":"Lead time (hari)"})
            fig.update_layout(height=320, margin=dict(l=5,r=5,t=15,b=5), plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
            st.plotly_chart(fig, use_container_width=True)

elif page == "Data & Preprocessing":
    st.subheader("Data Overview")
    a,b,c = st.columns(3)
    a.metric("Jumlah Baris", f"{len(data):,}")
    b.metric("Jumlah Kolom", f"{data.shape[1]}")
    c.metric("Missing Values", f"{int(data.isna().sum().sum()):,}")
    st.markdown("#### Pratinjau Dataset")
    st.dataframe(data.head(30), use_container_width=True, height=420)
    st.markdown("#### Informasi Tipe Data")
    info = pd.DataFrame({"Kolom":data.columns, "Tipe Data":[str(x) for x in data.dtypes],
                         "Missing":[int(data[col].isna().sum()) for col in data.columns],
                         "Unique":[int(data[col].nunique(dropna=True)) for col in data.columns]})
    st.dataframe(info, use_container_width=True, hide_index=True)
    st.markdown("#### Tahapan Preprocessing")
    st.markdown("""
    1. Menghapus data duplikat berdasarkan `Booking_ID` (jika kolom tersedia).
    2. Menghapus baris yang tidak memiliki label target `booking_status`.
    3. Mengeluarkan `Booking_ID` dari fitur karena merupakan identifier.
    4. Mengisi nilai numerik dengan median dan kategorikal dengan modus melalui pipeline.
    5. Melakukan One-Hot Encoding pada fitur kategorikal.
    6. Melakukan standardisasi fitur numerik untuk KNN; model berbasis pohon menggunakan nilai numerik tanpa standardisasi.
    7. Membagi data menjadi data latih 80% dan data uji 20% dengan stratifikasi target.
    """)
    st.info("Preprocessing dijalankan di dalam pipeline setelah train-test split untuk mencegah data leakage.")

elif page == "EDA":
    st.subheader("Exploratory Data Analysis")
    numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [x for x in data.select_dtypes(exclude=np.number).columns if x not in ["Booking_ID","booking_status"]]
    tab1,tab2,tab3 = st.tabs(["Numerik","Kategorikal","Hubungan dengan Target"])
    with tab1:
        if numeric_cols:
            col = st.selectbox("Pilih variabel numerik", numeric_cols)
            fig = px.histogram(data, x=col, color="booking_status" if "booking_status" in data else None,
                               marginal="box", nbins=35, color_discrete_sequence=[PURPLE[0],PURPLE[3]])
            fig.update_layout(height=420, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(data[numeric_cols].describe().T, use_container_width=True)
    with tab2:
        if cat_cols:
            col = st.selectbox("Pilih variabel kategorikal", cat_cols)
            counts = data[col].astype(str).value_counts().head(15).reset_index()
            counts.columns = [col,"Jumlah"]
            fig = px.bar(counts, x=col, y="Jumlah", color_discrete_sequence=[PURPLE[0]])
            fig.update_layout(height=400, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Tidak ada variabel kategorikal untuk ditampilkan.")
    with tab3:
        if numeric_cols:
            col = st.selectbox("Pilih variabel untuk dibandingkan", numeric_cols, key="target_compare")
            fig = px.box(data, x="booking_status", y=col, color="booking_status",
                         color_discrete_sequence=[PURPLE[0],PURPLE[3]], points=False)
            fig.update_layout(height=400, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

elif page == "Modeling":
    st.subheader("Evaluasi model klasifikasi")
    with st.spinner("Melatih KNN, Decision Tree, dan Random Forest..."):
        X, y, X_train, X_test, y_train, y_test, results, numeric, categorical = train_models(data)
    metrics = pd.DataFrame([
        {"Model":name, "Accuracy":v["accuracy"], "Precision":v["precision"],
         "Recall":v["recall"], "F1-Score":v["f1"], "ROC-AUC":v["auc"]}
        for name,v in results.items()
    ]).sort_values("F1-Score", ascending=False)
    best = metrics.iloc[0]
    st.info(f"F1-Score tertinggi pada data uji: {best['Model']} ({best['F1-Score']:.3f}).")
    a,b,c,d = st.columns(4)
    a.metric("Data Latih", f"{len(X_train):,}")
    b.metric("Data Uji", f"{len(X_test):,}")
    c.metric("Jumlah Fitur Awal", f"{X.shape[1]}")
    d.metric("Model Dievaluasi", "3")
    st.markdown("#### Metrik Evaluasi")
    st.dataframe(metrics.style.format({x:"{:.3f}" for x in ["Accuracy","Precision","Recall","F1-Score","ROC-AUC"]}),
                 use_container_width=True, hide_index=True)
    chart = metrics.melt(id_vars="Model", var_name="Metrik", value_name="Skor")
    fig = px.bar(chart, x="Model", y="Skor", color="Metrik", barmode="group",
                 color_discrete_sequence=PURPLE[:5], range_y=[0,1])
    fig.update_layout(height=390, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Confusion Matrix")
    selected_model = st.selectbox("Pilih model", list(results.keys()))
    cm = results[selected_model]["matrix"]
    fig = px.imshow(cm, text_auto=True, x=["Prediksi Tidak Batal","Prediksi Batal"],
                    y=["Aktual Tidak Batal","Aktual Batal"], color_continuous_scale=["#f6f2ff","#8054cf"],
                    aspect="auto")
    fig.update_layout(height=360, margin=dict(l=10,r=10,t=20,b=10), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Precision, recall, dan F1-Score dihitung dengan kelas positif Canceled. ROC-AUC menggunakan probabilitas kelas Canceled.")

elif page == "Prediction":
    st.subheader("Prediksi Status Reservasi")
    st.write("Isi karakteristik reservasi di bawah ini untuk membandingkan hasil prediksi dari ketiga model.")
    with st.spinner("Menyiapkan model..."):
        X, y, X_train, X_test, y_train, y_test, results, numeric, categorical = train_models(data)
    with st.form("prediction_form"):
        cols = st.columns(3)
        values = {}
        for i, col in enumerate(X_train.columns):
            with cols[i % 3]:
                if col in categorical:
                    opts = sorted(data[col].dropna().astype(str).unique().tolist())
                    values[col] = st.selectbox(col.replace("_"," ").title(), opts)
                else:
                    series = pd.to_numeric(data[col], errors="coerce").dropna()
                    default = float(series.median()) if len(series) else 0.0
                    low = float(series.min()) if len(series) else 0.0
                    high = float(series.max()) if len(series) else max(1.0, default)
                    if pd.api.types.is_integer_dtype(data[col]):
                        values[col] = st.number_input(col.replace("_"," ").title(), min_value=int(low), max_value=int(high),
                                                      value=int(default), step=1)
                    else:
                        values[col] = st.number_input(col.replace("_"," ").title(), min_value=float(low), max_value=float(high),
                                                      value=float(default))
        submitted = st.form_submit_button("Prediksi Reservasi", use_container_width=True)
    if submitted:
        row = pd.DataFrame([values], columns=X_train.columns)
        cards = st.columns(3)
        for (name, result), card in zip(results.items(), cards):
            pred = result["model"].predict(row)[0]
            try:
                idx = list(result["model"].classes_).index("Canceled")
                probability = result["model"].predict_proba(row)[0][idx]
            except Exception:
                probability = np.nan
            with card:
                st.markdown(f"**{name}**")
                if pred == "Canceled":
                    st.error("Diprediksi Dibatalkan")
                else:
                    st.success("Diprediksi Tidak Dibatalkan")
                if not np.isnan(probability):
                    st.metric("Probabilitas pembatalan", f"{probability:.1%}")
        st.caption("Probabilitas merupakan keluaran model, bukan kepastian bahwa reservasi akan dibatalkan.")

st.divider()
st.caption("Hotelytics | Final Project | KNN, Decision Tree, Random Forest")
