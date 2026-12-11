"""
pipeline.py
===========
Seluruh logika analisis FP Data Mining & Visualisasi (Hotel Reservations):

    1. load_data()            -> membaca CSV mentah
    2. audit_data()           -> profil kualitas data (missing, duplikat, anomali)
    3. clean_data()           -> preprocessing / pembersihan + log setiap langkah
    4. add_features()         -> fitur turunan (opsional)
    5. split_data()           -> pembagian train-test (group / random / temporal)
    6. build_models()         -> pipeline KNN, Decision Tree, Random Forest
    7. tune_models()          -> GridSearchCV (dipakai oleh train.py)
    8. train_and_evaluate()   -> latih model final + hitung semua metrik
    9. business_insights()    -> angka-angka untuk halaman rekomendasi

File ini tidak bergantung pada Streamlit, jadi bisa dijalankan / diuji
di Google Colab atau terminal biasa.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    StratifiedKFold,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TARGET = "booking_status"
POSITIVE_LABEL = "Canceled"          # kelas positif = pembatalan

CATEGORICAL = ["type_of_meal_plan", "room_type_reserved", "market_segment_type"]
NUMERIC_RAW = [
    "no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights",
    "required_car_parking_space", "lead_time", "arrival_year", "arrival_month",
    "arrival_date", "repeated_guest", "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled", "avg_price_per_room",
    "no_of_special_requests",
]
ENGINEERED = ["total_nights", "total_guests", "weekend_ratio", "price_per_guest", "arrival_weekday"]

MODEL_NAMES = ["KNN", "Decision Tree", "Random Forest"]

# Parameter default bila train.py belum dijalankan (artifacts/best_params.json belum ada)
DEFAULT_PARAMS = {
    "KNN": {"clf__n_neighbors": 15, "clf__weights": "distance"},
    "Decision Tree": {"clf__max_depth": 12, "clf__min_samples_leaf": 5, "clf__criterion": "gini"},
    "Random Forest": {"clf__n_estimators": 300, "clf__max_depth": None, "clf__min_samples_leaf": 1,
                      "clf__max_features": "sqrt"},
}

PARAM_GRIDS = {
    "KNN": {"clf__n_neighbors": [5, 15, 31, 51, 75], "clf__weights": ["uniform", "distance"]},
    "Decision Tree": {"clf__max_depth": [6, 8, 12, 16, None], "clf__min_samples_leaf": [1, 5, 20],
                      "clf__criterion": ["gini", "entropy"]},
    "Random Forest": {"clf__n_estimators": [200, 300], "clf__max_depth": [None, 20],
                      "clf__min_samples_leaf": [1, 3], "clf__max_features": ["sqrt"]},
}


# --------------------------------------------------------------------------- #
# 1. LOAD
# --------------------------------------------------------------------------- #
def load_data(path) -> pd.DataFrame:
    """Baca CSV. Dataset Kaggle asli pakai koma, versi kelompok pakai titik koma;
    sep=None membuat pandas mendeteksi pemisah secara otomatis."""
    return pd.read_csv(path, sep=None, engine="python")


# --------------------------------------------------------------------------- #
# 2. AUDIT KUALITAS DATA
# --------------------------------------------------------------------------- #
def _arrival_dates(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(
        dict(year=df["arrival_year"], month=df["arrival_month"], day=df["arrival_date"]),
        errors="coerce",
    )


def audit_data(df: pd.DataFrame) -> dict:
    """Ringkasan kualitas data sebelum dibersihkan."""
    feats = df.drop(columns=["Booking_ID", TARGET], errors="ignore")
    dates = _arrival_dates(df)
    q1, q3 = df["avg_price_per_room"].quantile([0.25, 0.75])
    iqr = q3 - q1
    return {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "missing_total": int(df.isna().sum().sum()),
        "missing_per_col": df.isna().sum().to_dict(),
        "duplicate_full_rows": int(df.drop(columns="Booking_ID", errors="ignore").duplicated().sum()),
        "duplicate_feature_rows": int(feats.duplicated().sum()),
        "invalid_dates": int(dates.isna().sum()),
        "zero_nights": int(((df["no_of_weekend_nights"] + df["no_of_week_nights"]) == 0).sum()),
        "zero_guests": int(((df["no_of_adults"] + df["no_of_children"]) == 0).sum()),
        "children_gt3": int((df["no_of_children"] > 3).sum()),
        "price_zero": int((df["avg_price_per_room"] == 0).sum()),
        "price_outliers_iqr": int(((df["avg_price_per_room"] < q1 - 1.5 * iqr) |
                                   (df["avg_price_per_room"] > q3 + 1.5 * iqr)).sum()),
        "class_balance": df[TARGET].value_counts().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }


# --------------------------------------------------------------------------- #
# 3. CLEANING / PREPROCESSING
# --------------------------------------------------------------------------- #
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Bersihkan data dan kembalikan (data_bersih, log_langkah).
    Setiap langkah dicatat agar bisa ditampilkan di dashboard dan ditulis di paper."""
    log = []
    d = df.copy()

    def step(name, reason, before):
        log.append({"Langkah": name, "Alasan": reason,
                    "Baris sebelum": before, "Baris sesudah": len(d),
                    "Baris terdampak": before - len(d)})

    # a) Buang identitas unik: tidak informatif dan memicu overfitting
    n = len(d)
    d = d.drop(columns=["Booking_ID"], errors="ignore")
    step("Hapus kolom Booking_ID", "Kode unik tiap baris, tidak punya daya prediksi", n)

    # b) Rapikan tipe & spasi kategori
    for c in CATEGORICAL + [TARGET]:
        d[c] = d[c].astype(str).str.strip()

    # c) Tanggal kedatangan tidak valid (mis. 29 Februari 2018)
    n = len(d)
    d = d[_arrival_dates(d).notna()]
    step("Hapus tanggal tidak valid", "Kombinasi tahun-bulan-tanggal tidak ada di kalender (29 Feb 2018)", n)

    # d) Reservasi tanpa malam menginap
    n = len(d)
    d = d[(d["no_of_weekend_nights"] + d["no_of_week_nights"]) > 0]
    step("Hapus reservasi 0 malam", "Tidak konsisten: reservasi kamar tanpa durasi menginap", n)

    # e) Reservasi tanpa tamu
    n = len(d)
    d = d[(d["no_of_adults"] + d["no_of_children"]) > 0]
    step("Hapus reservasi 0 tamu", "Tidak konsisten: reservasi tanpa satu pun tamu", n)

    # f) Outlier ekstrem jumlah anak (9-10 anak) -> capping ke 3
    n_cap = int((d["no_of_children"] > 3).sum())
    d["no_of_children"] = d["no_of_children"].clip(upper=3)
    log.append({"Langkah": "Capping no_of_children ≤ 3",
                "Alasan": "Nilai 9-10 anak sangat jarang (diduga salah input); baris dipertahankan",
                "Baris sebelum": len(d), "Baris sesudah": len(d), "Baris terdampak": n_cap})

    # g) Target biner
    d["target"] = (d[TARGET] == POSITIVE_LABEL).astype(int)
    log.append({"Langkah": "Encoding target", "Alasan": "Canceled = 1, Not_Canceled = 0",
                "Baris sebelum": len(d), "Baris sesudah": len(d), "Baris terdampak": 0})

    # Catatan: duplikat fitur TIDAK dihapus (Booking_ID berbeda = reservasi berbeda),
    # tetapi ditangani dengan group-based split agar baris kembar tidak bocor ke data uji.
    return d.reset_index(drop=True), log


# --------------------------------------------------------------------------- #
# 4. FEATURE ENGINEERING (opsional)
# --------------------------------------------------------------------------- #
def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["total_nights"] = d["no_of_weekend_nights"] + d["no_of_week_nights"]
    d["total_guests"] = d["no_of_adults"] + d["no_of_children"]
    d["weekend_ratio"] = d["no_of_weekend_nights"] / d["total_nights"]
    d["price_per_guest"] = d["avg_price_per_room"] / d["total_guests"]
    d["arrival_weekday"] = _arrival_dates(d).dt.dayofweek
    d["arrival_dt"] = _arrival_dates(d)
    return d


def feature_lists(use_engineered: bool, excluded: list[str] | None = None):
    excluded = set(excluded or [])
    num = [c for c in NUMERIC_RAW + (ENGINEERED if use_engineered else []) if c not in excluded]
    cat = [c for c in CATEGORICAL if c not in excluded]
    return num, cat


# --------------------------------------------------------------------------- #
# 5. SPLIT
# --------------------------------------------------------------------------- #
def make_groups(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """ID grup = baris dengan nilai fitur identik. Baris kembar selalu
    berada di sisi yang sama (train ATAU test) -> mencegah kebocoran."""
    return pd.util.hash_pandas_object(d[cols], index=False).values


def split_data(d: pd.DataFrame, cols: list[str], method: str = "group", test_size: float = 0.2):
    """Kembalikan (idx_train, idx_test, groups_train)."""
    idx = np.arange(len(d))
    y = d["target"].values
    groups = make_groups(d, cols)
    if method == "group":
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
        tr, te = next(gss.split(idx, y, groups))
    elif method == "temporal":
        order = np.argsort(d["arrival_dt"].values, kind="stable")
        cut = int(len(d) * (1 - test_size))
        tr, te = order[:cut], order[cut:]
    else:  # random stratified
        tr, te = train_test_split(idx, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
    return tr, te, groups[tr]


# --------------------------------------------------------------------------- #
# 6. MODEL
# --------------------------------------------------------------------------- #
def build_preprocessor(num, cat, scale: bool):
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])


def build_models(num, cat) -> dict[str, Pipeline]:
    """Scaler & encoder ada DI DALAM pipeline -> di-fit hanya pada data latih."""
    return {
        # KNN berbasis jarak -> wajib standarisasi
        "KNN": Pipeline([("prep", build_preprocessor(num, cat, scale=True)),
                         ("clf", KNeighborsClassifier(n_jobs=-1))]),
        # Model pohon tidak sensitif skala -> tanpa scaler
        "Decision Tree": Pipeline([("prep", build_preprocessor(num, cat, scale=False)),
                                   ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
        "Random Forest": Pipeline([("prep", build_preprocessor(num, cat, scale=False)),
                                   ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]),
    }


def tune_models(X_tr, y_tr, groups_tr, num, cat, split_method="group", cv_folds=3, verbose=0):
    """GridSearchCV dengan F1 (kelas Canceled) sebagai skor utama."""
    cv = GroupKFold(n_splits=cv_folds) if split_method == "group" else \
        StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, pipe in build_models(num, cat).items():
        t0 = time.time()
        gs = GridSearchCV(pipe, PARAM_GRIDS[name], scoring="f1", cv=cv, n_jobs=-1, verbose=verbose)
        if split_method == "group":
            gs.fit(X_tr, y_tr, groups=groups_tr)
        else:
            gs.fit(X_tr, y_tr)
        cvres = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
        results[name] = {"best_params": gs.best_params_, "best_cv_f1": float(gs.best_score_),
                         "cv_table": cvres.sort_values("rank_test_score").head(10).to_dict("records"),
                         "seconds": round(time.time() - t0, 1)}
    return results


# --------------------------------------------------------------------------- #
# 7. TRAIN & EVALUATE
# --------------------------------------------------------------------------- #
@dataclass
class ModelResult:
    name: str
    model: Pipeline
    metrics: dict
    cm: np.ndarray
    roc: tuple
    train_seconds: float
    importance: pd.DataFrame | None = None
    extra: dict = field(default_factory=dict)


def _feature_names(pipe: Pipeline) -> list[str]:
    names = pipe.named_steps["prep"].get_feature_names_out()
    return [n.split("__", 1)[1] for n in names]


def train_and_evaluate(d, num, cat, split_method="group", params=None, test_size=0.2):
    params = params or DEFAULT_PARAMS
    cols = num + cat
    tr, te, _ = split_data(d, cols, split_method, test_size)
    X_tr, X_te = d.iloc[tr][cols], d.iloc[te][cols]
    y_tr, y_te = d["target"].values[tr], d["target"].values[te]

    out = {}
    for name, pipe in build_models(num, cat).items():
        p = {k: v for k, v in params.get(name, {}).items() if k in pipe.get_params()}
        pipe.set_params(**p)
        t0 = time.time()
        pipe.fit(X_tr, y_tr)
        secs = time.time() - t0
        prob = pipe.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        pred_tr = pipe.predict(X_tr)
        m = {
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, zero_division=0),
            "Recall": recall_score(y_te, pred),
            "F1-Score": f1_score(y_te, pred),
            "ROC-AUC": roc_auc_score(y_te, prob),
            "Train Accuracy": accuracy_score(y_tr, pred_tr),
        }
        fpr, tpr, _ = roc_curve(y_te, prob)
        imp = None
        clf = pipe.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            imp = (pd.DataFrame({"feature": _feature_names(pipe), "importance": clf.feature_importances_})
                   .sort_values("importance", ascending=False).reset_index(drop=True))
        out[name] = ModelResult(name, pipe, m, confusion_matrix(y_te, pred), (fpr, tpr), secs, imp,
                                {"params": p, "prob": prob, "y_test": y_te})

    split_info = {"method": split_method, "n_train": len(tr), "n_test": len(te),
                  "cancel_rate_train": float(y_tr.mean()), "cancel_rate_test": float(y_te.mean()),
                  "test_index": te}
    return out, split_info


def metrics_table(results: dict[str, ModelResult]) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        rows.append({"Model": name, **{k: round(v, 4) for k, v in r.metrics.items()},
                     "Waktu latih (detik)": round(r.train_seconds, 2)})
    return pd.DataFrame(rows)


def best_model_name(results: dict[str, ModelResult], key="F1-Score") -> str:
    return max(results, key=lambda k: results[k].metrics[key])


# --------------------------------------------------------------------------- #
# 8. INSIGHT BISNIS (semua dihitung dari data, bukan asumsi)
# --------------------------------------------------------------------------- #
def cancel_rate_by(d: pd.DataFrame, col: str, bins=None, labels=None) -> pd.DataFrame:
    key = pd.cut(d[col], bins=bins, labels=labels, include_lowest=True) if bins is not None else d[col]
    g = d.groupby(key, observed=True)["target"].agg(["mean", "size"]).reset_index()
    g.columns = [col, "cancel_rate", "n"]
    return g


LEAD_BINS = [-1, 7, 30, 90, 180, 1000]
LEAD_LABELS = ["0-7 hari", "8-30 hari", "31-90 hari", "91-180 hari", ">180 hari"]


def business_insights(d: pd.DataFrame) -> dict:
    lead = cancel_rate_by(d, "lead_time", LEAD_BINS, LEAD_LABELS)
    req = cancel_rate_by(d, "no_of_special_requests")
    seg = cancel_rate_by(d, "market_segment_type").sort_values("cancel_rate", ascending=False)
    park = cancel_rate_by(d, "required_car_parking_space")
    rep = cancel_rate_by(d, "repeated_guest")
    month = cancel_rate_by(d, "arrival_month")
    price_q = d.assign(price_band=pd.qcut(d["avg_price_per_room"].rank(method="first"), 4,
                                          labels=["Q1 (termurah)", "Q2", "Q3", "Q4 (termahal)"]))
    price = cancel_rate_by(price_q, "price_band")
    lost_nights = int(d.loc[d["target"] == 1, ["no_of_weekend_nights", "no_of_week_nights"]].sum().sum())
    lost_revenue = float((d.loc[d["target"] == 1, "avg_price_per_room"] *
                          (d.loc[d["target"] == 1, "no_of_weekend_nights"] +
                           d.loc[d["target"] == 1, "no_of_week_nights"])).sum())
    return {"lead": lead, "requests": req, "segment": seg, "parking": park, "repeated": rep,
            "month": month, "price": price, "lost_room_nights": lost_nights,
            "lost_revenue_est": lost_revenue}
