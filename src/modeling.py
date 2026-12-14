"""Utilitas modelling Olist Insight (Person 2 - ML Engineer), versi revisi sesuai panduan.

Dipakai oleh notebooks/05_model_training.ipynb dan 06_model_evaluation.ipynb.
Protokol lengkap: reports/experiment_protocol.md (ditetapkan sebelum training).
Aturan utama:
  * hanya tiga algoritma panduan: Decision Tree, SVM, KNN
  * feature set dari seleksi Person 1 (reports/feature_dictionary.xlsx); est_days TIDAK dipakai
  * semua preprocessing ada DI DALAM sklearn Pipeline (fit hanya pada train)
  * split temporal, tuning hanya pada train (TimeSeriesSplit)
  * threshold & model dipilih pada validation: recall Late >= 0,30 dan lift PR-AUC >= 1,5
  * test hanya dipakai sekali di notebook 06
"""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def find_root() -> Path:
    for p in [Path(__file__).resolve().parents[1], Path.cwd(), *Path.cwd().parents]:
        if (p / "src" / "olist_pipeline.py").exists():
            return p
    raise FileNotFoundError("Folder proyek (berisi src/olist_pipeline.py) tidak ditemukan")


ROOT = find_root()
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import olist_pipeline as op  # noqa: E402

SEED = op.RANDOM_SEED  # 42
TARGET = op.TARGET

MODEL_LABELS = {"dt": "Decision Tree", "svm": "SVM", "knn": "KNN"}
MODEL_FILES = {"dt": "decision_tree.joblib", "svm": "svm.joblib", "knn": "knn.joblib"}  # panduan Bab 13
ALL_MODELS = ["dt", "svm", "knn"]
NEEDS_SCALING = {"svm", "knn"}               # DT tidak butuh scaling
N_ITER = {"dt": 20, "svm": 12, "knn": 8}
TUNE_MAX_ROWS = {"svm": 25000, "knn": 25000}  # subsample (stride, urutan waktu terjaga) saat tuning

# Kriteria keberhasilan (panduan 7.4), ditetapkan sebelum evaluasi: reports/experiment_protocol.md
RECALL_LATE_MIN = 0.30
PR_AUC_LIFT_MIN = 1.5


# --------------------------------------------------------------------------------------
# Data & split
# --------------------------------------------------------------------------------------
def load_modeling_data(root: Path = ROOT) -> pd.DataFrame:
    df = pd.read_csv(root / "data/processed/olist_modeling_dataset.csv",
                     parse_dates=["order_purchase_timestamp"],
                     dtype={"customer_zip_code_prefix": str, "seller_zip_code_prefix": str})
    return df.sort_values("order_purchase_timestamp", kind="stable").reset_index(drop=True)


def validate_dataset(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Validasi X, y (tugas Person 2 no. 1). Mengembalikan tabel ringkas hasil cek."""
    checks = {
        "satu baris per order (order_id unik)": df["order_id"].is_unique,
        "target hanya 0/1 tanpa NaN": set(df[TARGET].dropna().unique()) <= {0, 1} and df[TARGET].notna().all(),
        "tidak ada fitur terlarang (leakage)": not (set(features) & set(op.FORBIDDEN_FEATURES)),
        "est_days tidak dipakai (panduan 4.2, protokol)": "est_days" not in features,
        "semua fitur ada di dataset": set(features) <= set(df.columns),
        "data terurut waktu": df["order_purchase_timestamp"].is_monotonic_increasing,
    }
    out = pd.DataFrame({"cek": list(checks), "lolos": list(checks.values())})
    if not out["lolos"].all():
        raise AssertionError(f"Validasi dataset gagal:\n{out}")
    return out


def temporal_split(df: pd.DataFrame, train: float = 0.70, val: float = 0.15) -> dict[str, pd.DataFrame]:
    n = len(df)
    i1, i2 = int(n * train), int(n * (train + val))
    return {"train": df.iloc[:i1], "val": df.iloc[i1:i2], "test": df.iloc[i2:]}


def split_summary(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame([{"set": k, "baris": len(d), "mulai": d["order_purchase_timestamp"].min().date(),
                          "akhir": d["order_purchase_timestamp"].max().date(), "late_rate": round(d[TARGET].mean(), 4)}
                         for k, d in splits.items()])


def get_feature_sets() -> dict[str, list[str]]:
    """Tiga feature set dari seleksi Person 1 (rekomendasi handover Person 1 -> 2):
    A = fitur 'Ambil', B = A + 'Pertimbangkan', C = B tanpa purchase_month. est_days tidak dipakai."""
    fs = pd.read_excel(ROOT / "reports/feature_dictionary.xlsx", sheet_name="feature_selection")
    fs = fs.sort_values("cramers_v", ascending=False)
    core = fs.loc[fs.decision == "Ambil", "feature"].tolist()
    cand = fs.loc[fs.decision == "Pertimbangkan", "feature"].tolist()
    sets = {"A_core": core, "B_core_kandidat": core + cand,
            "C_tanpa_purchase_month": core + [c for c in cand if c != "purchase_month"]}
    for k, v in sets.items():
        assert "est_days" not in v, "est_days tidak boleh dipakai (protokol eksperimen)"
        assert not set(v) & set(op.FORBIDDEN_FEATURES), k
    return sets


# --------------------------------------------------------------------------------------
# Preprocessing (di dalam Pipeline)
# --------------------------------------------------------------------------------------
def build_preprocessor(features: list[str], scale: bool) -> ColumnTransformer:
    cat = [f for f in features if f in op.CATEGORICAL_FEATURES]
    num = [f for f in features if f in op.NUMERIC_FEATURES]
    heavy = [f for f in num if f in op.OUTLIER_CAP_FEATURES]
    plain = [f for f in num if f not in heavy]
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False)),
    ])
    if scale:  # SVM & KNN: winsorize (persentil 1-99 train) + log1p + scaling (notebook 04 §4a)
        heavy_pipe = Pipeline([("cap", op.Winsorizer(0.01, 0.99)),
                               ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                               ("log", FunctionTransformer(np.log1p)),
                               ("scale", StandardScaler())])
        plain_pipe = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                               ("scale", StandardScaler())])
    else:      # Decision Tree: tanpa perlakuan outlier/scaling
        heavy_pipe = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True))])
        plain_pipe = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True))])
    transformers = []
    if cat:
        transformers.append(("cat", cat_pipe, cat))
    if heavy:
        transformers.append(("num_heavy", heavy_pipe, heavy))
    if plain:
        transformers.append(("num", plain_pipe, plain))
    return ColumnTransformer(transformers, remainder="drop")


class UnderSampledClassifier(ClassifierMixin, BaseEstimator):
    """Untuk KNN: di fit() semua kelas positif dipertahankan, kelas negatif disampling ratio x jumlah positif.
    Karena terjadi di fit(), undersampling hanya menyentuh data train (aman di dalam CV)."""

    def __init__(self, estimator=None, ratio: float = 3.0, random_state: int = SEED):
        self.estimator = estimator
        self.ratio = ratio
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.RandomState(self.random_state)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        n_neg = min(len(neg), int(self.ratio * len(pos)))
        idx = np.sort(np.concatenate([pos, rng.choice(neg, n_neg, replace=False)]))
        self.estimator_ = clone(self.estimator).fit(X[idx] if not hasattr(X, "iloc") else X.iloc[idx], y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


# --------------------------------------------------------------------------------------
# Model & ruang pencarian (panduan 7.2)
# --------------------------------------------------------------------------------------
def make_pipeline(name: str, features: list[str]) -> Pipeline:
    prep = build_preprocessor(features, scale=name in NEEDS_SCALING)
    if name == "dt":
        return Pipeline([("prep", prep), ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=SEED))])
    if name == "svm":  # kernel non-linear: Nystroem (aproksimasi kernel) + LinearSVC; kernel linear: nys='passthrough'
        return Pipeline([("prep", prep),
                         ("nys", Nystroem(kernel="rbf", gamma=0.02, n_components=300, random_state=SEED)),
                         ("clf", LinearSVC(class_weight="balanced", C=1.0, dual=False, max_iter=5000, random_state=SEED))])
    if name == "knn":
        return Pipeline([("prep", prep), ("clf", UnderSampledClassifier(
            KNeighborsClassifier(n_neighbors=31, n_jobs=-1), ratio=3.0, random_state=SEED))])
    raise ValueError(name)


def get_param_dist(name: str):
    if name == "dt":
        return {"clf__max_depth": [3, 5, 7, 10, 15, None], "clf__min_samples_split": [2, 10, 50, 100],
                "clf__min_samples_leaf": [1, 5, 20, 50, 100], "clf__criterion": ["gini", "entropy"],
                "clf__class_weight": ["balanced", None]}
    if name == "svm":  # C, kernel, gamma, class_weight
        common = {"clf__C": [0.1, 1, 10], "clf__class_weight": ["balanced", None]}
        return [{**common, "nys": ["passthrough"]},                                         # kernel linear
                {**common, "nys__kernel": ["rbf", "sigmoid"], "nys__gamma": [0.005, 0.02, 0.05, 0.1],
                 "nys__n_components": [200, 400]},
                {**common, "nys__kernel": ["poly"], "nys__degree": [2, 3], "nys__gamma": [0.005, 0.02, 0.05],
                 "nys__n_components": [200, 400]}]
    if name == "knn":  # metric euclidean = minkowski p=2, manhattan = p=1
        return {"clf__estimator__n_neighbors": [5, 15, 31, 51, 101],
                "clf__estimator__weights": ["uniform", "distance"],
                "clf__estimator__metric": ["euclidean", "manhattan"], "clf__ratio": [2, 3, 5]}
    raise ValueError(name)


def svm_kernel(params: dict) -> str:
    return "linear" if params.get("nys") == "passthrough" else params.get("nys__kernel", "rbf")


def tune_and_save(name: str, X_tr: pd.DataFrame, y_tr: pd.Series, features: list[str], *,
                  models_dir: Path | None = None, n_splits: int = 3) -> tuple[Pipeline, dict]:
    """RandomizedSearchCV + TimeSeriesSplit hanya pada train, lalu refit konfigurasi terbaik pada seluruh train."""
    t0 = time.time()
    pipe = make_pipeline(name, features)
    max_rows = TUNE_MAX_ROWS.get(name)
    Xs, ys = X_tr, y_tr
    if max_rows and len(X_tr) > max_rows:
        step = int(np.ceil(len(X_tr) / max_rows))
        Xs, ys = X_tr.iloc[::step], y_tr.iloc[::step]
    search = RandomizedSearchCV(pipe, get_param_dist(name), n_iter=N_ITER[name], scoring="average_precision",
                                cv=TimeSeriesSplit(n_splits=n_splits), random_state=SEED, n_jobs=1, refit=False,
                                error_score="raise")
    search.fit(Xs, ys)
    params = search.best_params_
    best = clone(pipe).set_params(**params).fit(X_tr, y_tr)
    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best, models_dir / MODEL_FILES[name])
    clean = {k: (v if isinstance(v, (str, int, float, type(None))) else (v.item() if hasattr(v, "item") else str(v)))
             for k, v in params.items()}
    info = {"model": name, "label": MODEL_LABELS[name], "features": list(features), "cv_pr_auc": round(float(search.best_score_), 4),
            "best_params": clean, "tune_rows": len(Xs), "train_rows": len(X_tr), "seconds": round(time.time() - t0, 1)}
    if name == "svm":
        info["kernel"] = svm_kernel(params)
    return best, info


# --------------------------------------------------------------------------------------
# Skor, threshold, metrik
# --------------------------------------------------------------------------------------
def get_scores(model, X) -> np.ndarray:
    """Skor kelas Late: probabilitas jika ada, kalau tidak decision_function (SVM)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def score_type(model) -> str:
    return "probability" if hasattr(model, "predict_proba") else "decision_function"


def select_threshold(y, s, *, min_recall: float | None = RECALL_LATE_MIN) -> float:
    """Threshold di VALIDATION: F1 kelas Late tertinggi di antara threshold dengan recall >= min_recall (protokol §4.3)."""
    prec, rec, thr = precision_recall_curve(y, s)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    if min_recall is not None:
        f1 = np.where(rec >= min_recall, f1, -1)
    return float(thr[int(np.argmax(f1))])


def compute_metrics(y, s, thr: float) -> dict:
    y = np.asarray(y)
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pr = average_precision_score(y, s)
    return {"accuracy": accuracy_score(y, pred), "precision_late": precision_score(y, pred, zero_division=0),
            "recall_late": recall_score(y, pred), "f1_late": f1_score(y, pred), "roc_auc": roc_auc_score(y, s),
            "pr_auc": pr, "baseline_pr_auc": float(y.mean()), "lift_pr_auc": pr / float(y.mean()),
            "threshold": thr, "flagged_rate": float(pred.mean()),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def meets_criteria(m: dict) -> bool:
    return bool(m["recall_late"] >= RECALL_LATE_MIN and m["lift_pr_auc"] >= PR_AUC_LIFT_MIN)


class PlattScaler(BaseEstimator):
    """Memetakan skor mentah (mis. decision_function SVM) ke 0-1 secara monoton: 1 / (1 + exp(-(a*s + b))).
    Dipakai aplikasi untuk menampilkan skor risiko; urutan skor, threshold, dan metrik peringkat tidak berubah."""

    def fit(self, s, y):
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1e6).fit(np.asarray(s).reshape(-1, 1), y)
        self.a_, self.b_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def transform(self, s):
        return 1 / (1 + np.exp(-(self.a_ * np.asarray(s) + self.b_)))


def environment_info() -> dict:
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
            "numpy": np.__version__, "joblib": joblib.__version__, "pipeline_version": op.PIPELINE_VERSION,
            "random_seed": SEED}
