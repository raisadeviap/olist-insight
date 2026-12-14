"""Lokasi file, path import, dan pemuat data yang di-cache (dipakai semua halaman)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]          # root project olist-insight/
for p in (ROOT, ROOT / "src"):                      # pickle model merujuk modul di src/
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DATA_APP = ROOT / "data" / "app"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
LOG_DIR = ROOT / "logs"

MODEL_LABELS = {"dt": "Decision Tree", "svm": "SVM", "knn": "KNN"}
GUIDE_MODELS = ["dt", "svm", "knn"]                 # tiga algoritma wajib di panduan

try:                                                # cache Streamlit bila tersedia (tes unit tanpa Streamlit tetap jalan)
    import streamlit as st
    cache_data, cache_resource = st.cache_data, st.cache_resource
except Exception:  # pragma: no cover
    def cache_data(f=None, **_):
        return f if f else (lambda g: g)
    cache_resource = cache_data


@cache_data(show_spinner=False)
def load_orders() -> pd.DataFrame:
    df = pd.read_parquet(DATA_APP / "orders_slim.parquet")
    df["month"] = df["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    return df


@cache_data(show_spinner=False)
def load_metadata() -> dict:
    return json.loads((MODELS / "model_metadata.json").read_text())


@cache_data(show_spinner=False)
def load_thresholds() -> dict:
    return json.loads((MODELS / "thresholds.json").read_text())


@cache_data(show_spinner=False)
def load_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(REPORTS / "validation_results.csv"), pd.read_csv(REPORTS / "test_results.csv")


@cache_data(show_spinner=False)
def load_test_scores() -> pd.DataFrame:
    return pd.read_parquet(DATA_APP / "test_scores.parquet")


@cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


@cache_data(show_spinner=False)
def load_geojson() -> dict:
    return json.loads((DATA_APP / "brazil_states.geojson").read_text())


@cache_data(show_spinner=False)
def load_monitoring_reference() -> dict:
    return json.loads((DATA_APP / "monitoring_reference.json").read_text())
