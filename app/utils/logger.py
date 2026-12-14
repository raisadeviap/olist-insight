"""Log prediksi dan log error (bahan Monitoring).

- logs/predictions.csv : satu baris per order yang diproses (diprediksi atau ditolak)
- logs/errors.csv      : error aplikasi / schema
Catatan: di Streamlit Community Cloud sistem file bersifat sementara (hilang saat app restart).
Untuk produksi, ganti fungsi _append dengan penulisan ke database (mis. SQLite/Postgres/Google Sheets).
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pandas as pd

from app.utils.core import LOG_DIR

PRED_LOG = LOG_DIR / "predictions.csv"
ERR_LOG = LOG_DIR / "errors.csv"
LOG_COLS = ["timestamp", "request_id", "source", "model_version", "latency_ms", "rows_in_request", "status",
            "customer_state", "seller_state", "product_category", "purchase_month", "distance_km", "total_freight",
            "payment_value", "avg_product_weight_g", "total_volume_cm3", "seller_prior_orders",
            "seller_prior_late_rate", "raw_score", "risk_score", "flag_late", "errors", "warnings"]


def _enabled() -> bool:
    return os.environ.get("OLIST_DISABLE_LOG", "0") != "1"


def _append(path, df: pd.DataFrame) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def log_predictions(res: pd.DataFrame, source: str, latency_ms: float, model_version: str) -> None:
    if not _enabled() or res.empty:
        return
    out = pd.DataFrame(index=res.index)
    for c in LOG_COLS:
        out[c] = res[c] if c in res.columns else pd.NA
    out["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out["request_id"] = uuid.uuid4().hex[:10]
    out["source"] = source
    out["model_version"] = model_version
    out["latency_ms"] = round(latency_ms, 1)
    out["rows_in_request"] = len(res)
    _append(PRED_LOG, out[LOG_COLS])


def log_error(source: str, message: str) -> None:
    if not _enabled():
        return
    _append(ERR_LOG, pd.DataFrame([{"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                    "source": source, "message": message[:500]}]))


def read_logs() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_csv(PRED_LOG, parse_dates=["timestamp"]) if PRED_LOG.exists() else pd.DataFrame(columns=LOG_COLS)
    e = pd.read_csv(ERR_LOG, parse_dates=["timestamp"]) if ERR_LOG.exists() else pd.DataFrame(columns=["timestamp", "source", "message"])
    return p, e
