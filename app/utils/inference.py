"""Inferensi: memuat model final, membangun fitur dengan logika yang SAMA dengan pipeline training,
memprediksi, menjelaskan, dan mencatat setiap prediksi ke log.

- Koordinat dari centroid KODE POS (`op.clean_geolocation`, sama dengan training); bila kosong/tidak ditemukan
  memakai centroid negara bagian (`op.state_centroids`, juga sama dengan training).
- Skor mentah model + threshold dari metadata; skor tampilan 0-1 lewat Platt scaling monoton (SVM).
- Uji konsistensi (tests/test_consistency.py) memastikan skor aplikasi = skor notebook.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from app.utils import core
from app.utils.core import DATA_APP, cache_data, cache_resource
from app.utils import logger, validation
import olist_pipeline as op
import src.predict as P

FEATURES: list[str] = P.FEATURES
THRESHOLD: float = P.THRESHOLD                    # skala mentah
DISPLAY_THRESHOLD: float = P.DISPLAY_THRESHOLD    # skala tampilan 0-1
MODEL_VERSION = f"{P.META['model_label']} | {P.META['feature_set']} | {P.META['created']}"
CATEGORY_STATS: dict = P.REF["category"]
KNOWN_CATEGORIES = set(CATEGORY_STATS)


@cache_resource(show_spinner="Memuat model...")
def get_model():
    return P.load_model()


@cache_data(show_spinner=False)
def _centroids() -> tuple[pd.DataFrame, pd.DataFrame]:
    z = pd.read_csv(DATA_APP / "zip_centroids.csv", dtype={"zip_code_prefix": str})
    s = pd.read_csv(DATA_APP / "state_centroids.csv")
    return z, s


@cache_data(show_spinner=False)
def explain_baseline() -> dict:
    return json.loads((DATA_APP / "explain_baseline.json").read_text())


def zip_lookup(zip_prefix: str | None) -> dict | None:
    if not zip_prefix:
        return None
    z, _ = _centroids()
    hit = z[z.zip_code_prefix == zip_prefix]
    return None if hit.empty else hit.iloc[0].to_dict()


def build_features(d: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:
    """d = input tervalidasi -> (fitur sesuai urutan model, catatan per baris)."""
    z, s = _centroids()
    notes: list[list[str]] = [[] for _ in range(len(d))]
    x = d.copy().reset_index(drop=True)
    role_id = {"customer": "pelanggan", "seller": "seller"}
    for role in ["customer", "seller"]:
        x = x.merge(z[["zip_code_prefix", "lat", "lng", "geo_state"]], how="left",
                    left_on=f"{role}_zip_code_prefix", right_on="zip_code_prefix").drop(columns="zip_code_prefix")
        x = x.merge(s, how="left", left_on=f"{role}_state", right_on="state").drop(columns="state")
        for i in range(len(x)):
            zp = x[f"{role}_zip_code_prefix"].iat[i]
            if zp and pd.isna(x["lat"].iat[i]):
                notes[i].append(f"kode pos {role_id[role]} {zp} tidak ditemukan; memakai titik tengah negara bagian")
            elif zp and x["geo_state"].iat[i] != x[f"{role}_state"].iat[i]:
                notes[i].append(f"kode pos {role_id[role]} {zp} terdaftar di {x['geo_state'].iat[i]}, bukan {x[f'{role}_state'].iat[i]}")
            elif not zp:
                notes[i].append(f"kode pos {role_id[role]} kosong")
        x[f"{role}_lat"] = x["lat"].fillna(x["state_lat"])
        x[f"{role}_lng"] = x["lng"].fillna(x["state_lng"])
        x = x.drop(columns=["lat", "lng", "geo_state", "state_lat", "state_lng"])
    for n in notes:  # gabungkan catatan kode pos kosong menjadi satu kalimat
        empty = [m for m in n if m.endswith(" kosong")]
        if empty:
            n[:] = [m for m in n if m not in empty] + [" dan ".join(e.replace(" kosong", "") for e in empty) +
                                                       " kosong; lokasi memakai titik tengah negara bagian (kurang presisi)"]
    x["distance_km"] = op.haversine_km(x.customer_lat, x.customer_lng, x.seller_lat, x.seller_lng)
    x["same_state"] = (x.customer_state == x.seller_state).astype(int)
    x["same_region"] = (x.customer_state.map(op.STATE_TO_REGION) == x.seller_state.map(op.STATE_TO_REGION)).astype(int)
    x["freight_ratio"] = np.where(x.total_price > 0, x.total_freight / x.total_price, np.nan)
    x["payment_value"] = x["payment_value"].fillna(x.total_price + x.total_freight)
    for col, key in [("avg_product_weight_g", "w"), ("total_volume_cm3", "v")]:  # kosong -> median kategori
        x[col] = x[col].fillna(x.product_category.map(lambda c: CATEGORY_STATS.get(c, {}).get(key, np.nan)))
    return x[FEATURES], notes


def score_raw(X: pd.DataFrame) -> np.ndarray:
    return P.raw_scores(get_model(), X)


def score_percentile(display_score: float) -> float:
    """Persentase order validation dengan skor lebih rendah (risiko relatif)."""
    ref = core.load_monitoring_reference()["score"]
    cum = np.concatenate([[0], np.cumsum(ref["props"])])
    return float(np.interp(display_score, ref["edges"], cum) * 100)


def predict_frame(raw: pd.DataFrame, source: str) -> tuple[pd.DataFrame, list[str]]:
    """Validasi + prediksi + log. Kembalikan (hasil per baris, error schema)."""
    t0 = time.perf_counter()
    try:
        d, schema_errors = validation.validate(raw, KNOWN_CATEGORIES)
        if schema_errors:
            logger.log_error(source, "; ".join(schema_errors))
            return pd.DataFrame(), schema_errors
        ok = d["errors"] == ""
        res = d.copy()
        res["raw_score"] = np.nan
        res["risk_score"] = np.nan
        res["flag_late"] = pd.NA
        res["status"] = np.where(ok, "diprediksi", "ditolak")
        if ok.any():
            X, notes = build_features(d[ok])
            raw_s = score_raw(X)
            idx = res.index[np.where(ok)[0]]
            res.loc[idx, "raw_score"] = raw_s
            res.loc[idx, "risk_score"] = P.to_display(raw_s)
            res.loc[idx, "flag_late"] = (raw_s >= THRESHOLD).astype(int)
            res.loc[idx, "distance_km"] = X["distance_km"].values
            res.loc[idx, "warnings"] = [("; ".join(filter(None, [w, "; ".join(n)]))) for w, n in zip(d.loc[ok, "warnings"], notes)]
        res["risk_level"] = np.select([res.flag_late == 1, res.flag_late == 0], ["Risiko tinggi", "Di bawah ambang"], "-")
        logger.log_predictions(res, source, (time.perf_counter() - t0) * 1000, MODEL_VERSION)
        return res, []
    except Exception as e:  # error tak terduga tetap dicatat, aplikasi tidak crash
        logger.log_error(source, repr(e))
        raise


# ------------------------------------------------------------------ penjelasan per order (model-agnostic)
INPUT_GROUPS = {
    "Lokasi pelanggan": ["customer_state", "customer_zip_code_prefix"],
    "Lokasi seller": ["seller_state", "seller_zip_code_prefix"],
    "Biaya pengiriman & nilai order": ["total_price", "total_freight", "payment_value"],
    "Riwayat seller": ["seller_prior_orders", "seller_prior_late_rate"],
    "Produk & isi order": ["product_category", "unique_products", "unique_sellers", "avg_product_weight_g",
                           "total_volume_cm3", "avg_photos_qty"],
    "Bulan pembelian": ["purchase_month"],
}


def explain_one(row: pd.DataFrame) -> pd.DataFrame:
    """Kontribusi tiap kelompok input = skor order ini − skor bila kelompok itu diganti nilai order tipikal (data train).
    Positif = kelompok tersebut menaikkan risiko dibanding order tipikal. Fitur turunan (jarak dll.) dihitung ulang."""
    base = explain_baseline()["values"]
    d, _ = validation.validate(row, KNOWN_CATEGORIES)
    X0, _ = build_features(d)
    s0 = float(P.to_display(score_raw(X0))[0])
    rows = []
    for g, cols in INPUT_GROUPS.items():
        alt = d.copy()
        for c in cols:
            alt[c] = base.get(c)
        Xa, _ = build_features(alt)
        rows.append((g, s0 - float(P.to_display(score_raw(Xa))[0])))
    return pd.DataFrame(rows, columns=["kelompok", "kontribusi"]).sort_values("kontribusi", key=abs, ascending=False)


def recommendations(flag: int, exp: pd.DataFrame) -> list[str]:
    """Saran operasional berdasarkan kelompok yang paling menaikkan skor. Saran, bukan keputusan otomatis."""
    if not flag:
        return ["Proses seperti biasa. Tetap pantau pesanan bila seller memiliki riwayat keterlambatan."]
    up = exp[exp.kontribusi > 0].kelompok.tolist()[:3]
    recs = []
    if "Lokasi pelanggan" in up or "Lokasi seller" in up:
        recs.append("Rute jauh atau tujuan berisiko tinggi: prioritaskan penjemputan, pilih layanan kurir lebih cepat, "
                    "atau tawarkan seller/gudang yang lebih dekat bila tersedia.")
    if "Riwayat seller" in up:
        recs.append("Riwayat seller kurang baik: kirim pengingat batas waktu penyerahan ke kurir dan pantau status pesanan.")
    if "Biaya pengiriman & nilai order" in up or "Produk & isi order" in up:
        recs.append("Paket besar/berat atau ongkir tinggi: pastikan kurir yang dipilih menangani kargo besar.")
    if "Bulan pembelian" in up:
        recs.append("Periode ramai (musim belanja): tambahkan buffer pada estimasi tiba yang ditampilkan.")
    recs.append("Sampaikan estimasi yang realistis kepada pelanggan dan pantau pesanan secara proaktif.")
    return recs
