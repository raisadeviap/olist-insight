"""Memuat model final (best_model.joblib) beserta metadata untuk aplikasi.

Model final dipilih di notebook 05 dan dievaluasi di notebook 06 (lihat models/model_metadata.json).
Skor mentah:
  * probability       -> predict_proba (Decision Tree, KNN)
  * decision_function -> SVM; untuk tampilan dipetakan ke 0-1 dengan Platt scaling monoton (metadata.display_scaler)
Threshold di metadata berlaku pada skor MENTAH.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import olist_pipeline as op  # noqa: E402,F401  (pickle: Winsorizer)
import modeling  # noqa: E402,F401              (pickle: UnderSampledClassifier)
import joblib  # noqa: E402

META = json.loads((ROOT / "models/model_metadata.json").read_text())
REF = json.loads((ROOT / "data/app/reference.json").read_text())
FEATURES: list[str] = META["features_in_order"]
THRESHOLD: float = META["threshold"]                 # skala skor mentah
SCORE_TYPE: str = META["score_type"]
_SC = META.get("display_scaler")


def load_model():
    return joblib.load(ROOT / "models" / META["model_file"])


def raw_scores(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1] if SCORE_TYPE == "probability" else model.decision_function(X)


def to_display(s) -> np.ndarray:
    """Skor mentah -> skala 0-1 untuk tampilan (monoton, urutan tidak berubah)."""
    s = np.asarray(s, dtype=float)
    return 1 / (1 + np.exp(-(_SC["a"] * s + _SC["b"]))) if _SC else s


DISPLAY_THRESHOLD: float = float(to_display([THRESHOLD])[0])

GLOSSARY = {
    "distance_km": ("Jarak seller–pelanggan (km)", "Dihitung dari centroid kode pos (haversine)."),
    "total_freight": ("Ongkos kirim", "Ongkir tinggi biasanya berkaitan dengan rute jauh atau barang besar."),
    "freight_ratio": ("Rasio ongkir/harga", "Ongkir dibanding harga barang."),
    "payment_value": ("Total pembayaran", "Harga barang + ongkir."),
    "customer_state": ("Negara bagian pelanggan", "Wilayah tujuan; Northeast cenderung lebih sering terlambat."),
    "seller_state": ("Negara bagian seller", "Lokasi asal pengiriman."),
    "customer_lat": ("Lintang pelanggan", "Koordinat tujuan."), "customer_lng": ("Bujur pelanggan", "Koordinat tujuan."),
    "seller_lat": ("Lintang seller", "Koordinat asal."), "seller_lng": ("Bujur seller", "Koordinat asal."),
    "same_state": ("Satu negara bagian", "1 jika seller dan pelanggan di negara bagian yang sama."),
    "same_region": ("Satu region", "1 jika berada di macro-region yang sama."),
    "seller_prior_late_rate": ("Late rate historis seller", "Proporsi order seller yang terlambat sebelum order ini."),
    "seller_prior_orders": ("Riwayat order seller", "Jumlah order seller yang sudah terkirim sebelum order ini."),
    "product_category": ("Kategori produk", "Jenis barang."),
    "avg_product_weight_g": ("Berat rata-rata (g)", "Barang berat lebih sulit dikirim."),
    "total_volume_cm3": ("Total volume (cm³)", "Ukuran paket."),
    "unique_sellers": ("Jumlah seller", "Order multi-seller dikirim terpisah."),
    "unique_products": ("Jumlah produk berbeda", "Variasi produk dalam order."),
    "avg_photos_qty": ("Rata-rata foto produk", "Proksi kelengkapan listing."),
    "purchase_month": ("Bulan pembelian", "Musim belanja; berisiko drift karena data hanya ±2 tahun."),
}

# Kelompok input untuk penjelasan per order (diganti bersama-sama)
GROUPS = {
    "Lokasi pelanggan": ["customer_state", "customer_lat", "customer_lng"],
    "Lokasi seller": ["seller_state", "seller_lat", "seller_lng"],
    "Jarak & rute": ["distance_km", "same_state", "same_region"],
    "Biaya": ["total_freight", "freight_ratio", "payment_value"],
    "Riwayat seller": ["seller_prior_late_rate", "seller_prior_orders"],
    "Produk & isi order": ["product_category", "avg_product_weight_g", "total_volume_cm3", "avg_photos_qty",
                           "unique_products", "unique_sellers"],
    "Bulan pembelian": ["purchase_month"],
}
