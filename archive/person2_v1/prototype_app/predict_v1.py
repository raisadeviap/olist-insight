"""Helper prediksi untuk app Streamlit: memuat model + membangun 21 fitur dari input checkout."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import olist_pipeline as op  # noqa: E402  (dibutuhkan joblib untuk Winsorizer)
import joblib  # noqa: E402

META = json.loads((ROOT / "models/model_metadata.json").read_text())
REF = json.loads((ROOT / "data/app/reference.json").read_text())
FEATURES = META["features_in_order"]
THRESHOLD = META["threshold"]

def load_model():
    """Muat model. Jalur utama: preprocessing (joblib) + booster XGBoost format JSON bawaan
    (stabil antar versi/OS). Jika file itu tidak ada, jatuh ke pickle lengkap lama."""
    prep_f, booster_f = ROOT / "models/prep.joblib", ROOT / "models/xgb_booster.json"
    if prep_f.exists() and booster_f.exists():
        from sklearn.pipeline import Pipeline
        from xgboost import XGBClassifier
        clf = XGBClassifier()
        clf.load_model(str(booster_f))
        return Pipeline([("prep", joblib.load(prep_f)), ("clf", clf)])
    return joblib.load(ROOT / "models/best_model.joblib")

STATES = sorted(set(REF["customer_centroid"]) | set(REF["seller_centroid"]))
CUST_STATES = sorted(REF["customer_centroid"])
SELLER_STATES = sorted(REF["seller_centroid"])
CATEGORIES = sorted(REF["category"])

def default_est_days(seller_state, customer_state):
    return int(REF["route_est"].get(f"{seller_state}>{customer_state}", REF["est_days_median"]))

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df berisi kolom input pengguna -> DataFrame 21 fitur sesuai urutan model."""
    d = df.copy()
    cc, sc, cat = REF["customer_centroid"], REF["seller_centroid"], REF["category"]
    d["customer_lat"] = d.customer_state.map(lambda s: cc.get(s, {}).get("customer_lat", np.nan))
    d["customer_lng"] = d.customer_state.map(lambda s: cc.get(s, {}).get("customer_lng", np.nan))
    d["seller_lat"] = d.seller_state.map(lambda s: sc.get(s, {}).get("seller_lat", np.nan))
    d["seller_lng"] = d.seller_state.map(lambda s: sc.get(s, {}).get("seller_lng", np.nan))
    d["distance_km"] = op.haversine_km(d.customer_lat, d.customer_lng, d.seller_lat, d.seller_lng)
    d["same_state"] = (d.customer_state == d.seller_state).astype(int)
    d["same_region"] = (d.customer_state.map(op.STATE_TO_REGION) == d.seller_state.map(op.STATE_TO_REGION)).astype(int)
    d["freight_ratio"] = np.where(d.total_price > 0, d.total_freight / d.total_price, np.nan)
    if "payment_value" not in d or d.payment_value.isna().any():
        pv = d.total_price + d.total_freight
        d["payment_value"] = d["payment_value"].fillna(pv) if "payment_value" in d else pv
    return d[FEATURES]

def predict(model, df: pd.DataFrame) -> pd.DataFrame:
    X = build_features(df)
    score = model.predict_proba(X)[:, 1]
    out = X.copy()
    out["risk_score"] = score
    out["flag_late"] = (score >= THRESHOLD).astype(int)
    return out


# ---------------------------------------------------------------- penjelasan per fitur
import xgboost as xgb  # noqa: E402

_CAT = ["customer_state", "seller_state", "product_category"]

def _origin(name: str) -> str:
    """Nama kolom hasil transform -> nama fitur asli."""
    base = name.split("__", 1)[1]
    if base.startswith("missingindicator_"):
        return base.replace("missingindicator_", "")
    for c in _CAT:
        if base.startswith(c + "_"):
            return c
    return base

def explain(model, df: pd.DataFrame) -> pd.DataFrame:
    """Kontribusi tiap fitur asli (log-odds, via pred_contribs XGBoost) untuk baris pertama df.
    Positif = mendorong skor ke arah 'terlambat'."""
    X = build_features(df.iloc[[0]])
    Z = model.named_steps["prep"].transform(X)
    names = model.named_steps["prep"].get_feature_names_out()
    booster = model.named_steps["clf"].get_booster()
    contrib = booster.predict(xgb.DMatrix(np.asarray(Z, dtype=float), feature_names=list(booster.feature_names or names)),
                              pred_contribs=True)[0]
    agg: dict[str, float] = {}
    for n, v in zip(names, contrib[:-1]):
        agg[_origin(n)] = agg.get(_origin(n), 0.0) + float(v)
    out = pd.DataFrame({"fitur": list(agg), "kontribusi": list(agg.values())})
    out["nilai"] = [X.iloc[0][f] for f in out.fitur]
    out.attrs["bias"] = float(contrib[-1])
    return out.sort_values("kontribusi", key=abs, ascending=False).reset_index(drop=True)

GLOSSARY = {
    "est_days": ("Estimasi hari tiba", "Janji waktu pengiriman ke pelanggan. Estimasi pendek pada rute jauh lebih mudah meleset."),
    "distance_km": ("Jarak penjual–pembeli (km)", "Dihitung dari titik tengah provinsi (haversine)."),
    "total_freight": ("Ongkir", "Ongkir tinggi biasanya berkaitan dengan rute jauh atau barang besar."),
    "freight_ratio": ("Rasio ongkir/harga", "Ongkir dibanding harga barang."),
    "payment_value": ("Total pembayaran", "Harga barang + ongkir."),
    "customer_state": ("Provinsi pembeli", "Wilayah tujuan; Northeast cenderung lebih sering terlambat."),
    "seller_state": ("Provinsi penjual", "Lokasi asal pengiriman."),
    "customer_lat": ("Lintang pembeli", "Koordinat tujuan."), "customer_lng": ("Bujur pembeli", "Koordinat tujuan."),
    "seller_lat": ("Lintang penjual", "Koordinat asal."), "seller_lng": ("Bujur penjual", "Koordinat asal."),
    "same_state": ("Satu provinsi", "1 jika penjual & pembeli di provinsi sama."),
    "same_region": ("Satu wilayah", "1 jika di macro-region yang sama."),
    "seller_prior_late_rate": ("Late rate historis penjual", "Proporsi order penjual yang terlambat sebelum order ini."),
    "seller_prior_orders": ("Riwayat order penjual", "Jumlah order penjual sebelum order ini."),
    "product_category": ("Kategori produk", "Jenis barang."),
    "avg_product_weight_g": ("Berat rata-rata (g)", "Barang berat lebih sulit dikirim."),
    "total_volume_cm3": ("Total volume (cm³)", "Ukuran paket."),
    "unique_sellers": ("Jumlah penjual", "Order multi-penjual dikirim terpisah."),
    "unique_products": ("Jumlah produk berbeda", "Variasi produk dalam order."),
    "avg_photos_qty": ("Rata-rata foto produk", "Proksi kelengkapan listing."),
}

GROUPS = {
    "Lokasi pembeli": ["customer_state", "customer_lat", "customer_lng"],
    "Lokasi penjual": ["seller_state", "seller_lat", "seller_lng"],
    "Jarak & rute": ["distance_km", "same_state", "same_region"],
    "Biaya": ["total_freight", "freight_ratio", "payment_value"],
    "Estimasi tiba": ["est_days"],
    "Riwayat penjual": ["seller_prior_late_rate", "seller_prior_orders"],
    "Produk & isi order": ["product_category", "avg_product_weight_g", "total_volume_cm3",
                           "avg_photos_qty", "unique_products", "unique_sellers"],
}

def explain_grouped(e: pd.DataFrame) -> pd.DataFrame:
    rows = [(g, float(e[e.fitur.isin(fs)].kontribusi.sum())) for g, fs in GROUPS.items()]
    return pd.DataFrame(rows, columns=["kelompok", "kontribusi"]).sort_values("kontribusi", key=abs, ascending=False)
