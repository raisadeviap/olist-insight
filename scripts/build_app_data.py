"""
Menyiapkan data ringan untuk aplikasi Streamlit (Person 3).

Jalankan dari root project SETELAH `python src/olist_pipeline.py` (dataset v1.1.0 + 9 CSV mentah di data/raw/):
    python scripts/build_app_data.py

Output (semua di data/app/, cukup kecil untuk di-commit ke GitHub):
    orders_slim.parquet         data order untuk Overview, Analytics, Business Insights (dengan filter)
    zip_centroids.csv           centroid kode pos (logika SAMA dengan training) -> fitur lokasi konsisten
    state_centroids.csv         fallback centroid negara bagian (logika SAMA dengan training)
    test_scores.parquet         skor test set 3 model (DT, SVM, KNN) -> Model Comparison interaktif
    explain_baseline.json       nilai 'order tipikal' (train) untuk penjelasan faktor per order
    monitoring_reference.json   distribusi acuan fitur & skor (data train / validation) -> monitoring drift
    sample_batch.csv            contoh file batch (order nyata dari test set, format input aplikasi)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import olist_pipeline as op  # noqa: E402
import modeling  # noqa: E402,F401  (dibutuhkan pickle: UnderSampledClassifier)
import src.predict as P  # noqa: E402

OUT = ROOT / "data" / "app"
OUT.mkdir(parents=True, exist_ok=True)
SELECTED = json.loads((ROOT / "reports/selected_model.json").read_text())["per_algorithm"]

# input yang diisi pengguna (kontrak aplikasi)
INPUT_COLS = ["customer_zip_code_prefix", "customer_state", "seller_zip_code_prefix", "seller_state", "product_category",
              "purchase_month", "total_price", "total_freight", "payment_value", "unique_products", "unique_sellers",
              "avg_product_weight_g", "total_volume_cm3", "avg_photos_qty", "seller_prior_orders", "seller_prior_late_rate"]


def main() -> None:
    dtype = {"customer_zip_code_prefix": str, "seller_zip_code_prefix": str}
    a = pd.read_csv(ROOT / "data/processed/olist_analysis_dataset.csv", dtype=dtype,
                    parse_dates=["order_purchase_timestamp", "order_estimated_delivery_date", "order_delivered_customer_date"])
    m = pd.read_csv(ROOT / "data/processed/olist_modeling_dataset.csv", dtype=dtype, parse_dates=["order_purchase_timestamp"])
    m = m.sort_values("order_purchase_timestamp").reset_index(drop=True)

    # 1. orders_slim ------------------------------------------------------------------
    cols = ["order_purchase_timestamp", "customer_state", "customer_region", "seller_state", "seller_region",
            "seller_id", "product_category", "payment_type", "distance_km", "same_state", "total_price", "total_freight",
            "total_weight_g", "delay_days", "review_score", "is_late_delivery"]
    slim = a[cols + ["avg_product_weight_g", "total_volume_cm3", "payment_value", "seller_prior_late_rate"]].copy()
    for c in ["customer_state", "customer_region", "seller_state", "seller_region", "product_category", "payment_type", "seller_id"]:
        slim[c] = slim[c].astype("category")
    slim.to_parquet(OUT / "orders_slim.parquet", index=False)

    # 2. centroid kode pos & negara bagian: fungsi yang sama dengan pipeline training ---------
    geo = pd.read_csv(ROOT / "data/raw/olist_geolocation_dataset.csv", dtype={"geolocation_zip_code_prefix": str})
    geo["geolocation_zip_code_prefix"] = geo["geolocation_zip_code_prefix"].str.zfill(5)
    zc = op.clean_geolocation(geo)[["zip_code_prefix", "lat", "lng", "geo_state"]]
    zc.to_csv(OUT / "zip_centroids.csv", index=False)
    op.state_centroids(geo).to_csv(OUT / "state_centroids.csv", index=False)

    # 3. skor test set ketiga model (feature set & threshold masing-masing dari notebook 05) -----------
    n = len(m)
    test = m.iloc[int(n * 0.85):].copy()
    val = m.iloc[int(n * 0.70):int(n * 0.85)].copy()
    sc = pd.DataFrame({"order_id": test.order_id.values, "purchase": test.order_purchase_timestamp.values,
                       "y": test[op.TARGET].values})
    for k, v in SELECTED.items():
        mdl = joblib.load(ROOT / "models" / v["file"])
        sc[k] = modeling.get_scores(mdl, test[v["features"]])
    sc.to_parquet(OUT / "test_scores.parquet", index=False)

    # 4. acuan monitoring ---------------------------------------------------------------
    train = m.iloc[:int(n * 0.70)]
    final = P.load_model()
    ref = {"source": "train set (70% periode awal)", "rows": int(len(train)), "numeric": {}, "categorical": {}}
    for c in ["distance_km", "total_freight", "payment_value", "avg_product_weight_g",
              "total_volume_cm3", "seller_prior_orders", "seller_prior_late_rate"]:
        s = train[c].dropna()
        edges = np.unique(np.quantile(s, np.linspace(0, 1, 11)))
        cnt = np.histogram(s, bins=np.r_[-np.inf, edges[1:-1], np.inf])[0]
        ref["numeric"][c] = {"edges": edges[1:-1].tolist(), "props": (cnt / cnt.sum()).tolist(),
                             "min": float(s.min()), "max": float(s.max()), "missing_rate": float(train[c].isna().mean())}
    for c in ["customer_state", "seller_state", "product_category"]:
        ref["categorical"][c] = train[c].value_counts(normalize=True).round(6).to_dict()
    vs = P.to_display(P.raw_scores(final, val[P.FEATURES]))
    edges = np.linspace(0, 1, 11)
    cnt = np.histogram(vs, bins=edges)[0]
    ref["score"] = {"source": "validation set", "edges": edges.tolist(), "props": (cnt / cnt.sum()).tolist(),
                    "flag_rate": float((vs >= P.DISPLAY_THRESHOLD).mean())}
    (OUT / "monitoring_reference.json").write_text(json.dumps(ref, indent=1))

    # 5. order tipikal untuk penjelasan faktor (modus/median data train) ---------------
    med = lambda c: float(train[c].median())  # noqa: E731
    base = {"customer_state": train.customer_state.mode().iat[0], "customer_zip_code_prefix": None,
            "seller_state": train.seller_state.mode().iat[0], "seller_zip_code_prefix": None,
            "product_category": train.product_category.mode().iat[0], "purchase_month": int(train.purchase_month.mode().iat[0]),
            "total_price": med("total_price"), "total_freight": med("total_freight"), "payment_value": med("payment_value"),
            "unique_products": 1, "unique_sellers": 1, "avg_product_weight_g": med("avg_product_weight_g"),
            "total_volume_cm3": med("total_volume_cm3"), "avg_photos_qty": med("avg_photos_qty"),
            "seller_prior_orders": med("seller_prior_orders"), "seller_prior_late_rate": med("seller_prior_late_rate")}
    (OUT / "explain_baseline.json").write_text(json.dumps({"source": "modus/median data train", "values": base}, indent=1))

    # 6. contoh batch: 30 order nyata dari test set -------------------------------------
    sample = test.sample(30, random_state=42)
    sample[["order_id"] + INPUT_COLS].to_csv(OUT / "sample_batch.csv", index=False)
    print("selesai ->", OUT)


if __name__ == "__main__":
    main()
