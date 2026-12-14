"""Backend Flask untuk UI web Olist Delivery Risk. Jalankan: python server.py -> http://127.0.0.1:5000"""
import math
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

import src.predict as P

ROOT = Path(__file__).parent
app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="")
model = P.load_model()


def clean(v):
    return None if isinstance(v, float) and math.isnan(v) else v


@app.get("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/options")
def options():
    return jsonify(cust=P.CUST_STATES, sell=P.SELLER_STATES, cats=P.REF["category"], sellers=P.REF["seller_state_stats"],
                   route_est=P.REF["route_est"], base=P.REF["base_rate"], n=P.REF["n_orders"], thr=P.THRESHOLD,
                   metrics=P.META["metrics_test"], n_features=len(P.FEATURES))


@app.get("/api/models")
def models():
    df = pd.read_csv(ROOT / "reports/test_results.csv")
    cols = [c for c in ["label", "pr_auc", "roc_auc", "recall_late", "precision_late", "f1_late"] if c in df.columns]
    return jsonify([{k: clean(v) for k, v in r.items()} for r in df[cols].to_dict("records")])


@app.post("/api/predict")
def predict():
    d = request.get_json(force=True)
    n = int(d.get("prior_n", 0))
    row = pd.DataFrame([dict(
        customer_state=d["cust"], seller_state=d["sell"], product_category=d["cat"], est_days=float(d["est"]),
        total_price=float(d["price"]), total_freight=float(d["freight"]), unique_products=int(d.get("nprod", 1)),
        unique_sellers=int(d.get("nsell", 1)), avg_product_weight_g=float(d["weight"]), total_volume_cm3=float(d["volume"]),
        avg_photos_qty=float(d.get("photos", 2)), seller_prior_orders=n,
        seller_prior_late_rate=float(d["prior_late"]) if n > 0 else float("nan"))])
    out = P.predict(model, row)
    score = float(out.risk_score.iloc[0])
    ex = P.explain(model, row)
    factors = [dict(name=P.GLOSSARY[r.fitur][0], note=P.GLOSSARY[r.fitur][1], value=float(r.kontribusi))
               for r in ex.head(6).itertuples()]
    rt = P.REF["route_late"].get(f"{d['sell']}>{d['cust']}")
    return jsonify(score=score, flag=score >= P.THRESHOLD, thr=P.THRESHOLD, distance=float(out.distance_km.iloc[0]),
                   factors=factors, base=P.REF["base_rate"], route=rt)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
