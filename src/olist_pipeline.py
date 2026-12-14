"""
Olist Insight - Data pipeline (Person 1: Data Analyst & Data Engineer)

Builds the order-level modeling dataset for checkout-time delivery-delay prediction
following CRISP-ML(Q) phase 2 (Data Preparation).

Usage (from project root):
    python src/olist_pipeline.py            # builds data/processed/*.csv

Every step is a pure function so notebooks, Person 2 (ML) and Person 3 (app)
can reuse exactly the same logic.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_VERSION = "1.0.0"
RANDOM_SEED = 42

# --------------------------------------------------------------------------------------
# Constants / documented mappings
# --------------------------------------------------------------------------------------
RAW_FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# Official IBGE macro-regions of Brazil
STATE_TO_REGION = {
    **dict.fromkeys(["AC", "AP", "AM", "PA", "RO", "RR", "TO"], "North"),
    **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "Northeast"),
    **dict.fromkeys(["DF", "GO", "MT", "MS"], "Center-West"),
    **dict.fromkeys(["ES", "MG", "RJ", "SP"], "Southeast"),
    **dict.fromkeys(["PR", "RS", "SC"], "South"),
}

# Two Portuguese categories have no row in the official translation file
EXTRA_CATEGORY_TRANSLATION = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "portable_kitchen_food_preparers",
}

# Brazil bounding box (incl. islands) used to drop invalid geolocation points
BRAZIL_BBOX = {"lat_min": -33.75, "lat_max": 5.27, "lng_min": -73.99, "lng_max": -34.79}

DATE_COLS_ORDERS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

# Columns that must never be model inputs (post-checkout info / identifiers)
FORBIDDEN_FEATURES = [
    "order_delivered_customer_date", "order_delivered_carrier_date", "order_approved_at",
    "order_status", "review_score", "review_comment_message", "review_comment_title",
    "review_creation_date", "review_answer_timestamp", "shipping_limit_date",
    "order_estimated_delivery_date", "order_id", "customer_id", "customer_unique_id",
    "review_id", "seller_id", "product_id",
]

# Final, checkout-time feature schema handed to Person 2
NUMERIC_FEATURES = [
    "customer_lat", "customer_lng", "seller_lat", "seller_lng", "distance_km",
    "same_state", "same_region", "geo_imputed",
    "total_items", "unique_products", "unique_sellers", "n_categories",
    "total_price", "total_freight", "avg_product_price", "max_item_price", "freight_ratio",
    "total_weight_g", "avg_product_weight_g", "total_volume_cm3", "avg_photos_qty",
    "payment_value", "payment_installments", "n_payments", "n_payment_types",
    "purchase_hour", "purchase_dayofweek", "purchase_month", "is_weekend",
    "seller_prior_orders", "seller_prior_late_rate",
]
CATEGORICAL_FEATURES = [
    "customer_state", "customer_region", "seller_state", "seller_region",
    "product_category", "payment_type",
]
# Kept in the CSV for traceability, NOT recommended as model inputs (very high cardinality)
OPTIONAL_HIGH_CARDINALITY = ["customer_zip_code_prefix", "seller_zip_code_prefix"]
ID_AND_SPLIT_COLS = ["order_id", "order_purchase_timestamp"]
TARGET = "is_late_delivery"


# --------------------------------------------------------------------------------------
# 1. Load
# --------------------------------------------------------------------------------------
def load_raw(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Read all nine CSVs. Zip prefixes are read as zero-padded strings."""
    raw_dir = Path(raw_dir)
    zip_cols = {
        "customer_zip_code_prefix": str,
        "seller_zip_code_prefix": str,
        "geolocation_zip_code_prefix": str,
    }
    dfs = {}
    for key, fname in RAW_FILES.items():
        df = pd.read_csv(raw_dir / fname, dtype=zip_cols, encoding="utf-8-sig")
        dfs[key] = df
    for c in DATE_COLS_ORDERS:
        dfs["orders"][c] = pd.to_datetime(dfs["orders"][c], errors="coerce")
    dfs["order_items"]["shipping_limit_date"] = pd.to_datetime(
        dfs["order_items"]["shipping_limit_date"], errors="coerce")
    for c in ["review_creation_date", "review_answer_timestamp"]:
        dfs["reviews"][c] = pd.to_datetime(dfs["reviews"][c], errors="coerce")
    for key, col in [("customers", "customer_zip_code_prefix"), ("sellers", "seller_zip_code_prefix"),
                     ("geolocation", "geolocation_zip_code_prefix")]:
        dfs[key][col] = dfs[key][col].str.zfill(5)
    return dfs


# --------------------------------------------------------------------------------------
# 2. Clean individual tables
# --------------------------------------------------------------------------------------
def clean_products(products: pd.DataFrame, translation: pd.DataFrame) -> pd.DataFrame:
    p = products.copy()
    # fix the misspelled source columns
    p = p.rename(columns={"product_name_lenght": "product_name_length",
                          "product_description_lenght": "product_description_length"})
    tr = dict(zip(translation["product_category_name"], translation["product_category_name_english"]))
    tr.update(EXTRA_CATEGORY_TRANSLATION)
    p["product_category"] = p["product_category_name"].map(tr)
    p.loc[p["product_category_name"].isna(), "product_category"] = "unknown"
    p["product_category"] = p["product_category"].fillna(p["product_category_name"])
    # physical attributes: weight 0 g is physically impossible -> NaN, then impute by category median
    for c in ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]:
        p.loc[p[c] <= 0, c] = np.nan
        p[c] = p[c].fillna(p.groupby("product_category")[c].transform("median"))
        p[c] = p[c].fillna(p[c].median())
    p["product_volume_cm3"] = p["product_length_cm"] * p["product_height_cm"] * p["product_width_cm"]
    p["product_photos_qty"] = p["product_photos_qty"].fillna(0)
    return p


def clean_payments(payments: pd.DataFrame) -> pd.DataFrame:
    pay = payments.copy()
    # installments == 0 is invalid (min 1 payment); treat as 1
    pay.loc[pay["payment_installments"] < 1, "payment_installments"] = 1
    return pay


def clean_geolocation(geo: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates and points outside Brazil, then centroid (median) per zip prefix."""
    g = geo.drop_duplicates().copy()
    b = BRAZIL_BBOX
    inside = g["geolocation_lat"].between(b["lat_min"], b["lat_max"]) & \
        g["geolocation_lng"].between(b["lng_min"], b["lng_max"])
    g = g[inside]
    zip_centroid = (g.groupby("geolocation_zip_code_prefix")
                    .agg(lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median"),
                         geo_state=("geolocation_state", lambda s: s.mode().iat[0]))
                    .reset_index().rename(columns={"geolocation_zip_code_prefix": "zip_code_prefix"}))
    return zip_centroid


def state_centroids(geo: pd.DataFrame) -> pd.DataFrame:
    b = BRAZIL_BBOX
    g = geo[geo["geolocation_lat"].between(b["lat_min"], b["lat_max"]) &
            geo["geolocation_lng"].between(b["lng_min"], b["lng_max"])]
    return (g.groupby("geolocation_state")
            .agg(state_lat=("geolocation_lat", "median"), state_lng=("geolocation_lng", "median"))
            .reset_index().rename(columns={"geolocation_state": "state"}))


def attach_coordinates(df: pd.DataFrame, zip_col: str, state_col: str, prefix: str,
                       zip_centroid: pd.DataFrame, state_centroid: pd.DataFrame) -> pd.DataFrame:
    """Lookup zip centroid; fallback = state centroid. Adds <prefix>_lat/lng and <prefix>_geo_imputed."""
    out = df.merge(zip_centroid[["zip_code_prefix", "lat", "lng"]], how="left",
                   left_on=zip_col, right_on="zip_code_prefix").drop(columns="zip_code_prefix")
    out = out.merge(state_centroid, how="left", left_on=state_col, right_on="state").drop(columns="state")
    out[f"{prefix}_geo_imputed"] = out["lat"].isna().astype(int)
    out[f"{prefix}_lat"] = out["lat"].fillna(out["state_lat"])
    out[f"{prefix}_lng"] = out["lng"].fillna(out["state_lng"])
    return out.drop(columns=["lat", "lng", "state_lat", "state_lng"])


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------------------
# 3. Order-level aggregations (avoid join multiplication)
# --------------------------------------------------------------------------------------
def aggregate_items(items: pd.DataFrame, products: pd.DataFrame, sellers: pd.DataFrame) -> pd.DataFrame:
    """Join items->products->sellers at item level, then aggregate to one row per order.

    Rule for multi-seller / multi-category orders: the *primary* seller and *primary* category
    are those with the largest summed item price within the order (ties -> first alphabetically).
    """
    it = items.merge(products[["product_id", "product_category", "product_weight_g",
                               "product_volume_cm3", "product_photos_qty"]], on="product_id", how="left")
    it = it.merge(sellers[["seller_id", "seller_zip_code_prefix", "seller_state"]], on="seller_id", how="left")

    agg = it.groupby("order_id").agg(
        total_items=("order_item_id", "count"),
        unique_products=("product_id", "nunique"),
        unique_sellers=("seller_id", "nunique"),
        n_categories=("product_category", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        avg_product_price=("price", "mean"),
        max_item_price=("price", "max"),
        total_weight_g=("product_weight_g", "sum"),
        avg_product_weight_g=("product_weight_g", "mean"),
        total_volume_cm3=("product_volume_cm3", "sum"),
        avg_photos_qty=("product_photos_qty", "mean"),
    ).reset_index()

    seller_val = (it.groupby(["order_id", "seller_id", "seller_zip_code_prefix", "seller_state"], as_index=False)
                  ["price"].sum().sort_values(["order_id", "price", "seller_id"], ascending=[True, False, True])
                  .drop_duplicates("order_id").drop(columns="price"))
    cat_val = (it.groupby(["order_id", "product_category"], as_index=False)["price"].sum()
               .sort_values(["order_id", "price", "product_category"], ascending=[True, False, True])
               .drop_duplicates("order_id").drop(columns="price"))
    agg = agg.merge(seller_val, on="order_id", how="left").merge(cat_val, on="order_id", how="left")
    agg["freight_ratio"] = np.where(agg["total_price"] > 0, agg["total_freight"] / agg["total_price"], np.nan)
    return agg


def aggregate_payments(payments: pd.DataFrame) -> pd.DataFrame:
    """One row per order. Primary payment_type = type with the largest paid value."""
    agg = payments.groupby("order_id").agg(
        payment_value=("payment_value", "sum"),
        payment_installments=("payment_installments", "max"),
        n_payments=("payment_sequential", "count"),
        n_payment_types=("payment_type", "nunique"),
    ).reset_index()
    primary = (payments.groupby(["order_id", "payment_type"], as_index=False)["payment_value"].sum()
               .sort_values(["order_id", "payment_value", "payment_type"], ascending=[True, False, True])
               .drop_duplicates("order_id")[["order_id", "payment_type"]])
    return agg.merge(primary, on="order_id", how="left")


def aggregate_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """For analytics only (NOT a feature): latest review score per order."""
    r = reviews.sort_values("review_answer_timestamp").drop_duplicates("order_id", keep="last")
    return r[["order_id", "review_score"]]


# --------------------------------------------------------------------------------------
# 4. Target
# --------------------------------------------------------------------------------------
def make_target(orders: pd.DataFrame) -> pd.DataFrame:
    """is_late_delivery for delivered orders that have both dates.

    Comparison is done at DATE level (calendar day): estimated dates are always stored at 00:00:00,
    so a timestamp comparison would wrongly mark every same-day delivery as late. This matches the
    guide's definition: 'sama dengan atau lebih awal' => On Time (0).
    """
    o = orders.copy()
    valid = (o["order_status"] == "delivered") & o["order_delivered_customer_date"].notna() & \
        o["order_estimated_delivery_date"].notna()
    o = o[valid].copy()
    o[TARGET] = (o["order_delivered_customer_date"].dt.normalize() >
                 o["order_estimated_delivery_date"].dt.normalize()).astype(int)
    # analysis-only columns (never model inputs)
    o["actual_delivery_days"] = (o["order_delivered_customer_date"] - o["order_purchase_timestamp"]).dt.total_seconds() / 86400
    o["estimated_delivery_days"] = (o["order_estimated_delivery_date"] - o["order_purchase_timestamp"]).dt.total_seconds() / 86400
    o["delay_days"] = (o["order_delivered_customer_date"].dt.normalize() -
                       o["order_estimated_delivery_date"].dt.normalize()).dt.days
    return o


# --------------------------------------------------------------------------------------
# 5. Seller history (leakage-safe, point-in-time)
# --------------------------------------------------------------------------------------
def seller_history(df: pd.DataFrame) -> pd.DataFrame:
    """For each order: number of the primary seller's earlier orders that were already DELIVERED
    before this order's purchase timestamp, and the late rate among them.

    Only deliveries completed strictly before checkout are counted, so the feature is
    available at checkout time (no look-ahead). Orders with no history get count 0 and
    rate NaN (Person 2 imputes, e.g. with the training-set global rate).
    """
    ev = df[["seller_id", "order_delivered_customer_date", TARGET]].dropna().sort_values(
        "order_delivered_customer_date")
    ev["cum_n"] = ev.groupby("seller_id").cumcount() + 1
    ev["cum_late"] = ev.groupby("seller_id")[TARGET].cumsum()
    q = df[["order_id", "seller_id", "order_purchase_timestamp"]].dropna().sort_values("order_purchase_timestamp")
    m = pd.merge_asof(q, ev[["seller_id", "order_delivered_customer_date", "cum_n", "cum_late"]],
                      left_on="order_purchase_timestamp", right_on="order_delivered_customer_date",
                      by="seller_id", allow_exact_matches=False, direction="backward")
    m["seller_prior_orders"] = m["cum_n"].fillna(0).astype(int)
    m["seller_prior_late_rate"] = np.where(m["cum_n"] > 0, m["cum_late"] / m["cum_n"], np.nan)
    return m[["order_id", "seller_prior_orders", "seller_prior_late_rate"]]


# --------------------------------------------------------------------------------------
# 5b. Outlier handling (for modeling pipelines - fit on TRAIN only)
# --------------------------------------------------------------------------------------
# Heavy-tailed continuous features: valid extreme values (bulk/furniture orders, long distances).
# Rows are NOT removed (outliers carry a higher late rate); instead cap + log inside the model pipeline.
OUTLIER_CAP_FEATURES = [
    "distance_km", "total_price", "total_freight", "avg_product_price", "max_item_price", "freight_ratio",
    "total_weight_g", "avg_product_weight_g", "total_volume_cm3", "payment_value", "seller_prior_orders",
]
LOG1P_FEATURES = [f for f in OUTLIER_CAP_FEATURES if f != "freight_ratio"] + ["freight_ratio"]

try:
    from sklearn.base import BaseEstimator, TransformerMixin

    class Winsorizer(BaseEstimator, TransformerMixin):
        """Clip each column to [q_low, q_high] quantiles learned in fit() (train data only).

        Works with DataFrames or arrays; NaN is left untouched (imputer handles it).
        Usage in a ColumnTransformer:
            ('num_heavy', Pipeline([('cap', Winsorizer()), ('log', FunctionTransformer(np.log1p)),
                                    ('scale', StandardScaler())]), OUTLIER_CAP_FEATURES)
        """

        def __init__(self, q_low: float = 0.01, q_high: float = 0.99):
            self.q_low = q_low
            self.q_high = q_high

        def fit(self, X, y=None):
            X = pd.DataFrame(X)
            self.lower_ = X.quantile(self.q_low).to_numpy()
            self.upper_ = X.quantile(self.q_high).to_numpy()
            self.n_features_in_ = X.shape[1]
            if hasattr(X, "columns"):
                self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            return self

        def transform(self, X):
            is_df = isinstance(X, pd.DataFrame)
            arr = np.asarray(X, dtype=float).copy()
            arr = np.clip(arr, self.lower_, self.upper_)
            return pd.DataFrame(arr, columns=X.columns, index=X.index) if is_df else arr

        def get_feature_names_out(self, input_features=None):
            return np.asarray(input_features if input_features is not None else self.feature_names_in_, dtype=object)
except ImportError:  # sklearn not installed: data build still works
    Winsorizer = None


# --------------------------------------------------------------------------------------
# 6. Full build
# --------------------------------------------------------------------------------------
def build(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (modeling_df, analysis_df, build_log)."""
    log: dict = {"pipeline_version": PIPELINE_VERSION}
    d = load_raw(raw_dir)
    log["raw_rows"] = {k: int(len(v)) for k, v in d.items()}

    products = clean_products(d["products"], d["category_translation"])
    payments = clean_payments(d["payments"])
    zip_c = clean_geolocation(d["geolocation"])
    st_c = state_centroids(d["geolocation"])

    items_agg = aggregate_items(d["order_items"], products, d["sellers"])
    pay_agg = aggregate_payments(payments)
    rev_agg = aggregate_reviews(d["reviews"])

    labeled = make_target(d["orders"])
    log["labeled_orders"] = int(len(labeled))

    df = (labeled.merge(d["customers"], on="customer_id", how="left")
          .merge(items_agg, on="order_id", how="left")
          .merge(pay_agg, on="order_id", how="left")
          .merge(rev_agg, on="order_id", how="left"))
    assert df["order_id"].is_unique, "join multiplication detected"

    # orders without items cannot be described at checkout -> drop (documented)
    n_before = len(df)
    df = df[df["total_items"].notna()].copy()
    log["dropped_no_items"] = int(n_before - len(df))

    # geolocation
    df = attach_coordinates(df, "customer_zip_code_prefix", "customer_state", "customer", zip_c, st_c)
    df = attach_coordinates(df, "seller_zip_code_prefix", "seller_state", "seller", zip_c, st_c)
    df["geo_imputed"] = ((df["customer_geo_imputed"] + df["seller_geo_imputed"]) > 0).astype(int)
    df["distance_km"] = haversine_km(df["customer_lat"], df["customer_lng"], df["seller_lat"], df["seller_lng"])
    df["customer_region"] = df["customer_state"].map(STATE_TO_REGION)
    df["seller_region"] = df["seller_state"].map(STATE_TO_REGION)
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    df["same_region"] = (df["customer_region"] == df["seller_region"]).astype(int)

    # checkout-time features
    ts = df["order_purchase_timestamp"]
    df["purchase_hour"] = ts.dt.hour
    df["purchase_dayofweek"] = ts.dt.dayofweek  # 0 = Monday
    df["purchase_month"] = ts.dt.month
    df["is_weekend"] = (df["purchase_dayofweek"] >= 5).astype(int)

    # payment missing for 1 order -> fallback documented
    df["payment_type"] = df["payment_type"].fillna("unknown")
    df["payment_value"] = df["payment_value"].fillna(df["total_price"] + df["total_freight"])
    df["payment_installments"] = df["payment_installments"].fillna(1)
    df["n_payments"] = df["n_payments"].fillna(0)
    df["n_payment_types"] = df["n_payment_types"].fillna(0)

    # seller history (point-in-time)
    df = df.merge(seller_history(df), on="order_id", how="left")

    df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
    assert df["order_id"].is_unique

    modeling_cols = ID_AND_SPLIT_COLS + CATEGORICAL_FEATURES + NUMERIC_FEATURES + OPTIONAL_HIGH_CARDINALITY + [TARGET]
    modeling = df[modeling_cols].copy()
    leak = set(modeling.columns) & (set(FORBIDDEN_FEATURES) - set(ID_AND_SPLIT_COLS))
    assert not leak, f"forbidden columns in modeling set: {leak}"

    analysis_cols = modeling_cols + [
        "customer_city", "seller_id", "order_estimated_delivery_date", "order_delivered_customer_date",
        "actual_delivery_days", "estimated_delivery_days", "delay_days", "review_score"]
    analysis = df[list(dict.fromkeys(analysis_cols))].copy()

    log["final_rows"] = int(len(modeling))
    log["late"] = int(modeling[TARGET].sum())
    log["on_time"] = int((modeling[TARGET] == 0).sum())
    log["late_rate"] = round(float(modeling[TARGET].mean()), 5)
    log["geo_imputed_orders"] = int(modeling["geo_imputed"].sum())
    log["purchase_range"] = [str(modeling["order_purchase_timestamp"].min()),
                             str(modeling["order_purchase_timestamp"].max())]
    return modeling, analysis, log


def feature_schema(modeling: pd.DataFrame) -> dict:
    schema = {"pipeline_version": PIPELINE_VERSION, "target": TARGET,
              "id_and_split_columns": ID_AND_SPLIT_COLS,
              "categorical_features": {}, "numeric_features": {},
              "optional_high_cardinality_not_recommended": OPTIONAL_HIGH_CARDINALITY,
              "forbidden_features": FORBIDDEN_FEATURES}
    for c in CATEGORICAL_FEATURES:
        schema["categorical_features"][c] = sorted(modeling[c].dropna().astype(str).unique().tolist())
    for c in NUMERIC_FEATURES:
        s = modeling[c]
        schema["numeric_features"][c] = {"dtype": str(s.dtype), "min": float(s.min()), "max": float(s.max()),
                                         "median": float(s.median()), "n_missing": int(s.isna().sum())}
    return schema


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    modeling, analysis, log = build(root / "data" / "raw")
    out = root / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    modeling.to_csv(out / "olist_modeling_dataset.csv", index=False)
    analysis.to_csv(out / "olist_analysis_dataset.csv", index=False)
    (out / "feature_schema.json").write_text(json.dumps(feature_schema(modeling), indent=2))
    (out / "build_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
