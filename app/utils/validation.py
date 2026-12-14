"""Validasi schema dan nilai input (satu order maupun batch CSV).

Aturan:
- ERROR  -> baris ditolak (tidak diprediksi), alasan dicatat.
- WARNING -> baris tetap diprediksi, tetapi pengguna diberi tahu (mis. di luar rentang data training).
Rentang training = min/maks pada data train (70% periode awal).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.utils import core  # noqa: F401  (menyiapkan sys.path)
import olist_pipeline as op

VALID_STATES = sorted(op.STATE_TO_REGION)

REQUIRED = ["customer_state", "seller_state", "product_category", "total_price", "total_freight"]
OPTIONAL_DEFAULTS = {
    "customer_zip_code_prefix": None, "seller_zip_code_prefix": None, "payment_value": np.nan,
    "unique_products": 1, "unique_sellers": 1, "avg_product_weight_g": np.nan, "total_volume_cm3": np.nan,
    "avg_photos_qty": 1, "seller_prior_orders": 0, "seller_prior_late_rate": np.nan,
    "purchase_month": pd.Timestamp.now().month,
}
INPUT_COLUMNS = ["customer_zip_code_prefix", "customer_state", "seller_zip_code_prefix", "seller_state",
                 "product_category", "purchase_month", "total_price", "total_freight", "payment_value", "unique_products",
                 "unique_sellers", "avg_product_weight_g", "total_volume_cm3", "avg_photos_qty",
                 "seller_prior_orders", "seller_prior_late_rate"]

# (min_error, max_error, min_train, max_train): di luar [min_error, max_error] = ERROR; di luar rentang training = WARNING
RANGES = {
    "purchase_month": (1, 12, 1, 12),
    "total_price": (0.01, 100_000, 2.29, 13_440),
    "total_freight": (0, 10_000, 0, 1_002),
    "payment_value": (0, 110_000, 10.07, 13_664),
    "unique_products": (1, 100, 1, 7),
    "unique_sellers": (1, 50, 1, 5),
    "avg_product_weight_g": (1, 200_000, 2, 40_425),
    "total_volume_cm3": (1, 5_000_000, 288, 1_476_000),
    "avg_photos_qty": (0, 50, 0, 20),
    "seller_prior_orders": (0, 100_000, 0, 1_465),
    "seller_prior_late_rate": (0, 1, 0, 1),
}
INTEGER_COLS = ["purchase_month", "unique_products", "unique_sellers", "seller_prior_orders"]


def _zip(v) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "nan", "None"):
        return None
    s = str(v).strip().split(".")[0]
    return s.zfill(5) if s.isdigit() and len(s) <= 5 else "INVALID"


def validate(df: pd.DataFrame, known_categories: set[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Kembalikan (df_bersih dengan kolom 'errors' dan 'warnings', daftar error tingkat schema).

    Error tingkat schema (kolom wajib hilang) menghentikan seluruh proses.
    """
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return df, [f"Kolom wajib tidak ditemukan: {', '.join(missing)}. "
                    f"Kolom wajib: {', '.join(REQUIRED)}."]
    d = df.copy()
    for c, v in OPTIONAL_DEFAULTS.items():
        if c not in d.columns:
            d[c] = v
    errs = [[] for _ in range(len(d))]
    warns = [[] for _ in range(len(d))]

    for c in ["customer_state", "seller_state"]:
        d[c] = d[c].astype(str).str.strip().str.upper()
        for i in np.where(~d[c].isin(VALID_STATES))[0]:
            errs[i].append(f"{c} '{d[c].iat[i]}' bukan kode negara bagian Brasil yang valid")
    d["product_category"] = d["product_category"].astype(str).str.strip().str.lower().replace({"": "unknown", "nan": "unknown"})
    if known_categories:
        for i in np.where(~d["product_category"].isin(known_categories))[0]:
            warns[i].append(f"kategori '{d['product_category'].iat[i]}' belum pernah dilihat model (diperlakukan sebagai kategori langka)")

    for c in ["customer_zip_code_prefix", "seller_zip_code_prefix"]:
        d[c] = d[c].map(_zip)
        for i in np.where(d[c] == "INVALID")[0]:
            errs[i].append(f"{c} harus berupa 5 digit angka")

    for c, (lo, hi, tlo, thi) in RANGES.items():
        raw = d[c]
        num = pd.to_numeric(raw, errors="coerce")
        bad_type = raw.notna() & num.isna() & ~raw.astype(str).str.strip().isin(["", "nan", "None"])
        for i in np.where(bad_type)[0]:
            errs[i].append(f"{c} harus berupa angka")
        d[c] = num
        if c in REQUIRED:
            for i in np.where(num.isna() & ~bad_type)[0]:
                errs[i].append(f"{c} wajib diisi")
        out = num.notna() & ((num < lo) | (num > hi))
        for i in np.where(out)[0]:
            errs[i].append(f"{c}={num.iat[i]:g} di luar batas yang diizinkan ({lo:g}–{hi:g})")
        tw = num.notna() & ~out & ((num < tlo) | (num > thi))
        for i in np.where(tw)[0]:
            warns[i].append(f"{c}={num.iat[i]:g} di luar rentang data training ({tlo:g}–{thi:g}); prediksi kurang andal")
        if c in INTEGER_COLS:
            nonint = num.notna() & (num != np.round(num))
            for i in np.where(nonint)[0]:
                errs[i].append(f"{c} harus bilangan bulat")

    # aturan antar-kolom
    for i in range(len(d)):
        up, us = d["unique_products"].iat[i], d["unique_sellers"].iat[i]
        if pd.notna(up) and pd.notna(us) and us > up:
            errs[i].append("unique_sellers tidak boleh lebih besar dari unique_products")
        po, lr = d["seller_prior_orders"].iat[i], d["seller_prior_late_rate"].iat[i]
        if pd.notna(po) and po == 0 and pd.notna(lr):
            warns[i].append("seller_prior_orders = 0, sehingga seller_prior_late_rate diabaikan (dikosongkan)")
            d.iat[i, d.columns.get_loc("seller_prior_late_rate")] = np.nan
        pv, tp, tf = d["payment_value"].iat[i], d["total_price"].iat[i], d["total_freight"].iat[i]
        if pd.notna(pv) and pd.notna(tp) and pd.notna(tf) and pv < 0.5 * (tp + tf):
            warns[i].append("payment_value jauh lebih kecil dari harga + ongkir (voucher?)")

    d["errors"] = ["; ".join(e) for e in errs]
    d["warnings"] = ["; ".join(w) for w in warns]
    return d, []
