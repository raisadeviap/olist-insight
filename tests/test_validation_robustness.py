"""Uji validasi input dan robustness inferensi (panduan 7.4: nilai hilang, kategori baru, nilai ekstrem, kombinasi tidak valid)."""
import os

import numpy as np
import pandas as pd

os.environ["OLIST_DISABLE_LOG"] = "1"
from app.utils import inference, monitoring as mon  # noqa: E402
from app.utils.validation import validate  # noqa: E402

BASE = {"customer_state": "RJ", "seller_state": "SP", "product_category": "bed_bath_table",
        "total_price": 120.0, "total_freight": 20.0}


def run(**kw):
    res, err = inference.predict_frame(pd.DataFrame([{**BASE, **kw}]), source="test")
    return res, err


def test_minimal_input_only_required_columns():
    res, err = run()
    assert not err and res.status.iat[0] == "diprediksi"
    assert 0 <= res.risk_score.iat[0] <= 1 and np.isfinite(res.raw_score.iat[0])


def test_missing_required_column_is_schema_error():
    res, err = inference.predict_frame(pd.DataFrame([{k: v for k, v in BASE.items() if k != "total_freight"}]), source="test")
    assert err and "total_freight" in err[0]


def test_invalid_values_are_rejected_not_crashing():
    cases = [dict(customer_state="XX"), dict(purchase_month=13), dict(purchase_month="sepuluh"), dict(total_price=-5),
             dict(purchase_month=2.5), dict(unique_products=1, unique_sellers=3), dict(customer_zip_code_prefix="12ab3"),
             dict(seller_prior_late_rate=1.7)]
    for c in cases:
        res, err = run(**c)
        assert not err and res.status.iat[0] == "ditolak", c
        assert res.errors.iat[0]


def test_unseen_category_and_unknown_zip_give_warning_but_predict():
    res, _ = run(product_category="kategori_baru_2026", customer_zip_code_prefix="00001")
    assert res.status.iat[0] == "diprediksi"
    assert "belum pernah dilihat" in res.warnings.iat[0] and "tidak ditemukan" in res.warnings.iat[0]


def test_missing_optional_values_are_handled():
    res, _ = run(avg_product_weight_g=np.nan, total_volume_cm3=np.nan, seller_prior_late_rate=np.nan,
                 payment_value=np.nan, seller_prior_orders=0)
    assert res.status.iat[0] == "diprediksi" and np.isfinite(res.risk_score.iat[0])


def test_extreme_but_valid_values_warn_and_predict():
    res, _ = run(total_price=90_000, total_freight=9_000, avg_product_weight_g=150_000)
    assert res.status.iat[0] == "diprediksi" and np.isfinite(res.risk_score.iat[0])
    assert "di luar rentang data training" in res.warnings.iat[0]


def test_mixed_batch_keeps_row_alignment():
    rows = pd.DataFrame([BASE, {**BASE, "customer_state": "ZZ"}, {**BASE, "purchase_month": 11}])
    res, _ = inference.predict_frame(rows, source="test")
    assert res.status.tolist() == ["diprediksi", "ditolak", "diprediksi"]
    assert res.risk_score.iloc[[0, 2]].notna().all() and pd.isna(res.risk_score.iat[1])


def test_zip_lowercase_state_and_whitespace_normalised():
    d, _ = validate(pd.DataFrame([{**BASE, "customer_state": " rj ", "customer_zip_code_prefix": "2041"}]))
    assert d.customer_state.iat[0] == "RJ" and d.customer_zip_code_prefix.iat[0] == "02041" and d.errors.iat[0] == ""


def test_latency_single_prediction_under_one_second():
    import time
    inference.get_model()
    t = time.perf_counter()
    run()
    assert time.perf_counter() - t < 1.0


def test_psi_detects_shift():
    ref = {"edges": [10, 20, 30], "props": [0.25, 0.25, 0.25, 0.25]}
    same = pd.Series(np.r_[np.full(25, 5), np.full(25, 15), np.full(25, 25), np.full(25, 35)])
    shifted = pd.Series(np.full(100, 35))
    assert mon.psi_numeric(same, ref) < mon.PSI_WARN
    assert mon.psi_numeric(shifted, ref) > mon.PSI_ALERT
    assert mon.psi_numeric(same.head(5), ref) is None


def test_explanation_groups_and_flag_consistency():
    row = pd.DataFrame([{**BASE, "customer_state": "AL", "seller_state": "SP", "seller_prior_orders": 40, "seller_prior_late_rate": 0.25}])
    res, _ = inference.predict_frame(row, source="test")
    exp = inference.explain_one(row)
    assert set(exp.kelompok) == set(inference.INPUT_GROUPS) and np.isfinite(exp.kontribusi).all()
    # label konsisten antara skala mentah dan skala tampilan
    assert (res.raw_score.iat[0] >= inference.THRESHOLD) == (res.risk_score.iat[0] >= inference.DISPLAY_THRESHOLD)
