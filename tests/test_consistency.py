"""Uji konsistensi preprocessing training vs inference (panduan 7.4 'Deployment quality').

Skor yang dihasilkan aplikasi dari input mentah (seperti diisi pengguna) harus sama dengan skor
model pada fitur hasil pipeline training. Butuh data/processed/olist_modeling_dataset.csv v1.1.0.
"""
import os

import numpy as np
import pandas as pd
import pytest

os.environ["OLIST_DISABLE_LOG"] = "1"
from app.utils import core, inference  # noqa: E402
from app.utils.validation import INPUT_COLUMNS  # noqa: E402

DATA = core.ROOT / "data/processed/olist_modeling_dataset.csv"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="dataset modeling tidak tersedia (jalankan src/olist_pipeline.py)")


@pytest.fixture(scope="module")
def test_set():
    m = pd.read_csv(DATA, dtype={"customer_zip_code_prefix": str, "seller_zip_code_prefix": str},
                    parse_dates=["order_purchase_timestamp"]).sort_values("order_purchase_timestamp").reset_index(drop=True)
    return m.iloc[int(len(m) * 0.85):].reset_index(drop=True)


def test_app_scores_equal_training_scores(test_set):
    """Seluruh test set (14.471 order nyata) sebagai input mentah: skor app == skor model pada fitur pipeline training."""
    expected = inference.score_raw(test_set[inference.FEATURES])
    res, schema_err = inference.predict_frame(test_set[INPUT_COLUMNS], source="test")
    assert not schema_err
    ok = res.status == "diprediksi"
    assert ok.mean() > 0.999, res.loc[~ok, "errors"].value_counts().head()
    diff = np.abs(res.loc[ok, "raw_score"].astype(float).values - expected[ok.values])
    assert diff.max() < 1e-6, f"selisih maks {diff.max()}"
    assert (res.loc[ok, "flag_late"].astype(int).values == (expected[ok.values] >= inference.THRESHOLD)).all()


def test_reproduces_reported_test_metrics(test_set):
    from sklearn.metrics import average_precision_score
    s = inference.score_raw(test_set[inference.FEATURES])
    pr = average_precision_score(test_set.is_late_delivery, s)
    assert abs(pr - core.load_metadata()["metrics_test"]["pr_auc"]) < 1e-3
