"""Uji setiap halaman Streamlit berjalan tanpa exception (Streamlit AppTest)."""
import os

import pytest
from streamlit.testing.v1 import AppTest

os.environ["OLIST_DISABLE_LOG"] = "1"
from pathlib import Path

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
PAGES = ["app/pages/1_overview.py", "app/pages/2_analytics.py", "app/pages/3_model_comparison.py", "app/pages/4_prediction_center.py",
         "app/pages/5_batch_prediction.py", "app/pages/6_business_insights.py", "app/pages/7_monitoring.py", "app/pages/8_about.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page(page).run()
    assert not at.exception, [e.value for e in at.exception]


def test_prediction_center_predicts():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page("app/pages/4_prediction_center.py").run()
    [b for b in at.button if b.label == "Prediksi risiko"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Skor risiko" in m.label for m in at.metric)
    assert at.session_state["pc_result"][1].status == "diprediksi"


def test_prediction_center_example_and_zip():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page("app/pages/4_prediction_center.py").run()
    [b for b in at.button if b.label == "Muat contoh"][0].click().run()
    assert at.session_state["pc_cust_zip"]  # contoh nyata membawa kode pos
    [b for b in at.button if b.label == "Prediksi risiko"][0].click().run()
    assert not at.exception


def test_batch_with_sample_file():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page("app/pages/5_batch_prediction.py").run()
    at.checkbox[0].check().run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {m.label: m.value for m in at.metric}
    assert labels["Baris diproses"] == "30"
