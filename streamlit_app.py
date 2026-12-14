"""Olist Insight – aplikasi Streamlit (Person 3: Application Developer & Business Analyst).

Jalankan dari root project:
    streamlit run streamlit_app.py

Titik masuk sengaja diletakkan di root (bukan app/app.py) agar nama file tidak bentrok dengan paket `app`,
dan karena Streamlit Community Cloud mencari `streamlit_app.py` secara default.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT / "src"), str(ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import streamlit as st  # noqa: E402

from app.components import ui  # noqa: E402
from app.utils import core  # noqa: E402

st.set_page_config(page_title="Olist Insight – Delivery Risk", page_icon="📦", layout="wide")
ui.setup()

PAGES = ROOT / "app" / "pages"
nav = st.navigation({
    "Dashboard": [
        st.Page(PAGES / "1_overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page(PAGES / "2_analytics.py", title="Analytics", icon=":material/query_stats:"),
        st.Page(PAGES / "6_business_insights.py", title="Business Insights", icon=":material/lightbulb:"),
    ],
    "Model": [
        st.Page(PAGES / "3_model_comparison.py", title="Model Comparison", icon=":material/compare_arrows:"),
        st.Page(PAGES / "4_prediction_center.py", title="Prediction Center", icon=":material/online_prediction:"),
        st.Page(PAGES / "5_batch_prediction.py", title="Batch Prediction", icon=":material/upload_file:"),
    ],
    "Operasional": [
        st.Page(PAGES / "7_monitoring.py", title="Monitoring", icon=":material/monitor_heart:"),
        st.Page(PAGES / "8_about.py", title="Tentang Model", icon=":material/info:"),
    ],
})

meta = core.load_metadata()
with st.sidebar:
    st.markdown("### 📦 Olist Insight")
    st.caption(f"Model aktif: **{meta['model_label']}** · {len(meta['features_in_order'])} fitur · "
               f"threshold {meta['threshold']:.3f}")
    st.caption("Prototype berbasis data historis Olist 2016–2018, bukan sistem logistik real-time.")
    st.divider()

nav.run()
