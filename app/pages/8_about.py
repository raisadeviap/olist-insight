"""Tentang Model: model card, kontrak input, dan keterbatasan."""
import pandas as pd
import streamlit as st

from app.components import ui
from app.utils import core

ui.header("Tentang Model", "Ringkasan model aktif, data, dan keterbatasannya.")
meta = core.load_metadata()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", meta["model_label"])
c2.metric("Jumlah fitur", len(meta["features_in_order"]))
c3.metric("Threshold", f"{meta['threshold']:.3f}")
c4.metric("PR-AUC test", f"{meta['metrics_test']['pr_auc']:.3f}", f"baseline {meta['metrics_test']['baseline_pr_auc']:.3f}",
          delta_color="off")
k = meta["success_criteria"]
st.caption(f"Kriteria keberhasilan (ditetapkan sebelum evaluasi): recall ≥ {k['recall_late_min']}, lift PR-AUC ≥ {k['pr_auc_lift_min']}×. "
           f"Validation: {'terpenuhi' if meta['meets_criteria']['validation'] else 'tidak terpenuhi'} · "
           f"Test: {'terpenuhi' if meta['meets_criteria']['test'] else 'tidak terpenuhi'}. Protokol: reports/experiment_protocol.md")
st.markdown(f"**Hyperparameter:** `{meta['best_params']}` · **Threshold (skor mentah):** {meta['threshold']:.4f} "
            f"({meta['threshold_rule']}, dipilih di validation)")

st.subheader("Data dan pembagian")
st.dataframe(pd.DataFrame(meta["split"]), hide_index=True, use_container_width=True)
st.subheader("Fitur model")
from src.predict import GLOSSARY  # noqa: E402
feat = pd.DataFrame({"fitur": meta["features_in_order"]})
feat["arti"] = feat.fitur.map(lambda f: GLOSSARY.get(f, (f, ""))[0])
feat["keterangan"] = feat.fitur.map(lambda f: GLOSSARY.get(f, ("", ""))[1])
feat["sumber"] = feat.fitur.map(lambda f: "dihitung aplikasi" if f in
                                ["customer_lat", "customer_lng", "seller_lat", "seller_lng", "distance_km", "same_state",
                                 "same_region", "freight_ratio"] else "input pengguna (bulan: default bulan checkout)" if f == "purchase_month"
                                else "input pengguna")
st.dataframe(feat, hide_index=True, use_container_width=True)
st.subheader("Model card")
card = core.REPORTS / "model_card.md"
if card.exists():
    with st.expander("Buka model card"):
        st.markdown(card.read_text())
st.subheader("Lingkungan")
st.json(meta["environment"], expanded=False)
