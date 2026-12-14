"""Batch Prediction: unggah CSV, validasi schema, prediksi, unduh hasil."""
import io

import pandas as pd
import streamlit as st

from app.components import ui
from app.utils import core, inference
from app.utils.validation import INPUT_COLUMNS, RANGES, REQUIRED

MAX_ROWS = 50_000
ui.header("Batch Prediction", "Prediksi banyak order sekaligus dari file CSV.")

with st.expander("Format file dan template", expanded=False):
    spec = pd.DataFrame({"kolom": INPUT_COLUMNS})
    spec["wajib"] = spec.kolom.isin(REQUIRED).map({True: "ya", False: "tidak"})
    spec["aturan"] = spec.kolom.map(lambda c: (f"angka {RANGES[c][0]:g}–{RANGES[c][1]:g}" if c in RANGES else
                                               "kode negara bagian (mis. SP)" if c.endswith("_state") else
                                               "5 digit angka" if "zip" in c else "nama kategori (Inggris)"))
    spec.loc[spec.kolom == "purchase_month", "aturan"] = "1–12 (default: bulan saat ini)"
    st.dataframe(spec, hide_index=True, use_container_width=True)
    st.caption("Kolom lain (mis. order_id) boleh ada dan akan ikut di file hasil. Kolom opsional yang kosong diisi otomatis: "
               "payment_value = harga + ongkir, berat & volume = median kategori, lokasi = titik tengah negara bagian.")
    sample = pd.read_csv(core.DATA_APP / "sample_batch.csv", dtype={"customer_zip_code_prefix": str, "seller_zip_code_prefix": str})
    st.download_button("Unduh template (30 order nyata dari test set)", sample.to_csv(index=False).encode(),
                       "template_batch_olist.csv", "text/csv")

up = st.file_uploader("Unggah file CSV", type=["csv"])
use_sample = st.checkbox("Atau pakai file contoh", value=False)
if not up and not use_sample:
    st.info("Unggah file CSV atau centang 'pakai file contoh' untuk mencoba.")
    st.stop()

try:
    raw = sample.copy() if use_sample and not up else pd.read_csv(
        up, dtype={"customer_zip_code_prefix": str, "seller_zip_code_prefix": str}, sep=None, engine="python")
except Exception as e:
    st.error(f"File tidak dapat dibaca sebagai CSV ({type(e).__name__}). Pastikan file berformat CSV dengan baris header.")
    st.stop()
if raw.empty:
    st.error("File tidak berisi baris data.")
    st.stop()
if len(raw) > MAX_ROWS:
    st.error(f"File berisi {len(raw):,} baris; batas satu kali proses adalah {MAX_ROWS:,} baris. Pecah file menjadi beberapa bagian.")
    st.stop()

with st.spinner(f"Memvalidasi dan memprediksi {len(raw):,} order..."):
    try:
        res, schema_err = inference.predict_frame(raw, source="batch")
    except Exception:
        st.error("Terjadi kesalahan saat memproses file. Kesalahan sudah dicatat di log aplikasi.")
        st.stop()
if schema_err:
    for e in schema_err:
        st.error(e)
    st.stop()

ok = res.status == "diprediksi"
c1, c2, c3, c4 = st.columns(4)
c1.metric("Baris diproses", ui.num(len(res)))
c2.metric("Ditolak (input tidak valid)", ui.num((~ok).sum()))
c3.metric("Ditandai risiko tinggi", ui.num((res.flag_late == 1).sum()))
c4.metric("Proporsi risiko tinggi", ui.pct((res.loc[ok, "flag_late"] == 1).mean()) if ok.any() else "–")
if (~ok).any():
    st.warning(f"{(~ok).sum()} baris ditolak. Alasan ada di kolom 'errors' pada tabel dan file hasil.")
if res.warnings.astype(str).str.len().gt(0).any():
    st.caption(f"{res.warnings.astype(str).str.len().gt(0).sum()} baris memiliki catatan (kolom 'warnings'), tetapi tetap diprediksi.")

front = [c for c in ["order_id"] if c in res.columns] + ["status", "risk_level", "risk_score", "customer_state", "seller_state",
                                                          "product_category", "purchase_month", "distance_km", "errors", "warnings"]
view = res[front + [c for c in res.columns if c not in front and c != "flag_late"]]
st.dataframe(view.sort_values("risk_score", ascending=False, na_position="last"), hide_index=True, use_container_width=True,
             column_config={"risk_score": st.column_config.NumberColumn("risk_score", format="%.3f"),
                            "distance_km": st.column_config.NumberColumn(format="%.0f")})

buf = io.StringIO()
view.to_csv(buf, index=False)
st.download_button("Unduh hasil prediksi (CSV)", buf.getvalue().encode(), "hasil_prediksi_olist.csv", "text/csv", type="primary")
st.caption("risk_score adalah skor SVM pada skala 0–1 (bukan probabilitas terkalibrasi); raw_score adalah skor mentahnya. "
           f"risk_level 'Risiko tinggi' berarti risk_score ≥ {inference.DISPLAY_THRESHOLD:.3f}.")
