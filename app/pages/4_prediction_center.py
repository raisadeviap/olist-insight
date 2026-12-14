"""Prediction Center: prediksi risiko keterlambatan untuk satu order saat checkout."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import ui
from app.utils import core, inference, validation
from app.utils.validation import VALID_STATES

ui.header("Prediction Center", "Masukkan data pesanan pada saat checkout untuk melihat skor risiko keterlambatan.")
CATS = sorted(inference.KNOWN_CATEGORIES)
S = st.session_state

DEFAULTS = {"pc_cust_state": "RJ", "pc_cust_zip": "", "pc_sell_state": "SP", "pc_sell_zip": "", "pc_cat": "bed_bath_table",
            "pc_price": 100.0, "pc_freight": 18.0, "pc_products": 1, "pc_sellers": 1, "pc_weight": None, "pc_volume": None,
            "pc_photos": 2, "pc_prior": 50, "pc_prior_rate": 0.05, "pc_month": pd.Timestamp.now().month}
for k, v in DEFAULTS.items():
    S.setdefault(k, v)


@st.cache_data
def _examples() -> pd.DataFrame:
    return pd.read_csv(core.DATA_APP / "sample_batch.csv", dtype={"customer_zip_code_prefix": str, "seller_zip_code_prefix": str})


def _load_example(row: pd.Series):
    m = {"pc_cust_state": "customer_state", "pc_cust_zip": "customer_zip_code_prefix", "pc_sell_state": "seller_state",
         "pc_sell_zip": "seller_zip_code_prefix", "pc_cat": "product_category", "pc_price": "total_price",
         "pc_freight": "total_freight", "pc_products": "unique_products", "pc_sellers": "unique_sellers",
         "pc_weight": "avg_product_weight_g", "pc_volume": "total_volume_cm3", "pc_photos": "avg_photos_qty",
         "pc_prior": "seller_prior_orders", "pc_prior_rate": "seller_prior_late_rate", "pc_month": "purchase_month"}
    for k, c in m.items():
        v = row[c]
        if k in ("pc_products", "pc_sellers", "pc_photos", "pc_prior", "pc_month"):
            v = int(v)
        elif k in ("pc_price", "pc_freight", "pc_weight", "pc_volume"):
            v = float(v)
        elif k == "pc_prior_rate":
            v = None if pd.isna(v) else float(v)
        S[k] = v


with st.expander("Isi dengan contoh order nyata (test set)"):
    ex = _examples()
    i = st.selectbox("Contoh", range(len(ex)), format_func=lambda i: f"#{i + 1}: {ex.seller_state[i]} → {ex.customer_state[i]}, "
                     f"{ex.product_category[i]}, bulan {ex.purchase_month[i]}")
    st.button("Muat contoh", on_click=_load_example, args=(ex.iloc[i],))

st.markdown("##### 1. Lokasi")
c1, c2, c3, c4 = st.columns(4)
c1.selectbox("Negara bagian pelanggan", VALID_STATES, key="pc_cust_state")
c2.text_input("Kode pos pelanggan (5 digit awal)", key="pc_cust_zip", max_chars=5, placeholder="opsional, mis. 22041",
              help="Diisi agar lokasi presisi. Jika kosong, dipakai titik tengah negara bagian.")
c3.selectbox("Negara bagian seller", VALID_STATES, key="pc_sell_state")
c4.text_input("Kode pos seller (5 digit awal)", key="pc_sell_zip", max_chars=5, placeholder="opsional, mis. 14940")

st.markdown("##### 2. Isi pesanan")
c1, c2, c3, c4 = st.columns(4)
c1.selectbox("Kategori produk utama", CATS, key="pc_cat")
c2.number_input("Jumlah produk berbeda", 1, 100, key="pc_products")
c3.number_input("Jumlah seller", 1, 50, key="pc_sellers")
c4.number_input("Rata-rata foto produk", 0, 50, key="pc_photos")
cs = inference.CATEGORY_STATS.get(S.pc_cat, {})
c1, c2, c3, c4 = st.columns(4)
c1.number_input("Total harga barang (BRL)", 0.01, 100000.0, key="pc_price", step=10.0)
c2.number_input("Total ongkos kirim (BRL)", 0.0, 10000.0, key="pc_freight", step=1.0)
c3.number_input("Rata-rata berat (g)", 1.0, 200000.0, key="pc_weight", step=100.0,
                placeholder=f"otomatis: {cs.get('w', 0):,.0f} g", help="Kosongkan untuk memakai median kategori.")
c4.number_input("Total volume (cm³)", 1.0, 5000000.0, key="pc_volume", step=1000.0,
                placeholder=f"otomatis: {cs.get('v', 0):,.0f} cm³", help="Kosongkan untuk memakai median kategori.")

st.markdown("##### 3. Waktu pembelian dan riwayat seller")
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
c1, c2, c3 = st.columns(3)
c1.selectbox("Bulan pembelian", list(range(1, 13)), key="pc_month", format_func=lambda m: BULAN[m - 1],
             help="Default = bulan saat ini (waktu checkout).")
c2.number_input("Order seller yang sudah terkirim sebelumnya", 0, 100000, key="pc_prior")
c3.number_input("Late rate historis seller (0–1)", 0.0, 1.0, key="pc_prior_rate", step=0.01,
                placeholder="kosong jika belum ada riwayat")

if st.button("Prediksi risiko", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "customer_state": S.pc_cust_state, "customer_zip_code_prefix": S.pc_cust_zip or None,
        "seller_state": S.pc_sell_state, "seller_zip_code_prefix": S.pc_sell_zip or None, "product_category": S.pc_cat,
        "purchase_month": S.pc_month, "total_price": S.pc_price, "total_freight": S.pc_freight, "payment_value": np.nan,
        "unique_products": S.pc_products, "unique_sellers": S.pc_sellers,
        "avg_product_weight_g": np.nan if S.pc_weight is None else S.pc_weight,
        "total_volume_cm3": np.nan if S.pc_volume is None else S.pc_volume, "avg_photos_qty": S.pc_photos,
        "seller_prior_orders": S.pc_prior, "seller_prior_late_rate": np.nan if S.pc_prior_rate is None else S.pc_prior_rate}])
    try:
        res, schema_err = inference.predict_frame(row, source="single")
    except Exception:
        st.error("Terjadi kesalahan saat memproses prediksi. Kesalahan sudah dicatat; coba lagi atau hubungi pengelola aplikasi.")
        st.stop()
    r = res.iloc[0]
    if r.status != "diprediksi":
        st.error("Input tidak valid: " + r.errors)
        st.stop()
    S.pc_result = (row, r)

if "pc_result" in S:
    row, r = S.pc_result
    X, _ = inference.build_features(validation.validate(row, inference.KNOWN_CATEGORIES)[0])
    score, flag = float(r.risk_score), int(r.flag_late)
    THR = inference.DISPLAY_THRESHOLD
    st.divider()
    c1, c2, c3 = st.columns([1.1, 1, 1])
    with c1:
        cls = "badge-high" if flag else "badge-low"
        st.markdown(f'<span class="badge {cls}">{"Risiko tinggi terlambat" if flag else "Di bawah ambang risiko"}</span>',
                    unsafe_allow_html=True)
        st.metric("Skor risiko", f"{score:.3f}".replace(".", ","),
                  help="Skor SVM yang dipetakan ke skala 0–1 (Platt scaling). Bukan probabilitas terkalibrasi.")
        st.caption(f"Ambang {THR:.3f}".replace(".", ",") + ": skor ≥ ambang ditandai berisiko.")
    with c2:
        p = inference.score_percentile(score)
        st.metric("Lebih berisiko daripada", f"{p:.0f}% order", help="Persentase order pada data validation yang skornya lebih rendah. "
                  "Sekitar 18% order validation melewati ambang, sehingga order di bawah ambang pun bisa berada di persentil cukup tinggi.")
        st.metric("Jarak seller–pelanggan", f"{X.distance_km.iat[0]:,.0f} km".replace(",", "."))
    with c3:
        fig = go.Figure(go.Indicator(mode="gauge", value=score, gauge=dict(
            axis=dict(range=[0, 1]), bar=dict(color=ui.LATE if flag else ui.ONTIME, thickness=0.35),
            steps=[dict(range=[0, THR], color="#F1F3F5"), dict(range=[THR, 1], color="#FFE8D9")],
            threshold=dict(line=dict(color="#16113A", width=3), value=THR))))
        fig.update_layout(height=170, margin=dict(l=20, r=20, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
    if r.warnings:
        st.warning("Catatan input: " + r.warnings)

    st.markdown("##### Faktor yang paling memengaruhi skor")
    exp_all = inference.explain_one(row)
    exp = exp_all.iloc[::-1]
    fig = go.Figure(go.Bar(x=exp.kontribusi, y=exp.kelompok, orientation="h",
                           marker_color=[ui.LATE if v > 0 else ui.ONTIME for v in exp.kontribusi],
                           hovertemplate="%{y}<br>perubahan skor %{x:+.3f}<extra></extra>"))
    fig.update_layout(template="olist", height=300, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="selisih skor dibanding order tipikal (oranye = menaikkan risiko, hijau = menurunkan)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("##### Rekomendasi")
    st.caption("Setiap kelompok input diganti dengan nilai order tipikal di data train (SP→SP, bed_bath_table, harga ±85 BRL, "
               "ongkir ±17 BRL, seller dengan riwayat median); selisih skornya menunjukkan pengaruh kelompok tersebut.")
    for rec in inference.recommendations(flag, exp_all):
        st.markdown(f"- {rec}")
    mt = core.load_metadata()["metrics_test"]
    ui.note(f"Model memiliki keterbatasan: di data test hanya {ui.pct(mt['precision_late'])} order yang ditandai berisiko benar-benar "
            f"terlambat (precision), dan model menangkap {ui.pct(mt['recall_late'])} order terlambat (recall). Model tidak memenuhi "
            "kriteria keberhasilan di test, sehingga skor ini hanya bahan pertimbangan, bukan keputusan otomatis.", "warn")
