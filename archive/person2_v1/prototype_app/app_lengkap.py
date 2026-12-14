"""Olist Delivery Risk — aplikasi Streamlit (Person 3)."""
import io
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import src.predict as P  # noqa: E402

ROOT = Path(__file__).parent
st.set_page_config(page_title="Olist Delivery Risk", page_icon="📦", layout="wide")

BLUE, RED, GREEN, GREY = "#2F5BEA", "#D92D20", "#1E7A3C", "#98A2B3"
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [BLUE, "#7A9BF5", "#F79009", GREEN, RED]
px.defaults.color_continuous_scale = ["#E9EDFB", BLUE]

st.markdown(
    """
<style>
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg,#2F5BEA 0%,#5B7FF0 55%,#8AA4F7 100%); color:#fff;
       padding:1.4rem 1.8rem; border-radius:16px; margin-bottom:1.2rem;}
.hero h1 {color:#fff; margin:0; font-size:2rem;}
.hero p {margin:.3rem 0 0; opacity:.9;}
.badge {display:inline-block; padding:.45rem 1.1rem; border-radius:999px; font-weight:700; font-size:1.1rem;}
.badge-high {background:#fde8e8; color:#b42318;}
.badge-low  {background:#e6f4ea; color:#1e7a3c;}
.reason {border-left:4px solid #2F5BEA; background:#fff; padding:.6rem .9rem; border-radius:6px; margin:.35rem 0;}
.reason.up {border-color:#D92D20;} .reason.down {border-color:#1E7A3C;}
[data-testid="stMetric"] {background:#fff; border:1px solid #E4E7EC; border-radius:12px; padding:.7rem 1rem;}
.small {font-size:.85rem; opacity:.75;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return P.load_model()


@st.cache_data
def agg(name):
    return pd.read_csv(ROOT / f"data/app/agg_{name}.csv")


model = get_model()
BASE = P.REF["base_rate"]
THR = P.THRESHOLD
M = P.META["metrics_test"]

# ------------------------------------------------------------------ header
st.markdown('<div class="hero"><h1>📦 Olist Delivery Risk</h1>'
            '<p>Prediksi risiko keterlambatan pengiriman saat checkout · XGBoost · data historis Olist 2016–2018</p></div>',
            unsafe_allow_html=True)

tab1, tab5, tab2, tab3, tab7, tab4, tab6 = st.tabs(["🔮 Prediksi Order", "🧪 Simulasi What-if", "📁 Prediksi Batch (CSV)",
                                                    "📊 Dashboard Insight", "🗺️ Peta Brasil", "🧠 Performa Model", "ℹ️ Panduan"])

# ------------------------------------------------------------------ TAB 1
with tab1:
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.subheader("Data order")
        c1, c2 = st.columns(2)
        cust = c1.selectbox("Provinsi pembeli", P.CUST_STATES, index=P.CUST_STATES.index("SP"))
        sell = c2.selectbox("Provinsi penjual", P.SELLER_STATES, index=P.SELLER_STATES.index("SP"))
        cat_default = P.CATEGORIES.index("health_beauty") if "health_beauty" in P.CATEGORIES else 0
        category = st.selectbox("Kategori produk", P.CATEGORIES, index=cat_default)
        cinfo = P.REF["category"][category]

        c3, c4 = st.columns(2)
        price = c3.number_input("Harga barang (BRL)", 1.0, 20000.0, float(max(cinfo["price"], 10)), step=10.0)
        freight = c4.number_input("Ongkir (BRL)", 0.0, 2000.0, 20.0, step=1.0)
        est_days = st.slider(
            "Estimasi hari tiba yang ditampilkan ke pelanggan",
            1, 90, P.default_est_days(sell, cust),
            help="Jumlah hari kalender dari tanggal beli sampai estimasi tiba. Default = median historis rute ini.",
        )

        with st.expander("Detail produk & penjual (opsional)"):
            e1, e2 = st.columns(2)
            n_prod = e1.number_input("Jumlah produk berbeda", 1, 10, 1)
            n_sell = e2.number_input("Jumlah penjual", 1, 5, 1)
            weight = e1.number_input("Rata-rata berat produk (g)", 1.0, 40000.0, float(max(cinfo["w"], 1)), step=100.0)
            volume = e2.number_input("Total volume (cm³)", 1.0, 300000.0, float(max(cinfo["v"], 1)), step=500.0)
            photos = e1.number_input("Rata-rata jumlah foto", 1.0, 20.0, float(max(cinfo["p"], 1)))
            sst = P.REF["seller_state_stats"].get(sell, {})
            prior_n = e2.number_input("Riwayat order penjual", 0, 5000, int(sst.get("prior_orders", 10) or 0))
            prior_late = st.slider(
                "Late rate historis penjual", 0.0, 1.0,
                float(sst.get("prior_late", BASE) if pd.notna(sst.get("prior_late", BASE)) else BASE), 0.01,
                disabled=prior_n == 0,
                help="Dinonaktifkan jika penjual belum punya riwayat (dianggap kosong, ditangani imputer model).",
            )

        go_btn = st.button("Prediksi Risiko", type="primary", width="stretch")

    with right:
        st.subheader("Hasil")
        if go_btn or "last" in st.session_state:
            if go_btn:
                row = pd.DataFrame([dict(
                    customer_state=cust, seller_state=sell, product_category=category, est_days=est_days,
                    total_price=price, total_freight=freight, unique_products=n_prod, unique_sellers=n_sell,
                    avg_product_weight_g=weight, total_volume_cm3=volume, avg_photos_qty=photos,
                    seller_prior_orders=prior_n, seller_prior_late_rate=(prior_late if prior_n > 0 else float("nan")),
                )])
                out = P.predict(model, row)
                st.session_state["row"] = row
                st.session_state["last"] = dict(score=float(out.risk_score.iloc[0]), dist=float(out.distance_km.iloc[0]),
                                                cust=cust, sell=sell, est=est_days)
            r = st.session_state["last"]
            score, flagged = r["score"], r["score"] >= THR

            badge = ('<span class="badge badge-high">⚠️ Risiko terlambat tinggi</span>' if flagged
                     else '<span class="badge badge-low">✅ Risiko terlambat rendah</span>')
            st.markdown(badge, unsafe_allow_html=True)
            st.markdown(f"<div class='small'>Skor risiko {score:.3f} · ambang keputusan {THR:.3f} · jarak ±{r['dist']:,.0f} km</div>",
                        unsafe_allow_html=True)

            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=score, number={"valueformat": ".2f"},
                gauge={"axis": {"range": [0, 1]}, "bar": {"color": RED if flagged else GREEN},
                       "threshold": {"line": {"color": "black", "width": 3}, "value": THR},
                       "steps": [{"range": [0, THR], "color": "rgba(30,122,60,.12)"},
                                 {"range": [THR, 1], "color": "rgba(217,45,32,.12)"}]},
            ))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=0))
            st.plotly_chart(fig, width="stretch")

            # grafik perbandingan late rate historis
            rk = f"{r['sell']}>{r['cust']}"
            rt = P.REF["route_late"].get(rk)
            cs = agg("by_cust_state").set_index("customer_state")
            items = [("Rata-rata semua order", BASE)]
            if r["cust"] in cs.index:
                items.append((f"Pembeli di {r['cust']}", float(cs.loc[r["cust"], "late_rate"])))
            if rt and rt["size"] >= 30:
                items.append((f"Rute {r['sell']}→{r['cust']} (n={int(rt['size'])})", rt["mean"]))
            cmp_df = pd.DataFrame(items, columns=["Segmen", "Late rate"])
            f2 = px.bar(cmp_df, x="Late rate", y="Segmen", orientation="h", text=cmp_df["Late rate"].map("{:.1%}".format),
                        title="Late rate historis: segmen order ini vs rata-rata")
            f2.update_layout(height=230, margin=dict(l=0, r=10, t=40, b=0), yaxis_title=None, xaxis_tickformat=".0%")
            st.plotly_chart(f2, width="stretch")

            # ---------------- penjelasan per fitur
            st.markdown("#### 🔍 Kenapa skornya segini?")
            ex = P.explain(model, st.session_state["row"])
            view = st.radio("Tampilan", ["Per kelompok", "Per fitur"], horizontal=True, label_visibility="collapsed")
            if view == "Per kelompok":
                g = P.explain_grouped(ex).head(8).sort_values("kontribusi")
                xs, ys = g.kontribusi, g.kelompok
            else:
                g = ex.head(10).copy()
                g["label"] = g.apply(lambda r: f"{P.GLOSSARY[r.fitur][0]} = {r.nilai:.4g}" if isinstance(r.nilai, (int, float))
                                     else f"{P.GLOSSARY[r.fitur][0]} = {r.nilai}", axis=1)
                g = g.sort_values("kontribusi")
                xs, ys = g.kontribusi, g.label
            fe = go.Figure(go.Bar(x=xs, y=ys, orientation="h", marker_color=[RED if v > 0 else GREEN for v in xs]))
            fe.update_layout(height=330, margin=dict(l=0, r=10, t=10, b=30), xaxis_title="← menurunkan risiko   |   menaikkan risiko →",
                             template="plotly_white")
            st.plotly_chart(fe, width="stretch")

            ups = ex[ex.kontribusi > 0].head(2)
            downs = ex[ex.kontribusi < 0].head(1)
            for _, rr in ups.iterrows():
                st.markdown(f"<div class='reason up'>⬆️ <b>{P.GLOSSARY[rr.fitur][0]}</b> menaikkan skor. {P.GLOSSARY[rr.fitur][1]}</div>",
                            unsafe_allow_html=True)
            for _, rr in downs.iterrows():
                st.markdown(f"<div class='reason down'>⬇️ <b>{P.GLOSSARY[rr.fitur][0]}</b> menurunkan skor. {P.GLOSSARY[rr.fitur][1]}</div>",
                            unsafe_allow_html=True)
            st.caption("Kontribusi dihitung langsung dari pohon XGBoost (log-odds, relatif terhadap order rata-rata). "
                       "Ini penjelasan atas perilaku model, bukan bukti sebab-akibat.")
        else:
            st.info("Isi data order di kiri, lalu klik **Prediksi Risiko**.")

        st.warning(
            f"**Baca dengan hati-hati.** Kemampuan model membedakan order terlambat masih terbatas "
            f"(ROC-AUC test {M['roc_auc']:.2f}, precision {M['precision_late']:.1%}). Skor adalah indikator risiko relatif, "
            f"bukan probabilitas kalibrasi; gunakan sebagai sinyal awal, bukan keputusan otomatis.",
            icon="ℹ️",
        )

# ------------------------------------------------------------------ TAB 2
with tab2:
    st.subheader("Prediksi banyak order sekaligus")
    req = ["customer_state", "seller_state", "product_category", "est_days", "total_price", "total_freight"]
    opt = {"unique_products": 1, "unique_sellers": 1, "avg_product_weight_g": 1000, "total_volume_cm3": 5000,
           "avg_photos_qty": 2, "seller_prior_orders": 0, "seller_prior_late_rate": None, "payment_value": None}
    st.write("Kolom wajib: " + ", ".join(f"`{c}`" for c in req))
    st.caption("Kolom opsional (diisi default jika kosong): " + ", ".join(f"`{c}`" for c in opt))

    tmpl = pd.DataFrame([
        dict(customer_state="BA", seller_state="SP", product_category="health_beauty", est_days=25, total_price=120, total_freight=45),
        dict(customer_state="SP", seller_state="SP", product_category="toys", est_days=9, total_price=80, total_freight=12),
    ])
    st.download_button("⬇️ Unduh template CSV", tmpl.to_csv(index=False), "template_order.csv", "text/csv")

    up = st.file_uploader("Unggah CSV", type="csv")
    if up:
        raw = pd.read_csv(up)
        miss = [c for c in req if c not in raw.columns]
        if miss:
            st.error(f"Kolom wajib belum ada: {', '.join(miss)}")
        else:
            d = raw.copy()
            for c, v in opt.items():
                if c not in d:
                    d[c] = v
            bad_c = ~d.customer_state.isin(P.CUST_STATES)
            bad_s = ~d.seller_state.isin(P.SELLER_STATES)
            if bad_c.any() or bad_s.any():
                st.warning(f"{int(bad_c.sum() + bad_s.sum())} sel berisi kode provinsi tidak dikenal (koordinat dikosongkan).")
            res = P.predict(model, d)
            res = pd.concat([raw.reset_index(drop=True), res[["distance_km", "risk_score", "flag_late"]].reset_index(drop=True)], axis=1)
            res["label"] = res.flag_late.map({1: "Risiko tinggi", 0: "Risiko rendah"})
            m1, m2, m3 = st.columns(3)
            m1.metric("Jumlah order", f"{len(res):,}")
            m2.metric("Ditandai risiko tinggi", f"{int(res.flag_late.sum()):,}")
            m3.metric("Persentase", f"{res.flag_late.mean():.1%}")
            st.plotly_chart(px.histogram(res, x="risk_score", nbins=30, title="Distribusi skor risiko")
                            .add_vline(x=THR, line_dash="dash", annotation_text="ambang"), width="stretch")
            st.dataframe(res.sort_values("risk_score", ascending=False), width="stretch", height=320)
            st.download_button("⬇️ Unduh hasil", res.to_csv(index=False), "hasil_prediksi.csv", "text/csv")

# ------------------------------------------------------------------ TAB 3
with tab3:
    st.subheader("Insight dari data historis")
    k1, k2, k3 = st.columns(3)
    k1.metric("Order dianalisis", f"{P.REF['n_orders']:,}")
    k2.metric("Late rate keseluruhan", f"{BASE:.2%}")
    rv = agg("review").set_index("is_late_delivery").review_score
    k3.metric("Skor review: tepat waktu vs terlambat", f"{rv[0]:.2f} vs {rv[1]:.2f}")

    a, b = st.columns(2)
    cs = agg("by_cust_state").sort_values("late_rate", ascending=False)
    a.plotly_chart(px.bar(cs, x="customer_state", y="late_rate", hover_data=["orders"],
                          title="Late rate per provinsi pembeli").update_layout(yaxis_tickformat=".0%", xaxis_title=None),
                   width="stretch")
    mo = agg("monthly")
    b.plotly_chart(px.line(mo, x="month", y="late_rate", markers=True, title="Tren late rate bulanan")
                   .update_layout(yaxis_tickformat=".0%", xaxis_title=None), width="stretch")

    c, d = st.columns(2)
    di = agg("by_distance")
    c.plotly_chart(px.bar(di, x="dist_bin", y="late_rate", text=di.late_rate.map("{:.1%}".format),
                          title="Late rate menurut jarak penjual–pembeli (km)").update_layout(yaxis_tickformat=".0%", xaxis_title=None),
                   width="stretch")
    ss = agg("same_state").assign(grup=lambda x: x.same_state.map({0: "Lintas provinsi", 1: "Satu provinsi"}))
    d.plotly_chart(px.bar(ss, x="grup", y="late_rate", text=ss.late_rate.map("{:.1%}".format),
                          title="Satu provinsi vs lintas provinsi").update_layout(yaxis_tickformat=".0%", xaxis_title=None),
                   width="stretch")

    cat = agg("by_category").sort_values("late_rate", ascending=False).head(15)
    st.plotly_chart(px.bar(cat, x="late_rate", y="product_category", orientation="h", hover_data=["orders"],
                           title="15 kategori dengan late rate tertinggi (≥300 order)")
                    .update_layout(yaxis={"autorange": "reversed"}, xaxis_tickformat=".0%", yaxis_title=None, height=480),
                    width="stretch")

# ------------------------------------------------------------------ TAB 4
with tab4:
    st.subheader("Performa model terpilih: XGBoost")
    st.caption(f"Fitur: {len(P.FEATURES)} · split temporal 70/15/15 · threshold dipilih di validation · test dipakai sekali")
    mm = st.columns(5)
    mm[0].metric("PR-AUC", f"{M['pr_auc']:.3f}", f"baseline {M['baseline_pr_auc']:.3f}", delta_color="off")
    mm[1].metric("ROC-AUC", f"{M['roc_auc']:.3f}")
    mm[2].metric("Recall (Late)", f"{M['recall_late']:.1%}")
    mm[3].metric("Precision (Late)", f"{M['precision_late']:.1%}")
    mm[4].metric("F1 (Late)", f"{M['f1_late']:.3f}")

    tr = pd.read_csv(ROOT / "reports/test_results.csv")
    tr = tr[["label", "pr_auc", "roc_auc", "recall_late", "precision_late", "f1_late"]].rename(columns={"label": "Model"})
    st.markdown("**Perbandingan 6 model (test set)**")
    st.dataframe(tr.style.format({c: "{:.3f}" for c in tr.columns[1:]}).highlight_max(subset=tr.columns[1:], color="#d1fadf"),
                 width="stretch", hide_index=True)

    pi_path = ROOT / "reports/permutation_importance.csv"
    if pi_path.exists():
        pi = pd.read_csv(pi_path)
        xcol = [c for c in pi.columns if "mean" in c.lower()] or [pi.columns[1]]
        pi = pi.sort_values(xcol[0], ascending=False).head(12)
        st.plotly_chart(px.bar(pi, x=xcol[0], y=pi.columns[0], orientation="h", title="Permutation importance (top 12)")
                        .update_layout(yaxis={"autorange": "reversed"}, yaxis_title=None), width="stretch")

    for f, cap in [("model_roc_pr_curves.png", "Kurva ROC & PR"), ("model_temporal_stability.png", "Stabilitas temporal")]:
        p = ROOT / "reports/figures" / f
        if p.exists():
            st.image(str(p), caption=cap, width="stretch")

    with st.expander("Model card & batasan"):
        st.markdown((ROOT / "reports/model_card.md").read_text())

# ------------------------------------------------------------------ TAB 5 (What-if)
with tab5:
    st.subheader("Simulasi what-if")
    if "row" not in st.session_state:
        st.info("Jalankan dulu satu prediksi di tab **Prediksi Order**; simulasi memakai order tersebut sebagai titik awal.")
    else:
        base_row = st.session_state["row"].iloc[0].to_dict()
        base_score = float(P.predict(model, pd.DataFrame([base_row])).risk_score.iloc[0])
        st.caption(f"Titik awal: {base_row['seller_state']} → {base_row['customer_state']} · estimasi {int(base_row['est_days'])} hari · "
                   f"ongkir {base_row['total_freight']:.0f} · skor {base_score:.3f} (ambang {THR:.3f})")

        def sweep(var, values):
            d = pd.DataFrame([base_row] * len(values))
            d[var] = list(values)
            return P.predict(model, d).risk_score.values

        a, b = st.columns(2)
        days = list(range(3, 61))
        fa = go.Figure(go.Scatter(x=days, y=sweep("est_days", days), mode="lines", line=dict(color=BLUE, width=3)))
        fa.add_hline(y=THR, line_dash="dash", line_color=RED, annotation_text="ambang")
        fa.add_vline(x=base_row["est_days"], line_dash="dot", line_color=GREY)
        fa.update_layout(title="Jika estimasi hari tiba diubah", xaxis_title="Estimasi hari", yaxis_title="Skor risiko",
                         height=320, margin=dict(l=0, r=10, t=40, b=0))
        a.plotly_chart(fa, width="stretch")

        fr = list(range(0, 201, 5))
        fb = go.Figure(go.Scatter(x=fr, y=sweep("total_freight", fr), mode="lines", line=dict(color="#F79009", width=3)))
        fb.add_hline(y=THR, line_dash="dash", line_color=RED, annotation_text="ambang")
        fb.add_vline(x=base_row["total_freight"], line_dash="dot", line_color=GREY)
        fb.update_layout(title="Jika ongkir diubah", xaxis_title="Ongkir (BRL)", yaxis_title="Skor risiko",
                         height=320, margin=dict(l=0, r=10, t=40, b=0))
        b.plotly_chart(fb, width="stretch")

        # heatmap estimasi x ongkir
        dd, ff = list(range(5, 61, 5)), list(range(0, 201, 20))
        grid = pd.DataFrame([base_row] * (len(dd) * len(ff)))
        grid["est_days"] = [x for x in dd for _ in ff]
        grid["total_freight"] = [y for _ in dd for y in ff]
        z = P.predict(model, grid).risk_score.values.reshape(len(dd), len(ff))
        hm = go.Figure(go.Heatmap(z=z, x=ff, y=dd, colorscale=[[0, "#E6F4EA"], [0.5, "#FEF0C7"], [1, "#FDE8E8"]],
                                  colorbar=dict(title="Skor"), zmid=THR))
        hm.add_trace(go.Contour(z=z, x=ff, y=dd, contours=dict(start=THR, end=THR, size=1, coloring="none"),
                                line=dict(color=RED, width=2), showscale=False, hoverinfo="skip"))
        hm.update_layout(title="Peta skor: estimasi hari × ongkir (garis merah = ambang)",
                         xaxis_title="Ongkir (BRL)", yaxis_title="Estimasi hari", height=380, margin=dict(l=0, r=10, t=40, b=0))
        st.plotly_chart(hm, width="stretch")

        # banding provinsi penjual
        sc = pd.DataFrame([base_row] * len(P.SELLER_STATES))
        sc["seller_state"] = P.SELLER_STATES
        sc["skor"] = P.predict(model, sc).risk_score.values
        sc = sc.sort_values("skor")
        fc = go.Figure(go.Bar(x=sc.seller_state, y=sc.skor, marker_color=[RED if v >= THR else BLUE for v in sc.skor]))
        fc.add_hline(y=THR, line_dash="dash", line_color=RED)
        fc.update_layout(title=f"Jika penjual berasal dari provinsi lain (tujuan {base_row['customer_state']}, estimasi hari tetap)",
                         height=320, margin=dict(l=0, r=10, t=40, b=0), yaxis_title="Skor risiko")
        st.plotly_chart(fc, width="stretch")
        st.caption("Simulasi mengubah satu/dua variabel sambil menahan yang lain tetap. Hubungan di luar rentang data historis "
                   "(misalnya estimasi sangat pendek di rute sangat jauh) tidak boleh dibaca sebagai prediksi yang andal.")

# ------------------------------------------------------------------ TAB 6 (Panduan)
with tab6:
    st.subheader("Cara memakai aplikasi")
    st.markdown(
        """
1. **Prediksi Order** — isi data order, klik *Prediksi Risiko*, lalu baca badge, gauge, dan bagian *Kenapa skornya segini?*.
2. **Simulasi What-if** — ubah estimasi hari, ongkir, atau provinsi penjual untuk melihat bagaimana skor bergeser.
3. **Prediksi Batch** — unggah CSV berisi banyak order, unduh hasilnya.
4. **Dashboard Insight** & **Performa Model** — konteks data dan kualitas model.
"""
    )
    st.subheader("Cara membaca skor")
    st.markdown(
        f"""
- Skor adalah keluaran XGBoost antara 0–1 yang dilatih dengan pembobotan kelas (`scale_pos_weight` ≈ 11,8), sehingga skornya terdorong naik dan **bukan probabilitas kalibrasi**.
  Skor 0,80 tidak berarti 80% kemungkinan terlambat.
- Order ditandai **risiko tinggi** jika skor ≥ **{THR:.3f}** (ambang dipilih pada data validation).
- Pada data test, order yang ditandai hanya terlambat sekitar **{M['precision_late']:.1%}** dari waktu
  (baseline {BASE:.1%}) dan model menangkap **{M['recall_late']:.0%}** order yang benar-benar terlambat.
  Gunakan untuk memprioritaskan pengecekan, bukan untuk keputusan otomatis.
"""
    )
    st.subheader("Kamus fitur")
    gl = pd.DataFrame([(k, v[0], v[1]) for k, v in P.GLOSSARY.items()], columns=["Kode fitur", "Nama", "Keterangan"])
    st.dataframe(gl, hide_index=True, width="stretch")
    st.subheader("Batasan")
    st.markdown(
        "- Hanya order *delivered*; tidak memprediksi pembatalan.\n"
        "- Data 2016–2018, pola keterlambatan bergeser antar periode (*temporal drift*).\n"
        "- Koordinat memakai titik tengah provinsi, jadi jarak hanyalah perkiraan.\n"
        "- `est_days` harus sama dengan estimasi yang ditampilkan ke pelanggan saat checkout."
    )


# ------------------------------------------------------------------ TAB 7 (Peta)
with tab7:
    st.subheader("Peta late rate per provinsi")

    @st.cache_data
    def geo():
        return json.loads((ROOT / "data/app/brazil_states.geojson").read_text())

    c1, c2, c3 = st.columns([1, 1, 1.3])
    sisi = c1.radio("Sisi", ["Pembeli (tujuan)", "Penjual (asal)"], horizontal=True)
    metrik = c2.radio("Warna berdasarkan", ["Late rate", "Jumlah order"], horizontal=True)
    min_n = c3.slider("Minimum order per provinsi", 0, 1000, 100, 50,
                      help="Provinsi dengan order sedikit disembunyikan karena late rate-nya tidak stabil.")

    if sisi.startswith("Pembeli"):
        md, key = agg("by_cust_state").rename(columns={"customer_state": "state"}), "pembeli"
    else:
        md, key = agg("by_seller_state").rename(columns={"seller_state": "state"}), "penjual"
    shown = md[md.orders >= min_n].copy()
    col = "late_rate" if metrik == "Late rate" else "orders"
    shown["Late rate"] = shown.late_rate.map("{:.1%}".format)

    fm = px.choropleth(shown, geojson=geo(), locations="state", featureidkey="id", color=col,
                       hover_name="state", hover_data={"Late rate": True, "orders": ":,", "state": False, col: False},
                       color_continuous_scale=["#E9EDFB", "#7A9BF5", "#D92D20"] if col == "late_rate" else ["#E9EDFB", BLUE])
    fm.update_geos(fitbounds="locations", visible=False)
    fm.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0),
                     coloraxis_colorbar=dict(title="Late rate" if col == "late_rate" else "Order",
                                             tickformat=".0%" if col == "late_rate" else ","))
    st.plotly_chart(fm, width="stretch")
    st.caption(f"{len(shown)} dari {len(md)} provinsi {key} ditampilkan (≥ {min_n} order). Rata-rata nasional {BASE:.2%}.")

    t = shown.sort_values("late_rate", ascending=False)[["state", "orders", "late_rate"]]
    t.columns = ["Provinsi", "Order", "Late rate"]
    st.dataframe(t.style.format({"Late rate": "{:.1%}", "Order": "{:,}"}), hide_index=True, width="stretch")
