"""Analytics: eksplorasi data historis (wilayah, seller, kategori, jarak, freight, distribusi)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, ui
from app.utils import core

ui.header("Analytics", "Eksplorasi pola keterlambatan pada data historis. Semua temuan bersifat asosiasi, bukan sebab-akibat.")
df = ui.order_filters(core.load_orders(), "an")
if df.empty:
    st.warning("Tidak ada order pada filter ini.")
    st.stop()
overall = df.is_late_delivery.mean()

t1, t2, t3, t4, t5, t6 = st.tabs(["Wilayah", "Seller", "Kategori", "Jarak", "Freight & berat", "Distribusi keterlambatan"])

with t1:
    g = charts.rate_table(df, "customer_state")
    st.plotly_chart(charts.choropleth(g, core.load_geojson(), overall), use_container_width=True)
    min_n = st.slider("Minimal order per negara bagian", 0, 500, 100, 50, key="an_state_min")
    st.plotly_chart(charts.hbar_rate(g[g.orders >= min_n], "customer_state", overall,
                                     "Late rate per negara bagian pelanggan (oranye = > 1,5× rata-rata)"), use_container_width=True)

with t2:
    ss = charts.rate_table(df, "seller_state", min_n=100)
    st.plotly_chart(charts.hbar_rate(ss, "seller_state", overall, "Late rate per negara bagian seller (≥ 100 order)"),
                    use_container_width=True)
    st.markdown("**Seller dengan late rate tertinggi**")
    k = st.slider("Minimal order per seller", 20, 300, 50, 10, key="an_seller_min")
    sel = charts.rate_table(df, "seller_id", min_n=k).sort_values("late_rate", ascending=False).head(15)
    sel = sel.merge(df.groupby("seller_id", observed=True).seller_state.first().reset_index(), on="seller_id")
    sel["seller"] = sel.seller_id.astype(str).str[:8] + "… (" + sel.seller_state.astype(str) + ")"
    st.dataframe(sel[["seller", "orders", "late_rate"]].rename(columns={"seller": "Seller (ID singkat)", "orders": "Order",
                                                                        "late_rate": "Late rate"}),
                 hide_index=True, use_container_width=True,
                 column_config={"Late rate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    st.caption(f"{(charts.rate_table(df, 'seller_id', min_n=k).late_rate > 2 * overall).sum()} seller (≥ {k} order) "
               f"memiliki late rate lebih dari 2× rata-rata.")

with t3:
    k = st.slider("Minimal order per kategori", 50, 1000, 300, 50, key="an_cat_min")
    cat = charts.rate_table(df, "product_category", min_n=k)
    n_show = st.radio("Tampilkan", ["10 tertinggi & 10 terendah", "Semua"], horizontal=True, key="an_cat_show")
    if n_show != "Semua" and len(cat) > 20:
        cat = pd.concat([cat.nsmallest(10, "late_rate"), cat.nlargest(10, "late_rate")])
    st.plotly_chart(charts.hbar_rate(cat, "product_category", overall, f"Late rate per kategori (≥ {k} order)"),
                    use_container_width=True)

with t4:
    bins = [0, 100, 300, 600, 1000, 1500, 2000, 5000]
    labels = ["<100", "100–300", "300–600", "600–1.000", "1.000–1.500", "1.500–2.000", ">2.000"]
    d = df.assign(jarak=pd.cut(df.distance_km, bins, labels=labels, include_lowest=True))
    st.plotly_chart(charts.vbar_rate(charts.rate_table(d, "jarak"), "jarak", overall, "Late rate per jarak seller–pelanggan",
                                     "jarak (km)"), use_container_width=True)
    c1, c2 = st.columns(2)
    same = df.groupby("same_state").is_late_delivery.mean()
    c1.metric("Late rate – dalam negara bagian yang sama", ui.pct(same.get(1, float("nan"))))
    c2.metric("Late rate – antarnegara bagian", ui.pct(same.get(0, float("nan"))))

with t5:
    c1, c2 = st.columns(2)
    for col, label, box in [("total_freight", "ongkos kirim", c1), ("total_weight_g", "berat total", c2)]:
        q = pd.qcut(df[col], 5, duplicates="drop")
        g = df.assign(kuintil=q).groupby("kuintil", observed=True).is_late_delivery.agg(late_rate="mean", orders="size").reset_index()
        g["kuintil"] = [f"Q{i + 1}<br>{iv.left:,.0f}–{iv.right:,.0f}" for i, iv in enumerate(g.kuintil)]
        box.plotly_chart(charts.vbar_rate(g, "kuintil", overall, f"Late rate per kuintil {label}"), use_container_width=True)

with t6:
    late = df[df.is_late_delivery == 1].delay_days.clip(upper=40)
    fig = go.Figure(go.Histogram(x=late, xbins=dict(start=0.5, end=40.5, size=1), marker_color=ui.LATE))
    fig.update_layout(template="olist", height=340, margin=dict(l=10, r=10, t=50, b=10),
                      title=dict(text="Berapa hari order terlambat melewati estimasi (dipotong di 40)", x=0),
                      xaxis_title="hari terlambat", yaxis_title="order", bargap=0.05)
    st.plotly_chart(fig, use_container_width=True)
    early = df[df.is_late_delivery == 0].delay_days
    st.caption(f"Order tepat waktu rata-rata tiba {abs(early.median()):.0f} hari lebih awal dari estimasi (median). "
               f"Order terlambat: median {df[df.is_late_delivery == 1].delay_days.median():.0f} hari setelah estimasi.")
