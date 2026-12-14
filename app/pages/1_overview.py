"""Overview: ringkasan performa pengiriman dari data historis."""
import streamlit as st

from app.components import charts, ui
from app.utils import core

ui.header("Overview", "Ringkasan performa pengiriman pada pesanan Olist yang sudah diterima pelanggan.")
df = ui.order_filters(core.load_orders(), "ov")
if df.empty:
    st.warning("Tidak ada order pada filter ini. Longgarkan filter di sidebar.")
    st.stop()

late = int(df.is_late_delivery.sum())
n = len(df)
rate = late / n
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Jumlah order", ui.num(n))
c2.metric("Late rate", ui.pct(rate))
c3.metric("On-time rate", ui.pct(1 - rate))
late_df = df[df.is_late_delivery == 1]
c4.metric("Median keterlambatan", f"{late_df.delay_days.median():.0f} hari" if len(late_df) else "–")
rv = df.groupby("is_late_delivery").review_score.mean()
c5.metric("Ulasan: terlambat vs tepat waktu", f"{rv.get(1, float('nan')):.2f} vs {rv.get(0, float('nan')):.2f}".replace(".", ","),
          help="Rata-rata skor ulasan (1–5).")

m = df.groupby("month").is_late_delivery.agg(late_rate="mean", orders="size").reset_index()
m = m[m.orders >= 50]
st.plotly_chart(charts.monthly_trend(m, rate), use_container_width=True)
st.caption("Bulan dengan kurang dari 50 order tidak ditampilkan. Garis putus-putus = late rate pada filter terpilih.")

left, right = st.columns([1, 1.3])
with left:
    st.plotly_chart(charts.outcome_bar(n - late, late), use_container_width=True)
    if len(m):
        top = m.sort_values("late_rate", ascending=False).head(3)
        ui.note("Bulan dengan late rate tertinggi: " + ", ".join(
            f"<b>{r.month:%b %Y}</b> ({ui.pct(r.late_rate)})" for r in top.itertuples()) +
                ". Lonjakan seperti ini membuat performa model bervariasi antarperiode.")
with right:
    reg = charts.rate_table(df, "customer_region")
    st.plotly_chart(charts.vbar_rate(reg.sort_values("late_rate", ascending=False), "customer_region", rate,
                                     "Late rate per region pelanggan"), use_container_width=True)
