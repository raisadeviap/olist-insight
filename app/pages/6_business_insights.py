"""Business Insights: temuan utama dan rekomendasi untuk pengambil keputusan."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, ui
from app.utils import core

ui.header("Business Insights", "Pola keterlambatan dan faktor prediktif, diterjemahkan menjadi rekomendasi operasional.")
df = core.load_orders()
overall = df.is_late_delivery.mean()
reg = charts.rate_table(df, "customer_region").set_index("customer_region")
st_ = charts.rate_table(df, "customer_state", min_n=300).sort_values("late_rate", ascending=False)
same = df.groupby("same_state").is_late_delivery.mean()
far = df[df.distance_km > 2000].is_late_delivery.mean()
near = df[df.distance_km < 100].is_late_delivery.mean()
cat = charts.rate_table(df, "product_category", min_n=300).sort_values("late_rate", ascending=False)
sel = charts.rate_table(df, "seller_id", min_n=50)
bad_sel = sel[sel.late_rate > 2 * overall]
bad_share = df.seller_id.isin(bad_sel.seller_id).mean()
rv = df.groupby("is_late_delivery").review_score.mean()
rev = df.dropna(subset=["review_score"])
one_star = rev.assign(s1=rev.review_score == 1).groupby("is_late_delivery").s1.mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Late rate keseluruhan", ui.pct(overall))
c2.metric("Region paling berisiko", "Northeast", f"{ui.pct(reg.loc['Northeast', 'late_rate'])}", delta_color="inverse")
c3.metric("Order > 2.000 km", ui.pct(far), f"vs {ui.pct(near)} untuk < 100 km", delta_color="off")
c4.metric("Ulasan bintang 1 (terlambat)", ui.pct(one_star.get(1, 0)), f"vs {ui.pct(one_star.get(0, 0))} tepat waktu", delta_color="off")

st.subheader("Temuan utama")
INSIGHTS = [
    ("Keterlambatan merusak kepuasan pelanggan.",
     f"Rata-rata ulasan order terlambat {rv.get(1):.2f} dibanding {rv.get(0):.2f} untuk order tepat waktu; ".replace(".", ",")
     + f"{ui.pct(one_star.get(1, 0))} order terlambat diberi bintang 1."),
    ("Wilayah tujuan adalah sumber risiko terbesar.",
     f"Northeast {ui.pct(reg.loc['Northeast', 'late_rate'])} dan North {ui.pct(reg.loc['North', 'late_rate'])}, "
     f"sedangkan Southeast {ui.pct(reg.loc['Southeast', 'late_rate'])}. Negara bagian tertinggi (≥ 300 order): " +
     ", ".join(f"{r.customer_state} {ui.pct(r.late_rate)}" for r in st_.head(4).itertuples()) + "."),
    ("Jarak dan lintas negara bagian menaikkan risiko.",
     f"Late rate naik dari {ui.pct(near)} (< 100 km) ke {ui.pct(far)} (> 2.000 km). Order antarnegara bagian "
     f"{ui.pct(same.get(0))} vs {ui.pct(same.get(1))} dalam negara bagian yang sama."),
    ("Sebagian kecil seller menyumbang risiko berulang.",
     f"{len(bad_sel)} seller (≥ 50 order) punya late rate lebih dari 2× rata-rata; mereka menangani {ui.pct(bad_share)} order."),
    ("Kategori produk berpengaruh moderat.",
     "Kategori tertinggi (≥ 300 order): " + ", ".join(f"{r.product_category} {ui.pct(r.late_rate)}" for r in cat.head(4).itertuples()) +
     f"; terendah {cat.iloc[-1].product_category} {ui.pct(cat.iloc[-1].late_rate)}."),
    ("Risiko berubah antarperiode.",
     "Lonjakan terjadi pada November 2017 dan Februari–Maret 2018, lalu turun tajam pada pertengahan 2018. "
     "Model perlu dievaluasi ulang secara berkala."),
]
for title, body in INSIGHTS:
    st.markdown(f'<div class="insight"><b>{title}</b><br>{body}</div>', unsafe_allow_html=True)

st.subheader("Faktor prediktif menurut model")
pi = core.load_csv("permutation_importance.csv").sort_values("penurunan_PR_AUC").tail(10)
from src.predict import GLOSSARY  # noqa: E402
pi["label"] = pi.fitur.map(lambda f: GLOSSARY.get(f, (f, ""))[0])
fig = go.Figure(go.Bar(x=pi.penurunan_PR_AUC, y=pi.label, orientation="h", marker_color=ui.PRIMARY,
                       error_x=dict(type="data", array=pi["std"], color="#ADB5BD"),
                       hovertemplate="%{y}<br>penurunan PR-AUC %{x:.4f}<extra></extra>"))
fig.update_layout(template="olist", height=380, margin=dict(l=10, r=10, t=45, b=10),
                  title=dict(text="Permutation importance (validation): seberapa besar PR-AUC turun bila fitur diacak", x=0))
st.plotly_chart(fig, use_container_width=True)
top = pi.sort_values("penurunan_PR_AUC", ascending=False).label.head(5).tolist()
st.caption(f"Model {core.load_metadata()['model_label']} paling bergantung pada: {', '.join(top)}. Lokasi seller dan pelanggan, "
           "riwayat keterlambatan seller, dan jarak menjadi sinyal utama. Importance menunjukkan apa yang dipakai model, "
           "bukan hubungan sebab-akibat.")

st.subheader("Rekomendasi")
RECS = pd.DataFrame([
    ("Operasional logistik", "Prioritaskan penjemputan dan pilih layanan kurir lebih cepat untuk order yang ditandai berisiko, "
     "terutama tujuan Northeast dan rute > 1.000 km.", "Turunnya late rate pada order berisiko"),
    ("Tim produk / checkout", "Tinjau rumus estimasi tiba untuk rute jauh dan tujuan Northeast; tambahkan buffer saat musim belanja.",
     "Proporsi order terlambat per rute"),
    ("Manajemen seller", "Pantau seller dengan late rate historis > 2× rata-rata; beri pengingat batas penyerahan ke kurir.",
     "Late rate seller dalam pemantauan"),
    ("Customer service", "Kirim pembaruan status proaktif untuk order berisiko sebelum melewati estimasi.",
     "Skor ulasan order terlambat"),
    ("Tim data", "Evaluasi ulang model setiap bulan dengan label terbaru (lihat halaman Monitoring).",
     "Recall dan PR-AUC pada data terbaru"),
], columns=["Pihak", "Rekomendasi", "Indikator keberhasilan"])
st.table(RECS.set_index("Pihak"))
ui.note("Rekomendasi bersumber dari pola historis 2016–2018. Model prediksi tidak memenuhi kriteria keberhasilan di data test "
        "(precision ±4,6%), sehingga skornya hanya bahan prioritas. "
        "Jangan dipakai untuk menolak order atau menghukum seller secara otomatis.", "warn")
