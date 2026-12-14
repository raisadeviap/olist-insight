"""Olist Delivery Risk: UI Streamlit bergaya landing page (referensi Py.zip). Dashboard & peta: app_lengkap.py"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import src.predict as P

ROOT = Path(__file__).parent
st.set_page_config(page_title="Olist Delivery Risk", page_icon="📦", layout="wide")
PU, RED, GRN = "#6D28D9", "#D92D20", "#1E7A3C"
BASE, THR, M = P.REF["base_rate"], P.THRESHOLD, P.META["metrics_test"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"],.stApp{font-family:'Plus Jakarta Sans',system-ui,sans-serif}
header[data-testid="stHeader"]{background:transparent}.block-container{max-width:1120px;padding-top:0}
.nav{display:flex;align-items:center;justify-content:space-between;padding:14px 0;border-bottom:1px solid #e8e4f5;margin-bottom:8px}
.logo{display:flex;gap:10px;align-items:center}.logo i{width:36px;height:36px;border-radius:10px;background:#6D28D9;display:grid;place-items:center;font-style:normal}
.logo b{display:block;font-size:15px;line-height:1.1}.logo small{font-size:9px;letter-spacing:.12em;color:#6D28D9;font-weight:700}
.nav ul{display:flex;gap:24px;list-style:none;margin:0;padding:0;font-size:13px;font-weight:500}.nav a{color:#16113A!important;text-decoration:none}
.btn{display:inline-block;padding:10px 20px;border-radius:10px;font-weight:700;font-size:13px;border:1px solid #e8e4f5;background:#fff;color:#16113A!important;text-decoration:none;margin-right:10px}
.btn.p{background:#6D28D9;color:#fff!important;border-color:#6D28D9;box-shadow:0 8px 20px -8px rgba(109,40,217,.6)}
.hero h1{font-size:50px;line-height:1.08;font-weight:800;letter-spacing:-.02em;margin:48px 0 0}.hero h1 em{font-style:normal;color:#6D28D9}
.hero p{color:#6b6788;margin:16px 0 24px;max-width:520px}
.stat{display:inline-block;margin:30px 36px 0 0}.stat b{display:block;font-size:24px;color:#6D28D9}.stat small{font-size:10px;letter-spacing:.08em;color:#6b6788;text-transform:uppercase}
.vis{margin-top:48px;background:linear-gradient(140deg,#f3edff,#e4d9ff);border-radius:24px;padding:26px;box-shadow:0 30px 60px -30px rgba(109,40,217,.45)}
.fl{background:#fff;border-radius:14px;padding:14px 16px;box-shadow:0 10px 30px -12px rgba(22,17,58,.25);font-size:12px;margin-bottom:14px}.fl b{display:block;font-size:13px}.fl span{color:#6b6788}
.tag{display:table;margin:64px auto 6px;background:#f3edff;color:#6D28D9;font-size:10px;font-weight:800;letter-spacing:.12em;padding:6px 14px;border-radius:99px}
h2{text-align:center;font-weight:800!important}.sub{text-align:center;color:#6b6788;max-width:640px;margin:0 auto 28px;font-size:14px}
.card{background:#fff;border:1px solid #e8e4f5;border-radius:18px;padding:22px;height:100%;box-shadow:0 12px 30px -20px rgba(22,17,58,.25)}
.card i{width:38px;height:38px;border-radius:10px;background:#f3edff;display:grid;place-items:center;font-style:normal;margin-bottom:12px}
.card h3{font-size:15px;margin:0 0 6px}.card p{font-size:13px;color:#6b6788;margin:0}
.step small{font-size:10px;color:#6D28D9;font-weight:800;letter-spacing:.1em}.step b{display:block;font-size:14px}.step span{font-size:12px;color:#6b6788}
.sum{background:#fff;border:1px solid #e8e4f5;border-radius:18px;padding:20px;box-shadow:0 20px 40px -24px rgba(109,40,217,.4)}
.row{display:flex;justify-content:space-between;font-size:13px;padding:7px 0;border-bottom:1px dashed #e8e4f5}.row span{color:#6b6788}
.res{margin-top:14px;border-radius:14px;padding:16px;background:linear-gradient(120deg,#f3edff,#fff);border:1px solid #e8e4f5}
.res small{font-size:10px;letter-spacing:.1em;color:#6b6788;font-weight:700}.res h4{font-size:18px;margin:2px 0 8px}
.bar{position:relative;height:10px;border-radius:99px;background:#ece8f8;margin:12px 0 6px}.bar i{position:absolute;inset:0 auto 0 0;border-radius:99px}.bar u{position:absolute;top:-4px;bottom:-4px;width:2px;background:#16113A}
.meta{display:flex;justify-content:space-between;font-size:11px;color:#6b6788}
.fac{display:flex;align-items:center;gap:8px;font-size:12px;margin:6px 0}.fac span{flex:1}.fac b{width:90px;height:6px;border-radius:9px;background:#eee;position:relative;overflow:hidden}.fac b i{position:absolute;top:0;bottom:0}
.warn{font-size:11px;color:#6b6788;margin-top:12px}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px}
.stButton>button{border-radius:10px;font-weight:600}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return P.load_model()


model = get_model()

# ------------------------------------------------------------ navbar + hero
st.markdown("""<div class="nav"><div class="logo"><i>📦</i><div><b>OLIST-RISK</b><small>AI LOGISTICS PLATFORM</small></div></div>
<ul><li><a href="#tentang" target="_self">Tentang</a></li><li><a href="#fitur" target="_self">Fitur</a></li><li><a href="#model" target="_self">Model</a></li><li><a href="#uji-prediksi" target="_self">Uji Prediksi</a></li></ul>
<a class="btn p" href="#uji-prediksi" target="_self" style="margin:0">Coba Prediksi →</a></div>""", unsafe_allow_html=True)

h1, h2c = st.columns([1.15, 1], gap="large")
with h1:
    st.markdown(f"""<div class="hero"><h1>Antisipasi Keterlambatan Pengiriman dengan <em>Kecerdasan Buatan</em></h1>
<p>Prediksi risiko pesanan terlambat sejak checkout berdasarkan rute, ongkir, estimasi tiba, dan riwayat penjual, lengkap dengan penjelasan faktor penyebabnya.</p>
<a class="btn p" href="#uji-prediksi" target="_self">✦ Mulai Analisis Order</a><a class="btn" href="#model" target="_self">📊 Lihat Metrik & Model</a><br>
<div class="stat"><b>{P.REF['n_orders']:,}</b><small>Order historis</small></div><div class="stat"><b>{BASE:.2%}</b><small>Late rate dasar</small></div>
<div class="stat"><b>{len(P.FEATURES)}</b><small>Fitur model</small></div></div>""", unsafe_allow_html=True)
with h2c:
    st.markdown(f"""<div class="vis"><div class="fl"><b>Status Sistem</b><span>Inferensi XGBoost aktif</span></div>
<div class="fl"><b>PR-AUC Test {M['pr_auc']:.3f}</b><span>dibanding baseline {M['baseline_pr_auc']:.3f}</span></div>
<div class="fl" style="margin:0"><b>Ambang keputusan {THR:.3f}</b><span>skor ≥ ambang ditandai berisiko</span></div></div>""", unsafe_allow_html=True)

# ------------------------------------------------------------ tentang & fitur
st.markdown('<span class="tag">TENTANG SISTEM</span>', unsafe_allow_html=True)
st.header("Menjawab Tantangan Keterlambatan E-Commerce", anchor="tentang")
st.markdown('<p class="sub">Pengiriman lintas provinsi di Brasil membuat sebagian order tiba melewati estimasi. Proyek ini memakai data Olist 2016–2018 untuk menandai order berisiko sebelum dikirim.</p>', unsafe_allow_html=True)


def cards(items):
    for col, (ic, t, d) in zip(st.columns(len(items), gap="medium"), items):
        col.markdown(f'<div class="card"><i>{ic}</i><h3>{t}</h3><p>{d}</p></div>', unsafe_allow_html=True)


cards([("🗺️", "Cakupan 27 Provinsi", "Jarak penjual–pembeli dihitung dari titik tengah provinsi, ditambah indikator satu provinsi dan satu wilayah."),
       ("⏱️", "Estimasi Tiba", "Janji hari kalender yang ditampilkan ke pelanggan adalah sinyal terkuat model."),
       ("🛡️", "Tanpa Kebocoran Data", "Hanya fitur yang tersedia saat checkout, dengan pembagian data secara temporal.")])
st.markdown('<span class="tag">FITUR UNGGULAN</span>', unsafe_allow_html=True)
st.header("Fasilitas untuk Pemantauan Pengiriman", anchor="fitur")
st.write("")
cards([("⚡", "Prediksi Instan", "Satu order dianalisis dalam hitungan milidetik."), ("🔍", "Penjelasan per Faktor", "Setiap hasil menampilkan faktor penaik dan penurun skor."),
       ("📈", "Pembanding Historis", "Skor dibandingkan late rate historis rute dan rata-rata.")])
st.write("")
cards([("🧪", "Simulasi What-if", "Ubah estimasi hari atau ongkir dan lihat skor bergeser."), ("📁", "Prediksi Batch", "Unggah CSV berisi banyak order sekaligus."),
       ("🎨", "Antarmuka Responsif", "Tampilan rapi di desktop maupun ponsel.")])

# ------------------------------------------------------------ model
st.markdown('<span class="tag">ARSITEKTUR & KOMPARASI</span>', unsafe_allow_html=True)
st.header("Tolok Ukur Model Machine Learning", anchor="model")
st.markdown('<p class="sub">Model dibandingkan pada data uji temporal; model terpilih dipilih dari metrik validation.</p>', unsafe_allow_html=True)
tr = pd.read_csv(ROOT / "reports/test_results.csv")[["label", "pr_auc", "roc_auc", "recall_late", "precision_late", "f1_late"]]
tr.columns = ["Model", "PR-AUC", "ROC-AUC", "Recall", "Precision", "F1"]
tr["Status"] = tr.Model.map(lambda m: "Terpilih (Production)" if m == "XGBoost" else "Benchmark")
st.dataframe(tr.style.format({c: "{:.3f}" for c in tr.columns[1:6]}).apply(
    lambda r: ["background-color:#f3edff;font-weight:700" if r.Model == "XGBoost" else "" for _ in r], axis=1),
    hide_index=True, width="stretch")
for col, (a, b, c) in zip(st.columns(4), [("TAHAP 1", "Fitur Checkout", "21 fitur tersedia saat order dibuat"), ("TAHAP 2", "Winsorizing", "Outlier numerik dipangkas"),
                                          ("TAHAP 3", "One-Hot & Imputasi", "Kategori dan nilai kosong"), ("TAHAP 4", "XGBoost", "200 pohon, ambang dari validation")]):
    col.markdown(f'<div class="card step"><small>{a}</small><b>{b}</b><span>{c}</span></div>', unsafe_allow_html=True)

# ------------------------------------------------------------ uji prediksi
st.markdown('<span class="tag">UJI COBA LANGSUNG</span>', unsafe_allow_html=True)
st.header("Analisis Risiko Order Real-Time", anchor="uji-prediksi")
st.markdown('<p class="sub">Isi data checkout atau pilih sampel cepat untuk melihat risiko keterlambatan.</p>', unsafe_allow_html=True)

D = dict(sell="SP", cust="BA", cat="health_beauty", price=120.0, freight=20.0, est=12, weight=1000.0, volume=5000.0, photos=2.0, prior_n=50, prior_late=0.05)
for k, v in D.items():
    st.session_state.setdefault(k, v)
SAMPLES = {"Rute Dekat (SP→SP)": dict(sell="SP", cust="SP", est=8, freight=12.0, price=90.0), "Lintas Pulau Jauh": dict(sell="SP", cust="AM", est=20, freight=90.0, price=150.0),
           "Barang Besar & Berat": dict(sell="SP", cust="BA", weight=15000.0, volume=80000.0, freight=120.0, est=18, price=400.0),
           "Estimasi Mepet": dict(sell="SP", cust="BA", est=7, freight=50.0, price=120.0), "Penjual Baru": dict(prior_n=0, est=14)}


def apply(d):
    st.session_state.update(d)


def route_cb():
    e = P.REF["route_est"].get(f"{st.session_state.sell}>{st.session_state.cust}")
    s = P.REF["seller_state_stats"].get(st.session_state.sell, {})
    if e:
        st.session_state.est = int(e)
    st.session_state.prior_n = int(s.get("prior_orders") or 0)
    st.session_state.prior_late = float(s.get("prior_late") if pd.notna(s.get("prior_late")) else BASE)


def cat_cb():
    c = P.REF["category"][st.session_state.cat]
    st.session_state.update(weight=float(max(c["w"], 1)), volume=float(max(c["v"], 1)), photos=float(max(c["p"], 1)), price=float(max(c["price"], 10)))


for col, (name, d) in zip(st.columns(len(SAMPLES)), SAMPLES.items()):
    col.button(name, on_click=apply, args=(d,), width="stretch")

L, R = st.columns([1.5, 1], gap="large")
with L:
    with st.container(border=True):
        st.markdown("**A · Rute Pengiriman**")
        a, b = st.columns(2)
        a.selectbox("Provinsi penjual (asal)", P.SELLER_STATES, key="sell", on_change=route_cb)
        b.selectbox("Provinsi pembeli (tujuan)", P.CUST_STATES, key="cust", on_change=route_cb)
    with st.container(border=True):
        st.markdown("**B · Produk & Biaya**")
        st.selectbox("Kategori produk", P.CATEGORIES, key="cat", on_change=cat_cb)
        a, b = st.columns(2)
        a.number_input("Harga barang (BRL)", 1.0, 20000.0, key="price", step=10.0)
        b.number_input("Ongkir (BRL)", 0.0, 2000.0, key="freight", step=1.0)
        a.number_input("Berat rata-rata (g)", 1.0, 40000.0, key="weight", step=100.0)
        b.number_input("Total volume (cm³)", 1.0, 300000.0, key="volume", step=500.0)
    with st.container(border=True):
        st.markdown("**C · Estimasi & Riwayat Penjual**")
        a, b = st.columns(2)
        a.number_input("Estimasi hari tiba", 1, 90, key="est")
        b.number_input("Riwayat order penjual", 0, 5000, key="prior_n")
        a.slider("Late rate historis penjual", 0.0, 1.0, key="prior_late", step=0.01, disabled=st.session_state.prior_n == 0)
        b.number_input("Rata-rata foto produk", 1.0, 20.0, key="photos")

with R:
    s = st.session_state
    st.markdown(f"""<div class="sum"><b style="font-size:16px">Ringkasan Order</b>
<div class="row"><span>Rute</span><b>{s.sell} → {s.cust}</b></div><div class="row"><span>Subtotal produk</span><b>R$ {s.price:,.0f}</b></div>
<div class="row"><span>Ongkir</span><b>R$ {s.freight:,.0f}</b></div><div class="row"><span>Estimasi tiba</span><b>{s.est} hari</b></div></div>""", unsafe_allow_html=True)
    go_btn = st.button("→ Analisis Risiko Sekarang", type="primary", width="stretch")
    if go_btn:
        row = pd.DataFrame([dict(customer_state=s.cust, seller_state=s.sell, product_category=s.cat, est_days=s.est, total_price=s.price, total_freight=s.freight,
                                 unique_products=1, unique_sellers=1, avg_product_weight_g=s.weight, total_volume_cm3=s.volume, avg_photos_qty=s.photos,
                                 seller_prior_orders=s.prior_n, seller_prior_late_rate=s.prior_late if s.prior_n > 0 else float("nan"))])
        out = P.predict(model, row)
        st.session_state.res = dict(score=float(out.risk_score.iloc[0]), dist=float(out.distance_km.iloc[0]), row=row, cust=s.cust, sell=s.sell,
                                    ex=P.explain(model, row).head(6))
    r = st.session_state.get("res")
    if r:
        fl = r["score"] >= THR
        col = RED if fl else GRN
        rt = P.REF["route_late"].get(f"{r['sell']}>{r['cust']}")
        mx = max(abs(r["ex"].kontribusi).max(), 0.01)
        fac = "".join(f'<div class="fac"><span>{P.GLOSSARY[f.fitur][0]}</span><b><i style="{"left:50%;background:"+RED if f.kontribusi > 0 else "right:50%;background:"+GRN};width:{abs(f.kontribusi)/mx*50:.0f}%"></i></b></div>'
                      for f in r["ex"].itertuples())
        st.markdown(f"""<div class="res"><small>HASIL KLASIFIKASI AI</small><h4 style="color:{col}">{'⚠️ Risiko Terlambat Tinggi' if fl else '✅ Risiko Terlambat Rendah'}</h4>
<div class="bar"><i style="width:{r['score']*100:.0f}%;background:{col}"></i><u style="left:{THR*100:.1f}%"></u></div>
<div class="meta"><span>Skor {r['score']:.3f}</span><span>Ambang {THR:.3f}</span></div>
<div class="meta" style="margin-top:6px"><span>Jarak ±{r['dist']:,.0f} km</span><span>Dasar {BASE:.1%}{f" · Rute {rt['mean']:.1%}" if rt and rt['size'] >= 30 else ""}</span></div>
<div style="margin-top:12px"><small>FAKTOR UTAMA (merah menaikkan, hijau menurunkan)</small>{fac}</div></div>""", unsafe_allow_html=True)
    st.markdown(f'<p class="warn">Skor adalah indikator risiko relatif, bukan probabilitas terkalibrasi. Kemampuan model masih terbatas (ROC-AUC test {M["roc_auc"]:.2f}, lift PR-AUC {M["pr_auc"]/M["baseline_pr_auc"]:.2f}×); gunakan sebagai sinyal awal.</p>', unsafe_allow_html=True)

# ------------------------------------------------------------ what-if & batch
t1, t2 = st.tabs(["🧪 Simulasi What-if", "📁 Prediksi Batch (CSV)"])
with t1:
    r = st.session_state.get("res")
    if not r:
        st.info("Jalankan satu analisis dulu; simulasi memakai order tersebut sebagai titik awal.")
    else:
        base = r["row"].iloc[0].to_dict()

        def sweep(var, vals):
            d = pd.DataFrame([base] * len(vals))
            d[var] = list(vals)
            return P.predict(model, d).risk_score.values

        c1, c2 = st.columns(2)
        for c, var, vals, ttl in [(c1, "est_days", list(range(3, 61)), "Jika estimasi hari diubah"), (c2, "total_freight", list(range(0, 201, 5)), "Jika ongkir diubah")]:
            f = go.Figure(go.Scatter(x=vals, y=sweep(var, vals), mode="lines", line=dict(color=PU, width=3)))
            f.add_hline(y=THR, line_dash="dash", line_color=RED, annotation_text="ambang")
            f.add_vline(x=base[var], line_dash="dot", line_color="#98A2B3")
            f.update_layout(title=ttl, height=300, margin=dict(l=0, r=10, t=40, b=0), template="plotly_white", yaxis_title="Skor risiko")
            c.plotly_chart(f, width="stretch")
        st.caption("Perubahan di luar rentang data historis tidak boleh dibaca sebagai prediksi yang andal.")
with t2:
    req = ["customer_state", "seller_state", "product_category", "est_days", "total_price", "total_freight"]
    opt = {"unique_products": 1, "unique_sellers": 1, "avg_product_weight_g": 1000, "total_volume_cm3": 5000, "avg_photos_qty": 2,
           "seller_prior_orders": 0, "seller_prior_late_rate": None, "payment_value": None}
    st.write("Kolom wajib: " + ", ".join(f"`{c}`" for c in req) + ". Kolom opsional diisi default jika kosong.")
    tmpl = pd.DataFrame([dict(customer_state="BA", seller_state="SP", product_category="health_beauty", est_days=25, total_price=120, total_freight=45)])
    st.download_button("⬇️ Unduh template CSV", tmpl.to_csv(index=False), "template_order.csv", "text/csv")
    up = st.file_uploader("Unggah CSV", type="csv")
    if up:
        raw = pd.read_csv(up)
        if [c for c in req if c not in raw.columns]:
            st.error("Kolom wajib belum lengkap: " + ", ".join(c for c in req if c not in raw.columns))
        else:
            d = raw.copy()
            for c, v in opt.items():
                if c not in d:
                    d[c] = v
            res = P.predict(model, d)
            res = pd.concat([raw.reset_index(drop=True), res[["distance_km", "risk_score", "flag_late"]].reset_index(drop=True)], axis=1)
            st.metric("Ditandai risiko tinggi", f"{int(res.flag_late.sum()):,} dari {len(res):,} order")
            st.dataframe(res.sort_values("risk_score", ascending=False), width="stretch", height=300)
            st.download_button("⬇️ Unduh hasil", res.to_csv(index=False), "hasil_prediksi.csv", "text/csv")

st.markdown('<p style="text-align:center;font-size:12px;color:#6b6788;margin-top:40px">Olist Delivery Risk · XGBoost · data Olist 2016–2018 · '
            'Dashboard & peta Brasil: <code>streamlit run app_lengkap.py</code></p>', unsafe_allow_html=True)
