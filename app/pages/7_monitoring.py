"""Monitoring: log prediksi, kualitas input, drift, dan simulasi monitoring pada periode historis."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import ui
from app.utils import core, logger, monitoring as mon
from app.utils.inference import DISPLAY_THRESHOLD, THRESHOLD
import src.predict as P
from sklearn.metrics import average_precision_score

ui.header("Monitoring", "Pemantauan input, prediksi, dan error aplikasi, serta pemicu review model.")
ref = core.load_monitoring_reference()
ui.note("Aplikasi ini prototype berbasis data historis, sehingga monitoring tidak diklaim sebagai pemantauan logistik live. "
        "Tab <b>Log aplikasi</b> membaca prediksi yang benar-benar dibuat di aplikasi ini. Tab <b>Simulasi historis</b> "
        "menerapkan prosedur monitoring yang sama pada periode validation–test untuk menunjukkan cara kerjanya.")

tab_log, tab_sim, tab_plan = st.tabs(["Log aplikasi", "Simulasi historis", "Pemicu & prosedur"])

with tab_log:
    pl, el = logger.read_logs()
    if pl.empty:
        st.info("Belum ada prediksi tercatat. Buat prediksi di Prediction Center atau Batch Prediction, lalu kembali ke sini.")
    else:
        done = pl[pl.status == "diprediksi"]
        req = pl.drop_duplicates("request_id")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Order diproses", ui.num(len(pl)))
        c2.metric("Input ditolak", ui.pct((pl.status != "diprediksi").mean()))
        c3.metric("Ditandai risiko tinggi", ui.pct(done.flag_late.mean()) if len(done) else "–",
                  f"acuan {ui.pct(ref['score']['flag_rate'])}", delta_color="off")
        c4.metric("Waktu respons p95", f"{req.latency_ms.quantile(0.95):,.0f} ms")
        c5.metric("Error aplikasi", ui.num(len(el)))

        st.markdown("**Drift input dan skor terhadap data training**")
        rows = []
        for c, r in ref["numeric"].items():
            if c in done:
                v = mon.psi_numeric(done[c], r)
                rows.append((c, v, mon.status(v), f"{done[c].isna().mean():.1%}"))
        for c, r in ref["categorical"].items():
            if c in done:
                v = mon.psi_categorical(done[c], r)
                unseen = (~done[c].astype(str).isin(r)).mean()
                rows.append((c, v, mon.status(v), f"{unseen:.1%} kategori baru"))
        v = mon.psi_scores(done.risk_score, ref["score"])
        rows.append(("risk_score", v, mon.status(v), "–"))
        dr = pd.DataFrame(rows, columns=["Fitur", "PSI", "Status", "Missing / kategori baru"])
        st.dataframe(dr, hide_index=True, use_container_width=True,
                     column_config={"PSI": st.column_config.NumberColumn(format="%.3f")})
        st.caption(f"PSI dihitung bila tersedia ≥ {mon.MIN_ROWS} order hasil prediksi; di bawah itu nilainya terlalu bising. Prediksi uji coba yang "
                   "diulang dengan input sama akan tampak sebagai drift, jadi tafsirkan PSI hanya pada traffic nyata.")
        st.caption(f"Ambang PSI: < {mon.PSI_WARN} stabil · {mon.PSI_WARN}–{mon.PSI_ALERT} "
                   f"perlu diperhatikan · > {mon.PSI_ALERT} bergeser signifikan.")

        c1, c2 = st.columns(2)
        span = done.timestamp.max() - done.timestamp.min() if len(done) else pd.Timedelta(0)
        freq, lab = ("D", "hari") if span > pd.Timedelta(days=2) else ("h", "jam")
        per = done.set_index("timestamp").resample(freq).risk_score.size()
        per = per[per > 0]
        fig = go.Figure(go.Bar(x=per.index.strftime("%d %b %H:%M" if freq == "h" else "%d %b"), y=per.values, marker_color=ui.PRIMARY))
        fig.update_xaxes(type="category")
        fig.update_layout(template="olist", height=280, margin=dict(l=10, r=10, t=40, b=10), title=dict(text=f"Prediksi per {lab}", x=0))
        c1.plotly_chart(fig, use_container_width=True)
        fig = go.Figure(go.Histogram(x=done.risk_score, xbins=dict(start=0, end=1, size=0.05), marker_color=ui.PRIMARY))
        fig.add_vline(x=DISPLAY_THRESHOLD, line_dash="dash", line_color=ui.LATE, annotation_text="ambang")
        fig.update_layout(template="olist", height=280, margin=dict(l=10, r=10, t=40, b=10),
                          title=dict(text="Distribusi skor risiko", x=0), bargap=0.05)
        c2.plotly_chart(fig, use_container_width=True)
        with st.expander("Log terbaru"):
            st.dataframe(pl.tail(200).iloc[::-1], hide_index=True, use_container_width=True)
            if len(el):
                st.markdown("**Error**")
                st.dataframe(el.tail(50).iloc[::-1], hide_index=True, use_container_width=True)
        st.download_button("Unduh log prediksi (CSV)", pl.to_csv(index=False).encode(), "prediction_log.csv", "text/csv")

with tab_sim:
    st.markdown("Setiap bulan pada periode test diperlakukan seolah-olah data baru: drift input dihitung terhadap data training, "
                "lalu performa dievaluasi ulang ketika label aktual tersedia.")
    orders = core.load_orders()
    sc = core.load_test_scores()
    sc["month"] = pd.to_datetime(sc.purchase).dt.to_period("M").dt.to_timestamp()
    o = orders[orders.order_purchase_timestamp >= pd.to_datetime(sc.purchase).min()]
    rows = []
    for mth, g in sc.groupby("month"):
        og = o[o.month == mth]
        if len(g) < 200:
            continue
        y, s = g.y.values, g[core.load_metadata()["model_name"]].values
        pred = s >= THRESHOLD
        tp = (pred & (y == 1)).sum()
        rows.append({"bulan": mth.strftime("%b %Y"), "order": len(g), "late rate": y.mean(),
                     "PSI seller_late_rate": mon.psi_numeric(og.seller_prior_late_rate, ref["numeric"]["seller_prior_late_rate"]),
                     "PSI distance_km": mon.psi_numeric(og.distance_km, ref["numeric"]["distance_km"]),
                     "PSI total_freight": mon.psi_numeric(og.total_freight, ref["numeric"]["total_freight"]),
                     "PSI skor": mon.psi_scores(pd.Series(P.to_display(s)), ref["score"]), "ditandai": pred.mean(),
                     "recall": tp / max(y.sum(), 1), "lift PR-AUC": average_precision_score(y, s) / y.mean() if y.sum() else np.nan})
    sim = pd.DataFrame(rows)
    st.dataframe(sim, hide_index=True, use_container_width=True, column_config={
        **{c: st.column_config.NumberColumn(format="%.3f") for c in sim.columns if c.startswith("PSI")},
        "late rate": st.column_config.NumberColumn(format="%.3f"), "ditandai": st.column_config.NumberColumn(format="%.3f"),
        "recall": st.column_config.NumberColumn(format="%.3f"), "lift PR-AUC": st.column_config.NumberColumn(format="%.2f×")})
    alerts = []
    for _, r in sim.iterrows():
        f = [f"{c} {r[c]:.2f}" for c in ["PSI seller_late_rate", "PSI distance_km", "PSI total_freight", "PSI skor"]
             if pd.notna(r[c]) and r[c] > mon.PSI_ALERT]
        if pd.notna(r["lift PR-AUC"]) and r["lift PR-AUC"] < 1.5:
            f.append(f"lift PR-AUC {r['lift PR-AUC']:.2f}× < 1,5×")
        if f:
            alerts.append(f"<b>{r['bulan']}</b>: " + ", ".join(f))
    if alerts:
        ui.note("Pemicu review yang akan aktif:<br>" + "<br>".join(alerts), "warn")
    st.caption("Sumber: skor test set seluruh model (data/app/test_scores.parquet) dan data order historis. "
               "Simulasi ini menunjukkan apakah pemicu monitoring aktif pada bulan ketika performa model turun.")

with tab_plan:
    st.markdown("**Pemicu review model**")
    st.dataframe(pd.DataFrame(list(mon.TRIGGERS.values()), columns=["Pemicu"]), hide_index=True, use_container_width=True)
    st.markdown("""
**Prosedur saat pemicu aktif**
1. Periksa log input: apakah ada perubahan format, kategori baru, atau lonjakan input tidak valid (masalah data, bukan model).
2. Bila label aktual sudah tersedia, hitung ulang recall, precision, F1, dan PR-AUC pada data terbaru.
3. Bila performa turun di bawah kriteria, jalankan ulang pipeline: `python src/olist_pipeline.py` → training & evaluasi
   (notebook 01–06) → QA (leakage audit, robustness, uji konsistensi `pytest`).
4. Model baru hanya menggantikan model aktif setelah disetujui tim dan lolos kriteria pada data validation & test terbaru.
5. Simpan model lama beserta metadata agar dapat dikembalikan (*rollback*).

Dokumen lengkap: `reports/monitoring_maintenance_plan.md`.
""")
