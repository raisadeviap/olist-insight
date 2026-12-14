"""Model Comparison: Decision Tree, SVM, KNN – metrik, confusion matrix, ROC/PR, threshold, stabilitas."""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from app.components import ui
from app.utils import core

ui.header("Model Comparison", "Perbandingan Decision Tree, SVM, dan KNN pada split temporal 70/15/15.")
meta = core.load_metadata()
sel = json.loads((core.REPORTS / "selected_model.json").read_text())
PA = sel["per_algorithm"]
val, test = core.load_results()
scores = core.load_test_scores()
L = core.MODEL_LABELS
final = meta["model_name"]
k = meta["success_criteria"]

ui.note(f"Protokol ditetapkan sebelum training (<code>reports/experiment_protocol.md</code>): setiap algoritma dituning pada data train, "
        f"lalu feature set, threshold, dan model final dipilih di <b>validation</b> dengan kriteria recall ≥ {k['recall_late_min']:.2f} "
        f"dan lift PR-AUC ≥ {k['pr_auc_lift_min']}×. Model final: <b>{meta['model_label']}</b> ({meta['feature_set']}). "
        "Test set hanya dievaluasi satu kali setelah keputusan dikunci.")

# ---------------------------------------------------------------- tabel validation (9 kombinasi)
st.subheader("1. Validation: 3 algoritma × 3 feature set")
v = val.copy()
v["Algoritma"] = v.model.map(L)
v["Dipilih"] = [("final" if (m == final and fs == meta["feature_set"]) else "✓" if PA[m]["feature_set"] == fs else "")
                for m, fs in zip(v.model, v.feature_set)]
st.dataframe(v[["Algoritma", "feature_set", "n_features", "pr_auc", "lift_pr_auc", "roc_auc", "recall_late", "precision_late",
                "f1_late", "memenuhi_kriteria", "Dipilih"]].sort_values(["Algoritma", "pr_auc"], ascending=[True, False]),
             hide_index=True, use_container_width=True, column_config={
                 "feature_set": "Feature set", "n_features": "Fitur",
                 "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
                 "lift_pr_auc": st.column_config.NumberColumn("Lift", format="%.2f×"),
                 "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                 "recall_late": st.column_config.NumberColumn("Recall", format="%.3f"),
                 "precision_late": st.column_config.NumberColumn("Precision", format="%.3f"),
                 "f1_late": st.column_config.NumberColumn("F1", format="%.3f"),
                 "memenuhi_kriteria": st.column_config.CheckboxColumn("Kriteria")})
st.caption("✓ = feature set terpilih untuk algoritma tersebut (PR-AUC validation tertinggi yang memenuhi kriteria).")

# ---------------------------------------------------------------- tabel test
st.subheader("2. Test (evaluasi akhir, satu kali)")
t = test.copy()
t["Algoritma"] = t.model.map(L) + np.where(t.model == final, " (final)", "")
st.dataframe(t[["Algoritma", "feature_set", "pr_auc", "baseline_pr_auc", "lift_pr_auc", "roc_auc", "recall_late",
                "precision_late", "f1_late", "accuracy", "memenuhi_kriteria"]], hide_index=True, use_container_width=True,
             column_config={"feature_set": "Feature set", "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
                            "baseline_pr_auc": st.column_config.NumberColumn("Baseline", format="%.3f"),
                            "lift_pr_auc": st.column_config.NumberColumn("Lift", format="%.2f×"),
                            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                            "recall_late": st.column_config.NumberColumn("Recall", format="%.3f"),
                            "precision_late": st.column_config.NumberColumn("Precision", format="%.3f"),
                            "f1_late": st.column_config.NumberColumn("F1", format="%.3f"),
                            "accuracy": st.column_config.NumberColumn("Accuracy", format="%.3f"),
                            "memenuhi_kriteria": st.column_config.CheckboxColumn("Kriteria")})
fv = val[(val.model == final) & (val.feature_set == meta["feature_set"])].iloc[0]
ft = test[test.model == final].iloc[0]
ui.note(f"Tidak ada algoritma yang memenuhi kriteria di test. {meta['model_label']} turun dari lift {fv.lift_pr_auc:.2f}× "
        f"(validation) menjadi {ft.lift_pr_auc:.2f}× (test), dan recall dari {ui.pct(fv.recall_late)} menjadi "
        f"{ui.pct(ft.recall_late)}. Penyebab utamanya <i>temporal drift</i>: model masih membedakan order berisiko pada "
        "April–Juli 2018, tetapi gagal pada Agustus 2018 (lihat bagian 5). Accuracy tidak dipakai untuk memilih model "
        "karena kelas sangat tidak seimbang.", "warn")

# ---------------------------------------------------------------- threshold interaktif
st.subheader("3. Pengaruh threshold pada test set")
c1, c2 = st.columns([1, 2])
with c1:
    mk = st.selectbox("Model", list(L), index=list(L).index(final), format_func=lambda m: L[m])
    s, y = scores[mk].values, scores.y.values
    t0 = float(PA[mk]["threshold"])
    lo, hi = float(np.quantile(s, 0.01)), float(np.quantile(s, 0.999))
    thr = st.slider("Threshold", min(lo, t0), max(hi, t0), t0, (hi - lo) / 200, format="%.3f",
                    help="Default = threshold yang dipilih di validation.")
    pred = (s >= thr).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    rec = tp / (tp + fn) if tp + fn else 0
    prec = tp / (tp + fp) if tp + fp else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    a, b = st.columns(2)
    a.metric("Recall", ui.pct(rec)); b.metric("Precision", ui.pct(prec))
    a.metric("F1", f"{f1:.3f}".replace(".", ",")); b.metric("Order ditandai", ui.pct(pred.mean()))
    if mk == "svm":
        st.caption("SVM memakai skor *decision function* (bukan 0–1).")
with c2:
    z = [[tn, fp], [fn, tp]]
    txt = [[f"TN<br>{ui.num(tn)}", f"FP<br>{ui.num(fp)}"], [f"FN<br>{ui.num(fn)}", f"TP<br>{ui.num(tp)}"]]
    fig = go.Figure(go.Heatmap(z=z, x=["Prediksi: tepat waktu", "Prediksi: terlambat"], y=["Aktual: tepat waktu", "Aktual: terlambat"],
                               text=txt, texttemplate="%{text}", textfont=dict(size=16), showscale=False,
                               colorscale=[[0, "#F3EDFF"], [1, "#6D28D9"]], hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(template="olist", height=330, margin=dict(l=10, r=10, t=45, b=10),
                      title=dict(text=f"Confusion matrix – {L[mk]} (threshold {thr:.3f})", x=0))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- ROC & PR
st.subheader("4. Kurva ROC dan Precision-Recall (test set)")
palette = {"dt": "#1C7ED6", "svm": "#F08C00", "knn": "#2B8A3E"}
roc, pr = go.Figure(), go.Figure()
for m in L:
    fpr, tpr, _ = roc_curve(y, scores[m])
    p, r, _ = precision_recall_curve(y, scores[m])
    roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{L[m]} ({roc_auc_score(y, scores[m]):.3f})", line=dict(color=palette[m], width=2)))
    pr.add_trace(go.Scatter(x=r, y=p, name=f"{L[m]} ({average_precision_score(y, scores[m]):.3f})", line=dict(color=palette[m], width=2)))
roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="acak (0,5)", line=dict(color="#ADB5BD", dash="dash")))
pr.add_hline(y=y.mean(), line_dash="dash", line_color="#ADB5BD", annotation_text=f"baseline {y.mean():.3f}")
for fig, title, xt, yt in [(roc, "ROC (AUC di legenda)", "False positive rate", "True positive rate"),
                           (pr, "Precision-Recall (PR-AUC di legenda)", "Recall", "Precision")]:
    fig.update_layout(template="olist", height=400, margin=dict(l=10, r=10, t=45, b=10), title=dict(text=title, x=0),
                      xaxis_title=xt, yaxis_title=yt, legend=dict(orientation="h", y=-0.2))
pr.update_yaxes(range=[0, 0.3]); pr.update_xaxes(range=[0, 1])
c1, c2 = st.columns(2)
c1.plotly_chart(roc, use_container_width=True)
c2.plotly_chart(pr, use_container_width=True)

# ---------------------------------------------------------------- stabilitas temporal
st.subheader("5. Stabilitas performa per bulan (validation + test)")
ts = core.load_csv("temporal_stability.csv")
BLN = {"01": "Jan", "02": "Feb", "03": "Mar", "04": "Apr", "05": "Mei", "06": "Jun", "07": "Jul", "08": "Agu", "09": "Sep", "10": "Okt", "11": "Nov", "12": "Des"}
xlab = [f"{BLN[b[5:7]]} {b[:4]}" for b in ts.bulan.astype(str)]
fig = go.Figure(go.Bar(x=xlab, y=ts.lift, marker_color=[ui.PRIMARY if v_ >= k["pr_auc_lift_min"] else ui.LATE for v_ in ts.lift],
                       text=[f"{x:.2f}×".replace(".", ",") for x in ts.lift], textposition="outside",
                       customdata=np.c_[ts.late_rate, ts.roc_auc],
                       hovertemplate="%{x}<br>lift %{y:.2f}×<br>late rate %{customdata[0]:.1%}<br>ROC-AUC %{customdata[1]:.3f}<extra></extra>"))
fig.add_hline(y=k["pr_auc_lift_min"], line_dash="dash", line_color=ui.LATE)
fig.add_hline(y=1, line_dash="dot", line_color="#ADB5BD")
fig.update_xaxes(type="category")
fig.update_layout(template="olist", height=360, margin=dict(l=10, r=10, t=45, b=10),
                  title=dict(text=f"Lift PR-AUC {meta['model_label']} per bulan pembelian", x=0))
st.plotly_chart(fig, use_container_width=True)
st.caption("Garis putus-putus oranye = kriteria 1,5×; garis titik = 1× (setara skor acak). Batang oranye = di bawah kriteria. "
           "April–Juni 2018 = validation, akhir Juni–Agustus 2018 = test.")
