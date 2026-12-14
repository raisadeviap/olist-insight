# Olist Insight — Prediksi Risiko Keterlambatan Pengiriman E-Commerce

Project data science end-to-end (CRISP-ML(Q)) berbasis *Brazilian E-Commerce Public Dataset by Olist*: memprediksi order yang berisiko terlambat **saat checkout** dengan Decision Tree, SVM, dan KNN, lengkap dengan aplikasi web.

| Peran | Pekerjaan | Serah terima |
|---|---|---|
| Person 1 — Data Analyst/Engineer | Pipeline data, EDA, feature engineering, seleksi fitur | `reports/handover_person1_to_person2.md` |
| Person 2 — ML Engineer | Training & tuning DT, SVM, KNN; evaluasi; model final (SVM) | `reports/experiment_protocol.md`, `reports/handover_person2_to_person3.md` |
| Person 3 — Aplikasi & Business Analyst | Aplikasi Streamlit 8 halaman, validasi input, log prediksi, monitoring, uji otomatis | `reports/app_architecture_and_deployment.md`, `reports/test_report.md`, `reports/monitoring_maintenance_plan.md` |

## Isi folder
| Folder / file | Isi dan kegunaan |
|---|---|
| `streamlit_app.py` + `app/` | Aplikasi: Overview, Analytics, Model Comparison, Prediction Center, Batch Prediction, Business Insights, Monitoring, Tentang Model |
| `src/` | `olist_pipeline.py` (pipeline data Person 1), `modeling.py` (pipeline model, tuning, threshold, kriteria), `predict.py` (memuat model final) |
| `notebooks/` | `01`–`04` (Person 1), `05_model_training`, `06_model_evaluation` (Person 2), `olist_insight_full_01-06` (gabungan) |
| `models/` | `best_model.joblib` (SVM final), `decision_tree.joblib`, `svm.joblib`, `knn.joblib`, `model_metadata.json`, `thresholds.json` |
| `data/raw/` | Tempat 9 CSV asli Olist (tidak disertakan; unduh dari Kaggle) |
| `data/processed/` | Dataset modeling & analitik (pipeline v1.0.0) |
| `data/app/` | Data ringan untuk aplikasi (±7 MB) |
| `scripts/build_app_data.py` | Membangun `data/app/` |
| `tests/` | 24 uji otomatis (halaman, konsistensi training–inference, validasi & robustness) |
| `reports/` | Data quality, dictionary, protokol eksperimen, hasil model, model card, handover, dokumen aplikasi, `figures/` |
| `archive/person2_v1/` | Versi pertama pekerjaan Person 2 (XGBoost + `est_days`), diarsipkan karena menyimpang dari panduan |

## Menjalankan (Windows PowerShell)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
streamlit run streamlit_app.py   # aplikasi -> http://localhost:8501
pytest                           # 24 uji otomatis
```
Notebook: `pip install -r requirements-notebooks.txt`, lalu `jupyter notebook notebooks/`. Membangun ulang dari nol: 9 CSV di `data/raw/` → `python src/olist_pipeline.py` → notebook 05 → notebook 06 → `python scripts/build_app_data.py`.

## Ringkasan hasil
- 96.470 order · **6,77% Late** · split temporal 70/15/15.
- Protokol ditetapkan sebelum training: hanya DT, SVM, KNN; fitur dari seleksi Person 1 tanpa `est_days`; kriteria recall ≥ 0,30 dan lift PR-AUC ≥ 1,5×.
- Model final **SVM** (kernel polinomial, 21 fitur), dipilih di validation: lift 1,78×, recall 34,3%.
- **Test (sekali): PR-AUC 0,047 vs baseline 0,043 (lift 1,10×), recall 13,7%, precision 4,6% — kriteria tidak terpenuhi.** Model bekerja pada April–Juli 2018 (lift 1,7–2,4×) tetapi gagal pada Agustus 2018 (0,82×) akibat *temporal drift*. Gunakan sebagai sinyal awal, bukan keputusan otomatis.
- Faktor terkuat: lokasi seller dan pelanggan, riwayat keterlambatan seller, jarak, lintas negara bagian.

## Catatan penting
- `scikit-learn` harus **1.6.1** (versi training).
- Streamlit Cloud: main file `streamlit_app.py`, Python 3.12 (langkah lengkap di `reports/app_architecture_and_deployment.md`).
