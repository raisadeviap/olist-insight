# Handover: Person 2 (ML Engineer) → Person 3 (Aplikasi / Deployment)

Sumber: `notebooks/olist_insight_full_01-06.ipynb` (Bagian 5–6), `models/`, `reports/`. Dokumen ini juga mencatat apa yang sudah dibangun Person 3 di atas model tersebut.

## 1. Kriteria penerimaan
| Kriteria | Status |
|---|---|
| Split temporal 70/15/15, threshold dipilih di validation, test dipakai sekali | ✔ |
| Leakage audit, robustness (nilai hilang, kategori baru, nilai ekstrem ×100), analisis error | ✔ lolos |
| Model final tersimpan + metadata + model card; skor memori = skor setelah load dari disk | ✔ |
| Seed 42, versi library tercatat (`models/model_metadata.json → environment`) | ✔ |
| Kriteria sukses `pr_auc_lift_min = 1,5` | ⚠ lolos di **validation** (3,16×), **tidak lolos di test** (1,32×) |
| Kriteria `recall_late_min` | ⚠ belum diisi (`None`), threshold dipilih dengan memaksimalkan F1 |

## 2. Artefak yang diserahkan
| Artefak | Lokasi | Dipakai app? |
|---|---|---|
| Model final (pickle pipeline lengkap) | `models/best_model.joblib` | cadangan |
| Preprocessing (ColumnTransformer) | `models/prep.joblib` | ✔ utama |
| Booster XGBoost format JSON (stabil lintas versi/OS) | `models/xgb_booster.json` | ✔ utama |
| Metadata: urutan 21 fitur, threshold, metrik, versi library | `models/model_metadata.json` | ✔ |
| Threshold semua model | `models/thresholds.json` | – |
| Model lain (DT, SVM, KNN, LR, RF, XGB) | `models/{dt,svm,knn,lr,rf,xgb}.joblib` | – (untuk laporan) |
| Hasil validation / test / tuning / stabilitas temporal | `reports/{validation,test}_results.csv`, `tuning_results.json`, `temporal_stability.csv` | tab *Performa Model* |
| Permutation importance | `reports/permutation_importance.csv` | tab *Performa Model* |
| Confusion matrix, ROC/PR, importance, stabilitas | `reports/figures/model_*.png` | tab *Performa Model* |
| Model card | `reports/model_card.md` | ✔ |

## 3. Model final
- **XGBoost**, feature set `C_tanpa_purchase_month`, **21 fitur**, dipilih berdasarkan **PR-AUC validation**.
- Hyperparameter: `n_estimators=200`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=0.8`, `min_child_weight=5`, **`scale_pos_weight=11.77`** (pembobotan kelas).
- **Threshold = 0,7126** (maks. F1 di validation). Skor `≥ threshold` → ditandai **Late**.
- ⚠ Karena `scale_pos_weight`, skor **bukan probabilitas terkalibrasi**. Jangan tampilkan sebagai “x% kemungkinan terlambat”; tampilkan sebagai skor risiko relatif.

## 4. Performa
| Set | PR-AUC | Baseline (late rate) | Lift | ROC-AUC | Recall Late | Precision Late |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 0,1364 | 0,0431 | **3,16×** | 0,761 | 35,1% | 16,6% |
| **Test** | 0,0567 | 0,0428 | **1,32×** | 0,554 | 22,7% | 5,5% |

Confusion matrix test: TN 11.443 · FP 2.408 · FN 479 · TP 141 → ±17,6% order ditandai risiko tinggi, hanya ±5,5% di antaranya benar-benar terlambat.

**Catatan jujur untuk presentasi/laporan:**
1. Performa turun tajam dari validation ke test (temporal drift; base rate train 7,8% → val/test 4,3%).
2. Uji stabilitas temporal (`reports/temporal_stability.csv`): lift 2,2×–8,1× pada empat blok pertama (Jan–Jul 2018), tetapi **blok terakhir (Jul–Agu 2018) hanya 1,12× dan ROC-AUC 0,514** (≈ acak).
3. `est_days` ditambahkan **setelah** melihat hasil iterasi 1 (tanpa `est_days` tidak mengalahkan baseline di test), jadi test **tidak sepenuhnya murni**. Dengan `est_days`, lift lebih tinggi di kelima blok waktu.
4. Fitur terpenting (permutation, validation): `est_days` (0,061) ≫ `distance_km` (0,019) > `customer_lng` ≈ `total_freight` ≈ `seller_prior_late_rate` (±0,012) > `same_state`.

## 5. Kontrak input model (21 fitur, urutan di metadata)
**13 fitur dari pengguna/form:** `customer_state`, `seller_state`, `product_category`, `est_days`, `total_freight`, `unique_products`, `unique_sellers`, `avg_product_weight_g`, `total_volume_cm3`, `avg_photos_qty`, `seller_prior_orders`, `seller_prior_late_rate`, `payment_value` (default = harga + ongkir).
**8 fitur turunan (dihitung app):** `customer_lat/lng`, `seller_lat/lng`, `distance_km` (haversine), `same_state`, `same_region`, `freight_ratio` (= ongkir / harga barang → form butuh `total_price`).
- `est_days` = jumlah **hari kalender** dari tanggal beli sampai tanggal estimasi tiba yang ditampilkan ke pelanggan saat checkout.
- `seller_prior_late_rate` boleh `NaN` jika penjual belum punya riwayat (`seller_prior_orders = 0`); imputer + indikator di dalam pipeline menanganinya.
- Kategori baru ditangani `OneHotEncoder(handle_unknown='infrequent_if_exist')`.

## 6. Cara memuat model (penting)
```python
import sys; sys.path.insert(0, 'src')          # wajib: pickle merujuk olist_pipeline (Winsorizer)
import src.predict as P
model = P.load_model()                          # prep.joblib + xgb_booster.json (utama), best_model.joblib (cadangan)
out = P.predict(model, df_input)                # kolom: risk_score, flag_late
```
- **Pin `scikit-learn==1.6.1`** (versi training). `xgboost` 3.4.1, `numpy` 2.4.6, `pandas` 2.2.3, Python 3.13 saat training.
- **Insiden:** `joblib.load('best_model.joblib')` gagal di Windows (`XGBoostError` saat `Unserialize`) meski versi XGBoost sama. Pickle XGBoost rapuh antar-lingkungan, sehingga app memakai booster JSON native. Verifikasi: skor dari jalur JSON = skor pickle (selisih maks 0,0) pada contoh uji.
- Jika model dilatih ulang, ekspor ulang: `pipe.named_steps['clf'].get_booster().save_model('models/xgb_booster.json')` dan `joblib.dump(pipe.named_steps['prep'], 'models/prep.joblib')`.

## 7. Yang sudah dibangun Person 3
| Kebutuhan | Implementasi |
|---|---|
| Form prediksi + badge + gauge + grafik pembanding | `app.py` (landing page) dan `app_lengkap.py` tab *Prediksi Order*; `static/index.html` bagian *Uji Prediksi* |
| Penjelasan per fitur | `src/predict.py → explain()` (kontribusi XGBoost `pred_contribs`, digabung ke fitur asli) |
| Simulasi what-if | `app.py` tab *Simulasi What-if* |
| Prediksi batch CSV | tab *Prediksi Batch* |
| Dashboard EDA + peta | `app_lengkap.py` tab *Dashboard Insight* dan *Peta Brasil* (agregat di `data/app/`) |
| Performa & model card | tab *Performa Model* dan *Panduan* |
| Web alternatif (landing page + API JSON) | `server.py` + `static/index.html` (`/api/predict`, `/api/options`, `/api/models`) |

## 8. Keterbatasan & keputusan yang perlu disetujui tim
1. **Koordinat:** training memakai centroid *zip prefix*, sedangkan app memakai **median centroid provinsi** → `distance_km` dan lat/lng di app berbeda skala dari data training. Opsi: tambahkan input kode pos (centroid ada di `olist_pipeline.py`).
2. **Ketersediaan `est_days` saat checkout** hanya asumsi dari deskripsi dataset (panduan 4.2). Perlu disetujui.
3. **Kriteria sukses:** apakah lift test 1,32× (< 1,5) dapat diterima, dan berapa `recall_late_min`.
4. **Dataset di `data/processed/` masih v1.0.0** (tanpa `est_days`); pelatihan ulang membutuhkan 9 CSV Olist mentah dan pipeline v1.1.0 (lihat `data/processed/README.md`).
5. Deploy: `server.py` (Flask) tidak bisa di Streamlit Community Cloud. Untuk Streamlit Cloud pakai `app.py`; untuk Flask gunakan Render/Hugging Face Spaces.

## 9. Checklist Person 3
- [x] Aplikasi memuat model & metadata, urutan fitur sesuai metadata
- [x] Validasi input (pilihan provinsi/kategori dari data, rentang angka)
- [x] Disclaimer performa & skor bukan probabilitas
- [x] Uji aplikasi otomatis (Streamlit AppTest + Flask test client) tanpa error
- [ ] Deploy publik (Streamlit Community Cloud) + uji dari perangkat lain — langkah siap di `reports/app_architecture_and_deployment.md` §6
- [x] Uji konsistensi: skor app = skor notebook pada **14.471** order test (selisih < 10⁻⁶). Masalah koordinat §8.1 diselesaikan dengan input kode pos + centroid yang sama dengan training (`app/utils/inference.py`)

## 10. Pembaruan Person 3 (aplikasi final)
Aplikasi utama kini `streamlit_app.py` + `app/` (8 halaman sesuai panduan Bab 10), dengan validasi input, log prediksi, halaman Monitoring, dan 23 uji otomatis. `app.py`, `app_lengkap.py`, dan `server.py` dipertahankan sebagai prototype awal. Dokumen: `reports/app_architecture_and_deployment.md`, `reports/test_report.md`, `reports/monitoring_maintenance_plan.md`.
