# Arsitektur Aplikasi dan Panduan Deployment — Olist Insight
**Disusun oleh:** Person 3 (Application Developer & Business Analyst) · **Fase CRISP-ML(Q):** 5 – Model Deployment

## 1. Struktur dan navigasi
Aplikasi Streamlit multipage dengan navigasi `st.navigation` yang dikelompokkan menjadi tiga bagian.

| Grup | Halaman | Fungsi (panduan Bab 10) | File |
|---|---|---|---|
| Dashboard | Overview | Jumlah order, late rate, on-time rate, tren bulanan | `app/pages/1_overview.py` |
| | Analytics | Peta & bar per wilayah, seller, kategori, jarak, freight, distribusi keterlambatan | `app/pages/2_analytics.py` |
| | Business Insights | Temuan utama, faktor prediktif, rekomendasi per pihak | `app/pages/6_business_insights.py` |
| Model | Model Comparison | Metrik 6 model, confusion matrix & threshold interaktif, ROC/PR, stabilitas temporal | `app/pages/3_model_comparison.py` |
| | Prediction Center | Form checkout → skor risiko, label, penjelasan faktor, rekomendasi | `app/pages/4_prediction_center.py` |
| | Batch Prediction | Upload CSV, validasi schema, prediksi, unduh hasil | `app/pages/5_batch_prediction.py` |
| Operasional | Monitoring | Log prediksi, PSI drift, error, simulasi monitoring historis, pemicu review | `app/pages/7_monitoring.py` |
| | Tentang Model | Model card, fitur, pembagian data, lingkungan | `app/pages/8_about.py` |

Halaman Overview dan Analytics memiliki filter di sidebar (periode, region pelanggan, kategori).

## 2. Struktur folder
```
olist-insight/
├── streamlit_app.py            titik masuk aplikasi (navigasi + sidebar)
├── app/
│   ├── pages/                  8 halaman
│   ├── components/ui.py        gaya, header, filter, template grafik (format angka Indonesia)
│   ├── components/charts.py    grafik Plotly seragam (bar late rate, tren, peta GeoJSON lokal)
│   └── utils/
│       ├── core.py             path + pemuat data/model yang di-cache
│       ├── validation.py       aturan validasi input (error vs warning)
│       ├── inference.py        bangun 21 fitur (logika = training), prediksi SVM, penjelasan per kelompok input, rekomendasi
│       ├── logger.py           log prediksi & error (logs/*.csv)
│       └── monitoring.py       PSI dan pemicu review
├── scripts/build_app_data.py   membangun data ringan untuk app (data/app/)
├── tests/                      24 uji otomatis (pytest)
├── src/                        pipeline data, modeling, loader model (Person 1 & 2)
├── models/                     best_model.joblib (SVM), decision_tree/svm/knn.joblib, metadata, thresholds (Person 2)
└── data/app/                   data ringan yang dibaca aplikasi (± 6 MB)
```
Catatan: titik masuk sengaja `streamlit_app.py` di root, bukan `app/app.py`. Nama `app/app.py` bentrok dengan paket `app` sehingga Python kadang mengimpor file tersebut alih-alih paketnya dan aplikasi gagal start.

## 3. Alur data inferensi
```
input pengguna / CSV
   └─ validation.validate()      tipe, rentang, kode negara bagian, aturan antar-kolom → errors / warnings
        └─ inference.build_features()
              kode pos → centroid kode pos (op.clean_geolocation, sama dengan training)
              kosong/tidak ditemukan → centroid negara bagian (op.state_centroids, sama dengan training)
              distance_km (haversine), same_state, same_region, freight_ratio, payment_value default
              berat/volume kosong → median kategori; purchase_month default = bulan checkout
        └─ SVM decision_function → flag (≥ threshold −0,697) → skor tampilan 0–1 (Platt scaling monoton)
        └─ logger.log_predictions()
```
**Perbaikan dari prototype sebelumnya:** versi awal memakai titik tengah provinsi untuk semua order, sehingga skor aplikasi berbeda dari skor model pada data yang sama (3,9% order berubah label). Dengan input kode pos dan fungsi centroid yang sama dengan training, skor aplikasi kini **identik** dengan skor notebook pada seluruh 14.471 order test (`tests/test_consistency.py`).

**Penjelasan per order:** SVM tidak memiliki kontribusi fitur bawaan, jadi aplikasi memakai metode yang berlaku untuk model apa pun. Setiap kelompok input (lokasi pelanggan, lokasi seller, biaya, riwayat seller, produk, bulan) diganti nilai order tipikal dari data train (`explain_baseline.json`). Fitur turunan dihitung ulang, dan selisih skornya ditampilkan.

## 4. Data yang dibutuhkan aplikasi (`data/app/`)
| File | Isi | Dibuat oleh |
|---|---|---|
| `orders_slim.parquet` | 96.470 order, 17 kolom untuk dashboard | `scripts/build_app_data.py` |
| `zip_centroids.csv`, `state_centroids.csv` | koordinat kode pos & negara bagian (logika training) | idem |
| `test_scores.parquet` | skor test set Decision Tree, SVM, KNN (Model Comparison & simulasi monitoring) | idem |
| `explain_baseline.json` | nilai order tipikal (modus/median train) untuk penjelasan faktor | idem |
| `monitoring_reference.json` | distribusi acuan fitur (train) & skor (validation) | idem |
| `sample_batch.csv` | 30 order nyata dari test set (template batch & contoh form) | idem |
| `reference.json`, `brazil_states.geojson` | median berat/volume/harga per kategori, peta | Person 2 |

Membangun ulang: letakkan 9 CSV Olist di `data/raw/`, lalu `python src/olist_pipeline.py`, notebook 05–06 (bila model dilatih ulang), dan `python scripts/build_app_data.py`.

## 5. Menjalankan secara lokal
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
streamlit run streamlit_app.py          # http://localhost:8501
pytest                                  # 24 uji (uji konsistensi butuh data/processed, selain itu di-skip)
```

## 6. Deployment ke Streamlit Community Cloud
1. Push folder project ke repository GitHub (publik, atau privat dengan akses Streamlit). `.gitignore` sudah mengecualikan data mentah, CSV besar, model RF/KNN, dan log.
2. Buka share.streamlit.io → **Create app** → pilih repository dan branch.
3. **Main file path:** `streamlit_app.py`. **Advanced settings → Python version:** 3.12.
4. Klik **Deploy**. Instalasi memakai `requirements.txt` (scikit-learn dipin 1.6.1 sesuai versi training).
5. Setelah aktif, jalankan *smoke test* di §7 dari perangkat lain (ponsel/laptop teman).

File yang wajib ada di repository: `streamlit_app.py`, `app/`, `src/`, `models/best_model.joblib`, `models/model_metadata.json`, `models/thresholds.json`, `data/app/`, `reports/*.csv`, `reports/selected_model.json`, `reports/feature_dictionary.xlsx`, `reports/model_card.md`, `.streamlit/config.toml`, `requirements.txt`. `models/knn.joblib` (±15 MB) tidak dibutuhkan aplikasi.

**Keterbatasan hosting gratis:** sistem file bersifat sementara, sehingga `logs/` hilang saat aplikasi restart atau tertidur. Untuk pemantauan berkelanjutan, ganti `logger._append()` dengan penulisan ke database (mis. Supabase/Postgres atau Google Sheets).

## 7. Checklist deployment
- [x] Aplikasi memuat model SVM final dan metadata; urutan 21 fitur sesuai `model_metadata.json`
- [x] Preprocessing inferensi identik dengan training (uji pada 14.471 order)
- [x] Validasi schema & input, pesan error yang dapat dipahami, error dicatat ke log
- [x] Disclaimer: skor bukan probabilitas terkalibrasi; model tidak memenuhi kriteria di test
- [x] Waktu respons: 1 order ±33 ms (p95 ±46 ms); batch 10.000 order ±1,5 detik
- [x] Peta tidak bergantung CDN eksternal (digambar dari GeoJSON lokal)
- [x] 24 uji otomatis lolos
- [ ] Deploy ke Streamlit Community Cloud (butuh akun GitHub/Streamlit tim)
- [ ] Smoke test dari perangkat lain: buka 8 halaman, 1 prediksi form, 1 batch dengan template, cek tab Monitoring
