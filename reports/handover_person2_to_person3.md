# Handover: Person 2 (ML Engineer) → Person 3 (Aplikasi) — versi revisi
Pekerjaan Person 2 direvisi agar sesuai panduan. Protokol: `reports/experiment_protocol.md` (ditetapkan sebelum training). Versi lama: `archive/person2_v1/`.

## 1. Ringkasan revisi
| Aspek | Versi lama | Versi revisi (sesuai panduan) |
|---|---|---|
| Algoritma | 6 model, final XGBoost | Decision Tree, SVM, KNN; final **SVM** |
| Fitur | 21 fitur termasuk `est_days` | 21 fitur dari seleksi Person 1 (feature set B), **tanpa `est_days`** |
| Test set | Dilihat sebelum desain fitur final | Dibuka sekali setelah keputusan dikunci (`selected_model.json`) |
| Kriteria | `recall_late_min` kosong | Recall ≥ 0,30 dan lift PR-AUC ≥ 1,5× (ditetapkan sebelum evaluasi) |
| Threshold | F1 maksimum | F1 maksimum dengan syarat recall ≥ 0,30 (di validation) |
| Tuning SVM | C, gamma, class_weight | + **kernel** (linear, RBF, polinomial, sigmoid) |
| Pipeline data | Diubah ke v1.1.0 (`est_days`) | Dikembalikan ke v1.0.0 Person 1; dataset identik dengan serahan Person 1 |
| Notebook & file | Satu notebook gabungan; `dt.joblib` | `05_model_training`, `06_model_evaluation`; `decision_tree.joblib`, `svm.joblib`, `knn.joblib`, `best_model.joblib` |

## 2. Kriteria penerimaan
| Kriteria | Status |
|---|---|
| Split temporal 70/15/15, tuning hanya di train (TimeSeriesSplit) | ✔ |
| Model, feature set, threshold dipilih di validation; test dipakai sekali | ✔ |
| Leakage audit, robustness, reproducibility, analisis error, permutation importance | ✔ lolos |
| Model final + metadata + model card tersimpan; skor setelah load = skor di memori | ✔ |
| Kriteria keberhasilan di **validation** | ✔ terpenuhi (ketiga algoritma) |
| Kriteria keberhasilan di **test** | ✘ **tidak terpenuhi** (ketiga algoritma) |

## 3. Hasil
**Validation (feature set terpilih per algoritma = B_core_kandidat, 21 fitur):**

| Model | PR-AUC | Lift | Recall | Precision |
|---|---:|---:|---:|---:|
| Decision Tree | 0,066 | 1,54× | 62,0% | 5,5% |
| KNN | 0,071 | 1,64× | 52,4% | 7,7% |
| **SVM (final)** | **0,077** | **1,78×** | **34,3%** | **8,2%** |

**Test (sekali):**

| Model | PR-AUC | Baseline | Lift | ROC-AUC | Recall | Precision | Ditandai |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0,046 | 0,043 | 1,08× | 0,513 | 16,3% | 4,4% | 16,0% |
| **SVM (final)** | 0,047 | 0,043 | 1,10× | 0,483 | 13,7% | 4,6% | 12,9% |
| KNN | 0,042 | 0,043 | 0,99× | 0,462 | 19,0% | 4,0% | 20,4% |

Stabilitas per bulan (SVM): lift 2,13× (Apr), 1,84× (Mei), 1,71× (Jun), 2,44× (Jul), **0,82× (Agu 2018)**. Model masih bekerja sampai Juli 2018 dan gagal pada Agustus, bulan dengan lonjakan keterlambatan. Penurunan dari validation ke test adalah *temporal drift*, dan dilaporkan apa adanya.

Fitur terpenting (permutation importance, validation): lintang seller, late rate historis seller, bujur pelanggan, jarak, satu negara bagian.

## 4. Model final
- **SVM** kernel polinomial derajat 2 (aproksimasi Nystroem, 200 komponen, gamma 0,005) + LinearSVC (C = 1), feature set B_core_kandidat (21 fitur).
- Threshold **−0,6969** pada skor *decision function* (bukan probabilitas).
- Untuk tampilan aplikasi, skor dipetakan ke 0–1 dengan Platt scaling monoton (a = 6,0525; b = 2,4271; dipelajari dari train). Ambang tampilan = 0,143. Urutan skor dan label tidak berubah.

## 5. Kontrak input (21 fitur, urutan di `models/model_metadata.json`)
**Input pengguna:** `customer_state`, `seller_state`, kode pos (opsional), `product_category`, `purchase_month` (default bulan checkout), `total_price`, `total_freight`, `payment_value` (opsional), `unique_products`, `unique_sellers`, `avg_product_weight_g`, `total_volume_cm3`, `avg_photos_qty`, `seller_prior_orders`, `seller_prior_late_rate`.
**Dihitung aplikasi:** lat/lng pelanggan & seller, `distance_km`, `same_state`, `same_region`, `freight_ratio`.

## 6. Cara memuat
```python
import sys; sys.path.insert(0, 'src')
import src.predict as P
model = P.load_model()                          # models/best_model.joblib
raw = P.raw_scores(model, X)                    # decision function SVM
flag = raw >= P.THRESHOLD; disp = P.to_display(raw)
```
`scikit-learn==1.6.1` (versi training).

## 7. Keputusan yang perlu diketahui tim
1. Model **tidak memenuhi kriteria di test**. Aplikasi menampilkan peringatan ini di Prediction Center, Model Comparison, dan Business Insights.
2. `purchase_month` ikut dipakai karena feature set B unggul tipis di validation (1,78× vs 1,74× tanpa fitur ini), sesuai prosedur ablation dari Person 1.
3. Laporan Bab IV–V perlu memakai angka revisi ini, bukan angka XGBoost versi lama.
