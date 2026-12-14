# Protokol Eksperimen Modeling (revisi agar sesuai panduan)
**Ditetapkan:** 12 Desember 2026, 02.13 UTC — **sebelum** model revisi dilatih atau dievaluasi.
**Konteks:** revisi pekerjaan Person 2 agar sesuai panduan Bab 4.2, 7, dan 9.2. Versi sebelumnya diarsipkan di `archive/person2_v1/`.

## 1. Penyimpangan versi sebelumnya yang diperbaiki
| No. | Penyimpangan (versi Person 2) | Ketentuan panduan | Perbaikan |
|---|---|---|---|
| 1 | Fitur `est_days` ditambahkan setelah melihat hasil test iterasi 1 | 7.2: test set hanya dipakai satu kali setelah keputusan model ditetapkan | Semua keputusan ditetapkan di dokumen ini sebelum training; test dibuka sekali di notebook 06 |
| 2 | `est_days` (turunan `order_estimated_delivery_date`) dipakai sebagai fitur | 4.2: hanya boleh jika terbukti tersedia saat checkout; laporan Person 1 mengecualikannya | `est_days` **tidak dipakai** |
| 3 | Model final XGBoost | 1, 7, 9.2: algoritma project adalah Decision Tree, SVM, KNN | Model final dipilih hanya dari DT, SVM, KNN |
| 4 | `recall_late_min` tidak ditetapkan | 7.4: kriteria minimum Recall dan PR-AUC disepakati sebelum evaluasi final | Kriteria ditetapkan di §3 |
| 5 | SVM tidak menguji parameter `kernel` | 7.2: SVM dituning pada C, kernel, gamma, class_weight | Kernel linear, RBF, polinomial, sigmoid diuji |
| 6 | Seleksi fitur Person 1 diubah (`est_days` ditandai "Ambil"); `data/processed` tidak sesuai kode | Handover Person 1 → 2; reproducibility | Seleksi Person 1 dikembalikan; dataset dibangun ulang dari CSV mentah |
| 7 | Notebook 05 dan 06 digabung; nama file model berbeda | Bab 13: `05_model_training`, `06_model_evaluation`, `decision_tree.joblib`, `svm.joblib`, `knn.joblib`, `best_model.joblib` | Mengikuti struktur Bab 13 |

## 2. Data dan fitur
- Dataset: `data/processed/olist_modeling_dataset.csv` (pipeline v1.1.0), 96.470 order delivered berlabel.
- Split temporal 70/15/15 berdasarkan `order_purchase_timestamp` (panduan 7.1).
- Feature set dari seleksi Person 1 (`reports/feature_dictionary.xlsx`, sheet `feature_selection`):
  - **A_core**: 11 fitur "Ambil".
  - **B_core_kandidat**: A + 10 fitur "Pertimbangkan".
  - **C_tanpa_purchase_month**: B tanpa `purchase_month`.
- Tidak ada fitur lain yang ditambahkan, termasuk `est_days`.

## 3. Kriteria keberhasilan (panduan 7.4)
- **Recall kelas Late ≥ 0,30** pada threshold terpilih.
- **Lift PR-AUC ≥ 1,5×** terhadap baseline (proporsi kelas Late pada set yang dievaluasi).
- Precision dipantau dan dilaporkan, tanpa batas minimum.

## 4. Prosedur
1. Tuning `RandomizedSearchCV` + `TimeSeriesSplit(3)` **hanya pada data train**, metrik `average_precision`.
   - DT: max_depth, min_samples_split, min_samples_leaf, criterion, class_weight.
   - SVM: kernel (linear / RBF / polinomial / sigmoid), C, gamma, class_weight. Kernel non-linear diaproksimasi Nystroem + LinearSVC agar komputasinya layak untuk 67 ribu baris.
   - KNN: n_neighbors, weights, metric (euclidean = p 2, manhattan = p 1), rasio undersampling (hanya di train).
2. Refit konfigurasi terbaik pada seluruh train.
3. **Threshold** setiap model dipilih di validation: F1 tertinggi di antara threshold yang memberi recall ≥ 0,30.
4. **Pemilihan model final** di validation: di antara 9 kombinasi (3 model × 3 feature set) yang memenuhi kedua kriteria, pilih PR-AUC validation tertinggi. Bila tidak ada yang memenuhi, pilih PR-AUC tertinggi dan laporkan bahwa kriteria tidak terpenuhi.
5. Keputusan disimpan ke `reports/selected_model.json` di notebook 05.
6. Notebook 06 memuat keputusan tersebut, lalu mengevaluasi test set **satu kali**. Tidak ada perubahan model, fitur, atau threshold setelah test dibuka.
7. QA: leakage audit, robustness, reproducibility (skor setelah load dari disk = skor di memori), analisis error, permutation importance (validation), stabilitas temporal, model card.
