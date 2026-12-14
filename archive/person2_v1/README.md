# Arsip: pekerjaan Person 2 versi pertama (tidak dipakai)
Disimpan untuk keterlacakan. Versi ini **diganti** karena menyimpang dari panduan (rincian: `reports/experiment_protocol.md` di root project):
1. `est_days` (turunan `order_estimated_delivery_date`) dipakai sebagai fitur dan ditambahkan setelah melihat hasil test.
2. Model final XGBoost, bukan salah satu dari Decision Tree, SVM, KNN.
3. Kriteria minimum recall tidak ditetapkan sebelum evaluasi.
4. Parameter `kernel` SVM tidak dituning; seleksi fitur Person 1 diubah; `data/processed` tidak sesuai kode.

Isi: `models/` (model XGBoost & pendukung; rf.joblib dan knn.joblib dihapus karena ukurannya ±60 MB), `reports/` (hasil, model card, handover lama),
`notebooks/` (notebook gabungan lama), `prototype_app/` (app.py, app_lengkap.py, server.py versi awal; membutuhkan model lama dan tidak dijalankan lagi).
Hasil versi lama (test): XGBoost PR-AUC 0,0567, lift 1,32×. Angka ini tidak murni karena desain fitur dipengaruhi data test.
