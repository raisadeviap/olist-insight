# Monitoring & Maintenance Plan — Olist Insight
**Disusun oleh:** Person 3 (bersama Person 2) · **Fase CRISP-ML(Q):** 6 – Monitoring and Maintenance

Dataset Olist adalah data historis 2016–2018 dan aplikasi ini prototype, sehingga rencana ini **tidak diklaim sebagai pemantauan logistik live**. Rencana ini siap diterapkan bila aplikasi kelak menerima transaksi baru. Implementasinya sudah ada di aplikasi (halaman Monitoring, `app/utils/logger.py`, `app/utils/monitoring.py`).

## 1. Apa yang dicatat
Setiap order yang diproses (form atau batch) ditulis ke `logs/predictions.csv`:

| Kelompok | Kolom |
|---|---|
| Permintaan | `timestamp` (UTC), `request_id`, `source` (single/batch), `model_version`, `latency_ms`, `rows_in_request` |
| Hasil | `status` (diprediksi/ditolak), `raw_score` (SVM), `risk_score` (skala 0–1), `flag_late`, `errors`, `warnings` |
| Input utama | `customer_state`, `seller_state`, `product_category`, `purchase_month`, `distance_km`, `total_freight`, `payment_value`, `avg_product_weight_g`, `total_volume_cm3`, `seller_prior_orders`, `seller_prior_late_rate` |

Error tak terduga dan error schema ditulis ke `logs/errors.csv`. Di Streamlit Community Cloud file ini hilang saat restart, sehingga untuk penggunaan nyata penulisan log dipindah ke database.

## 2. Indikator yang dipantau
| Aspek | Indikator | Acuan | Frekuensi |
|---|---|---|---|
| Kualitas input | % input ditolak, % nilai hilang, % kategori/negara bagian baru | 0% pada data historis | harian |
| Distribusi input | PSI 7 fitur numerik + 3 kategorikal vs data train (bin desil) | `data/app/monitoring_reference.json` | mingguan (≥ 100 order) |
| Distribusi prediksi | % order ditandai berisiko, PSI skor | 17,9% & distribusi skor validation | mingguan |
| Operasional | jumlah prediksi, latency p95, jumlah error | p95 ±46 ms | harian |
| Performa (saat label tersedia) | recall, precision, F1, PR-AUC, lift vs late rate | test: recall 13,7%, lift 1,10× | bulanan |

PSI: < 0,10 stabil · 0,10–0,25 perlu diperhatikan · > 0,25 bergeser signifikan.

## 3. Pemicu review model
1. PSI fitur penting (`seller_prior_late_rate`, `distance_km`, `total_freight`) > 0,25.
2. Proporsi order ditandai berisiko berbeda lebih dari 2× dari acuan validation (17,9%).
3. Input ditolak > 5% dari permintaan.
4. Kategori/negara bagian baru > 2% dari order.
5. Latency p95 > 2.000 ms atau error aplikasi berulang.
6. Saat label aktual tersedia: recall kelas terlambat turun > 20% relatif terhadap test, atau lift PR-AUC < 1,5×.

## 4. Bukti dari simulasi historis
Prosedur ini dijalankan pada periode test (Juni–Agustus 2018) di tab *Simulasi historis* dengan model final SVM. Setiap bulan diperlakukan sebagai data baru:

| Bulan | Late rate | PSI late rate seller | PSI ongkir | PSI skor | Recall | Lift PR-AUC | Pemicu |
|---|---:|---:|---:|---:|---:|---:|---|
| Jun 2018 (mulai 21 Jun) | 1,0% | 0,66 | 0,36 | 0,01 | 42,1% | 2,41× | input |
| Jul 2018 | 3,4% | 0,45 | 0,33 | 0,02 | 26,9% | 2,44× | input |
| Agu 2018 | 6,2% | 0,34 | 0,29 | 0,06 | 5,3% | 0,82× | input + lift < 1,5× |

Pergeseran input, terutama riwayat keterlambatan seller dan ongkir, sudah memicu peringatan sejak Juni 2018, dua bulan sebelum performa jatuh pada Agustus 2018. Sebaliknya, distribusi skor model tetap stabil (PSI < 0,1). Artinya, memantau skor saja tidak cukup; pemicu berbasis PSI input dan evaluasi ulang dengan label tetap diperlukan.

## 5. Prosedur bila pemicu aktif
1. **Periksa data dulu.** Cek log input: perubahan format, kategori baru, atau lonjakan input tidak valid adalah masalah data, bukan model.
2. **Evaluasi ulang.** Bila label aktual sudah tersedia (± 1–2 bulan setelah pembelian), hitung recall, precision, F1, dan PR-AUC pada periode terbaru.
3. **Latih ulang bila perlu.** Tetapkan dulu protokol (kriteria, fitur, prosedur pemilihan) seperti `reports/experiment_protocol.md`, lalu jalankan `python src/olist_pipeline.py` → notebook 05 (training) → notebook 06 (evaluasi test sekali) → QA: leakage audit, robustness, `pytest` (termasuk uji konsistensi).
4. **Persetujuan.** Model baru hanya menggantikan model aktif bila lolos kriteria pada validation dan test terbaru serta disetujui tim (Person 2: metrik, Person 3: uji aplikasi, Person 1: data).
5. **Rilis.** Notebook 05–06 menghasilkan `models/best_model.joblib`, `model_metadata.json`, dan `selected_model.json` baru; jalankan `python scripts/build_app_data.py`, `pytest`, lalu deploy.
6. **Rollback.** Simpan folder `models/` versi lama (mis. tag Git) agar dapat dikembalikan bila model baru bermasalah.

## 6. Penanggung jawab
| Tugas | Person |
|---|---|
| Memeriksa halaman Monitoring dan log | Person 3 |
| Evaluasi ulang dan retraining | Person 2 |
| Pembaruan pipeline data dan validasi data baru | Person 1 |
| Persetujuan penggantian model | Semua anggota |
