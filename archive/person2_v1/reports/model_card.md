# Model Card – Olist Delivery Risk
- **Model:** XGBoost  |  **Dibuat:** 2026-12-06T10:55:42  |  **Feature set:** C_tanpa_purchase_month (21 fitur)
- **Tujuan:** memprediksi risiko `is_late_delivery` (1 = Late) pada saat checkout (prototype berbasis data historis Olist 2016–2018).
- **Target:** 1 jika tanggal terima > tanggal estimasi; hanya order delivered.
- **Data:** train 67,529 / val 14,470 / test 14,471 baris (split temporal 70/15/15).
- **Threshold:** 0.7126 (dipilih di validation; skor = probability).

## Performa (test, sekali)
| Metrik | Nilai |
|---|---|
| pr_auc | 0.0567 |
| roc_auc | 0.5538 |
| recall_late | 0.2274 |
| precision_late | 0.0553 |
| f1_late | 0.089 |
| accuracy | 0.8005 |
| baseline_pr_auc | 0.0428 |

## Batasan
- Hanya order *delivered*; tidak memprediksi pembatalan. Asosiasi historis, bukan sebab-akibat.
- Base rate bergeser (train ~7,8% → val/test ~4,3%); precision bergantung pada base rate.
- Data 2016–2018, bukan integrasi logistik real-time.
- Model memakai `est_days` (lama estimasi pengiriman yang diinformasikan ke pelanggan saat checkout); aplikasi harus menyediakan nilainya. Asumsi bahwa estimasi tersedia saat checkout bersumber dari deskripsi dataset Olist dan perlu disetujui tim (panduan 4.2).
- Pola keterlambatan bergeser antar periode (temporal drift). Iterasi 1 (tanpa est_days) tidak mengalahkan baseline di test. Penambahan est_days diputuskan setelah melihat hasil iterasi 1, sehingga test tidak sepenuhnya murni; lihat `reports/temporal_stability.csv`.

## QA yang dilakukan
Leakage audit lolos · robustness (nilai hilang, kategori baru, nilai ekstrem) lolos · seed 42 · versi library tercatat di `model_metadata.json`.

