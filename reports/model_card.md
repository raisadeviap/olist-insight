# Model Card – SVM (Olist Insight)

**Tujuan:** menandai pesanan yang berisiko terlambat pada saat checkout (klasifikasi biner `is_late_delivery`).
**Data:** Olist 2016–2018, 96.470 pesanan delivered; split temporal 70/15/15 (train s.d. 15 Apr 2018, validation s.d. 21 Jun 2018, test s.d. 29 Agu 2018).
**Algoritma yang dibandingkan:** Decision Tree, SVM, KNN (panduan). Model final dipilih di validation.
**Fitur (21, feature set B_core_kandidat):** customer_state, customer_lng, customer_lat, distance_km, same_state, total_freight, seller_prior_late_rate, seller_state, seller_lat, product_category, seller_prior_orders, purchase_month, payment_value, seller_lng, same_region, avg_product_weight_g, total_volume_cm3, unique_sellers, avg_photos_qty, unique_products, freight_ratio. `est_days` dan seluruh kolom pasca-checkout tidak dipakai.
**Hyperparameter:** {'nys__n_components': 200, 'nys__kernel': 'poly', 'nys__gamma': 0.005, 'nys__degree': 2, 'clf__class_weight': None, 'clf__C': 1}
**Threshold:** -0.6969 (F1 maksimum dengan recall Late >= 0,30, dipilih di validation). Jenis skor: decision_function.

## Kinerja
| Set | PR-AUC | Baseline | Lift | ROC-AUC | Recall Late | Precision Late |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 0.0769 | 0.0431 | 1.78x | – | 0.343 | – |
| Test | 0.0469 | 0.0428 | 1.10x | 0.483 | 0.137 | 0.046 |

Kriteria (recall >= 0.3, lift >= 1.5x): validation **terpenuhi**, test **tidak terpenuhi**.

## Keterbatasan
- Pola keterlambatan bergeser antarperiode (late rate train 7,8% vs validation/test 4,3%); performa test lebih rendah daripada validation.
- Skor adalah decision function SVM; aplikasi menampilkannya pada skala 0–1 melalui Platt scaling monoton, sehingga bukan probabilitas terkalibrasi.
- Model berbasis data historis; gunakan sebagai sinyal awal, bukan keputusan otomatis.
- Test period sempat dilihat pada eksperimen versi sebelumnya (diarsipkan); pada revisi ini keputusan dikunci sebelum test dibuka.

## QA
Leakage audit lolos · robustness (nilai hilang, kategori baru, nilai ekstrem, seller baru) lolos · skor setelah load dari disk identik · seed 42 · lingkungan: {'python': '3.13.18', 'scikit-learn': '1.6.1', 'pandas': '3.0.5', 'numpy': '2.5.3', 'joblib': '1.6.0', 'pipeline_version': '1.1.0', 'random_seed': 42}
