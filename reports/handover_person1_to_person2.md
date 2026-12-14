# Handover: Person 1 → Person 2 (dan Person 3)
Sesuai Bab 12 panduan. **Kriteria penerimaan:** satu baris per order ✔ · target valid ✔ · tidak ada fitur leakage ✔ · schema terdokumentasi ✔

## Artefak
| Artefak | Lokasi |
|---|---|
| Dataset modeling (untuk training) | `data/processed/olist_modeling_dataset.csv` |
| Dataset analitik (untuk dashboard Person 3, termasuk kolom pasca-checkout) | `data/processed/olist_analysis_dataset.csv` |
| Schema fitur (tipe, kategori valid, rentang, split) | `data/processed/feature_schema.json` |
| Feature dictionary + leakage audit | `reports/feature_dictionary.xlsx` |
| Data dictionary (kolom mentah) | `reports/data_dictionary.xlsx` |
| Pipeline (fungsi reusable) | `src/olist_pipeline.py` |
| Log build | `data/processed/build_log.json` |

Rebuild dari raw: `python src/olist_pipeline.py` (±10 detik).

## Definisi target
`is_late_delivery` = 1 jika tanggal terima (kalender) > tanggal estimasi; hanya order delivered. **6.534 Late / 89.936 On Time (6,77%).**

## Cara memuat
```python
import pandas as pd, sys; sys.path.insert(0, 'src'); import olist_pipeline as op
df = pd.read_csv('data/processed/olist_modeling_dataset.csv', parse_dates=['order_purchase_timestamp'],
                 dtype={'customer_zip_code_prefix': str, 'seller_zip_code_prefix': str})
X = df[op.CATEGORICAL_FEATURES + op.NUMERIC_FEATURES]; y = df[op.TARGET]
```
- `order_id` = identifier (drop). `order_purchase_timestamp` = kunci split (bukan fitur).
- `customer_zip_code_prefix` / `seller_zip_code_prefix` tidak direkomendasikan (kardinalitas sangat tinggi; informasinya sudah ada di lat/lng dan state).

## Fitur (37)
**Kategorikal (6):** customer_state, customer_region, seller_state, seller_region, product_category (74 nilai), payment_type
**Numerik (31):** customer_lat/lng, seller_lat/lng, distance_km, same_state, same_region, geo_imputed, total_items, unique_products, unique_sellers, n_categories, total_price, total_freight, avg_product_price, max_item_price, freight_ratio, total_weight_g, avg_product_weight_g, total_volume_cm3, avg_photos_qty, payment_value, payment_installments, n_payments, n_payment_types, purchase_hour, purchase_dayofweek, purchase_month, is_weekend, seller_prior_orders, seller_prior_late_rate

## Hasil seleksi fitur (Sankey, notebook 04 §4b, dihitung hanya pada data train)
Metode: Cramér's V terhadap target (desil untuk numerik) + redundansi |Spearman| ≥ 0,90 / V ≥ 0,95. Diagram: `reports/figures/12_sankey_feature_selection.(png|html)`.
- **Ambil – core (11):** customer_state, customer_lng, customer_lat, distance_km, same_state, total_freight, seller_prior_late_rate, seller_state, seller_lat, product_category, seller_prior_orders
- **Pertimbangkan – uji ablation (10):** purchase_month (V tertinggi tetapi berisiko drift), payment_value, seller_lng, same_region, avg_product_weight_g, total_volume_cm3, unique_sellers, avg_photos_qty, unique_products, freight_ratio
- **Buang (16):** redundan → customer_region, seller_region, avg_product_price, max_item_price, total_price, total_weight_g; sangat lemah → total_items, payment_installments, purchase_dayofweek, payment_type, n_categories, n_payment_types, n_payments, purchase_hour, is_weekend, geo_imputed

Saran eksperimen: (1) core saja, (2) core + kandidat, (3) (2) tanpa purchase_month → pilih berdasarkan PR-AUC/Recall validation, lalu konfirmasi dengan permutation importance. Daftar ada di `feature_schema.json → feature_selection`.

## Rekomendasi preprocessing untuk Person 2 (semuanya DI DALAM sklearn Pipeline)
1. `seller_prior_late_rate`: `SimpleImputer` (median/konstanta = late rate train) + gunakan `seller_prior_orders == 0` sebagai indikator.
2. One-hot: `OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=50)` untuk menangani kategori langka dan kategori baru di aplikasi.
3. **Outlier (SVM/KNN):** jangan hapus baris. Untuk `op.OUTLIER_CAP_FEATURES` gunakan `op.Winsorizer(0.01, 0.99)` → `FunctionTransformer(np.log1p)` → `StandardScaler` di dalam ColumnTransformer. Decision Tree tidak perlu perlakuan ini. Lihat notebook 04 §4a.
4. Class imbalance: `class_weight='balanced'` (DT, SVM); untuk KNN gunakan undersampling **hanya pada train**.
5. SVM dengan kernel RBF pada ~67 ribu baris cukup berat → pertimbangkan `LinearSVC`/`SGDClassifier`, subsample saat tuning, atau `Nystroem` + linear SVM. Probabilitas: `CalibratedClassifierCV`.

## Temporal split yang disarankan (70/15/15, dari dataset final)
| Set | Baris | Periode | Late rate |
|---|---:|---|---:|
| Train | 67.529 | 2016-09-15 → 2018-04-15 | 7,83% |
| Validation | 14.470 | 2018-04-15 → 2018-06-21 | 4,31% |
| Test | 14.471 | 2018-06-21 → 2018-08-29 | 4,28% |

⚠️ **Base rate turun dari train ke val/test** (lonjakan Feb–Mar 2018). Konsekuensinya: (a) bandingkan PR-AUC dengan baseline late rate setiap set, (b) threshold dipilih pada validation, (c) laporkan ROC-AUC sebagai metrik yang tahan terhadap perubahan prior. Data 2016 hanya 267 order; boleh dibuang dari train jika mengganggu.

## Catatan untuk Person 3 (aplikasi)
- Form prediksi harus meminta input yang sama dengan daftar fitur. Fitur turunan (distance, region, same_state, fitur waktu, freight_ratio) dihitung otomatis memakai fungsi di `src/olist_pipeline.py` (`haversine_km`, `STATE_TO_REGION`, centroid zip).
- Nilai kategori yang valid dan rentang numerik tersedia di `feature_schema.json` untuk validasi input.
- Grafik EDA siap pakai tersedia di `reports/figures/`; angka dashboard dapat diambil dari `olist_analysis_dataset.csv`.

## Keputusan yang perlu disetujui tim
1. Label per **tanggal kalender** (6,77%) vs timestamp (8,11%).
2. `order_estimated_delivery_date` **tidak** dipakai sebagai fitur.
3. Fitur tambahan `seller_prior_orders` / `seller_prior_late_rate` (point-in-time, aman dari leakage, tetapi tidak tercantum di panduan awal).
