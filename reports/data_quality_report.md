# Data Quality Report — Olist Insight
**Disusun oleh:** Person 1 (Data Analyst & Data Engineer) · **Fase:** CRISP-ML(Q) 1–2 · **Pipeline:** `src/olist_pipeline.py` v1.0.0
Bukti lengkap: `notebooks/01_data_understanding.ipynb`, `02_data_preprocessing.ipynb`, dan `reports/data_dictionary.xlsx`.

## 1. Inventaris data mentah
| Tabel | Baris | Kolom | Kunci |
|---|---:|---:|---|
| orders | 99.441 | 8 | order_id |
| customers | 99.441 | 5 | customer_id |
| order_items | 112.650 | 7 | order_id + order_item_id |
| order_payments | 103.886 | 5 | order_id + payment_sequential |
| order_reviews | 99.224 | 7 | review_id (814 duplikat) |
| products | 32.951 | 9 | product_id |
| sellers | 3.095 | 4 | seller_id |
| geolocation | 1.000.163 | 5 | tidak ada (banyak titik per zip prefix) |
| category_translation | 71 | 2 | product_category_name |

Rentang `order_purchase_timestamp`: 2016-09-04 s/d 2018-10-17.

## 2. Integritas relasi
- Seluruh foreign key valid (100%): orders→customers, items→orders/products/sellers, payments/reviews→orders.
- 775 order (0,78%) tidak memiliki item. Seluruhnya **bukan** order delivered, sehingga tidak masuk dataset modeling.
- 1 order delivered tidak memiliki data payment → fallback (lihat §4).
- Relasi item, payment, dan review bersifat 1:N terhadap order → **wajib diagregasi sebelum join**. 1,3% order memiliki lebih dari 1 seller dan 2,3% memiliki lebih dari 1 jenis pembayaran.

## 3. Temuan kualitas
| Isu | Jumlah | Dampak |
|---|---:|---|
| `review_comment_title` / `message` kosong | 88% / 59% | tidak dipakai (dilarang sebagai fitur) |
| `order_delivered_customer_date` kosong | 2.965 | order tidak dapat diberi label |
| Status delivered tetapi tanpa tanggal terima | 8 | dikeluarkan dari label |
| Status ≠ delivered tetapi ada tanggal terima | 6 | dikeluarkan (label hanya untuk delivered) |
| `order_delivered_carrier_date` < tanggal beli | 166 | kolom tidak dipakai sebagai fitur; dicatat saja |
| Kategori produk kosong | 610 produk | → `unknown` |
| Kategori tanpa terjemahan Inggris | 2 | terjemahan manual |
| Berat / dimensi produk kosong | 2 | median kategori |
| Berat produk = 0 g | 4 | median kategori |
| `payment_installments` = 0 | 2 | → 1 |
| `payment_value` = 0 | 9 | dipertahankan (voucher) |
| `payment_type` = not_defined | 3 | tidak muncul pada order delivered |
| `freight_value` = 0 | 383 item | dipertahankan (gratis ongkir valid) |
| Duplikat persis geolocation | 261.831 | dihapus |
| Koordinat di luar Brasil | 42 | dihapus sebelum centroid |
| Kode pos customer / seller tanpa koordinat | 0,28% / 0,23% | fallback centroid state, `geo_imputed = 1` (477 order) |
| `order_estimated_delivery_date` selalu 00:00:00 | 100% | **label dihitung per tanggal kalender** (lihat §5) |

## 4. Aturan cleaning dan agregasi (terdokumentasi)
1. **Zip prefix** dibaca sebagai string 5 digit (zero-padded).
2. **Geolocation:** dedup → filter bounding box Brasil → centroid **median** per prefix. Fallback: median state; flag `geo_imputed`.
3. **Products:** rename kolom salah eja (`lenght`→`length`); terjemahan kategori; berat/dimensi ≤ 0 atau NaN → median kategori, lalu median global; `volume = P × T × L`.
4. **Items → order:** join items+products+sellers di level item, lalu agregasi (count, nunique, sum, mean, max). *Primary seller* dan *primary category* = nilai item terbesar (seri → alfabet).
5. **Payments → order:** `payment_value` = sum, `installments` = max, `payment_type` = jenis dengan nilai terbesar, `n_payments`, `n_payment_types`. Order tanpa payment: `payment_type = unknown`, `payment_value = harga + ongkir`.
6. **Join final:** orders (berlabel) ⟕ customers ⟕ item_agg ⟕ payment_agg ⟕ geolocation. Assertion: `order_id` unik setelah setiap join.

## 5. Target
`is_late_delivery = 1` jika `date(order_delivered_customer_date) > date(order_estimated_delivery_date)`; hanya untuk order `delivered` dengan kedua tanggal lengkap.

| Metode | Late | On Time | Late rate |
|---|---:|---:|---:|
| Timestamp (angka awal panduan) | 7.826 | 88.644 | 8,11% |
| **Tanggal kalender (dipakai)** | **6.534** | **89.936** | **6,77%** |

Alasan: estimasi tersimpan pukul 00:00, sehingga perbandingan timestamp akan menandai setiap order yang tiba *pada hari estimasi* sebagai terlambat. Hal ini bertentangan dengan definisi panduan ("sama dengan … = On Time"). **Keputusan ini perlu disetujui tim.** Untuk kembali ke metode timestamp cukup hapus `.dt.normalize()` di `make_target()`.

## 6. Dataset final
- `data/processed/olist_modeling_dataset.csv`: **96.470 baris × 42 kolom**, satu baris per order, terurut berdasarkan waktu.
- Missing value hanya pada `seller_prior_late_rate` (5.265 baris = seller tanpa riwayat; disengaja, diimputasi di pipeline model).
- Tidak ada kolom pasca-checkout (assertion otomatis + leakage audit di notebook 04).
- Uji point-in-time fitur histori seller: 300/300 sampel cocok.

## 7. Outlier
- **Tidak valid** (sudah dibersihkan, §4): berat 0 g, dimensi kosong, cicilan 0, koordinat di luar Brasil.
- **Valid tetapi ekstrem**: aturan IQR menandai 50,8% baris train pada minimal satu fitur (skew 1,6–10,7). Outlier memiliki late rate **lebih tinggi** (jarak 13,8% vs 7,3%; freight 10,9% vs 7,5%), sehingga **tidak ada baris yang dihapus**.
- **Penanganan**: `Winsorizer` (persentil 1–99, fit pada train) + `log1p` di dalam pipeline untuk SVM/KNN; Decision Tree tanpa perlakuan. Skew setelah perlakuan: −1,0 s/d 1,4. CSV tetap menyimpan nilai asli. Detail: notebook 04 §4a, `reports/figures/13_outlier_boxplot.png`, `feature_schema.json → outlier_handling`.

## 8. Risiko yang tersisa
- **Drift base rate:** late rate bulanan berkisar 1–19%; split temporal 70/15/15 menghasilkan train 7,8%, validation 4,3%, test 4,3%.
- **Order non-delivered tidak berlabel:** model tidak berlaku untuk pembatalan.
- **Data historis 2016–2018:** aplikasi adalah prototype, bukan sistem logistik real-time.
