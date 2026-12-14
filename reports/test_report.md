# Test Report — Aplikasi Olist Insight
**Disusun oleh:** Person 3 · **Tanggal:** 12 Desember 2026 · **Lingkungan uji:** Python 3.13, scikit-learn 1.6.1, streamlit 1.68, pandas 3.0

Perintah: `pytest -v` dari root project. **Hasil: 24 dari 24 uji lolos (±11 detik).** Model yang diuji: SVM final versi revisi (`models/best_model.joblib`).

## 1. Uji halaman (Streamlit AppTest) — `tests/test_app_pages.py`
| Uji | Yang diperiksa | Hasil |
|---|---|---|
| 8 × `test_page_renders` | Setiap halaman (Overview, Analytics, Model Comparison, Prediction Center, Batch Prediction, Business Insights, Monitoring, Tentang Model) dirender tanpa exception | Lolos |
| `test_prediction_center_predicts` | Tombol prediksi menghasilkan skor dan status `diprediksi` | Lolos |
| `test_prediction_center_example_and_zip` | Contoh order nyata dimuat lengkap dengan kode pos lalu diprediksi | Lolos |
| `test_batch_with_sample_file` | File contoh 30 baris diproses seluruhnya | Lolos |

## 2. Konsistensi training vs inference — `tests/test_consistency.py`
| Uji | Yang diperiksa | Hasil |
|---|---|---|
| `test_app_scores_equal_training_scores` | Seluruh 14.471 order test dimasukkan sebagai input mentah; skor SVM aplikasi dibandingkan dengan skor model pada fitur pipeline training | Selisih maks < 10⁻⁶; label 100% sama |
| `test_reproduces_reported_test_metrics` | PR-AUC test dari model yang dimuat aplikasi = 0,0469 (sama dengan notebook 06) | Lolos |

Temuan selama pengujian: penyimpanan koordinat kode pos yang dibulatkan ke 6 desimal mengubah skor hingga 0,031 pada beberapa order, karena nilainya bergeser melewati batas split pohon. File centroid kini disimpan dengan presisi penuh.

## 3. Validasi input dan robustness — `tests/test_validation_robustness.py`
| Uji | Skenario | Perilaku yang diharapkan | Hasil |
|---|---|---|---|
| Input minimal | Hanya 5 kolom wajib | Diprediksi; kolom opsional diisi default | Lolos |
| Kolom wajib hilang | Tanpa `total_freight` | Error schema, tidak ada prediksi | Lolos |
| Nilai tidak valid | Kode negara bagian `XX`, `purchase_month` 13 / teks / desimal, harga negatif, seller > produk, kode pos huruf, late rate 1,7 | Baris ditolak dengan alasan; aplikasi tidak crash | Lolos |
| Kategori & kode pos baru | Kategori belum pernah dilihat, kode pos tidak ada | Diprediksi + peringatan | Lolos |
| Nilai hilang | Berat, volume, late rate, pembayaran kosong | Diprediksi; skor terhingga | Lolos |
| Nilai ekstrem valid | Harga 90.000, ongkir 9.000, berat 150 kg | Diprediksi + peringatan "di luar rentang data training" | Lolos |
| Batch campuran | Baris valid–tidak valid–valid | Urutan baris terjaga; hanya baris valid diprediksi | Lolos |
| Normalisasi | `" rj "`, kode pos `2041` | Menjadi `RJ` dan `02041` | Lolos |
| Waktu respons | Satu prediksi | < 1 detik | Lolos |
| PSI | Distribusi sama vs bergeser vs data terlalu sedikit | < 0,10 / > 0,25 / tidak dihitung | Lolos |
| Penjelasan & label | Penjelasan per kelompok input terhingga; label sama di skala mentah dan skala tampilan | Konsisten | Lolos |

## 4. Kinerja
| Skenario | Waktu |
|---|---|
| 1 order (validasi + fitur + prediksi + log), 50 kali | p50 33,0 ms · p95 45,8 ms |
| Penjelasan faktor 1 order (7 skenario pengganti) | ±146 ms |
| Batch 1.000 order | 0,19 detik |
| Batch 10.000 order | 1,54 detik |
| Batch 50.000 order (batas maksimum) | 8,23 detik |

## 5. Uji manual (browser)
Seluruh 8 halaman dibuka di Chrome 1400 px dan diperiksa secara visual. Perbaikan yang dilakukan dari pemeriksaan ini:
1. Titik masuk `app/app.py` gagal start karena bentrok nama dengan paket `app` → dipindah ke `streamlit_app.py`.
2. Peta Plotly kosong karena membutuhkan unduhan dari `cdn.plot.ly` → diganti peta dari GeoJSON lokal.
3. Label "Risiko rendah" bertentangan dengan persentil tinggi pada skor dekat threshold → diganti "Di bawah ambang risiko" + penjelasan.
4. PSI pada sedikit prediksi uji memberi alarm palsu → batas minimum dinaikkan menjadi 100 order + catatan tafsir.
5. Persentase ulasan bintang 1 kini dihitung hanya dari order yang memiliki ulasan (53,8%).

## 6. Belum diuji
- Akses dari perangkat lain setelah deploy publik (lihat checklist deployment).
- Uji beban dengan banyak pengguna bersamaan.
