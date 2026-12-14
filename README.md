# Dashboard Segmentasi Pinjaman Mikro Kiva

Dashboard Streamlit untuk Final Project Big Data Analytics (Clustering & Segmentation, K-Means).

## Menjalankan di komputer sendiri
```bash
pip install -r requirements.txt
streamlit run app.py
```
Browser akan terbuka di http://localhost:8501. Peta dunia butuh koneksi internet (peta dimuat dari CDN Plotly).

## Deploy online (gratis) ke Streamlit Community Cloud
1. Buat repo GitHub baru, lalu unggah **seluruh isi folder ini** (termasuk folder `data/` dan `.streamlit/`).
   Ukuran parquet ±14 MB, aman di bawah batas GitHub 100 MB.
2. Buka https://share.streamlit.io → *Create app* → pilih repo → *Main file path*: `app.py` → *Deploy*.
3. Link dashboard bisa dicantumkan di laporan (Bab IV / Lampiran).

## Struktur
| File | Isi |
|---|---|
| `app.py` | Aplikasi dashboard (8 halaman) |
| `segments.json` | Nama, warna, deskripsi, risiko, strategi, KPI, dan SDG tiap segmen. **Edit file ini untuk mengubah nama/rekomendasi** tanpa menyentuh kode |
| `data/kiva_dashboard.parquet` | Data hasil clustering (663.730 pinjaman), versi ringkas dari CSV 128 MB |
| `data/model_params.json` | Parameter scaler + centroid K-Means (dipakai Simulator, tanpa perlu scikit-learn) |
| `data/k_eval.json` | Hasil evaluasi k = 2–10 dari notebook |
| `prepare_data.py` | Skrip untuk membuat ulang isi folder `data/` bila notebook dijalankan ulang |

## Jika notebook dijalankan ulang
Hasil clustering bisa berubah, jadi data dashboard perlu dibuat ulang:
```bash
pip install scikit-learn joblib pycountry
python prepare_data.py --csv output/23A_BigData_1_HasilOlahData.csv --model-dir model --k-eval data/k_eval.json
```
Setelah itu, periksa kembali `segments.json`, karena nomor klaster bisa tertukar.
