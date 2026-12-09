# FINALIZATION CHANGELOG — Final Version

Ringkasan perubahan terarah pada direktori `revision_final/` berbasis `revision_v2_1/`.

---

## 1. Temuan yang Diperbaiki & Bagian Notebook yang Diubah

| Kelompok | Temuan yang Diperbaiki | Bagian / Cell Notebook | Perubahan yang Dilakukan |
| :--- | :--- | :--- | :--- |
| **A — Pemisahan `income`** | Penggunaan `income` masih muncul sebelum clustering pada audit duplikasi/missingness (Cell 7), distribusi pasca-deduplikasi (Cell 12), dan TVD audit representativitas (Cell 18). | Cell 7, 12, 17–18, 43–44, 51 | Menghapus `income` dari Cell 7, 12, dan `cat_audit_cols` (Cell 18); memindahkan distribusi `income` dataset bersih & perbandingan `workclass missing` vs `income` ke Bagian 22 (*Post-Clustering Income Profiling & External Association Analysis*); menambahkan assertion `"income" not in df_cat_audit["Variabel"].values`. |
| **B — Konsistensi Decision Matrix** | Narasi Tingkat B menyebut `Agg-Ward k=3..4`, tetapi tabel Tingkat B di V2.1 belum mencantumkan `Agg-Ward (k=4)`; nilai `NaN` pada `Mean_Sens_ARI` perlu ditandai `N/A`. | Cell 38–39, 51 | Menambahkan `Agg-Ward (k=4)` ke tabel `df_substantive` Tingkat B; mengganti `np.nan` menjadi `"N/A"` pada `Mean_Sens_ARI (Info)`; memperjelas bahwa `Avg_Rank_4Kriteria` hanya menghitung 4 metrik kuantitatif (Tingkat A) dan model final dipilih dari gabungan Tingkat A & B tanpa `income`. |
| **C — Validitas Interpretasi Cluster & Visualisasi** | (1) Kalimat missingness Cluster 2 berbunyi *"tanpa catatan pekerjaan"*; (2) label grafik menggunakan istilah *"Populasi (32.537)"* / *"Pop Mean"*; (3) `education_num` divisualisasikan dengan KDE kontinu pada Cell 18. | Cell 9, 17–18, 42, 51 | (1) Mengubah narasi Cluster 2 menjadi *"pendataan dan verifikasi ulang informasi pekerjaan pada 7,49% anggota yang memiliki nilai missing pada atribut workclass dan occupation"*; (2) mengganti label *"Populasi"* menjadi *"Dataset Bersih / Kerangka Sampling (N=32.537)"* & *"Mean Dataset Bersih"*; (3) mengganti KDE `education_num` di Cell 18 menjadi bar chart diskret dengan label `education_num (Ordinal Score 1–16)`. |
| **D — Konsistensi Dokumentasi & Judul** | Judul validasi masih menyebut `Revision V2.1`, dan penyebab rendahnya Silhouette / tingginya DBI perlu dirumuskan lebih hati-hati tanpa klaim penyebab tunggal. | Cell 48, 50–51, `README_Unsupervised.md`, `FINALIZATION_CHANGELOG.md` | Mengubah judul validasi ke `Final Version`; memperbarui poin keterbatasan representasi data campuran agar lebih hati-hati; menambahkan keterbatasan ketiadaan variabel masa kerja; menyelaraskan seluruh isi `README_Unsupervised.md`. |

---

## 2. Validasi yang Dijalankan

- **Perintah:** `python -m nbconvert --to notebook --execute --inplace DS_Unsupervised_Segmentation.ipynb --ExecutePreprocessor.timeout=600` (dari `revision_final/`).
- **Status:** **Berhasil (`exit code 0`, durasi `2m 10s`)**, `24/24` *code cell* tereksekusi tanpa error (`Missing exec_count: []`, `Errors: []`).
- **Acceptance Tests & Assertions:**
  - `SELURUH ACCEPTANCE ASSERTIONS FINAL VERSION LOLOS!` (Cell 51).
  - 5/5 acceptance test Gower sintetis berstatus `PASS`.
  - Acceptance test anti-*triple-counting* Euclidean lolos (`0.5 + 0.5 = 1.0`).

---

## 3. Perbandingan Hasil V2.1 vs Final Version

Seluruh metrik pembentukan cluster, ukuran segmen, dan asosiasi eksternal **identik** dengan V2.1 karena proses pembersihan, sampling, fitur, dan algoritma tidak diubah:

| Indikator | Hasil V2.1 | Hasil Final Version | Status |
| :--- | :---: | :---: | :--- |
| Data bersih / Sampel / Seed | `32.537` / `3.000` / `42` | `32.537` / `3.000` / `42` | Tidak berubah |
| Dimensi `X_base` | `3.000 × 32` | `3.000 × 32` | Tidak berubah |
| Model final | `K-Means (k=3)` | `K-Means (k=3)` | Tidak berubah |
| Silhouette / DBI / CHI | `0.1874` / `1.6825` / `696.6` | `0.1874` / `1.6825` / `696.6` | Tidak berubah |
| Mean ARI / Refit Pipeline ARI | `0.9524 ± 0.0160` / `0.9532` | `0.9524 ± 0.0160` / `0.9532` | Tidak berubah |
| Cluster 0 / Cluster 1 / Cluster 2 | `1.147 (38.23%)` / `905 (30.17%)` / `948 (31.60%)` | `1.147 (38.23%)` / `905 (30.17%)` / `948 (31.60%)` | Tidak berubah |
| Cramér's V (`Cluster × Income`) | `0.4117` | `0.4117` | Tidak berubah |
