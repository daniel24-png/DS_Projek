# Segmentasi Karakteristik Tenaga Kerja Dewasa untuk Identifikasi Pola Kesejahteraan Penduduk (Final Version)

Dokumentasi resmi paket final proyek *unsupervised data science* pada **Adult Census Income Dataset** (US Census Bureau / Current Population Survey 1994, UCI Machine Learning Repository) untuk mengidentifikasi segmen tenaga kerja dewasa dan memetakan pola kesejahteraan penduduk secara objektif.

---

## 1. Ringkasan Proyek

Proyek ini membangun *pipeline* segmentasi tenaga kerja dewasa berbasis **K-Means Clustering** dan **Agglomerative Hierarchical Clustering** tanpa menggunakan label pendapatan (`income`) maupun atribut demografis sensitif (`sex`, `race`, `native_country`) pada seluruh tahap pra-clustering, pemilihan fitur, sampling, maupun pemilihan model. Evaluasi eksternal terhadap kesejahteraan (`income`) dan audit keadilan demografis ditempatkan sepenuhnya pada tahap *pasca-clustering* setelah model final ditetapkan.

---

## 2. Tujuan

1. Mengidentifikasi segmen tenaga kerja dewasa yang homogen berdasarkan karakteristik usia, skor pendidikan (`education_num`, skala ordinal `1–16`), jam kerja, sektor pekerjaan, jenis profesi, dan status perkawinan.
2. Mengevaluasi stabilitas dan ketahanan segmen lintas ruang jarak (Euclidean baseline, Gower untuk data campuran, PCA) serta uji sensitivitas fitur dan pembobotan blok.
3. Memprofilkan distribusi tingkat pendapatan (`<=50K` vs `>50K`) antar-cluster secara statistik *pasca-clustering* dan menyusun rekomendasi intervensi spesifik berbasis profil aktual.

---

## 3. Dataset

- **Sumber:** Adult Census Income Dataset (Sensus AS 1994, UCI Machine Learning Repository, lisensi CC BY 4.0).
- **Dimensi mentah (`df_raw`):** `32.561` baris × `15` kolom (`adult.csv` di direktori proyek induk).
- **Keterbatasan historis:** Dominasi responden pria (`66,92%`), ras `White` (`85,43%`), negara asal `United-States` (`89,59%`), serta sifat *zero-inflated* ekstrem pada `capital_gain` (>91% nol) dan `capital_loss` (>95% nol).

---

## 4. Prinsip Unsupervised Learning & Batas Penggunaan `income`

- `income` **tidak** digunakan dalam audit duplikasi/missingness pra-clustering, sampling, representativeness audit, pembentukan `X_cluster_raw`/`X_base`, pembobotan blok, Decision Matrix, maupun penetapan `BEST_MODEL` dan `BEST_K`.
- `income` baru digunakan pada **Bagian 22 (*Post-Clustering Income Profiling & External Association Analysis*)** setelah model final ditetapkan.
- `sex`, `race`, `native_country`, dan `relationship` (karena berkorelasi tinggi dengan `sex`, Cramér's V = `0,649`) **dikeluarkan** dari fitur clustering dan hanya disimpan di `df_profile` untuk *profiling* dan *demographic fairness audit*.
- `education` dikeluarkan (redundan 100% dengan `education_num`); `fnlwgt` dikeluarkan (bobot makro sensus).
- `capital_gain` dan `capital_loss` hanya digunakan dalam eksperimen sensitivitas (Skenario B dan C).
- **Tidak ada** penggunaan *SMOTE*, *RandomForestClassifier*, *stratified split* berbasis `income`, maupun *income-based feature/model selection*.

---

## 5. Data Cleaning

Pembersihan dilakukan pada **seluruh dataset mentah sebelum sampling**:
1. **Deduplikasi:** Menghapus `24` baris duplikat identik pada seluruh 15 kolom asli → **`32.537` observasi bersih** (`df_clean`).
2. **Audit `native_country` Missing:** Terdapat `583` nilai *missing* pada `df_raw` dan `582` nilai *missing* setelah deduplikasi; seluruhnya diisi `"Unknown"` khusus untuk keperluan *profiling* (bukan fitur clustering).
3. **Penanganan `Never-worked`:** `7` baris dengan `workclass == "Never-worked"` dan `occupation` *missing* diisi `occupation = "Not-applicable"`.
4. **Penanganan Joint-Missing (`1.836` baris):** Baris yang *missing* secara bersamaan pada `workclass` dan `occupation` ditandai dengan `employment_info_missing = 1` dan nilai asli `NaN` dipertahankan untuk kontrol representasi jarak.

---

## 6. Sampling & Representativeness Audit (Deskriptif, Bebas `income`)

- Menggunakan **Simple Random Sampling Without Replacement (SRSWOR)** sebanyak **`3.000` observasi** dari **Dataset Bersih / Kerangka Sampling (`df_clean`, `N = 32.537`)** dengan `RANDOM_SEED = 42` tanpa stratifikasi `income`.
- Karena `df_sample` merupakan *subset* SRSWOR dari `df_clean` (bukan sampel independen), representativitas dinilai **secara deskriptif** tanpa *p-value* dua sampel independen dan **tanpa melibatkan `income`**:
  - **Kategorikal (TVD):** `workclass` `0,0078`, `occupation` `0,0250`, `marital_status` `0,0106`, `sex` `0,0039`, `race` `0,0032`, `native_country` `0,0135`.
  - **Numerik & Skor Ordinal (KS D-Stat & Selisih Mean/Median):** `age` (`KS D = 0,0163`, selisih mean `0,35`, median sama `37`), `education_num` (`KS D = 0,0122`, selisih mean `0,05`, median sama `10`, divisualisasikan dengan grafik batang diskret per skor `1–16`), `hours_per_week` (`KS D = 0,0088`, selisih mean `0,03`, median sama `40`).

---

## 7. Feature Selection & Preprocessing Anti-Triple-Counting

- **Fitur Clustering Utama (`X_cluster_raw`, 7 kolom):** `age`, `education_num`, `hours_per_week`, `workclass`, `occupation`, `marital_status`, dan `employment_info_missing` (indikator *joint-missing* untuk Gower & *profiling*).
- **Metadata Profiling (`df_profile`, 16 kolom setelah rekayasa `capital_activity`):** `age`, `education_num`, `hours_per_week`, `workclass`, `occupation`, `marital_status`, `employment_info_missing`, `relationship`, `sex`, `race`, `native_country`, `capital_gain`, `capital_loss`, `capital_activity`, `income`, dan `fnlwgt`.
- **Ruang Euclidean Baseline (`X_base`, `3000 × 32`):** Fitur numerik diskalakan dengan `StandardScaler`; `workclass` OHE dan `occupation` OHE masing-masing diskalakan $1/\sqrt{2}$ tanpa kolom biner `employment_info_missing` ke-3. Acceptance test Euclidean membuktikan kontribusi jarak kuadrat *satu joint-missing vs lengkap* = `0.5 + 0.5 = 1.0` (turun dari `3.0`) dan *keduanya joint-missing* = `0.0`.

---

## 8. Algoritma & Eksperimen

- **Algoritma Utama:** `K-Means` (`k-means++`, `n_init=20`) dan `Agglomerative Hierarchical Clustering` (`ward`, `complete`, `average`, `single` pada Euclidean; `average` dan `complete` pada Gower `metric='precomputed'`, tanpa `ward`).
- **Pembobotan Blok Fitur:** Baseline tanpa bobot tambahan dibandingkan dengan *W1 (Equal-Block)*, *W2 (Balanced Num vs Cat 50:50)*, dan *W3 (Employment-Focused 1.5x/0.5x)*.
- **Gower Distance (`3000 × 3000`, `float32`, `34,33 MiB`, `1,25 dtk`) & Acceptance Test Sintetis:** Seluruh **5 kondisi pasangan sintetis** berstatus **`PASS`** (`0.0000`, `0.2000`, `0.1429`, `0.1429`, `0.1429`).
- **Eksperimen PCA:** `4` komponen utama mencapai `80,16%` variansi (`PCA-KMeans k=3`: Silhouette `0,2540`, DBI `1,3476`, CHI `979,28`, Mean ARI Stability `0,9596`, ARI vs Baseline `0,9609`). Dievaluasi terpisah.
- **Repeated Subsampling Stability (ARI):** 10 iterasi × 80% tanpa pengembalian (`n_overlap = 2.400`) untuk seluruh kandidat Euclidean & Gower, ditambah verifikasi *refit pipeline* pada K-Means.
- **Uji Sensitivitas Fitur (Skenario A–D):** A (Baseline), B (`+capital_activity`, ARI `0,9779` pada `k=3`), C (`+log1p` modal, Silhouette `0,4143` tetapi ARI `0,0152` karena didominasi pemilik modal ekstrem), D (`tanpa marital_status`, ARI `0,7020` pada `k=3`).

---

## 9. Hasil Aktual & Decision Matrix Dua Tingkat

- **Tingkat A — Ranking Kuantitatif (`Avg_Rank_4Kriteria`):** Hanya menghitung 4 metrik (`Rank_Sil`, `Rank_DBI`, `Rank_CHI`, `Rank_ARI`) untuk kandidat `Layak` (kandidat `Min_Cluster_Pct < 1%` atau `Max_Cluster_Pct > 85%` ditandai `Degeneratif`). `Mean_Sens_ARI` hanya informasi tambahan (bernilai `N/A` jika tidak dievaluasi, tidak masuk ke `Avg_Rank_4Kriteria`).
- **Tingkat B — Evaluasi Substantif Terpisah:** Membandingkan `K-Means (k=3..5)`, `Agg-Ward (k=3..4)`, dan `Agg-Complete (k=4)` pada keseimbangan ukuran, stabilitas & sensitivitas, interpretabilitas & relevansi rekomendasi, serta risiko bias proxy.
- **Model Final Terpilih:** **`K-Means (k = 3)`** (`Avg_Rank_4Kriteria = 1,75`, Peringkat #1 kuantitatif pada batas flagging `1%`, `3%`, `5%`, serta unggul pada evaluasi substantif, tanpa melibatkan `income`).

| Metrik Evaluasi | Nilai Aktual (`K-Means, k=3`) | Target Proposal | Status |
| :--- | :---: | :---: | :--- |
| **Silhouette Score (Euclidean)** | `0.1874` | `>= 0.25` | Belum tercapai |
| **Davies-Bouldin Index (DBI)** | `1.6825` | `< 1.50` | Belum tercapai |
| **Calinski-Harabasz Index (CHI)** | `696.6` | Tinggi | Tertinggi di kandidat layak `k=3..6` |
| **Repeated Subsampling Stability (Mean ARI)** | `0.9524 ± 0.0160` (Min `0.9258`) | `>= 0.80` | **Tercapai** (Refit pipeline: `0.9532`) |
| **Ukuran Cluster (Min / Max %)** | `30.17%` / `38.23%` | 3–6 segmen seimbang | **Tercapai** |

---

## 10. Profil Cluster, Rekomendasi & Post-Clustering Income Profiling

| Cluster | Ukuran | Label & Profil Aktual | Proporsi `>50K` | Rekomendasi Intervensi |
| :---: | :---: | :--- | :---: | :--- |
| **Cluster 0** | `1.147` (`38,23%`) | **Pekerja Dewasa Muda dengan Dominasi Status Belum Menikah** — Usia `26,2` (med `26`), skor pendidikan `education_num` `9,4` (med `9`), jam kerja `35,2` (med `40`), *missing* `8,02%`, dominan `Never-married` (`66,9%`), terbanyak `Other-service` (`16,9%`). | `4,71%` | Pemagangan terstruktur, *upskilling* kompetensi dasar-menengah, dan fasilitasi stabilitas penempatan kerja. |
| **Cluster 1** | `905` (`30,17%`) | **Pekerja dengan Skor Pendidikan Relatif Tinggi dan Jam Kerja Panjang (Proporsi Terbesar `Prof-specialty` `31,1%`)** — Usia `40,6` (med `40`), skor pendidikan `education_num` `12,4` (med `13`), jam kerja `49,6` (med `48`), *missing* `2,54%`, `Married-civ-spouse` (`65,3%`). | `47,07%` | Pengembangan karier lanjutan, sertifikasi kompetensi, dan kebijakan keseimbangan beban kerja. |
| **Cluster 2** | `948` (`31,60%`) | **Pekerja Dewasa Matang dengan Karakteristik Pendidikan Menengah (Proporsi Terbesar `Craft-repair` `18,9%`)** — Usia `50,5` (med `49`), skor pendidikan `education_num` `8,5` (med `9`), jam kerja `38,1` (med `40`), *missing* `7,49%`, `Married-civ-spouse` (`61,3%`). | `23,00%` | *Reskilling*/sertifikasi teknis menengah, perlindungan pekerja dewasa matang, serta pendataan dan verifikasi ulang informasi pekerjaan pada `7,49%` anggota yang memiliki nilai *missing* pada atribut `workclass` dan `occupation`. |

- **Konteks `income` Pasca-Clustering (`df_clean`, `N = 32.537`):** `<=50K` = `75,91%`, `>50K` = `24,09%`; pada kondisi `workclass` *joint-missing* (`1.836` baris) proporsi `>50K` sebesar `10,40%` vs `24,91%` pada `workclass` tersedia.
- **Uji Chi-Square (`Cluster × Income`, `n = 3.000`):** `χ² = 508,58`, `df = 2`, `p = 3,6636 × 10⁻¹¹¹`, frekuensi harapan minimum `210,56` (`>= 5`), **Cramér's V = `0,4117`**.

---

## 11. Keterbatasan

1. **Konteks Historis 1994:** Dataset berasal dari Sensus AS 1994 dengan bias demografis historis sehingga generalisasi memerlukan kehati-hatian.
2. **Keterbatasan Representasi Data Campuran:** Nilai Silhouette dan Davies-Bouldin Index menunjukkan keterbatasan pemisahan cluster pada representasi Euclidean campuran yang digunakan, yang menggabungkan variabel numerik dan kategorikal hasil One-Hot Encoding.
3. **Potensi Bias Proxy:** Pengeluaran `sex` dan `race` tidak otomatis menghilangkan keterkaitan demografis karena `occupation` dan `marital_status` masih dapat membawa efek *proxy*.
4. **Ketiadaan Variabel Pengalaman / Masa Kerja:** Dataset tidak mencatat masa kerja atau pengalaman aktual sehingga interpretasi usia dibatasi secara deskriptif tanpa menyimpulkan tahap karier atau senioritas.

---

## 12. Environment & Cara Menjalankan Notebook

**Versi Environment Aktual:** Python `3.13.12` | pandas `3.0.1` | NumPy `2.5.1` | SciPy `1.18.0` | scikit-learn `1.9.0` | Matplotlib `3.10.8` | Seaborn `0.13.2` | ipykernel `7.2.0` | nbformat `5.11.1` | nbconvert `7.17.2`.

```bash
cd revision_final
python -m nbconvert --to notebook --execute --inplace DS_Unsupervised_Segmentation.ipynb --ExecutePreprocessor.timeout=600
```

---

## 13. Struktur File

```text
├── adult.csv                                 # Dataset mentah (tidak diubah)
├── revision_v2/                              # Hasil Revision V2 (tetap utuh)
├── revision_v2_1/                            # Hasil Revision V2.1 (tetap utuh)
└── revision_final/
    ├── DS_Unsupervised_Segmentation.ipynb    # Notebook final (tereksekusi penuh)
    ├── README_Unsupervised.md                # Dokumentasi final
    └── FINALIZATION_CHANGELOG.md             # Ringkasan perubahan finalisasi
```
