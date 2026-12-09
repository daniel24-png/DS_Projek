# Panduan Presentasi & Tanya-Jawab Asdos — Projek Data Science (Clustering)

Dokumen ini disusun 100% berdasarkan source code dan output aktual dari [DS_Projekk_clustering.ipynb](file:///C:/Users/Daniel%20Requel/Documents/Tugas%20KULIAH/Kuliah%20SEM%205/DS/DS_Projek/DS_Projek/DS_Projekk_clustering.ipynb) menggunakan kerangka **CRISP-DM**. Gunakan panduan ini untuk memahami projek **secara keseluruhan dari awal sampai akhir**, bukan hanya satu bagian.

---

## Bagian A: Peta Alur Projek (End-to-End CRISP-DM)

Projek ini adalah projek **Unsupervised Learning (Clustering)** murni. Tujuannya bukan memprediksi label, melainkan **mengelompokkan tenaga kerja dewasa ke dalam segmen-segmen yang bermakna** berdasarkan profil sosio-demografis dan pekerjaan, lalu membaca pola kesejahteraannya (`income`) setelah segmen terbentuk.

```mermaid
flowchart LR
    A["1. Business Understanding<br/>(Rumusan masalah & 6 target)"] --> B["2. Data Understanding<br/>(32.561 baris x 15 kolom)"]
    B --> C["3. Data Preparation<br/>(Hapus 24 duplikat, 'Unlisted',<br/>log1p, split 80/20, StandardScaler + OHE,<br/>PCA 5 komp = 73.8% variansi)"]
    C --> D["4. Modeling<br/>(K-Means vs Agglomerative Ward,<br/>k = 2..8, seleksi 7 syarat)"]
    D --> E["5. Evaluation<br/>(K-Means k=5 terpilih,<br/>9 capaian evaluasi & audit keadilan)"]
```

**Tiga prinsip metodologis utama yang dijaga sepanjang notebook:**
1. **`income` tidak pernah masuk sebagai fitur clustering.** Ia hanya dipakai *setelah* klaster terbentuk untuk memvalidasi apakah segmen yang terbentuk memang membedakan tingkat kesejahteraan (`<=50K` vs `>50K`).
2. **Atribut sensitif (`sex`, `race`, `native.country`) dikeluarkan dari perhitungan jarak**, lalu dipakai di akhir untuk *audit keadilan (post-hoc fairness audit)*.
3. **Aturan pemilihan model (7 syarat kelayakan) ditetapkan di awal sebelum melihat tabel hasil tuning**, sehingga pemilihan model objektif dan tidak bias terhadap angka tertentu.

---

## Bagian B: Jawaban Terstruktur untuk 6 Pertanyaan Asdos

### 1. Projek ini tentang apa?
**Jawaban Inti:**
Projek ini berjudul **"Segmentasi Karakteristik Tenaga Kerja Dewasa untuk Identifikasi Pola Kesejahteraan Penduduk"** menggunakan dataset *Adult Census Income* (`adult.csv`, 32.561 baris mentah → **32.537 baris bersih**).

Secara teknis, kami melakukan **unsupervised clustering** (membandingkan **K-Means** dan **Agglomerative Hierarchical Clustering**) untuk membagi tenaga kerja dewasa ke dalam beberapa segmen berdasarkan usia, jenjang pendidikan, jam kerja, sektor/jenis pekerjaan, status pernikahan, serta kepemilikan *capital gain/loss*. Setelah segmen terbentuk, kami memetakan profil dan proporsi penghasilan `>50K` di tiap segmen untuk merumuskan **persona** dan **rekomendasi intervensi kebijakan**.

**3 Rumusan Masalah yang dijawab projek ini:**
1. Bagaimana membentuk segmen tenaga kerja dewasa berdasarkan karakteristik sosio-demografis dan profil pekerjaan menggunakan K-Means dan Hierarchical Clustering?
2. Bagaimana karakteristik tiap segmen agar dapat diinterpretasikan untuk identifikasi pola kesejahteraan dan perumusan rekomendasi intervensi kebijakan?
3. Metode mana yang menghasilkan segmen lebih berkualitas dan optimal: K-Means atau Hierarchical Clustering?

---

### 2. Stakeholder-nya siapa dan kenapa mereka butuh model ini?
**Siapa Stakeholder-nya?**
- **Pembuat kebijakan publik & perencana program sosial/ketenagakerjaan** (misalnya Kementerian/Dinas Ketenagakerjaan, Kementerian Sosial, atau lembaga perencana pembangunan daerah).

**Kenapa mereka butuh model ini (Kegunaan Praktis)?**
1. **Merancang intervensi kebijakan yang tepat sasaran (bukan satu solusi untuk semua):** Populasi pekerja sangat beragam—ada pekerja muda awal karier, pekerja senior berpendidikan menengah, profesional berjam kerja panjang, hingga pemilik keuntungan modal. Model menghasilkan **5 persona segmen** beserta usulan program spesifik (magang/vokasi, *reskilling*, pengawasan lembur/kelayakan upah, literasi investasi).
2. **Menekan *inclusion error* bantuan sosial:** Segmen **S4 (Pemilik Keuntungan Modal)** memiliki proporsi penghasilan `>50K` sebesar **62,7%**. Dengan mengenali kelompok relatif mapan ini, stakeholder bisa mengeluarkannya dari sasaran bantuan sosial/upah dan mengarahkannya ke kebijakan perpajakan modal.
3. **Catatan Etika/Batasan Penggunaan:** Model ini dipakai untuk **merancang jenis program di tingkat kelompok/populasi**, **bukan** sebagai alat otomatis untuk menyaring atau menilai individu secara langsung (karena batas antar segmen bersifat kontinu dan ada ketimpangan gender tidak langsung dari fitur pekerjaan/pernikahan).

---

### 3. Alasan menggunakan Metrik Evaluasi tersebut & Penjelasannya
Karena projek ini adalah **unsupervised clustering**, tidak ada label kebenaran (*ground truth*) saat melatih model. Oleh karena itu, evaluasi dibagi menjadi 4 lapisan metrik:

| Lapisan Evaluasi | Metrik | Nilai Akhir (K-Means k=5) | Target | Penjelasan Sederhana & Alasan Dipakai |
|---|---|---|---|---|
| **Kualitas Internal Klaster** | **Silhouette Score** (ruang PCA) | **0,309** | ≥ 0,25 | Mengukur seberapa pas titik berada di klasternya sendiri dibanding klaster terdekat lain (rentang -1 s/d 1). Nilai ~0,31 berarti segmen **bisa dibedakan**, meski batasnya masih bersinggungan (wajar untuk data sensus yang kontinu). |
| **Kualitas Internal Klaster** | **Davies-Bouldin Index (DBI)** | **1,020** | < 1,50 | Membandingkan sebaran di dalam klaster dengan jarak antar klaster. Makin kecil makin baik. Nilai ~1,02 menandakan jarak antar segmen umumnya lebih besar daripada sebaran internalnya. |
| **Kualitas Internal Klaster** | **Calinski-Harabasz (CH)** | **12.959** | Makin besar makin baik | Rasio variansi antar-klaster terhadap variansi dalam-klaster. Dipakai sebagai salah satu dari 4 metrik pemeringkatan model layak. |
| **Stabilitas Model** | **Stabilitas Bootstrap** (30x latih ulang 80% data) & **ARI** | **99,5%** (terburuk 98,8%), ARI **0,986** | ≥ 80% | Mengukur: *"Jika model dilatih ulang dengan sampel data yang sedikit berbeda, berapa persen orang tetap masuk ke segmen yang sama?"* Nomor klaster dicocokkan dulu dengan **algoritma Hungarian** (`linear_sum_assignment`), lalu dihitung persentase kecocokan dan **Adjusted Rand Index (ARI)**. |
| **Validasi Eksternal (Kesejahteraan)** | **Chi-Square** & **Cramér's V** (`segmen × income`) | **χ² = 6.560,0, p < 1e-300**, V = **0,449** | p < 0,01 | Membuktikan secara statistik bahwa perbedaan proporsi penghasilan `>50K` antar segmen (dari **3,5%** di S0 sampai **62,7%** di S4) **nyata dan bukan kebetulan**, dengan kekuatan hubungan sedang-kuat (V = 0,449). |
| **Generalisasi (Anti-Overfitting)** | **Perbandingan Train vs Test** | Selisih Silhouette **0,0013** (0,3090 vs 0,3104) | Stabil | Model dilatih **hanya** pada data latih (80%). Selisih metrik dan proporsi segmen (maks 1,64 poin persen) yang sangat kecil membuktikan model **tidak overfitting**. |

---

### 4. Modelnya pakai algoritma apa, ada berapa, dan mengapa menggunakan model tersebut? (Alasan membuat banyak model)
**Berapa model yang dibuat & algoritmanya apa?**
Kami membandingkan **2 algoritma clustering**:
1. **K-Means** (`init='k-means++'`, `n_init=20`) — metode *centroid-based* yang memindahkan pusat klaster secara iteratif hingga jarak titik ke pusatnya minimum.
2. **Agglomerative Clustering** (`linkage='ward'`) — metode *hierarchical clustering* (bottom-up) yang menggabungkan titik/klaster paling mirip sambil meminimalkan kenaikan variansi dalam klaster.

Masing-masing algoritma diuji untuk **`k = 2` sampai `k = 8`** → total ada **14 kombinasi model** (`2 algoritma × 7 nilai k`).

**Mengapa membandingkan dua algoritma & banyak nilai k?**
1. Untuk menjawab **Rumusan Masalah 3** (memilih metode terbaik secara objektif).
2. Untuk memastikan segmen yang ditemukan **memang struktur alami data**, bukan sekadar artefak satu algoritma. Pada `k = 5`, kesepakatan antara K-Means dan Agglomerative cukup tinggi (**ARI = 0,650**, **87,0%** orang masuk segmen yang sama setelah nomor klaster dicocokkan).
3. Agglomerative tetap berguna untuk eksplorasi awal melalui **dendrogram** (memperlihatkan hierarki hubungan antar-klaster).

**Aturan Pemilihan Model (7 Syarat Kelayakan yang Ditetapkan Sebelum Tuning):**
Sebuah kombinasi `(metode, k)` hanya dianggap **layak** jika memenuhi *semua* syarat:
1. `3 ≤ k ≤ 6` (target laporan)
2. `Silhouette ≥ 0,25`
3. `DBI < 1,50`
4. `Stabilitas ≥ 80%`
5. `Chi-Square income × segmen` signifikan (`p < 0,01`)
6. **Tidak ada segmen > 40% populasi** (aturan keterterapan: segmen yang terlalu besar tidak spesifik untuk intervensi)
7. **Tidak ada segmen < 3% populasi** (menghindari segmen terlalu kecil untuk dijadikan program)

**Hasil Seleksi — Kenapa K-Means `k = 5` Menang?**
Dari 14 kombinasi, hanya **3 kombinasi yang layak** (K-Means `k=5`, Agglomerative `k=6`, K-Means `k=6`). Peringkat rata-rata dari 4 metrik (Silhouette, DBI, CH, Stabilitas) menempatkan **K-Means `k = 5` di peringkat #1 (skor peringkat 1,500)** mengalahkan Agglomerative `k = 6` (skor 2,000) dan K-Means `k = 6` (skor 2,500):
- **Kualitas hampir sama, tapi K-Means jauh lebih stabil:** Pada `k = 5`, Silhouette K-Means vs Agglomerative hampir identik (**0,309 vs 0,309**), tetapi stabilitas K-Means **99,6%** berbanding **85,1%** (dan di `k=6` Agglomerative hanya **81,3%**).
- **Keterbatasan memori Agglomerative (Ward):** Ward butuh memori $O(n^2)$, sehingga tidak muat untuk 26.029 baris latih sekaligus dan harus dilatih pada **sampel acak 8.000 baris**, lalu data lain diprediksi via `NearestCentroid`. Akibatnya hasil Agglomerative lebih bergantung pada sampel.
- **Praktis untuk data baru:** K-Means dilatih pada seluruh data latih dan punya `.predict()` langsung yang konsisten.
- **Kenapa `k=3` dan `k=4` ditolak meski Silhouette `k=3` = 0,490?** Karena `k=3` menghasilkan satu segmen raksasa berisi **86,9% populasi** (hanya memisahkan 2 kelompok modal kecil dari mayoritas), dan `k=4` masih menyisakan segmen **47,2% populasi**—melanggar syarat maksimal 40%.

---

### 5. Kenapa tidak ada ROC/AUC, dan bagaimana Evaluasi di projek ini?
> [!NOTE]
> **Jika Asdos menanyakan ROC/AUC:**
> **ROC/AUC adalah metrik evaluasi untuk *supervised binary classification*** (mengukur trade-off *True Positive Rate* dan *False Positive Rate* dari probabilitas prediksi terhadap label target).
> Karena projek ini adalah **unsupervised clustering** (tidak memprediksi label `income` saat training, dan `income` sengaja tidak dimasukkan sebagai fitur), maka **ROC/AUC tidak relevan dan tidak digunakan**.

**Apa penggantinya? (9 Capaian Evaluasi di Bagian 5 Notebook):**
1. **Metrik akhir seluruh data** (Silhouette 0,309, DBI 1,020, CH 12.959, Stabilitas 99,5%, Chi-Square p < 1e-300, Cramér's V 0,449).
2. **Grafik pendukung:** Plot Silhouette per segmen, scatter plot sebaran segmen di PC1–PC2, heatmap profil segmen, dan bar chart `% income >50K`.
3. **Perbandingan Train vs Test:** Selisih Silhouette hanya **0,0013** (tidak overfitting).
4. **Pemilihan model terbaik:** Perbandingan adil K-Means vs Agglomerative pada `k = 5` dan ranking model layak.
5. **Analisis kesalahan (*Error Analysis*):**
   - **Titik meragukan (Silhouette negatif):** Ada **1.042 orang (3,2%)** dengan Silhouette < 0 (paling banyak di **S2** sebanyak 801 orang / 9,3%, karena berada di perbatasan menuju S0 atau S1). Penyebabnya: fitur usia, pendidikan, dan jam kerja bersifat **kontinu** tanpa celah alami, dan PCA membuang ~26% variansi.
   - **Pemisahan kesejahteraan (diagnostik):** Jika menebak `income` dari mayoritas segmen, akurasi diagnostiknya hanya **78,1%** (dibanding *baseline* tanpa segmen **75,9%**). Segmen S2 (39,1%), S3 (50,9%), dan S4 (62,7%) masih berisi campuran berpenghasilan tinggi dan rendah—menegaskan bahwa **klaster adalah gambaran kecenderungan, bukan prediktor income**.
6. **Menjawab 3 rumusan masalah + 5 persona & rekomendasi**.
7. **Arti metrik dalam bahasa sehari-hari** (mudah dipahami stakeholder non-teknis).
8. **Pencapaian target Business Understanding:** **Seluruh 6 target tercapai.**
9. **Audit Keadilan (Post-Hoc) & Uji Kepekaan + 9 Keterbatasan:**
   - **Audit keadilan:** Ras (`V = 0,054`) dan negara asal relatif merata, namun proporsi perempuan di S4 hanya **22,6%** dibanding populasi **33,1%** (`V = 0,167`, hubungan lemah karena pola pekerjaan dan status pernikahan membawa efek gender secara tidak langsung).
   - **Uji kepekaan:** Target tetap terpenuhi hingga PCA ≥ 80% (7 komponen), namun tidak pada PCA ≥ 90% atau tanpa PCA (34 kolom, Silhouette turun ke 0,187 karena *curse of dimensionality* jarak Euclidean pada kolom *one-hot*). Menghapus `capital.gain`/`capital.loss` menurunkan Silhouette ke 0,232 dan mengubah klaster drastis (`ARI = 0,411`).

---

### 6. Seputar Dataset (Missing Values, Duplikat, dan Cara Penanganan)
- **Sumber & Ukuran:** `adult.csv` (Adult Census Income, sensus AS 1994) berukuran **32.561 baris × 15 kolom**. Proporsi `income`: `<=50K` **75,92%**, `>50K` **24,08%**.
- **Missing Values:** Ditulis sebagai `'?'` pada 3 kolom kategorikal:
  - `workclass`: **1.836 baris (5,64%)**
  - `occupation`: **1.843 baris (5,66%)** — catatan penting: **1.836 baris hilang bersamaan** antara `workclass` dan `occupation`.
  - `native.country`: **583 baris (1,79%)** (kolom ini akhirnya tidak dipakai karena atribut sensitif).
  - **Cara penanganan:** Nilai `'?'` pada `workclass` dan `occupation` **tidak diimputasi** (misal dengan modus), melainkan dijadikan **kategori tersendiri bernama `'Unlisted'`**, agar tidak memalsukan profil pekerjaan responden.
- **Duplikat:** Ditemukan **24 baris duplikat penuh**, langsung **dihapus** (`drop_duplicates()`), sehingga sisa data bersih adalah **32.537 baris**.
- **Seleksi Fitur (8 fitur dipakai, 7 dikeluarkan):**
  - **Dipakai (5 numerik + 3 kategorikal):** `age`, `education.num`, `hours.per.week`, `capital.gain`, `capital.loss`, `workclass`, `occupation`, `marital.status`.
  - **Dikeluarkan:** `fnlwgt` (bobot survei, bukan ciri individu), `education` (duplikat teks dari `education.num`), `relationship` (tumpang tindih dengan `marital.status` dan membawa informasi gender Husband/Wife), atribut sensitif (`sex`, `race`, `native.country`), dan `income` (khusus validasi pasca-clustering).
- **Transformasi, Anti-Leakage & PCA:**
  - Data di-split **80% latih (26.029 baris) / 20% uji (6.508 baris)** dengan `stratify=high_income` dan `random_state=42`. Semua `fit()` (scaler, encoder, PCA, model) **hanya dilakukan pada data latih** untuk mencegah *data leakage*.
  - `capital.gain` dan `capital.loss` sangat miring (*skewness* 11,95 dan 4,59; >90% bernilai 0), sehingga ditransformasi **`log1p`** sebelum distandardisasi.
  - Numerik memakai **`StandardScaler`** (bukan `RobustScaler`, karena >90% nol membuat IQR = 0 sehingga `RobustScaler` tidak akan menskalakan fitur modal).
  - Kategorikal memakai **`OneHotEncoder`** (`min_frequency=0.01`, kategori <1% digabung menjadi `infrequent`) → menghasilkan **34 kolom**.
  - **PCA** mereduksi 34 kolom menjadi **5 komponen** (mempertahankan **73,8% variansi**, tepat di siku *scree plot* dan memenuhi syarat ≥ 70%).

---

## Bagian C: Ringkasan 5 Segmen (S0–S4) untuk Dihafal Cepat

Nomor segmen diurutkan dari persentase `income >50K` terendah ke tertinggi:

| Segmen | Nama Persona | Populasi | `>50K` | Ciri Utama (Rata-rata / Dominan) | Usulan Intervensi Kebijakan |
|---|---|---|---|---|---|
| **S0** | **Pekerja Muda Awal Karier** | 34,3% (11.171) | **3,5%** | Usia 26,2 th, edu 9,2, 35,0 jam/mgg, *Other-service*, *Never-married* | Magang, pelatihan vokasi, sertifikasi keterampilan untuk naik ke pekerjaan bergaji lebih tinggi. |
| **S1** | **Pekerja Senior Pendidikan Menengah** | 26,2% (8.516) | **18,9%** | Usia 51,5 th, edu 8,5, 37,6 jam/mgg, *Craft-repair*, *Married-civ-spouse* | *Reskilling*, sertifikasi keahlian teknis, dan perlindungan jaminan hari tua. |
| **S2** | **Profesional Berjam Kerja Panjang** | 26,6% (8.655) | **39,1%** | Usia 39,7 th, edu 12,2, **48,8 jam/mgg**, *Prof-specialty*, *Married-civ-spouse* | Kajian kelayakan upah terhadap jam kerja, jenjang karier/sertifikasi profesi, pengawasan lembur. |
| **S3** | **Pelaku Investasi dengan Kerugian Modal** | 4,7% (1.519) | **50,9%** | Usia 41,7 th, edu 11,0, 43,3 jam/mgg, *Exec-managerial*, **100% punya capital loss** | Edukasi literasi keuangan & manajemen risiko investasi; bukan prioritas bantuan upah. |
| **S4** | **Pemilik Keuntungan Modal** | 8,2% (2.676) | **62,7%** | Usia 44,2 th, edu 11,1, 43,8 jam/mgg, *Prof-specialty*, **100% punya capital gain** | Relatif mapan; keluarkan dari sasaran bansos (tekan *inclusion error*), cocok untuk kebijakan pajak modal. |

---

## Bagian D: Pertanyaan Kritis ("Jebakan") Asdos & Cara Menjawabnya

1. **"Kenapa Silhouette-nya cuma 0,309? Bukannya itu rendah?"**
   - *Jawab:* Untuk data sensus manusia yang fitur utamanya (usia, pendidikan, jam kerja) bersifat **kontinu**, memang tidak ada jurang pemisah alami antar kelompok. Nilai ~0,31 (di atas target 0,25) dan DBI 1,02 (< 1,50) sudah menunjukkan segmen bisa dibedakan dengan baik meski batasnya bersinggungan. Buktinya, stabilitasnya mencapai **99,5%** dan perbedaan `income` antar segmen sangat signifikan (`p < 1e-300`).
2. **"Kenapa `k = 3` tidak dipilih padahal Silhouette-nya 0,490 dan DBI-nya 0,803?"**
   - *Jawab:* Karena pada `k = 3`, satu segmen menampung **86,9% populasi** dan hanya memisahkan dua kelompok kecil pemilik *capital gain/loss*. Itu tidak berguna bagi stakeholder untuk merancang intervensi kebijakan yang spesifik. Oleh karena itu kami menetapkan aturan batas ukuran segmen maksimal 40% sebelum melihat hasil tuning.
3. **"Kenapa fitur `income` tidak dimasukkan sekalian ke clustering?"**
   - *Jawab:* Karena tujuan kami membentuk segmen berdasarkan **profil sosio-demografis dan pekerjaan**, lalu menggunakan `income` secara independen untuk **memvalidasi** apakah segmen tersebut mencerminkan perbedaan kesejahteraan. Jika `income` dimasukkan ke fitur, validasi dengan Chi-Square/Cramér's V menjadi tidak objektif (circular).
4. **"Kenapa pakai PCA dulu? Bukannya informasi hilang?"**
   - *Jawab:* One-hot encoding menghasilkan 34 kolom 0/1 yang saling berkorelasi dan membuat jarak Euclidean kurang kontras (*curse of dimensionality*). Tanpa PCA, Silhouette turun ke 0,187. Dengan 5 komponen PCA (73,8% variansi, tepat di siku *scree plot*), derau berkurang namun pembagian segmen utamanya tetap konsisten (ARI tinggi saat diuji di uji kepekaan).
5. **"Apa keterbatasan paling penting dari projek ini?"**
   - *Jawab:* (1) Data berasal dari Sensus AS 1994 sehingga tidak bisa langsung digeneralisasi ke kondisi Indonesia 2026; (2) Kesejahteraan hanya diwakili `income` biner (`<=50K` / `>50K`) tanpa biaya hidup atau tanggungan; (3) Dua segmen (S3 & S4, ~13% populasi) sangat ditentukan oleh peristiwa tahunan `capital.gain`/`capital.loss`; (4) Fitur numerik terstandardisasi mendominasi ruang PCA dibanding kolom *one-hot* yang variansnya lebih kecil.
