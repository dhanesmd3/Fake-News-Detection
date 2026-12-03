# Fake News Detection v1

Klasifikasi berita **hoaks vs valid** pakai ML klasik (TF-IDF + Logistic Regression, dengan Naive Bayes sebagai pembanding).

> 🚧 Masih dikerjakan. README lengkap diisi di M10.

## Dataset

- **Sumber:** Kaggle, _TODO: link halaman dataset_
- **Lisensi:** _TODO: cek di halaman Kaggle_
- **Bahasa:** Indonesia
- **Isi:** 4 file hasil scraping (folder `Cleaned/`)

| Sumber | Label | Kolom teks yang dipakai | Jumlah (setelah dibersihkan) |
|---|---|---|---|
| CNN Indonesia | valid (0) | `FullText` | 9.630 |
| Kompas | valid (0) | `FullText` | 4.723 |
| Tempo | valid (0) | `FullText` | 6.592 |
| Turnbackhoax | hoaks (1) | `Narasi` | 6.121 |
| **Total** | | | **27.066** (77,4% valid / 22,6% hoaks) |

**Pembersihan yang dilakukan** (detail di `notebooks/01_eda.ipynb`):
- Hoaks pakai kolom `Narasi` (isi hoaks yang beredar), bukan `FullText` (artikel bantahan pemeriksa fakta). `Narasi` dipotong di pembatas `===` / `Penjelasan:` supaya penjelasan pemeriksa fakta tidak ikut.
- Hanya artikel Turnbackhoax berjudul `[SALAH]`, `[HOAX]`, `[DISINFORMASI]`, dsb. Yang berjudul `[BENAR]`, `[KLARIFIKASI]`, `[BERITA]`, dll. dibuang (1.158 baris) karena bukan hoaks.
- Teks kosong / kurang dari 3 kata dibuang.

**Keterbatasan:** label ditentukan dari **sumber** (portal berita = valid, unggahan medsos yang dicek Turnbackhoax = hoaks). Akibatnya ada banyak "jejak sumber": dateline media, sisa scraping, perbedaan panjang teks (median 312 vs 28 kata), dan gaya bahasa formal vs informal. Lihat bagian Audit kebocoran (M7).

## Evaluasi di val set (M5)

![Confusion matrix](reports/figures/confusion_matrix_val.png)

![ROC curve](reports/figures/roc_curve_val.png)

| Model | Precision hoaks | Recall hoaks | F1 hoaks | ROC-AUC | FP (valid dituduh hoaks) | FN (hoaks lolos) |
|---|---|---|---|---|---|---|
| Dummy | 0,000 | 0,000 | 0,000 | 0,500 | 0 | 916 |
| TF-IDF + Naive Bayes | 0,997 | 0,346 | 0,514 | 0,997 | 1 | 599 |
| TF-IDF + LogReg | 0,986 | 0,965 | 0,975 | 0,998 | 13 | 32 |

Val set: 3.142 valid, 916 hoaks. Ambang keputusan 0,5.

**Catatan Naive Bayes:** ROC-AUC-nya hampir sama dengan LogReg (0,997), artinya NB sebenarnya bisa *mengurutkan* hoaks di atas valid dengan baik. Tapi peluang yang dia keluarkan terlalu kecil, jadi di ambang 0,5 dua pertiga hoaks lolos. Masalahnya ada di **ambang/kalibrasi**, bukan kemampuan membedakan. Ini akan diuji di M6 (nilai `alpha` lebih kecil).

### Mana yang lebih berbahaya: hoaks lolos (FN) atau berita asli dituduh hoaks (FP)?

Jawabannya tergantung **model ini dipakai untuk apa**.

| Skenario pemakaian | Kesalahan yang lebih mahal | Metrik prioritas |
|---|---|---|
| **A. Alat bantu penyaring untuk pemeriksa fakta manusia**: model menandai konten yang *perlu dicek*, keputusan akhir tetap di manusia | **FN**. Hoaks yang lolos nggak akan pernah dicek dan terus menyebar. FP cuma bikin pemeriksa buang beberapa menit | **Recall hoaks**, dengan syarat precision tetap wajar |
| **B. Pelabelan otomatis ke publik**: model langsung memberi cap "HOAKS" tanpa dicek manusia | **FP**. Berita asli yang dicap hoaks merusak kepercayaan ke media dan ke alat ini sendiri, dan bisa jadi bentuk sensor | **Precision hoaks** |

**Keputusan untuk project ini: skenario A, prioritas recall hoaks** (dengan F1 sebagai pembanding keseluruhan). Alasannya:
1. Model ini mendeteksi **gaya bahasa**, bukan **kebenaran fakta** (lihat Keterbatasan dan M7). Model seperti ini **tidak layak** memberi cap otomatis ke publik, jadi skenario B memang bukan pilihan.
2. Di skenario A, satu hoaks yang lolos (FN) bisa menyebar ke ribuan orang, sedangkan satu FP cuma menambah satu item di antrean pemeriksa.

Artinya, waktu memilih model di M6–M8, kita lihat **recall hoaks** dulu, dan precision dijaga jangan sampai anjlok (patokan kasar: ≥ 0,90). Untuk LogReg saat ini: dari 916 hoaks di val, **32 lolos** (recall 96,5%), dan **13 berita asli** ikut tertandai (precision 98,6%).

> ⚠️ Angka setinggi ini **belum tentu** berarti model paham hoaks. Lihat temuan EDA soal jejak sumber; ini diaudit di M7.

## Audit "model nyontek" (M7) ⭐

Model yang diaudit: LogReg terbaik dari M6 (C=10, ngram 1–2, min_df=5, tanpa stopword removal), val F1 0,986.

![Koefisien LogReg](reports/figures/koefisien_logreg.png)

### 1. Kata yang paling dipercaya model

| Kategori | Condong hoaks (+) | Condong valid (−) | Penilaian |
|---|---|---|---|
| **Gaya bahasa** | yg, anda, nya, semoga, info, dr | kata, mengatakan, ia, dia, tersebut | Ciri **genre** (pesan berantai vs tulisan wartawan), bukan ciri benar/salah |
| **Topik** | virus, pki, china, islam, allah, muslim, darah | politik, partai, pemilu, dpr, ketua, persen | **Bias topik dataset**: berita valid didominasi politik 2018–2023, hoaks banyak bertema agama, kesehatan, komunisme |
| **Sisa tulisan pemeriksa fakta** | narasi, foto, gambar | – | Lihat catatan di bawah |
| **Kata fungsi** | – | itu, yang, dalam, pada, juga, dari, dan | Ciri tulisan formal & panjang |

Hampir **tidak ada** kata yang menunjukkan model memahami *isi klaim*. Model belajar membedakan **unggahan medsos** dari **artikel portal berita**.

**Perbaikan dari audit ini:** di putaran audit pertama, top 20 kata hoaks juga berisi *referensi*, *sumber*, *akun facebook*, dan *narasi* di peringkat 2. Ternyata itu tulisan **pemeriksa fakta Turnbackhoax** yang lolos dari M3, misalnya "REFERENSI: (1) https://…", "Sumber hasut:", "diposting akun Facebook X", "Narasi dalam gambar:", "(narasi dilanjutkan setelah referensi)", "Penjelasan Lengkap:". Pola-pola ini ditambahkan ke `POLA_JEJAK` di `src/preprocess.py`. Hasilnya: kata *referensi* di teks hoaks turun dari 4,8% → 0% dokumen, *narasi* 8,6% → 2,2%, dan *referensi*/*sumber*/*akun facebook* hilang dari top 20. Semua angka di bawah memakai preprocessing yang sudah diperbaiki ini.

⚠️ **Risiko bias:** kata *islam*, *allah*, *muslim*, *china* berbobot positif (condong hoaks). Kalau model dipakai sungguhan, konten keagamaan atau tentang etnis tertentu berisiko lebih sering ditandai hoaks, padahal penyebabnya cuma komposisi topik di dataset.

### 2. Eksperimen jejak sumber & uji shortcut panjang (di val)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (tebak "valid" terus) | 0,774 | 0 | 0 | 0 | 0,500 |
| **Cuma tahu panjang teks** (1 fitur: log jumlah kata) | **0,970** | 0,976 | 0,890 | **0,931** | 0,977 |
| LogReg terbaik, jejak **dibuang** (model utama) | 0,993 | 0,989 | 0,980 | 0,985 | 0,998 |
| LogReg terbaik, jejak **tidak dibuang** | 0,994 | 0,995 | 0,980 | 0,987 | 0,999 |

- **Membuang jejak sumber hampir tidak mengubah skor** (F1 0,987 → 0,985). Bukan karena jejaknya nggak berbahaya, tapi karena model punya **banyak shortcut lain** yang sama kuatnya. Begitu satu ditutup, dia pakai yang lain.
- **Model yang cuma tahu panjang teks**, tanpa membaca satu kata pun, sudah dapat **akurasi 97% dan F1 0,93**. Artinya sebagian besar "kepintaran" model berasal dari fakta bahwa hoaks di dataset ini pendek (median ~24 kata) dan berita valid panjang (~300 kata). Membaca isi teks cuma menambah F1 dari 0,93 ke 0,99.

### 3. Kesimpulan audit

Skor 98–99% **tidak** berarti model bisa mendeteksi hoaks di dunia nyata. Model ini mendeteksi **"apakah teks ini terlihat seperti unggahan medsos atau seperti artikel berita panjang tentang politik"**. Hoaks yang ditulis rapi ala berita akan lolos (lihat error analysis), dan berita asli yang pendek/non-politik bisa dituduh hoaks.

## Error analysis (M7)

Semua prediksi salah model utama di val: **18 FN** (hoaks lolos) dan **10 FP** (valid dituduh hoaks). Daftar lengkap: `reports/m7/kesalahan_val.csv`. Median panjang teks yang salah ditebak: **200 kata**, padahal median hoaks di val cuma 24 kata.

**Hoaks yang lolos (18 FN):** hampir semuanya hoaks yang **panjang dan bergaya formal**

| Pola | Jumlah | Contoh |
|---|---|---|
| Opini/narasi politik panjang | 7 | skandal petinggi partai, "agen CIA" soal capres, "pengakuan JK", petisi Papua |
| Hoaks berformat artikel berita (situs abal-abal, dateline palsu, "BREAKING") | 6 | "PETROKSI – Komisi Pemilihan Umum…", "ASATUNEWS – …", jalur tol mudik, aturan Piala AFF |
| Klaim atas nama tokoh/pakar | 2 | surat dari "Prof. DR. … Dekan Fakultas Psikologi UGM", tulisan "oleh Prof. Dr. Yusril" |
| Dokumen/surat resmi palsu | 2 | surat tugas KPK, surat rekomendasi partai |
| Bahasa asing (huruf Cyrillic) | 1 | hoaks berbahasa Serbia. Langkah "buang selain a–z" di M3 menghapus **seluruh** teksnya, jadi model menebak dari teks kosong |

**Berita valid yang dituduh hoaks (10 FP):**

| Pola | Jumlah | Contoh |
|---|---|---|
| Hiburan, selebritas & berita bernada sensasional (bukan politik) | 5 | lagu Coldplay, rekomendasi film "…referensi tontonan **Anda**", film "dapat **Anda** saksikan", gosip selebritas |
| Pengumuman layanan publik (topik yang sering dipalsukan) | 2 | cuti bersama ASN, aturan tanda tangan paspor |
| **Artikel cek fakta** dari media valid | 1 | "Beredar **narasi** di media sosial… Iwan Fals membantah". Berita yang *membahas* hoaks ikut dianggap hoaks |
| Sejarah/luar negeri | 1 | asal-usul nama Taiwan (kata *china*) |
| Berita pendek | 1 | kabar duka 60 kata |

**Polanya konsisten dengan audit:** model gagal tepat di kasus yang **tidak cocok dengan shortcut-nya**, yaitu hoaks yang panjang & formal, dan berita yang pendek atau non-politik. Sayangnya, hoaks yang ditulis meniru berita itulah yang paling berbahaya di dunia nyata.

## Hasil final di test set (M8)

Model final **dipilih sebelum test dibuka**, berdasarkan CV & val: TF-IDF + LogReg (C=10, ngram 1–2, min_df=5, tanpa stopword removal, jejak sumber dibuang, ambang 0,5). Semua model dilatih ulang di **train + val** (22.994 dok), lalu dinilai **sekali** di test (4.058 dok: 3.142 valid, 916 hoaks). Script: `src/final.py`. Script ini menolak jalan dua kali.

![Confusion matrix test](reports/figures/confusion_matrix_test.png)

| Model | Accuracy | Precision hoaks | Recall hoaks | F1 hoaks | ROC-AUC | FP | FN |
|---|---|---|---|---|---|---|---|
| Dummy | 0,774 | 0 | 0 | 0 | 0,500 | 0 | 916 |
| Cuma panjang teks (1 fitur) | 0,969 | 0,966 | 0,895 | 0,929 | 0,987 | 29 | 96 |
| TF-IDF + Naive Bayes (alpha 0,03) | 0,955 | 0,989 | 0,809 | 0,890 | 0,997 | 8 | 175 |
| **TF-IDF + LogReg (model final v1)** | **0,995** | **0,998** | **0,980** | **0,989** | **0,999** | **2** | **18** |

**Val vs test (model final):** F1 0,985 → 0,989, recall 0,980 → 0,980. Skor test **nggak turun**, artinya pemilihan model di val/CV nggak "kebablasan" menyesuaikan diri ke val. Naiknya sedikit wajar karena model final dilatih dengan data lebih banyak (train + val).

**Temuan M7 juga terbukti di test:** model yang cuma tahu panjang teks tetap dapat F1 0,929. Jadi kesimpulan audit berlaku juga di data yang belum pernah dilihat: angka 98–99% ini **sebagian besar** datang dari shortcut panjang & gaya, dan baru berlaku untuk data yang **mirip dataset ini** (portal berita besar vs unggahan medsos yang dicek Turnbackhoax).

Angka ini jadi **patokan untuk v2 (LLM + RAG)**. Prediksi per dokumen disimpan di `reports/final/prediksi_test.csv` supaya v2 bisa dibandingkan di **id test yang sama**. Model tersimpan di `models/logreg_final_v1.joblib` (tidak di-commit). Teks input harus dibersihkan dulu dengan `bersihkan_teks(teks, buang_jejak=True)`.

## Bonus: Logistic Regression dari nol (M9)

`src/logreg_scratch.py` berisi Logistic Regression yang ditulis sendiri pakai NumPy: sigmoid, binary cross-entropy, gradien (dicek dengan turunan numerik), gradient descent, dan regularisasi L2 yang disamakan dengan `C` scikit-learn (λ = 1 / (C·n)). Fiturnya TF-IDF 5.000 kata (ngram 1–2, min_df 5), dengan C=10, learning rate 40, dan 3.000 epoch. Model ini dinilai di **val** saja, karena test sudah dipakai di M8.

![LogReg scratch](reports/figures/logreg_scratch.png)

| Di val (fitur sama) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Scratch (gradient descent, 3.000 epoch, ~100 detik) | 0,995 | 0,992 | 0,985 | 0,989 | 0,999 |
| scikit-learn (lbfgs, 23 iterasi, ~1 detik) | 0,995 | 0,992 | 0,984 | 0,988 | 0,999 |

- **Hampir identik:** 99,8% tebakan di val sama persis. Korelasi bobot 5.000 kata = 0,990. Kata favorit juga hampir sama (top 20 hoaks: 16/20 sama, top 20 valid: 19/20 sama).
- **Kenapa nggak 100% sama?** Dua-duanya **berhenti sebelum benar-benar sampai di titik terendah** loss. Nilai objektif (BCE + L2) di train: scratch 0,02859, sklearn default 0,02991 (berhenti karena perbaikannya sudah < `tol=1e-4`), dan titik terendah sebenarnya 0,02816 (sklearn dengan `tol=1e-8`). Karena lembahnya landai, banyak kombinasi bobot yang loss-nya hampir sama, jadi bobotnya bisa beda sedikit walau tebakannya hampir sama. Selain itu, cara melangkahnya juga beda: gradient descent cuma pakai arah turunan pertama dengan langkah tetap, sedangkan lbfgs juga memperkirakan "kelengkungan" lembah. Makanya lbfgs butuh 23 iterasi, sedangkan GD butuh 3.000.
- **Zig-zag di awal grafik loss:** learning rate 40 aman untuk bobot kata, tapi **kebesaran untuk intercept**. Batas aman intercept ±8, karena "fitur"-nya bernilai 1 di semua dokumen. Akibatnya, di ±50 epoch pertama intercept meloncat bolak-balik melewati lembah. Begitu peluang mulai yakin (dekat 0/1), lembahnya jadi lebih landai dan langkahnya stabil lagi.

## Cara menjalankan

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```
