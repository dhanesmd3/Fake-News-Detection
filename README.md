# Fake News Detection v1

Klasifikasi berita berbahasa Indonesia jadi **hoaks vs valid** pakai ML klasik: **TF-IDF + Logistic Regression**, dengan Naive Bayes sebagai pembanding. Bonusnya, ada Logistic Regression yang ditulis dari nol pakai NumPy.

> **TL;DR.** Di test set, model final dapat F1 **0,989**. Tapi audit menunjukkan model yang **cuma tahu panjang teks** saja sudah dapat F1 **0,929**. Model ini membedakan **gaya bahasa** (unggahan medsos vs artikel portal berita), **bukan** kebenaran fakta. Hoaks yang ditulis rapi ala berita bisa lolos. Detailnya ada di bagian [Audit](#5-audit-model-nyontek-).

## 1. Masalah

Hoaks menyebar lebih cepat daripada kemampuan pemeriksa fakta mengecek satu per satu. Project ini membangun **alat bantu penyaring**: model menandai teks yang *perlu dicek* supaya pemeriksa fakta manusia bisa memprioritaskan antrean. Keputusan akhir tetap di tangan manusia.

Project ini juga jadi **baseline** untuk v2 (LLM + RAG). Karena itu test set dibekukan dan hasilnya disimpan per dokumen, supaya v2 nanti bisa dibandingkan di data yang sama persis.

## 2. Dataset

- **Sumber:** [Indonesian Fact and Hoax Political News](https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news) (Kaggle, oleh M Razif Rizqullah / `linkgish`, versi 8, update 2023-04-20). Hasil scraping CNN Indonesia, Kompas, Tempo, dan Turnbackhoax.
- **Lisensi:** MIT License (dicantumkan di deskripsi dataset; di kolom lisensi Kaggle tertulis "Other").
- **Bahasa:** Indonesia. Yang dipakai: folder `Cleaned/` (4 file `.xlsx`).

| Sumber | Label | Kolom teks yang dipakai | Jumlah (setelah dibersihkan) |
|---|---|---|---|
| CNN Indonesia | valid (0) | `FullText` | 9.630 |
| Kompas | valid (0) | `FullText` | 4.723 |
| Tempo | valid (0) | `FullText` | 6.592 |
| Turnbackhoax | hoaks (1) | `Narasi` | 6.121 |
| **Total** | | | **27.066** (77,4% valid / 22,6% hoaks) |

**Pembersihan data** (detail di `notebooks/01_eda.ipynb`):
- Hoaks pakai kolom `Narasi` (isi hoaks yang beredar), **bukan** `FullText`, karena `FullText` berisi artikel bantahan pemeriksa fakta. `Narasi` juga dipotong di pembatas `===` / `Penjelasan:`.
- Hanya artikel Turnbackhoax berjudul `[SALAH]`, `[HOAX]`, `[DISINFORMASI]`, dsb. Yang berjudul `[BENAR]`, `[KLARIFIKASI]`, `[BERITA]`, dll. dibuang (1.158 baris) karena bukan hoaks.
- Teks kosong / kurang dari 3 kata dibuang. Duplikat dihapus **sebelum** split (14 baris) → 27.052 baris.
- Split stratified 70/15/15 (seed 42): train 18.936, val 4.058, test 4.058. Proporsi hoaks di ketiganya sama (22,6%), dan tidak ada teks yang muncul di dua split sekaligus.

**Keterbatasan dataset:** label ditentukan dari **sumber** (portal berita besar = valid, unggahan medsos yang dicek Turnbackhoax = hoaks). Akibatnya, kedua kelas beda jauh dalam hal yang **bukan** benar/salah: panjang (median ~300 vs ~25 kata), gaya bahasa (formal vs informal), topik (berita valid didominasi politik), dan "jejak sumber" (dateline media, sisa scraping, tulisan pemeriksa fakta).

## 3. Pendekatan

```
teks mentah → bersihkan_teks() → TF-IDF → Logistic Regression → peluang hoaks → ambang 0,5 → label
```

1. **Preprocessing** (`src/preprocess.py`): buang **jejak sumber** (dateline & nama media, "ADVERTISEMENT", "Baca juga:", inisial wartawan, label & referensi pemeriksa fakta Turnbackhoax), lalu lowercase, buang URL, angka, tanda baca, dan spasi berlebih. Stopword **tidak** dibuang di sini; on/off-nya diuji saat tuning.
2. **Fitur:** TF-IDF, di-fit **hanya di train** lewat `sklearn.pipeline.Pipeline` supaya val/test tidak bocor.
3. **Model:**
   - `DummyClassifier`: selalu tebak "valid", jadi patokan minimum.
   - Multinomial Naive Bayes: pembanding klasik untuk teks.
   - **Logistic Regression** (model utama): bobot tiap kata bisa dibaca langsung, jadi bisa **diaudit** (bagian 5).
4. **Tuning** (`src/tune.py`): `GridSearchCV` 5-fold stratified **di train saja**, refit pakai F1. Hasil terbaik LogReg: `C=10`, ngram (1,2), `min_df=5`, tanpa batas fitur, stopword **tidak** dibuang. CV F1 0,986 vs val F1 0,986, jadi skor CV bisa dipercaya. NB terbaik `alpha=0,03` (F1 val naik dari 0,51 ke 0,89).
5. **Metrik prioritas: recall hoaks**, dengan precision dijaga ≥ ~0,90 (lihat bagian 4). F1 dipakai sebagai pembanding keseluruhan.

## 4. Hasil

Precision, recall, dan F1 dihitung untuk kelas **hoaks**. Model untuk kolom test dilatih ulang di train+val dan dinilai **sekali** (`src/final.py`, script ini menolak jalan dua kali). Semua eksperimen tercatat di [`reports/results.md`](reports/results.md).

| Model | Val F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Dummy (tebak "valid" terus) | 0,000 | 0,774 | 0 | 0 | 0 | 0,500 |
| Cuma panjang teks (1 fitur, pembanding shortcut) | 0,931 | 0,969 | 0,966 | 0,895 | 0,929 | 0,987 |
| TF-IDF + Naive Bayes (alpha 0,03) | 0,891\* | 0,955 | 0,989 | 0,809 | 0,890 | 0,997 |
| **TF-IDF + LogReg (model final v1)** | **0,985** | **0,995** | **0,998** | **0,980** | **0,989** | **0,999** |
| LogReg scratch NumPy (5.000 fitur, bagian bonus) | 0,989 | – | – | – | – | – |

\* NB di val diukur sebelum pola jejak tambahan dari M7. Scratch sengaja **tidak** dinilai di test karena test sudah dipakai untuk model final.

![Confusion matrix test](reports/figures/confusion_matrix_test.png)

- Model final di test: dari **916 hoaks**, **898 ketangkap** dan 18 lolos. Dari **3.142 berita asli**, cuma **2** yang dituduh hoaks.
- **Val → test: F1 0,985 → 0,989.** Skor tidak turun, artinya pemilihan model di val/CV tidak "kebablasan" menyesuaikan diri ke val. Naik sedikit wajar karena model final dilatih dengan data lebih banyak (train+val).
- Prediksi per dokumen disimpan di `reports/final/prediksi_test.csv` (id, label, peluang hoaks), jadi **patokan untuk v2** di id test yang sama.

### FN atau FP, mana yang lebih berbahaya?

| Skenario pemakaian | Kesalahan yang lebih mahal | Metrik prioritas |
|---|---|---|
| **A. Alat bantu penyaring untuk pemeriksa fakta**: model menandai konten yang *perlu dicek*, keputusan akhir di manusia | **FN**. Hoaks yang lolos tidak akan pernah dicek dan terus menyebar. FP cuma menambah satu item di antrean pemeriksa | **Recall hoaks** |
| **B. Pelabelan otomatis ke publik**: model langsung memberi cap "HOAKS" | **FP**. Berita asli dicap hoaks merusak kepercayaan dan bisa jadi bentuk sensor | **Precision hoaks** |

**Project ini memakai skenario A.** Model yang menilai gaya bahasa (bukan fakta) **tidak layak** memberi cap otomatis ke publik, jadi skenario B memang bukan pilihan.

<details>
<summary>Evaluasi baseline di val (M5) & ROC curve</summary>

![Confusion matrix val](reports/figures/confusion_matrix_val.png)
![ROC curve test](reports/figures/roc_curve_test.png)

Baseline M4 (sebelum tuning) di val: NB alpha=1 punya ROC-AUC 0,997 tapi recall cuma 0,346. NB sebenarnya bisa *mengurutkan* hoaks di atas valid dengan baik, tapi peluang yang dia keluarkan terlalu kecil, jadi di ambang 0,5 dua pertiga hoaks lolos. Masalahnya ada di **kalibrasi/ambang**, bukan kemampuan membedakan. Ini terbukti di M6: alpha 1 → 0,03 menaikkan F1 dari 0,51 ke 0,89.
</details>

## 5. Audit "model nyontek" ⭐

Skor 98–99% terlalu bagus untuk masalah sesulit "mendeteksi hoaks". Jadi modelnya diaudit, bukan langsung dirayakan.

![Panjang teks per label](reports/figures/eda_panjang_teks.png)

### Kata yang paling dipercaya model

![Koefisien LogReg](reports/figures/koefisien_logreg.png)

| Kategori | Condong hoaks (+) | Condong valid (−) | Penilaian |
|---|---|---|---|
| **Gaya bahasa** | yg, anda, nya, semoga, info, dr | kata, mengatakan, ia, dia, tersebut | Ciri **genre** (pesan berantai vs tulisan wartawan), bukan ciri benar/salah |
| **Topik** | virus, pki, china, islam, allah, muslim, darah | politik, partai, pemilu, dpr, ketua, persen | **Bias topik dataset**: berita valid didominasi politik 2018–2023, hoaks banyak bertema agama, kesehatan, komunisme |
| **Sisa tulisan pemeriksa fakta** | narasi, foto, gambar | – | Sebagian besar sudah dibuang (lihat di bawah) |
| **Kata fungsi** | – | itu, yang, dalam, pada, juga, dari, dan | Ciri tulisan formal & panjang |

Hampir **tidak ada** kata yang menunjukkan model memahami *isi klaim*.

**Perbaikan dari audit:** di putaran pertama, top 20 kata hoaks berisi *referensi*, *sumber*, *akun facebook*, dan *narasi* di peringkat 2. Ternyata itu tulisan **pemeriksa fakta Turnbackhoax** yang lolos preprocessing ("REFERENSI: …", "Sumber hasut:", "diposting akun Facebook X", "Narasi dalam gambar:"). Pola-pola ini ditambahkan ke `POLA_JEJAK`. Hasilnya, kata *referensi* di teks hoaks turun dari 4,8% → 0% dokumen dan *narasi* 8,6% → 2,2%. Semua angka di README ini memakai preprocessing yang sudah diperbaiki.

⚠️ **Risiko bias:** kata *islam*, *allah*, *muslim*, *china* berbobot positif (condong hoaks). Kalau model dipakai sungguhan, konten keagamaan atau tentang etnis tertentu berisiko lebih sering ditandai hoaks, padahal penyebabnya cuma komposisi topik di dataset.

### Eksperimen jejak sumber & shortcut panjang (val)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Cuma tahu panjang teks** (1 fitur: log jumlah kata) | **0,970** | 0,976 | 0,890 | **0,931** | 0,977 |
| LogReg terbaik, jejak **dibuang** (model utama) | 0,993 | 0,989 | 0,980 | 0,985 | 0,998 |
| LogReg terbaik, jejak **tidak dibuang** | 0,994 | 0,995 | 0,980 | 0,987 | 0,999 |

- **Membuang jejak sumber hampir tidak mengubah skor.** Bukan karena jejaknya tidak berbahaya, tapi karena model punya **banyak shortcut lain** yang sama kuatnya. Begitu satu ditutup, dia pakai yang lain.
- **Model yang cuma tahu panjang teks**, tanpa membaca satu kata pun, sudah dapat akurasi 97% dan F1 0,93, **di val maupun di test**. Membaca isi teks cuma menambah F1 dari 0,93 ke 0,99.

**Kesimpulan:** model ini mendeteksi *"apakah teks ini terlihat seperti unggahan medsos atau seperti artikel berita panjang tentang politik"*. Contoh dari `predict.py`, pakai hoaks buatan sendiri yang ditulis meniru gaya wartawan:

```
> python src/predict.py "Kementerian Keuangan mengatakan pemerintah akan memberikan bantuan tunai sebesar Rp 5 juta kepada seluruh pemilik rekening bank mulai pekan depan. Menteri menyebut pendaftaran dapat dilakukan melalui tautan yang beredar di media sosial, kata dia dalam keterangan resmi di Jakarta."

    Tebakan       : VALID
    Peluang hoaks : 14.1%
    Dorong ke VALID: kata (-0.49), dalam (-0.35), dia (-0.34), mengatakan (-0.33), menyebut (-0.31)
```

Isinya klasik penipuan bansos, tapi model menganggapnya valid karena **gayanya** seperti berita.

## 6. Error analysis

Semua prediksi salah model utama di **val**: 18 FN + 10 FP (daftar lengkap: `reports/m7/kesalahan_val.csv`). Median panjang teks yang salah ditebak **200 kata**, padahal median hoaks cuma 24 kata.

**Hoaks yang lolos (18 FN):** hampir semuanya **panjang dan bergaya formal**.

| Pola | Jumlah | Contoh |
|---|---|---|
| Opini/narasi politik panjang | 7 | skandal petinggi partai, "agen CIA" soal capres, petisi Papua |
| Hoaks berformat artikel berita (situs abal-abal, dateline palsu, "BREAKING") | 6 | "PETROKSI – Komisi Pemilihan Umum…", jalur tol mudik, aturan Piala AFF |
| Klaim atas nama tokoh/pakar | 2 | surat dari "Prof. DR. … Dekan Fakultas Psikologi UGM" |
| Dokumen/surat resmi palsu | 2 | surat tugas KPK, surat rekomendasi partai |
| Bahasa asing (huruf Cyrillic) | 1 | hoaks berbahasa Serbia; langkah "buang selain a–z" menghapus **seluruh** teksnya |

**Berita valid yang dituduh hoaks (10 FP):**

| Pola | Jumlah | Contoh |
|---|---|---|
| Hiburan, selebritas & berita bernada sensasional | 5 | rekomendasi film "…referensi tontonan **Anda**", gosip selebritas |
| Pengumuman layanan publik (topik yang sering dipalsukan) | 2 | cuti bersama ASN, aturan tanda tangan paspor |
| **Artikel cek fakta** dari media valid | 1 | "Beredar **narasi** di media sosial…" (berita yang *membahas* hoaks ikut dianggap hoaks) |
| Sejarah/luar negeri | 1 | asal-usul nama Taiwan (kata *china*) |
| Berita pendek | 1 | kabar duka 60 kata |

Model gagal tepat di kasus yang **tidak cocok dengan shortcut-nya**: hoaks yang panjang & formal, dan berita yang pendek atau non-politik. Sayangnya, hoaks yang meniru gaya berita justru yang paling berbahaya di dunia nyata.

## 7. Keterbatasan

- **Mendeteksi gaya bahasa, bukan kebenaran fakta.** Model tidak tahu apa pun tentang dunia nyata, dan tidak bisa mengecek klaim ke sumber mana pun.
- **Label = sumber.** "Valid" artinya "dari portal berita besar", "hoaks" artinya "unggahan medsos yang dibantah Turnbackhoax". Skor tinggi sebagian besar datang dari perbedaan panjang, gaya, dan topik antara dua sumber itu.
- **Tidak teruji di luar distribusi ini:** media kecil, opini, berita non-politik, hoaks gaya formal, atau teks dari tahun lain.
- **Bias topik/agama/etnis** dari komposisi dataset (bagian 5).
- **Teks non-Latin hilang total** saat preprocessing, jadi model tidak bisa menilainya.
- Tuning M6 tidak diulang setelah pola jejak tambahan di M7. `C=10` ada di ujung grid, jadi mungkin C yang lebih besar sedikit lebih baik.

## 8. Next step: v2 (LLM + RAG)

v2 akan **mengecek klaim** ke basis pengetahuan, bukan cuma membaca gaya bahasa. Rencananya:
- Basis pengetahuan: arsip hoaks yang sudah dibantah (mis. data Komdigi yang sempat ditolak untuk v1 karena cuma 1 kelas, plus artikel cek fakta Turnbackhoax).
- Dibandingkan dengan v1 di **test set yang sama** (`reports/final/prediksi_test.csv`). Fokusnya: apakah v2 menangkap hoaks bergaya formal yang lolos di v1.
- Uji tambahan di luar distribusi, misalnya hoaks yang ditulis ulang dengan gaya berita.

## Bonus: Logistic Regression dari nol (M9)

`src/logreg_scratch.py` adalah Logistic Regression yang ditulis sendiri pakai NumPy: sigmoid, binary cross-entropy, gradien (dicek dengan turunan numerik), gradient descent, dan regularisasi L2 yang disamakan dengan `C` scikit-learn (λ = 1 / (C·n)). Fitur: TF-IDF 5.000 kata; C=10, learning rate 40, 3.000 epoch. Dinilai di val.

![LogReg scratch](reports/figures/logreg_scratch.png)

| Di val (fitur sama) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Scratch (gradient descent, 3.000 epoch, ~100 detik) | 0,995 | 0,992 | 0,985 | 0,989 | 0,999 |
| scikit-learn (lbfgs, 23 iterasi, ~1 detik) | 0,995 | 0,992 | 0,984 | 0,988 | 0,999 |

- **Hampir identik:** 99,8% tebakan di val sama persis, korelasi bobot 5.000 kata 0,990, dan top 20 kata hoaks/valid 16/20 & 19/20 sama.
- **Kenapa tidak 100% sama?** Dua-duanya berhenti **sebelum** sampai di titik terendah loss. Nilai objektif (BCE + L2) di train: scratch 0,02859, sklearn default 0,02991 (berhenti karena perbaikannya < `tol=1e-4`), titik terendah sebenarnya 0,02816 (sklearn `tol=1e-8`). Lembahnya landai, jadi banyak kombinasi bobot yang loss-nya hampir sama. lbfgs juga memperkirakan kelengkungan lembah, jadi butuh jauh lebih sedikit langkah daripada gradient descent.
- **Zig-zag di awal grafik loss:** learning rate 40 aman untuk bobot kata, tapi **kebesaran untuk intercept** (batas amannya ±8, karena "fitur"-nya bernilai 1 di semua dokumen).

## 9. Cara menjalankan

```bash
# 1. Setup (Python 3.10+)
python -m venv .venv
.venv\Scripts\activate              # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

# 2. Data: unduh dataset dari Kaggle (link di bagian 2), ekstrak ke data/raw/hoax_id/
#    sehingga ada data/raw/hoax_id/Cleaned/*.xlsx. Lalu jalankan semua sel notebook:
#    notebooks/01_eda.ipynb  -> data/processed/dataset_gabungan.csv

# 3. Pipeline (urut)
python src/split.py                 # dedupe + split 70/15/15 (menolak menimpa test.csv)
python src/train.py                 # baseline M4 di val
python src/evaluate.py              # confusion matrix & ROC di val
python src/tune.py                  # GridSearchCV (30-60 menit; --uji untuk tes cepat)
python src/audit.py                 # audit koefisien, shortcut, error analysis
python src/final.py                 # evaluasi SEKALI di test + simpan model
                                    # (hasil test sudah ada di repo -> pakai --force untuk bikin
                                    #  ulang file model; angkanya sama persis karena seed 42)
python src/logreg_scratch.py        # bonus: LogReg dari nol

# 4. Pakai model
python src/predict.py "teks berita..."
python src/predict.py --file berita.txt
```

Contoh output:

```
[1] "Assalamualaikum, tolong sebarkan ke grup keluarga! Minum air hangat campur bawang putih ti..."
    Tebakan       : HOAKS
    Peluang hoaks : 99.9%   (ambang 50%)
    Jumlah kata   : 29 (setelah dibersihkan)
    Dorong ke HOAKS: virus (+0.44), info (+0.37), semoga (+0.32), corona (+0.26), assalamualaikum (+0.26)
    Dorong ke VALID: dari (-0.21), ke (-0.20), di (-0.13), bisa (-0.13), tiap (-0.10)
```

Dengan `--epoch`, `--lr`, `--C`, kamu bisa bereksperimen di `logreg_scratch.py`. Seed 42 dipakai di semua tempat, jadi hasilnya reproducible.

### Struktur folder

```
├── data/raw/            # dataset asli (tidak di-commit)
├── data/processed/      # dataset_gabungan, train/val/test.csv, cache (tidak di-commit)
├── notebooks/01_eda.ipynb
├── src/                 # preprocess, split, train, evaluate, tune, audit, final, logreg_scratch, predict
├── models/              # logreg_final_v1.joblib (tidak di-commit; buat ulang dengan src/final.py)
└── reports/             # results.md, figures/, tuning/, m7/, m9/, final/
```
