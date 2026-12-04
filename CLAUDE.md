# CLAUDE.md: Fake News Detection v1

> File konteks untuk Claude Code. Baca ini dulu sebelum mengerjakan apa pun di repo ini.

## Tentang project & pemiliknya

- **Pemilik:** mahasiswa yang sedang belajar jadi AI/ML engineer. Saat ini di **Fase 1 roadmap (ML klasik)**, belajar dari StatQuest + scikit-learn.
- **Tujuan project:** klasifikasi berita **hoaks vs valid** pakai ML klasik (TF-IDF + Logistic Regression), dengan Naive Bayes sebagai pembanding.
- **Tujuan belajar (lebih penting dari akurasi):** paham alur ML end-to-end (data → fitur → model → evaluasi), bisa membaca dan mengkritisi model sendiri, dan punya project portfolio yang rapi.
- **Rencana ke depan:** model ini akan jadi **baseline** untuk "Fake News v2" (LLM + RAG) di Fase 3. Jadi test set dan hasil evaluasinya harus disimpan rapi dan tidak berubah.

## 🎓 Mode belajar (WAJIB diikuti Claude Code)

Pemilik repo sedang **belajar**, bukan sekadar ingin project jadi. Karena itu:

1. **Jangan langsung menulis seluruh kode untuk satu milestone.** Default-nya: jelaskan apa yang harus dilakukan, beri hint atau kerangka (signature fungsi, TODO), lalu biarkan pemilik mencoba.
2. Tulis kode lengkap **hanya kalau diminta eksplisit** ("tulisin aja", "kasih solusinya") atau untuk hal boilerplate (setup folder, `.gitignore`, `requirements.txt`).
3. Saat me-review kode pemilik: tunjukkan bug atau masalahnya, jelaskan **kenapa**, sarankan perbaikan. Jangan diam-diam menulis ulang semuanya.
4. Hubungkan penjelasan ke konsep StatQuest yang relevan (mis. "ini yang dibahas di video Confusion Matrix").
5. Setelah tiap milestone, ajukan **1–2 pertanyaan cek pemahaman**.
6. Bahasa: Indonesia santai. Komentar kode boleh Bahasa Indonesia.
7. Kalau pemilik bilang **"mode cepat"**, aturan 1–5 boleh dilonggarkan untuk sesi itu.

## Tech stack

- Python 3.10+
- `pandas`, `numpy`, `scikit-learn`, `matplotlib` (opsional `seaborn`), `jupyter`, `joblib`
- Opsional untuk teks Bahasa Indonesia: daftar stopword Indonesia (mis. dari NLTK atau library Sastrawi). Putuskan setelah dataset dipilih.
- **Tanpa** deep learning, LLM, atau API eksternal di versi ini.

## Struktur folder target

```
fake-news-v1/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── .gitignore              # data/raw, data/processed, .venv, models/*.joblib
├── data/
│   ├── raw/                # dataset asli (TIDAK di-commit)
│   └── processed/          # train.csv, val.csv, test.csv (test DIBEKUKAN)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   └── 03_error_analysis.ipynb
├── src/
│   ├── preprocess.py       # pembersihan teks
│   ├── split.py            # dedupe + split stratified
│   ├── train.py            # pipeline TF-IDF + model
│   ├── evaluate.py         # metrik + plot
│   ├── logreg_scratch.py   # BONUS: logistic regression dari nol (NumPy)
│   └── predict.py          # prediksi 1 teks dari CLI
├── models/                 # model tersimpan (joblib)
└── reports/
    ├── figures/            # confusion matrix, ROC curve
    └── results.md          # tabel hasil semua eksperimen
```

## Aturan teknis (anti-bocor & reproducible)

- **Random seed = 42** di semua tempat (split, model, CV).
- **Hapus duplikat SEBELUM split.** Berita yang sama (atau hampir sama) tidak boleh ada di train dan test sekaligus.
- **Split stratified:** train 70% / val 15% / test 15%. Simpan ke `data/processed/`.
- **Test set dibekukan.** Tidak boleh dipakai untuk tuning atau eksplorasi. Hanya dipakai **sekali** di evaluasi akhir. Semua keputusan pakai val set atau cross-validation di train.
- **TF-IDF hanya di-fit di data train.** Selalu pakai `sklearn.pipeline.Pipeline` biar transform-nya otomatis benar dan tidak bocor.
- Setiap eksperimen dicatat di `reports/results.md` (model, parameter, metrik di val).

## Milestones

Centang `[x]` kalau selesai. Claude Code: perbarui checklist ini saat pemilik menyelesaikan milestone.

### M0: Setup
- [x] Virtual environment, `requirements.txt`, `.gitignore`, struktur folder, `git init`

### M1: Pilih dataset + EDA
- [x] Pilih dataset. Kandidat: dataset hoaks berbahasa Indonesia dari Kaggle (cari "indonesian hoax" / "berita hoaks"), atau dataset Inggris seperti LIAR / ISOT.
- [x] Cek dan catat di README: jumlah data, distribusi label (seimbang atau tidak?), bahasa, kolom apa saja, sumber, lisensi
- [x] EDA: distribusi panjang teks per label, jumlah duplikat, kata yang paling sering per label
- [x] **Cari "jejak sumber"**: string yang muncul hampir hanya di satu label (nama media, "(Reuters)", tag "[HOAKS]", pola URL, format tanggal). Ini calon kebocoran (lihat M7).

### M2: Split data
- [x] `src/split.py`: dedupe → stratified split 70/15/15 → simpan CSV
- [x] Verifikasi: distribusi label mirip di ketiga set, tidak ada teks yang sama di train & test

### M3: Preprocessing
- [x] `src/preprocess.py`: lowercase, buang URL, angka, tanda baca, spasi berlebih
- [x] Putuskan: pakai stopword removal atau tidak? (Coba dua-duanya nanti di M6, jangan diasumsikan) _(keputusan: tidak dibuang di preprocess; diuji on/off di M6 lewat `TfidfVectorizer(stop_words=...)`)_
- [x] Buang token "jejak sumber" yang ditemukan di M1 (atau simpan sebagai opsi on/off untuk eksperimen M7) _(opsi `buang_jejak=True/False`)_

### M4: Baseline
- [x] **Dummy baseline** (`DummyClassifier`, tebak kelas terbanyak). Patokan minimum.
- [x] **TF-IDF + Multinomial Naive Bayes**
- [x] **TF-IDF + Logistic Regression**
- [x] Catat semua di `reports/results.md`

### M5: Evaluasi yang benar
- [x] Confusion matrix (simpan gambarnya)
- [x] Precision, recall, F1 per kelas + ROC-AUC + ROC curve
- [x] **Diskusikan di README:** mana yang lebih berbahaya, hoaks lolos (false negative) atau berita valid dituduh hoaks (false positive)? Metrik mana yang jadi prioritas?

### M6: Tuning dengan cross-validation
- [x] `GridSearchCV` (5-fold stratified, **di train saja**) untuk: `C` (kekuatan regularisasi), `ngram_range` (1,1) vs (1,2), `min_df`, `max_features`, stopword on/off
- [x] Bandingkan skor CV vs skor val. Kalau beda jauh, curigai overfitting (StatQuest: Bias & Variance, Regularization)

### M7: Audit "model nyontek" ⭐ (bagian paling penting)
- [x] Tampilkan **20 kata dengan koefisien paling positif & paling negatif** dari Logistic Regression
- [x] Apakah kata-kata itu masuk akal secara isi, atau malah nama sumber, format, atau tag? Catat temuannya.
- [x] Eksperimen: latih ulang **dengan dan tanpa** token "jejak sumber". Seberapa turun skornya? Tulis di README.
- [x] Error analysis: ambil 20 prediksi salah dari val set, kelompokkan polanya _(semua 26 kesalahan dianalisis)_

### M8: Evaluasi akhir
- [x] Pilih model terbaik **berdasarkan val/CV**, latih ulang di train+val
- [x] Evaluasi **sekali** di test set. Simpan semua metrik ke `reports/results.md` sebagai **"Hasil final v1"**. Angka ini yang nanti dibandingkan dengan v2 (LLM).
- [x] Simpan model ke `models/` dengan `joblib`

### M9: BONUS, Logistic Regression dari nol
- [x] `src/logreg_scratch.py` pakai NumPy: sigmoid, binary cross-entropy loss, gradient, update gradient descent, plus opsi regularisasi L2
- [x] Pakai fitur TF-IDF yang sama (batasi `max_features` mis. 5000 biar ringan; matriks sparse dari scikit-learn bisa langsung dikali `@`)
- [x] Plot loss per epoch
- [x] Bandingkan akurasi & koefisien dengan `LogisticRegression` scikit-learn. Seberapa mirip? Kenapa bisa beda?

### M10: Finishing
- [x] `src/predict.py`: `python src/predict.py "teks berita..."` → label + probabilitas
- [x] README lengkap (lihat template di bawah)
- [ ] Push ke GitHub (cek `git status`: data mentah dan file model besar tidak ikut)

## Template README (isi di akhir)

1. **Masalah**: apa yang diklasifikasi dan kenapa penting
2. **Dataset**: sumber, ukuran, distribusi label, keterbatasan
3. **Pendekatan**: preprocessing, TF-IDF, model, alasan pemilihan
4. **Hasil**: tabel dummy vs NB vs LogReg vs scratch (val & test)
5. **Audit kebocoran**: temuan M7 ⭐
6. **Error analysis**: pola kesalahan model
7. **Keterbatasan**: model ini mendeteksi *gaya bahasa*, bukan *kebenaran fakta*
8. **Next step**: v2 dengan LLM + RAG (Fase 3)
9. **Cara menjalankan**

## Definition of done

- [x] Semua milestone M0–M8 selesai (M9 bonus)
- [x] Test set hanya dipakai sekali, dan hasilnya tercatat
- [x] Ada analisis kebocoran/shortcut yang jujur di README
- [ ] Pemilik bisa menjelaskan tanpa contekan: kenapa TF-IDF di-fit di train saja, arti tiap angka di confusion matrix, dan apa yang dilakukan parameter `C`

## Catatan progres

> Claude Code: tambahkan catatan singkat di sini tiap akhir sesi (tanggal, apa yang selesai, keputusan penting, langkah berikutnya).

- **2026-10-31**: M0 selesai. Root project = folder ini (bukan subfolder `fake-news-v1/`). `.venv` Python 3.10.5; terpasang pandas 2.3.3, numpy 2.2.6, scikit-learn 1.7.2, matplotlib 3.10.9. `git init` di branch `main`, belum ada commit. Berikutnya: M1 (pilih dataset + EDA).
- **2026-11-01**: M1 (sebagian). Dataset Komdigi (`data/raw/komdigi/`) ditolak karena isinya 100% hoaks (cuma 1 kelas); disimpan sebagai calon knowledge base RAG v2. Dataset yang dipakai: `data/raw/hoax_id/Cleaned/` (CNN, Kompas, Tempo = valid; Turnbackhoax = hoaks). Keputusan: teks hoaks = `Narasi` dipotong di pembatas `===`/`Penjelasan:` (bukan `FullText`, karena itu artikel cek fakta); hanya judul berawalan SALAH/HOAX/DISINFORMASI/dll. (buang [BENAR], [KLARIFIKASI], dll.); buang teks < 3 kata. Hasil: 27.066 baris (77,4% valid / 22,6% hoaks) → `data/processed/dataset_gabungan.csv` (belum di-dedupe). Notebook `notebooks/01_eda.ipynb` dibuat (ditulis Claude atas permintaan pemilik). Sisa M1: pemilik isi ringkasan temuan di notebook + info dataset di README.
- **2026-11-01**: Ringkasan temuan notebook (bagian 11) + bagian Dataset README diisi Claude atas permintaan pemilik; sisa M1 = link & lisensi Kaggle di README. M2 selesai: `src/split.py` (ditulis Claude atas permintaan) → dedupe 14 baris → 27.052 baris diberi kolom `id` permanen → train 18.936 / val 4.058 / test 4.058, semua 22,6% hoaks, 0 overlap. Ada pengaman: script menolak menimpa `test.csv` kecuali `--force`. **Test set sudah dibekukan, jangan di-split ulang.** Berikutnya: M3 (preprocessing).
- **2026-11-02**: M3 selesai. `src/preprocess.py` (ditulis Claude atas permintaan): `bersihkan_teks(teks, buang_jejak=True)`. Jejak yang dibuang: dateline & nama media (CNN/Kompas/Tempo), ADVERTISEMENT/SCROLL TO RESUME CONTENT, `[Gambas:...]`, penanda "Baca/Lihat Juga" (judul ikut dibuang hanya kalau di baris sendiri, karena di CNN judul nempel ke kalimat berikut; versi pertama regex sempat memakan ~100 kata/artikel CNN), inisial wartawan `(abc/def)`, "Penjelasan & Fakta:", catatan terjemahan pemeriksa fakta. Pembersihan umum: lowercase, `[dot]`→`.`, URL, angka, apostrof (tanpa spasi), non-huruf, spasi. Kecepatan ~6 ms/dok → di M4+ bersihkan sekali lalu pakai ulang (aman karena stateless). Sisa shortcut yang tidak bisa dibuang: panjang teks (median valid ~300 vs hoaks ~29 kata), gaya informal, topik politik. Berikutnya: M4 (baseline).
- **2026-11-02**: M4 selesai. `src/train.py` (ditulis Claude atas permintaan): 3 Pipeline (TF-IDF default → Dummy / MultinomialNB(alpha=1) / LogReg(C=1, max_iter=1000)), latih di train, nilai di val; `--catat` menambah baris ke `reports/results.md`. Tambahan di `preprocess.py`: `muat_split_bersih(nama, buang_jejak)` dengan cache pickle di `data/processed/cache/` (nama file memuat hash md5 preprocess.py → otomatis invalid kalau aturan berubah). Hasil val: Dummy acc 0.774; NB acc 0.852, recall 0.346, AUC 0.997; LogReg acc 0.989, F1 0.975, AUC 0.998 (acc train 0.995). NB: recall rendah merata di semua panjang teks, median proba hoaks ~0.3 → masalah ambang/kalibrasi, bukan ranking; dugaan: alpha=1 terlalu besar dibanding "massa" TF-IDF kelas hoaks (78.700 kosakata) → uji alpha kecil di M6. Skor LogReg 98,9% walau jejak sudah dibuang → dicurigai shortcut gaya/panjang (M7). Berikutnya: M5 (evaluasi: confusion matrix, ROC).
- **2026-11-03**: M5 selesai. `src/evaluate.py` (ditulis Claude atas permintaan): latih ulang 3 baseline, cetak TN/FP/FN/TP + `classification_report` per kelas + ROC-AUC, simpan `reports/figures/confusion_matrix_val.png` (3 panel, warna = % per baris) dan `roc_curve_val.png` (utuh + zoom FPR 0–5%, titik kerja ambang 0,5). LogReg di val: FP 13, FN 32. README: bagian "Evaluasi di val set" + diskusi FN vs FP. **Keputusan: skenario "alat bantu penyaring untuk pemeriksa fakta" → prioritas recall hoaks, precision dijaga ≥ ~0,90; F1 sebagai pembanding.** Draf diskusi ditulis Claude, pemilik diminta merevisi dengan kata-katanya sendiri. Berikutnya: M6 (GridSearchCV).
- **2026-11-04 (dicatat 2026-11-14)**: M6 selesai. `src/tune.py` (ditulis Claude atas permintaan): GridSearchCV 5-fold StratifiedKFold di train, refit="f1", Pipeline `memory=` (cache TF-IDF), n_jobs=2 (laptop 4 core, RAM ~3 GB bebas), flag `--uji` untuk smoke test. Stopword: Sastrawi (123 kata setelah dedupe/filter), ditambahkan ke requirements. LogReg 48 kombinasi → terbaik C=10, ngram (1,2), min_df=5, max_features None, stopword OFF: CV F1 0,9862 vs val F1 0,9857 (selisih +0,0005 → CV bisa dipercaya). NB alpha 1→0,03: CV F1 0,47→0,886, val F1 0,514→0,891 (dugaan M4 terbukti). Catatan: C=10 ada di ujung grid (mungkin C lebih besar lebih baik); stopword OFF lebih baik → kata fungsi/gaya ikut jadi sinyal (relevan M7); efek rata-rata ngram (1,2) negatif tapi kombinasi terbaik pakai (1,2) → interaksi dengan C. Output: `reports/tuning/cv_logreg.csv`, `cv_naive_bayes.csv`, `terbaik.json`; baris 4–5 di results.md. Berikutnya: M7 (audit model nyontek).
- **2026-11-20**: M7 selesai. `src/audit.py` (ditulis Claude atas permintaan) + `pipeline_terbaik()` di `tune.py` (bangun ulang pipeline dari terbaik.json). Temuan: (1) koefisien = gaya (yg/anda/nya vs kata/mengatakan/ia), topik (politik/partai/pemilu vs virus/pki/china/islam/allah/muslim → **risiko bias agama/etnis**), dan **sisa tulisan pemeriksa fakta yang lolos M3**: narasi, referensi, sumber, gambar, foto, akun facebook ("Narasi dalam gambar:", "REFERENSI:", "Sumber hasut:", "diposting akun Facebook X", "Penjelasan Lengkap:"). (2) Jejak tidak dibuang: F1 0,9874 vs dibuang 0,9857 → hampir sama (shortcut lain menggantikan). (3) **Model 1 fitur panjang teks: acc 0,970, F1 0,930** → sebagian besar skor dari shortcut panjang. (4) Error val: 21 FN (hoaks panjang/formal: opini politik, situs berita abal-abal, klaim pakar, dokumen palsu, 2 data kotor) + 5 FP (berita hiburan dgn "anda/referensi", topik vaksin/cuti bersama, berita pendek). README: bagian Audit + Error analysis. Baris 6–7 di results.md. **Belum diputuskan:** apakah pola pemeriksa fakta yang baru ditemukan ditambahkan ke `POLA_JEJAK` sebelum M8 (mengubah preprocess.py → cache dibuat ulang). Berikutnya: M8.
- **2026-11-20 (lanjutan)**: Pemilik memilih menambahkan pola. `POLA_JEJAK` ditambah: label "Narasi:"/"Narasi 1 (akun):", "narasi dalam/pada gambar|foto|video|judul|thumbnail|postingan", "narasi dilanjutkan/lanjutan", "setelah/di bagian referensi", "REFERENSI: …" (potong sampai akhir), "Sumber hasut:/Sumber: Youtube", "hasut serupa lainnya", "akun facebook/twitter/…", "Penjelasan Lengkap:". Hasil: referensi di hoaks 4,8%→0%, narasi 8,6%→2,2%; referensi/sumber/akun facebook hilang dari top 20. Model utama (params M6, preprocessing baru) val: acc 0,9931, P 0,9890, R 0,9803, F1 0,9846, AUC 0,9983 (FN 18, FP 10). Panjang-saja F1 0,9309. Error baru: 1 FN hoaks berbahasa Serbia (Cyrillic dihapus total oleh langkah non-huruf → keterbatasan), 1 FP artikel cek fakta Kompas. README M7 diperbarui. Tuning M6 **tidak** diulang (param dianggap tetap layak). Baris 8–9 di results.md. Berikutnya: M8.
- **2026-12-01**: M8 selesai. `src/final.py` (ditulis Claude atas permintaan): model final = TF-IDF + LogReg param M6 (dari `terbaik.json`), buang_jejak=True, ambang 0,5, dipilih dari val/CV sebelum test dibuka. Dilatih ulang di train+val (22.994 dok), dinilai **sekali** di test (4.058). **Hasil final v1 (test): acc 0,9951, P 0,9978, R 0,9803, F1 0,9890, AUC 0,9990 (TN 3140, FP 2, FN 18, TP 898).** Val→test F1 0,9846→0,9890 (nggak turun). Pembanding di test: NB alpha 0,03 F1 0,8901; panjang-saja F1 0,9292 (shortcut M7 terbukti juga di test); Dummy acc 0,7743. Output: `reports/final/hasil_test.json`, `prediksi_test.csv` (per id, untuk dibandingkan dengan v2), `confusion_matrix_test.png`, `roc_curve_test.png`, `models/logreg_final_v1.joblib` (3,5 MB, paket dict: pipeline + metadata; `stop_words_` TF-IDF dihapus biar kecil; input harus `bersihkan_teks(..., buang_jejak=True)` dulu). Pengaman: `final.py` menolak jalan lagi kalau `hasil_test.json` sudah ada (kecuali `--force`, cuma untuk bikin ulang file dengan model yang sama). **Test set sudah terpakai: jangan ubah model lalu nilai ulang di test.** Berikutnya: M9 (bonus logreg scratch) atau M10 (predict.py, README, push).
- **2026-12-03**: M9 selesai. `src/logreg_scratch.py` (ditulis Claude atas permintaan): fungsi `sigmoid`, `bce_dari_skor` (pakai `logaddexp`, stabil), `gradien` (X^T(p−y)/n + λw; intercept tidak direm), `objektif`, `cek_gradien` (vs turunan numerik, selisih 1e-10), kelas `LogRegScratch(lr, epoch, C)` dengan λ = 1/(C·n) supaya setara sklearn. Fitur TF-IDF ngram (1,2), min_df 5, max_features 5000, fit di train, nilai di **val** (test tidak disentuh). C=10, lr=40 (batas teori ~61 untuk bobot), 3000 epoch, ~100 detik. Val: scratch F1 0,9885 vs sklearn 0,9879; 99,83% tebakan sama; korelasi bobot 0,990; top 20 hoaks 16/20 & valid 19/20 sama. Objektif train: scratch 0,02859, sklearn default (23 iterasi, tol 1e-4) 0,02991, sklearn tol 1e-8 0,02816 → dua-duanya belum di titik terendah, sklearn default malah berhenti lebih dulu. Zig-zag loss di ~50 epoch awal: lr 40 kebesaran untuk intercept (batas ~8). Output: `reports/figures/logreg_scratch.png`, `reports/m9/koefisien_scratch_vs_sklearn.csv`, baris 10–11 results.md. Catatan: 5000 fitur di val F1 0,9885 sedikit > model final semua fitur (0,9846, beda ~beberapa dokumen) → tidak mengubah model final (test sudah dipakai). Berikutnya: M10 (predict.py, README lengkap, push) + sisa M1 (link & lisensi Kaggle).
- **2026-12-04**: M10 (sebagian, tinggal push oleh pemilik). Sumber dataset dikonfirmasi: Kaggle "Indonesian Fact and Hoax Political News" (`linkgish`, M Razif Rizqullah, v8, update 2023-04-20; total 105.988.818 byte = persis isi `archive (1).zip`); lisensi **MIT** (di deskripsi; kolom Kaggle "Other"). Link `ireddragonicy/indonesian-hoax-news-dataset` = dataset Komdigi (tidak dipakai v1). `src/predict.py` (ditulis Claude atas permintaan): muat paket joblib → `bersihkan_teks(buang_jejak=True)` → label + peluang hoaks + "kata pendorong" (TF-IDF × bobot) + peringatan teks kosong (non-Latin) & ragu-ragu (0,2–0,8) + disclaimer gaya≠fakta; opsi `--file`, `--top`. Contoh hoaks bansos bergaya wartawan → VALID 14% (demo keterbatasan, dipakai di README). README ditulis ulang mengikuti template 9 bagian (+ bonus M9, struktur folder). Notebook 02/03 di struktur target tidak dibuat (diganti script `train/evaluate/audit.py`). Berikutnya: pemilik commit & push, cek `git status`; DoD terakhir = pemilik bisa menjelaskan TF-IDF fit di train, confusion matrix, dan C tanpa contekan.
