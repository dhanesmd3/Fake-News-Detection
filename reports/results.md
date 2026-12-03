# Hasil Eksperimen

Semua metrik di bawah dihitung di **val set** (kecuali bagian "Hasil final v1").
Precision, Recall, dan F1 dihitung untuk kelas **hoaks (label 1)**.

| # | Tanggal | Model | Parameter | Accuracy | Precision | Recall | F1 | ROC-AUC | Catatan |
|---|---------|-------|-----------|----------|-----------|--------|----|---------|---------|
| 1 | 2026-11-02 | Dummy | strategy=most_frequent | 0.7743 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | baseline M4, buang_jejak=True |
| 2 | 2026-11-02 | TF-IDF + Naive Bayes | TF-IDF default; MultinomialNB(alpha=1.0) | 0.8521 | 0.9969 | 0.3461 | 0.5138 | 0.9972 | baseline M4, buang_jejak=True |
| 3 | 2026-11-02 | TF-IDF + LogReg | TF-IDF default; LogisticRegression(C=1.0) | 0.9889 | 0.9855 | 0.9651 | 0.9752 | 0.9978 | baseline M4, buang_jejak=True |
| 4 | 2026-11-04 | TF-IDF + LogReg | C=10.0; max_features=-; min_df=5; ngram_range=(1, 2); stop_words=- | 0.9936 | 0.9944 | 0.9771 | 0.9857 | 0.9986 | M6 GridSearchCV 5-fold, CV F1=0.9862, buang_jejak=True |
| 5 | 2026-11-04 | TF-IDF + Naive Bayes | alpha=0.03 | 0.9552 | 0.9842 | 0.8144 | 0.8913 | 0.9963 | M6 GridSearchCV 5-fold, CV F1=0.8863, buang_jejak=True |
| 6 | 2026-11-20 | TF-IDF + LogReg | C=10.0; max_features=-; min_df=5; ngram_range=(1, 2); stop_words=- | 0.9943 | 0.9945 | 0.9803 | 0.9874 | 0.9989 | M7 eksperimen: jejak sumber TIDAK dibuang (buang_jejak=False) |
| 7 | 2026-11-20 | LogReg cuma panjang teks | 1 fitur: log(1+jumlah kata) | 0.9699 | 0.9760 | 0.8886 | 0.9303 | 0.9748 | M7 uji shortcut panjang |
| 8 | 2026-11-20 | TF-IDF + LogReg | C=10.0; max_features=-; min_df=5; ngram_range=(1, 2); stop_words=- | 0.9931 | 0.9890 | 0.9803 | 0.9846 | 0.9983 | M7: buang_jejak=True + pola pemeriksa fakta tambahan (narasi/referensi/sumber/akun) |
| 9 | 2026-11-20 | LogReg cuma panjang teks | 1 fitur: log(1+jumlah kata) | 0.9702 | 0.9760 | 0.8897 | 0.9309 | 0.9766 | M7 uji shortcut panjang, setelah pola jejak tambahan |
| 10 | 2026-12-03 | LogReg scratch (NumPy) | TF-IDF ngram (1,2), min_df=5, max_features=5000; C=10.0; lr=40.0; epoch=3000 | 0.9948 | 0.9923 | 0.9847 | 0.9885 | 0.9988 | M9 gradient descent, korelasi bobot vs sklearn 0.990 |
| 11 | 2026-12-03 | LogReg scikit-learn | TF-IDF ngram (1,2), min_df=5, max_features=5000; C=10.0; lbfgs | 0.9946 | 0.9923 | 0.9836 | 0.9879 | 0.9987 | M9 pembanding scratch (fitur sama) |

## Hasil final v1 (test set, dipakai SEKALI)

Dievaluasi **2026-12-01**. Semua model dilatih ulang di **train + val** (22.994 dok), lalu dinilai **sekali** di test (4.058 dok: 3.142 valid, 916 hoaks). Ambang 0,5. Preprocessing `buang_jejak=True` (sidik `preprocess.py`: `17a016d5`).

**Model final v1: TF-IDF + LogReg** (C=10.0; max_features=-; min_df=5; ngram_range=(1, 2); stop_words=-). Dipilih berdasarkan CV & val (baris 4 & 8) **sebelum** test dibuka.

| Model | Parameter | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
|-------|-----------|----------|-----------|--------|----|---------|----|----|----|----|
| Dummy | strategy=most_frequent | 0.7743 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 3142 | 0 | 916 | 0 |
| TF-IDF + Naive Bayes | alpha=0.03 | 0.9549 | 0.9893 | 0.8090 | 0.8901 | 0.9965 | 3134 | 8 | 175 | 741 |
| **TF-IDF + LogReg** | C=10.0; max_features=-; min_df=5; ngram_range=(1, 2); stop_words=- | 0.9951 | 0.9978 | 0.9803 | **0.9890** | 0.9990 | 3140 | 2 | 18 | 898 |
| LogReg cuma panjang teks | 1 fitur: log(1+jumlah kata) | 0.9692 | 0.9658 | 0.8952 | 0.9292 | 0.9873 | 3113 | 29 | 96 | 820 |

F1 model final: val 0.9846 (dilatih di train) → test 0.9890 (selisih +0.0044).

Prediksi per dokumen (id, label, peluang hoaks): `reports/final/prediksi_test.csv`. **Angka di atas jadi patokan untuk v2 (LLM + RAG) di id test yang sama.**
