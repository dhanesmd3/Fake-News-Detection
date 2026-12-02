"""M8: evaluasi akhir. SATU-SATUNYA file yang boleh membuka test set.

Urutannya:
  1. Model final SUDAH dipilih sebelum test dibuka, berdasarkan val/CV (results.md baris 4 & 8):
     TF-IDF + LogReg dengan parameter terbaik M6, jejak sumber dibuang, ambang 0,5.
  2. Latih ulang di TRAIN + VAL (data lebih banyak = model sedikit lebih kuat).
  3. Nilai SEKALI di TEST. Model pembanding (Dummy, Naive Bayes, panjang-saja) ikut dinilai
     supaya tabel README lengkap, tapi pilihan model TIDAK boleh berubah karena angka test.
  4. Simpan: metrik (json + results.md), prediksi per dokumen (buat dibandingkan dengan v2),
     gambar, dan model (joblib).

Cara menjalankan (dari root project, venv aktif):
    python src/final.py           # cuma bisa sekali; kalau hasil sudah ada, script menolak jalan
    python src/final.py --force   # bikin ulang file output (angkanya sama persis karena seed 42)

Output:
    reports/final/hasil_test.json, prediksi_test.csv
    reports/figures/confusion_matrix_test.png, roc_curve_test.png
    reports/results.md -> bagian "Hasil final v1"
    models/logreg_final_v1.joblib
"""
import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from evaluate import FIG_DIR, atur_gaya, cetak_laporan, plot_confusion, plot_roc
from preprocess import muat_split_bersih
from train import RANDOM_STATE, RESULTS_PATH, evaluasi
from tune import pipeline_terbaik

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "final"
HASIL_JSON = OUT_DIR / "hasil_test.json"
MODEL_PATH = ROOT / "models" / "logreg_final_v1.joblib"
MODEL_FINAL = "TF-IDF + LogReg"

# Skor model final di VAL (dilatih di train saja), dari results.md baris 8.
# Dipakai buat cek: apakah skor test "mirip" dengan val? Kalau jauh lebih jelek, ada yang aneh.
VAL_F1_REFERENSI = 0.9846


def fitur_panjang(teks: pd.Series) -> np.ndarray:
    """1 fitur: log(1 + jumlah kata). Sama persis dengan uji shortcut di M7."""
    return np.log1p(teks.str.split().str.len().to_numpy()).reshape(-1, 1)


def daftar_model() -> dict:
    """Semua model yang dinilai di test. Return: {nama: (model, fungsi_fitur, deskripsi)}.

    fungsi_fitur = cara mengubah teks bersih jadi input model.
      - Model TF-IDF: teks langsung masuk (TF-IDF ada di dalam pipeline).
      - Model panjang: teks diubah dulu jadi 1 angka (jumlah kata).
    """
    teks_saja = lambda teks: teks  # noqa: E731  (fungsi yang nggak mengubah apa-apa)
    pipe_lr, desk_lr = pipeline_terbaik("TF-IDF + LogReg")
    pipe_nb, desk_nb = pipeline_terbaik("TF-IDF + Naive Bayes")
    return {
        # Dummy nggak baca teks sama sekali, jadi nggak perlu TF-IDF. Fitur apa pun diabaikan.
        "Dummy": (DummyClassifier(strategy="most_frequent"), fitur_panjang, "strategy=most_frequent"),
        "TF-IDF + Naive Bayes": (pipe_nb, teks_saja, desk_nb),
        "TF-IDF + LogReg": (pipe_lr, teks_saja, desk_lr),
        # Bukan kandidat model final. Ini "penggaris shortcut": seberapa jauh panjang teks saja bisa menebak.
        "LogReg cuma panjang teks": (
            LogisticRegression(random_state=RANDOM_STATE), fitur_panjang, "1 fitur: log(1+jumlah kata)",
        ),
    }


def tulis_hasil_final(ringkas: dict, info: dict) -> None:
    """Ganti bagian "## Hasil final v1" di results.md dengan tabel hasil test."""
    teks = RESULTS_PATH.read_text(encoding="utf-8")
    atas, _, _ = teks.partition("## Hasil final v1")  # buang bagian lama (placeholder)

    def ribuan(n: int) -> str:
        return f"{n:,}".replace(",", ".")  # 22994 -> 22.994 (format Indonesia)

    baris = [
        "## Hasil final v1 (test set, dipakai SEKALI)",
        "",
        f"Dievaluasi **{info['tanggal']}**. Semua model dilatih ulang di **train + val** "
        f"({ribuan(info['n_latih'])} dok), lalu dinilai **sekali** di test ({ribuan(info['n_test'])} dok: "
        f"{ribuan(info['n_test_valid'])} valid, {ribuan(info['n_test_hoaks'])} hoaks). "
        f"Ambang 0,5. Preprocessing `buang_jejak=True` (sidik `preprocess.py`: `{info['sidik_preprocess']}`).",
        "",
        f"**Model final v1: {MODEL_FINAL}** ({ringkas[MODEL_FINAL]['parameter']}). "
        "Dipilih berdasarkan CV & val (baris 4 & 8) **sebelum** test dibuka.",
        "",
        "| Model | Parameter | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |",
        "|-------|-----------|----------|-----------|--------|----|---------|----|----|----|----|",
    ]
    for nama, r in ringkas.items():
        tebal = "**" if nama == MODEL_FINAL else ""
        baris.append(
            f"| {tebal}{nama}{tebal} | {r['parameter']} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {tebal}{r['f1']:.4f}{tebal} | {r['roc_auc']:.4f} | "
            f"{r['tn']} | {r['fp']} | {r['fn']} | {r['tp']} |"
        )
    f1_test = ringkas[MODEL_FINAL]["f1"]
    baris += [
        "",
        f"F1 model final: val {VAL_F1_REFERENSI:.4f} (dilatih di train) → test {f1_test:.4f} "
        f"(selisih {f1_test - VAL_F1_REFERENSI:+.4f}).",
        "",
        "Prediksi per dokumen (id, label, peluang hoaks): `reports/final/prediksi_test.csv`. "
        "**Angka di atas jadi patokan untuk v2 (LLM + RAG) di id test yang sama.**",
        "",
    ]
    RESULTS_PATH.write_text(atas + "\n".join(baris), encoding="utf-8")
    print(f"Ditulis: {RESULTS_PATH.relative_to(ROOT)} (bagian Hasil final v1)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi akhir di test set (M8). Jalankan SEKALI.")
    parser.add_argument("--force", action="store_true", help="bikin ulang output walau hasil test sudah ada")
    args = parser.parse_args()

    # -----------------------------------------------------------------
    # 0. PENGAMAN: test cuma boleh dinilai sekali
    # -----------------------------------------------------------------
    # Kalau hasil sudah ada, kemungkinan besar kamu lagi tergoda "ubah dikit, cek test lagi".
    # Itu yang bikin test set nggak jujur lagi. --force cuma buat bikin ulang file yang hilang;
    # karena semua pakai seed 42, angkanya akan sama persis.
    if HASIL_JSON.exists() and not args.force:
        sys.exit(f"STOP: {HASIL_JSON.relative_to(ROOT)} sudah ada. Test set sudah dipakai.\n"
                 "Jangan menilai ulang model yang diubah di test. Pakai --force HANYA untuk "
                 "membuat ulang file output dengan model yang sama.")

    atur_gaya()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------
    # 1. DATA: latih di train + val, nilai di test
    # -----------------------------------------------------------------
    train = muat_split_bersih("train")
    val = muat_split_bersih("val")
    test = muat_split_bersih("test")  # <- pertama dan satu-satunya kali test dibuka
    # concat = tumpuk dua tabel jadi satu. ignore_index = nomor baris diurutkan ulang dari 0.
    latih = pd.concat([train, val], ignore_index=True)
    y_latih, y_test = latih["label"], test["label"].to_numpy()

    # Cek keamanan: nggak boleh ada id test yang nyasar ke data latih
    assert not set(latih["id"]) & set(test["id"]), "Ada dokumen test di data latih!"
    print(f"Latih (train+val): {len(latih)} dok | Test: {len(test)} dok "
          f"({(y_test == 1).sum()} hoaks, {(y_test == 0).mean():.1%} valid)")

    # -----------------------------------------------------------------
    # 2. LATIH ULANG & NILAI SEKALI DI TEST
    # -----------------------------------------------------------------
    ringkas, hasil_plot = {}, {}
    prediksi = test[["id", "sumber", "label"]].copy()
    prediksi["n_kata"] = test["teks_bersih"].str.split().str.len()

    for nama, (model, fitur, deskripsi) in daftar_model().items():
        print(f"\nMelatih {nama} di train+val ...")
        model.fit(fitur(latih["teks_bersih"]), y_latih)

        X_test = fitur(test["teks_bersih"])
        skor = evaluasi(model, X_test, y_test)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

        cetak_laporan(nama, y_test, pred, proba)
        ringkas[nama] = {"parameter": deskripsi, **skor,
                         "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        hasil_plot[nama] = {"pred": pred, "proba": proba}
        if nama != "Dummy":
            kunci = {"TF-IDF + LogReg": "logreg", "TF-IDF + Naive Bayes": "nb",
                     "LogReg cuma panjang teks": "panjang"}[nama]
            prediksi[f"proba_hoaks_{kunci}"] = proba.round(6)
            prediksi[f"tebakan_{kunci}"] = pred
        if nama == MODEL_FINAL:
            model_final = model

    # -----------------------------------------------------------------
    # 3. RINGKASAN DI LAYAR
    # -----------------------------------------------------------------
    print("\n=== HASIL FINAL DI TEST (sekali) ===")
    tabel = pd.DataFrame(ringkas).T.drop(columns="parameter")
    print(tabel.to_string(float_format=lambda x: f"{x:.4f}"))
    f1_test = ringkas[MODEL_FINAL]["f1"]
    print(f"\nF1 {MODEL_FINAL}: val {VAL_F1_REFERENSI:.4f} -> test {f1_test:.4f} "
          f"(selisih {f1_test - VAL_F1_REFERENSI:+.4f})")

    # -----------------------------------------------------------------
    # 4. SIMPAN HASIL
    # -----------------------------------------------------------------
    sidik = hashlib.md5((ROOT / "src" / "preprocess.py").read_bytes()).hexdigest()[:8]
    info = {
        "tanggal": date.today().isoformat(),
        "n_latih": len(latih), "n_test": len(test),
        "n_test_valid": int((y_test == 0).sum()), "n_test_hoaks": int((y_test == 1).sum()),
        "ambang": 0.5, "buang_jejak": True, "sidik_preprocess": sidik,
        "versi_sklearn": sklearn.__version__, "random_state": RANDOM_STATE,
    }
    HASIL_JSON.write_text(json.dumps({"info": info, "model_final": MODEL_FINAL, "hasil": ringkas},
                                     indent=2, ensure_ascii=False), encoding="utf-8")
    prediksi.to_csv(OUT_DIR / "prediksi_test.csv", index=False, encoding="utf-8-sig")
    print(f"\nTersimpan: {HASIL_JSON.relative_to(ROOT)}, {(OUT_DIR / 'prediksi_test.csv').relative_to(ROOT)}")

    # Gambar: confusion matrix 4 panel + ROC (ROC cuma NB & LogReg, sama seperti M5)
    plot_confusion(hasil_plot, y_test, FIG_DIR / "confusion_matrix_test.png",
                   judul="Confusion matrix di TEST set (dilatih di train+val, ambang 0,5)")
    plot_roc(hasil_plot, y_test, FIG_DIR / "roc_curve_test.png")
    tulis_hasil_final(ringkas, info)

    # -----------------------------------------------------------------
    # 5. SIMPAN MODEL (joblib)
    # -----------------------------------------------------------------
    # stop_words_ = daftar SEMUA kata/frasa yang dibuang TF-IDF karena min_df (bisa jutaan bigram).
    # Cuma buat "intip-intip", nggak dipakai buat prediksi -> dihapus biar file model jauh lebih kecil.
    tfidf = model_final.named_steps["tfidf"]
    if hasattr(tfidf, "stop_words_"):
        tfidf.stop_words_ = None

    # Disimpan sebagai "paket": pipeline + catatan cara pakainya. Pipeline-nya menerima teks yang
    # SUDAH dibersihkan, jadi predict.py (M10) wajib memanggil bersihkan_teks(teks, buang_jejak=True) dulu.
    paket = {
        "pipeline": model_final,
        "label": {0: "valid", 1: "hoaks"},
        "parameter": ringkas[MODEL_FINAL]["parameter"],
        "skor_test": {k: ringkas[MODEL_FINAL][k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")},
        **info,
    }
    joblib.dump(paket, MODEL_PATH, compress=3)  # compress=3: file lebih kecil, load sedikit lebih lambat

    # Cek: model yang dimuat ulang harus menebak PERSIS sama dengan model di memori
    dimuat = joblib.load(MODEL_PATH)
    sampel = test["teks_bersih"].iloc[:200]
    assert (dimuat["pipeline"].predict(sampel) == model_final.predict(sampel)).all()
    ukuran_mb = MODEL_PATH.stat().st_size / 1e6
    print(f"Tersimpan: {MODEL_PATH.relative_to(ROOT)} ({ukuran_mb:.1f} MB), lolos cek muat ulang")


if __name__ == "__main__":
    main()
