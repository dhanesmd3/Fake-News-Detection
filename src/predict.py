"""M10: tebak 1 (atau beberapa) teks berita pakai model final v1 (hasil M8).

Cara menjalankan (dari root project, venv aktif):
    python src/predict.py "teks berita..."
    python src/predict.py "teks pertama" "teks kedua"
    python src/predict.py --file berita.txt          # isi 1 file = 1 teks
    python src/predict.py "teks..." --top 8          # tampilkan 8 kata pendorong per arah

Model membaca GAYA BAHASA, bukan mengecek FAKTA (lihat README bagian Audit).
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

from preprocess import bersihkan_teks

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "logreg_final_v1.joblib"


def muat_model(path: Path = MODEL_PATH) -> dict:
    """Baca "paket" model dari M8: {"pipeline", "label", "ambang", "buang_jejak", ...}."""
    if not path.exists():
        sys.exit(f"Model belum ada di {path.relative_to(ROOT)}.\n"
                 "Jalankan dulu: python src/final.py  (atau --force kalau hasil test sudah ada; "
                 "angkanya sama persis, test nggak dinilai ulang dengan model lain).")
    return joblib.load(path)


def kata_pendorong(paket: dict, teks_bersih: str, n: int = 5) -> tuple[list, list]:
    """Kata/frasa di teks ini yang paling mendorong ke hoaks dan ke valid.

    Skor LogReg = intercept + jumlah (nilai TF-IDF kata x bobot kata).
    Jadi "sumbangan" tiap kata = nilai TF-IDF-nya di teks ini x bobotnya. Positif -> dorong ke hoaks.
    """
    tfidf = paket["pipeline"].named_steps["tfidf"]
    bobot = paket["pipeline"].named_steps["clf"].coef_[0]
    x = tfidf.transform([teks_bersih])           # matriks sparse 1 baris: cuma kata yang ADA di teks
    kolom, nilai = x.indices, x.data              # nomor kolom kata yang muncul + nilai TF-IDF-nya
    sumbangan = nilai * bobot[kolom]
    kata = tfidf.get_feature_names_out()[kolom]

    urut = np.argsort(sumbangan)                  # dari paling negatif (valid) ke paling positif (hoaks)
    ke_hoaks = [(kata[i], sumbangan[i]) for i in urut[::-1][:n] if sumbangan[i] > 0]
    ke_valid = [(kata[i], sumbangan[i]) for i in urut[:n] if sumbangan[i] < 0]
    return ke_hoaks, ke_valid


def prediksi(paket: dict, teks: str) -> dict:
    """Bersihkan teks PERSIS seperti saat model dilatih, lalu tebak."""
    # Wajib sama dengan preprocessing saat training (buang_jejak=True). Kalau beda,
    # kata-katanya nggak cocok dengan kamus TF-IDF dan tebakannya jadi ngaco.
    bersih = bersihkan_teks(teks, buang_jejak=paket["buang_jejak"])
    hasil = {"teks_bersih": bersih, "n_kata": len(bersih.split())}
    if hasil["n_kata"] == 0:
        return hasil  # nggak ada yang bisa dibaca model (mis. teks bukan huruf Latin)

    proba = float(paket["pipeline"].predict_proba([bersih])[0, 1])  # peluang hoaks
    hasil["proba_hoaks"] = proba
    hasil["label"] = paket["label"][int(proba >= paket["ambang"])]
    return hasil


def tampilkan(no: int, teks: str, hasil: dict, paket: dict, top: int) -> None:
    potongan = teks.strip().replace("\n", " ")
    potongan = potongan[:90] + ("..." if len(potongan) > 90 else "")
    print(f"\n[{no}] \"{potongan}\"")

    if hasil["n_kata"] == 0:
        print("    ⚠️  Teks kosong setelah dibersihkan (cuma angka/simbol, atau huruf non-Latin).")
        print("        Model nggak bisa menilai teks ini.")
        return

    p = hasil["proba_hoaks"]
    print(f"    Tebakan       : {hasil['label'].upper()}")
    print(f"    Peluang hoaks : {p:.1%}   (ambang {paket['ambang']:.0%})")
    print(f"    Jumlah kata   : {hasil['n_kata']} (setelah dibersihkan)")
    if 0.2 < p < 0.8:
        print("    Model ragu-ragu (peluang di tengah) -> jangan terlalu dipercaya.")

    ke_hoaks, ke_valid = kata_pendorong(paket, hasil["teks_bersih"], top)
    if ke_hoaks:
        print("    Dorong ke HOAKS:", ", ".join(f"{k} (+{s:.2f})" for k, s in ke_hoaks))
    if ke_valid:
        print("    Dorong ke VALID:", ", ".join(f"{k} ({s:.2f})" for k, s in ke_valid))


def main() -> None:
    # Biar emoji & huruf non-ASCII nggak bikin error di terminal Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Tebak hoaks/valid untuk teks berita (model final v1).")
    parser.add_argument("teks", nargs="*", help="satu atau lebih teks berita (pakai tanda kutip)")
    parser.add_argument("--file", type=Path, help="baca teks dari file .txt (seluruh isi file = 1 teks)")
    parser.add_argument("--top", type=int, default=5, help="jumlah kata pendorong yang ditampilkan (default 5)")
    args = parser.parse_args()

    daftar = list(args.teks)
    if args.file:
        daftar.append(args.file.read_text(encoding="utf-8"))
    if not daftar:
        parser.error('kasih minimal 1 teks, contoh: python src/predict.py "teks berita..."')

    paket = muat_model()
    print(f"Model: {MODEL_PATH.name} | dilatih {paket['tanggal']} | F1 test {paket['skor_test']['f1']:.3f}")
    for no, teks in enumerate(daftar, start=1):
        tampilkan(no, teks, prediksi(paket, teks), paket, args.top)

    print("\nCatatan: model ini menilai GAYA BAHASA (mirip unggahan medsos vs artikel berita), "
          "BUKAN kebenaran fakta.\nHoaks yang ditulis rapi ala berita bisa lolos. Cek ke sumber resmi / "
          "situs cek fakta untuk kepastian.")


if __name__ == "__main__":
    main()
