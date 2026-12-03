"""M9 (BONUS): Logistic Regression dari nol pakai NumPy, lalu dibandingkan dengan scikit-learn.

Isinya persis "mesin" di balik LogisticRegression (StatQuest: Logistic Regression + Gradient Descent):
  1. sigmoid       : ubah skor (angka bebas) jadi peluang 0..1
  2. loss (BCE)    : seberapa "salah" peluang yang ditebak, rata-rata semua dokumen
  3. gradien       : ke arah mana bobot harus digeser biar loss turun
  4. gradient descent : geser bobot sedikit demi sedikit, ulangi ribuan kali (epoch)
  + regularisasi L2 : "rem" biar bobot nggak kebesaran (ini peran C di scikit-learn)

Data: TRAIN untuk belajar, VAL untuk menilai. Test TIDAK disentuh (sudah dipakai sekali di M8).

Cara menjalankan (dari root project, venv aktif):
    python src/logreg_scratch.py                 # default: C=10, lr=40, 3000 epoch (~2 menit)
    python src/logreg_scratch.py --epoch 300     # coba lebih sedikit epoch, lihat bedanya
    python src/logreg_scratch.py --lr 80         # coba learning rate kebesaran, lihat loss-nya
    python src/logreg_scratch.py --catat         # catat hasil ke reports/results.md

Output:
    reports/figures/logreg_scratch.png        (kiri: loss per epoch, kanan: koefisien scratch vs sklearn)
    reports/m9/koefisien_scratch_vs_sklearn.csv
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evaluate import WARNA, atur_gaya
from preprocess import muat_split_bersih
from train import RANDOM_STATE, catat_ke_results, evaluasi

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "m9"
FIG_PATH = ROOT / "reports" / "figures" / "logreg_scratch.png"
WARNA_TRAIN, WARNA_VAL = "#2a78d6", "#eb6834"  # biru, oranye (palet yang sama dengan M5)


# =====================================================================
# 1. RUMUS-RUMUS DASAR
# =====================================================================
def sigmoid(z: np.ndarray) -> np.ndarray:
    """Ubah skor z (bisa -1000 sampai +1000) jadi peluang 0..1.

    sigmoid(z) = 1 / (1 + e^(-z))
      z besar positif -> mendekati 1 (yakin hoaks)
      z = 0           -> 0,5 (bingung)
      z besar negatif -> mendekati 0 (yakin valid)
    """
    # clip = potong z ke rentang -500..500. Tanpa ini, e^(1000) "meledak" jadi inf dan NumPy protes.
    # Hasilnya nggak berubah: sigmoid(500) dan sigmoid(1000) sama-sama 1,0 di komputer.
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def bce_dari_skor(z: np.ndarray, y: np.ndarray) -> float:
    """Binary cross-entropy (log loss), rata-rata semua dokumen.

    Rumus aslinya per dokumen:  -[ y*log(p) + (1-y)*log(1-p) ],  dengan p = sigmoid(z)
      - kalau y=1 (hoaks) dan p=0,99 -> loss kecil (0,01)  -> tebakan bagus
      - kalau y=1 (hoaks) dan p=0,01 -> loss besar (4,6)   -> yakin tapi salah, dihukum berat
    (Ini yang di StatQuest disebut "log(likelihood)", cuma tandanya dibalik biar jadi "loss" yang diturunkan.)

    Rumus di atas bisa disederhanakan jadi:  log(1 + e^z) - y*z
    Versi ini lebih aman: nggak ada log(0) yang bikin -inf. np.logaddexp(0, z) = log(e^0 + e^z) = log(1 + e^z),
    dihitung dengan cara yang nggak bisa "meledak".
    """
    return float(np.mean(np.logaddexp(0, z) - y * z))


def gradien(X, y, w, b, lam, z=None):
    """Turunan loss terhadap bobot w dan intercept b. Ini "arah menanjak"; kita jalan ke arah sebaliknya.

    Hasil turunan BCE + sigmoid ternyata sederhana sekali:
        error  = p - y                      (tebakan dikurangi jawaban, per dokumen)
        grad_w = X^T @ error / n  + lam * w (rata-rata "error x nilai fitur", plus tarikan rem L2)
        grad_b = rata-rata error

    Intuisinya: kalau dokumen hoaks (y=1) ditebak p=0,2 -> error = -0,8 (negatif).
    Kata-kata yang ADA di dokumen itu (nilai TF-IDF > 0) dapat gradien negatif,
    jadi setelah "w -= lr * grad", bobotnya NAIK -> lain kali dokumen mirip ditebak lebih hoaks.
    """
    if z is None:
        z = X @ w + b
    error = sigmoid(z) - y
    n = X.shape[0]
    grad_w = X.T @ error / n + lam * w   # X.T @ error: tiap kata dapat jumlah "error x TF-IDF-nya"
    grad_b = float(error.mean())         # intercept nggak direm (sama seperti scikit-learn)
    return grad_w, grad_b


def objektif(X, y, w, b, lam) -> float:
    """Yang BENERAN diturunkan oleh gradient descent: BCE + rem L2.

    Rem L2 = lam/2 * (jumlah kuadrat semua bobot). Bobot makin besar -> "denda" makin besar.
    """
    return bce_dari_skor(X @ w + b, y) + lam / 2 * float(w @ w)


def cek_gradien() -> None:
    """Pastikan rumus gradien di atas BENAR, dengan cara "brute force" di data kecil acak.

    Turunan = seberapa besar loss berubah kalau satu bobot digeser sedikit banget (eps).
    Kita geser tiap bobot +eps dan -eps, lihat perubahan loss-nya, lalu bandingkan dengan rumus.
    Kalau beda jauh, berarti rumus gradien kita salah (bug paling umum saat nulis ML dari nol).
    """
    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.normal(size=(30, 6))
    y = rng.integers(0, 2, size=30).astype(float)
    w, b, lam, eps = rng.normal(size=6), 0.3, 0.1, 1e-6

    grad_w, grad_b = gradien(X, y, w, b, lam)
    numerik = np.array([
        (objektif(X, y, w + eps * e, b, lam) - objektif(X, y, w - eps * e, b, lam)) / (2 * eps)
        for e in np.eye(6)  # np.eye(6) = 6 vektor "satuan": [1,0,0,..], [0,1,0,..], dst.
    ])
    numerik_b = (objektif(X, y, w, b + eps, lam) - objektif(X, y, w, b - eps, lam)) / (2 * eps)
    selisih = max(np.abs(grad_w - numerik).max(), abs(grad_b - numerik_b))
    assert selisih < 1e-6, f"Rumus gradien SALAH! selisih {selisih:.2e}"
    print(f"Cek gradien: rumus vs hitungan manual beda {selisih:.1e} -> rumus benar")


# =====================================================================
# 2. MODEL
# =====================================================================
class LogRegScratch:
    """Logistic Regression dari nol. Bentuknya dibuat mirip scikit-learn (fit / predict_proba / predict)
    supaya bisa dinilai pakai fungsi evaluasi() yang sama dari train.py."""

    def __init__(self, lr: float = 40.0, epoch: int = 3000, C: float | None = 10.0):
        self.lr = lr          # learning rate: seberapa besar langkah tiap kali bobot digeser
        self.epoch = epoch    # berapa kali seluruh data train dipakai untuk menggeser bobot
        self.C = C            # sama artinya dengan C di scikit-learn: kecil = rem kuat, None = tanpa rem

    def fit(self, X, y, X_val=None, y_val=None):
        n, d = X.shape  # n dokumen, d kata (kolom TF-IDF)
        y = np.asarray(y, dtype=float)

        # Menyamakan "rem" dengan scikit-learn. sklearn meminimalkan:
        #     C * (JUMLAH log loss)  +  1/2 * |w|^2
        # Kalau dibagi (C * n) -> RATA-RATA log loss + 1/(2*C*n) * |w|^2.
        # Jadi kekuatan rem kita: lam = 1 / (C * n). Titik terendahnya sama persis dengan sklearn.
        self.lam = 0.0 if self.C is None else 1.0 / (self.C * n)

        # Mulai dari nol: semua kata belum punya pendapat, semua dokumen ditebak peluang 0,5
        self.w = np.zeros(d)
        self.b = 0.0
        self.riwayat = {"epoch": [], "loss_train": [], "loss_val": []}

        for ep in range(1, self.epoch + 1):
            # (1) Tebak: skor tiap dokumen = jumlah (TF-IDF kata x bobot kata) + intercept.
            #     X itu matriks sparse dari scikit-learn; "@" (perkalian matriks) langsung jalan.
            z = X @ self.w + self.b

            # (2) Catat loss SEBELUM bobot digeser (buat grafik). Val cuma dinilai, nggak ikut belajar.
            self.riwayat["epoch"].append(ep)
            self.riwayat["loss_train"].append(bce_dari_skor(z, y))
            if X_val is not None:
                self.riwayat["loss_val"].append(bce_dari_skor(X_val @ self.w + self.b, np.asarray(y_val)))

            # (3) Hitung arah menanjak (gradien), lalu (4) melangkah ke arah SEBALIKNYA.
            grad_w, grad_b = gradien(X, y, self.w, self.b, self.lam, z=z)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b

            if ep == 1 or ep % 500 == 0:
                teks_val = f" | loss val {self.riwayat['loss_val'][-1]:.4f}" if X_val is not None else ""
                print(f"  epoch {ep:5d} | loss train {self.riwayat['loss_train'][-1]:.4f}{teks_val}")
        return self

    def predict_proba(self, X) -> np.ndarray:
        """2 kolom seperti scikit-learn: [peluang valid, peluang hoaks]."""
        p = sigmoid(X @ self.w + self.b)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)  # ambang 0,5, sama dengan sklearn


# =====================================================================
# 3. GAMBAR
# =====================================================================
def plot_hasil(riwayat: dict, loss_sklearn: dict, koef: pd.DataFrame, korelasi: float, path: Path) -> None:
    """Kiri: loss per epoch. Kanan: bobot tiap kata, scratch (y) vs scikit-learn (x)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # --- Kiri: loss per epoch ---
    ax1.plot(riwayat["epoch"], riwayat["loss_train"], color=WARNA_TRAIN, lw=2, label="scratch: train")
    ax1.plot(riwayat["epoch"], riwayat["loss_val"], color=WARNA_VAL, lw=2, label="scratch: val")
    # Garis putus-putus = loss yang dicapai scikit-learn. Kurva kita harusnya "mendarat" di dekat sini.
    ax1.axhline(loss_sklearn["train"], color=WARNA_TRAIN, ls="--", lw=1, label="sklearn: train")
    ax1.axhline(loss_sklearn["val"], color=WARNA_VAL, ls="--", lw=1, label="sklearn: val")
    ax1.set_yscale("log")  # skala log: penurunan dari 0,69 ke 0,02 tetap kelihatan detailnya
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("log loss (BCE), skala log")
    ax1.set_title("Loss per epoch (gradient descent)", loc="left")
    ax1.legend(frameon=False, fontsize=9)

    # --- Kanan: koefisien scratch vs sklearn ---
    ax2.scatter(koef["bobot_sklearn"], koef["bobot_scratch"], s=6, alpha=0.35, color=WARNA_TRAIN, linewidths=0)
    batas = np.abs(koef[["bobot_sklearn", "bobot_scratch"]].to_numpy()).max() * 1.05
    # Garis diagonal y = x: kalau dua model sama persis, semua titik numpuk di garis ini
    ax2.plot([-batas, batas], [-batas, batas], ls="--", lw=1, color=WARNA["redup"], label="sama persis (y = x)")
    ax2.set_xlim(-batas, batas)
    ax2.set_ylim(-batas, batas)
    ax2.set_xlabel("bobot scikit-learn")
    ax2.set_ylabel("bobot scratch (NumPy)")
    ax2.set_title(f"Bobot 5.000 kata: korelasi {korelasi:.3f}", loc="left")
    ax2.legend(frameon=False, fontsize=9, loc="upper left")

    for ax in (ax1, ax2):
        ax.grid(color=WARNA["grid"], lw=0.8)
        ax.set_axisbelow(True)
        for sisi in ("top", "right"):
            ax.spines[sisi].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Tersimpan: {path.relative_to(ROOT)}")


# =====================================================================
# 4. MAIN
# =====================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Logistic Regression dari nol (M9).")
    parser.add_argument("--lr", type=float, default=40.0, help="learning rate (default 40)")
    parser.add_argument("--epoch", type=int, default=3000, help="jumlah epoch (default 3000)")
    parser.add_argument("--C", type=float, default=10.0, help="kekuatan regularisasi, sama dengan model final (10)")
    parser.add_argument("--catat", action="store_true", help="catat hasil ke reports/results.md")
    args = parser.parse_args()
    atur_gaya()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cek_gradien()

    # -----------------------------------------------------------------
    # A. Fitur: TF-IDF, dibatasi 5.000 kata biar ringan (setting lain sama dengan model final)
    # -----------------------------------------------------------------
    train = muat_split_bersih("train")
    val = muat_split_bersih("val")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=5000)
    X_train = vec.fit_transform(train["teks_bersih"])  # fit HANYA di train (aturan anti-bocor)
    X_val = vec.transform(val["teks_bersih"])
    y_train, y_val = train["label"].to_numpy(), val["label"].to_numpy()
    print(f"Fitur: {X_train.shape[0]} dok train x {X_train.shape[1]} kata | val {X_val.shape[0]} dok")

    # -----------------------------------------------------------------
    # B. Latih versi scratch
    # -----------------------------------------------------------------
    print(f"\nGradient descent: lr={args.lr}, epoch={args.epoch}, C={args.C}")
    t0 = time.perf_counter()
    scratch = LogRegScratch(lr=args.lr, epoch=args.epoch, C=args.C).fit(X_train, y_train, X_val, y_val)
    print(f"Selesai dalam {time.perf_counter() - t0:.0f} detik")

    # -----------------------------------------------------------------
    # C. Latih scikit-learn dengan fitur & C yang SAMA (pembanding yang adil)
    # -----------------------------------------------------------------
    t0 = time.perf_counter()
    sk = LogisticRegression(C=args.C, max_iter=5000, random_state=RANDOM_STATE).fit(X_train, y_train)
    print(f"scikit-learn (lbfgs) selesai dalam {time.perf_counter() - t0:.1f} detik, {sk.n_iter_[0]} iterasi")

    # -----------------------------------------------------------------
    # D. Bandingkan: metrik, tebakan, loss, koefisien
    # -----------------------------------------------------------------
    skor = {"Scratch (NumPy)": evaluasi(scratch, X_val, y_val),
            "scikit-learn": evaluasi(sk, X_val, y_val)}
    print("\n=== Metrik di VAL (fitur sama: TF-IDF 5.000 kata) ===")
    print(pd.DataFrame(skor).T.round(4).to_string())

    sama = (scratch.predict(X_val) == sk.predict(X_val)).mean()
    beda_proba = np.abs(scratch.predict_proba(X_val)[:, 1] - sk.predict_proba(X_val)[:, 1])
    print(f"\nTebakan yang sama persis: {sama:.2%} dokumen val")
    print(f"Selisih peluang hoaks: rata-rata {beda_proba.mean():.4f}, terbesar {beda_proba.max():.4f}")

    # Siapa yang paling dekat ke "dasar lembah" (titik loss terendah)?
    # sklearn default berhenti begitu perbaikannya < tol=1e-4 (cukup bagus, belum tentu paling bawah).
    # "sklearn ketat" (tol=1e-8) dipakai sebagai patokan dasar lembah yang sebenarnya.
    lam = scratch.lam
    sk_ketat = LogisticRegression(C=args.C, max_iter=10000, tol=1e-8, random_state=RANDOM_STATE).fit(X_train, y_train)
    print("\nObjektif (BCE + rem L2) di train, makin kecil makin dekat ke dasar lembah:")
    for nama, w, b in [("scratch (gradient descent)", scratch.w, scratch.b),
                       (f"sklearn default ({sk.n_iter_[0]} iterasi)", sk.coef_[0], sk.intercept_[0]),
                       (f"sklearn ketat tol=1e-8 ({sk_ketat.n_iter_[0]} iterasi)", sk_ketat.coef_[0], sk_ketat.intercept_[0])]:
        print(f"  {nama:38s} {objektif(X_train, y_train, w, b, lam):.5f}")

    koef = pd.DataFrame({
        "kata": vec.get_feature_names_out(),
        "bobot_scratch": scratch.w,
        "bobot_sklearn": sk.coef_[0],
    })
    korelasi = float(np.corrcoef(koef["bobot_scratch"], koef["bobot_sklearn"])[0, 1])
    koef["selisih"] = koef["bobot_scratch"] - koef["bobot_sklearn"]
    koef.sort_values("bobot_sklearn", ascending=False).to_csv(
        OUT_DIR / "koefisien_scratch_vs_sklearn.csv", index=False, encoding="utf-8-sig")
    print(f"Intercept: scratch {scratch.b:.3f} vs sklearn {sk.intercept_[0]:.3f}")
    print(f"Korelasi bobot 5.000 kata: {korelasi:.4f} | |bobot| total: scratch "
          f"{np.linalg.norm(scratch.w):.1f} vs sklearn {np.linalg.norm(sk.coef_[0]):.1f}")

    # Apakah "kata favorit" kedua model sama? Hitung irisan top 20 di tiap arah.
    for arah, terbesar in [("hoaks (+)", True), ("valid (-)", False)]:
        def top(kolom):
            urut = koef.nlargest(20, kolom) if terbesar else koef.nsmallest(20, kolom)
            return list(urut["kata"])
        top_sc, top_sk = top("bobot_scratch"), top("bobot_sklearn")
        print(f"Top 20 {arah}: {len(set(top_sc) & set(top_sk))}/20 kata sama. "
              f"Top 5 scratch: {', '.join(top_sc[:5])} | sklearn: {', '.join(top_sk[:5])}")

    loss_sklearn = {
        "train": bce_dari_skor(sk.decision_function(X_train), y_train),
        "val": bce_dari_skor(sk.decision_function(X_val), y_val),
    }
    plot_hasil(scratch.riwayat, loss_sklearn, koef, korelasi, FIG_PATH)

    if args.catat:
        param = f"TF-IDF ngram (1,2), min_df=5, max_features=5000; C={args.C}"
        catat_ke_results([
            {"model": "LogReg scratch (NumPy)", "parameter": f"{param}; lr={args.lr}; epoch={args.epoch}",
             **skor["Scratch (NumPy)"], "catatan": f"M9 gradient descent, korelasi bobot vs sklearn {korelasi:.3f}"},
            {"model": "LogReg scikit-learn", "parameter": f"{param}; lbfgs",
             **skor["scikit-learn"], "catatan": "M9 pembanding scratch (fitur sama)"},
        ])


if __name__ == "__main__":
    main()
