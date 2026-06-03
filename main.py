"""
=============================================================================
PROJECT AKHIR PENGOLAHAN CITRA DIGITAL
Judul  : Perbandingan Metode Laplacian of Gaussian (LoG) Standar dan
         Improved LoG untuk Deteksi Tepi pada Citra Retakan Permukaan Jalan
Kelompok 4:
  - Restu Mahardika          (25051204314)
  - Anton Dwi Atmoko         (25051204376)
  - Faqih Rafasha Argandhi   (25051204263)
  - Felicia Andara Labdagati (25051204308)
Dosen  : Martini Dwi Endah Susanti, S.Kom., M.Kom.
Prodi  : S1 Teknik Informatika – Universitas Negeri Surabaya (UNESA)
Tahun  : 2026
=============================================================================

Referensi Artikel:
  Fang, H., & He, N. (2023). Detection Method of Cracks in Expressway Asphalt
  Pavement Based on Digital Image Processing Technology. Applied Sciences
  (MDPI), 13(22), 12270. https://doi.org/10.3390/app132212270

Deskripsi Program:
  Program ini membandingkan dua metode deteksi tepi:
  1. LoG Standar  – Gaussian smoothing + Laplacian + zero-crossing
  2. Improved LoG – NSCT-like enhancement + multi-directional LoG kernels +
                    adaptive zero-crossing (berdasarkan metode artikel di atas)

  Struktur folder yang diharapkan:
    PCD UAS KELOMPOK/
    ├── Dataset/
    │   ├── Normal/   (20 citra permukaan jalan tanpa retakan)
    │   └── Retak/    (50 citra permukaan jalan dengan retakan)
    └── main.py       ← file ini

  Output (folder 'output/' dibuat otomatis):
    output/
    ├── standard_log/    – hasil deteksi LoG Standar per citra
    ├── improved_log/    – hasil deteksi Improved LoG per citra
    ├── comparison/      – side-by-side comparison (original | standard | improved)
    ├── metrics_log.csv  – tabel metrik lengkap per citra
    └── hasil_evaluasi.png – grafik ringkasan F1, Precision, Recall

Cara menjalankan:
  Pastikan library berikut sudah terinstal:
    pip install opencv-python numpy matplotlib scikit-image scikit-learn tqdm

  Kemudian jalankan:
    python main.py
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. IMPORT LIBRARY
# ─────────────────────────────────────────────────────────────────────────────
import os
import sys
import warnings
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (aman untuk semua OS)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from skimage.filters import gaussian, laplace
from skimage.morphology import remove_small_objects, binary_closing, disk
from skimage.util import img_as_float, img_as_ubyte
from skimage.metrics import structural_similarity as ssim

from sklearn.metrics import (precision_score, recall_score,
                              f1_score, confusion_matrix)
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 1. KONFIGURASI GLOBAL
# ─────────────────────────────────────────────────────────────────────────────

# Direktori dataset (relatif terhadap lokasi main.py)
BASE_DIR      = Path(__file__).parent
DATASET_DIR   = BASE_DIR / "Dataset"
RETAK_DIR     = DATASET_DIR / "Retak"
NORMAL_DIR    = DATASET_DIR / "Normal"
OUTPUT_DIR    = BASE_DIR / "output"

# Subdirektori output
OUT_STANDARD  = OUTPUT_DIR / "standard_log"
OUT_IMPROVED  = OUTPUT_DIR / "improved_log"
OUT_COMPARE   = OUTPUT_DIR / "comparison"

# Format gambar yang didukung
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# ─── Parameter LoG Standar ───────────────────────────────────────────────────
STD_SIGMA          = 2.0    # standar deviasi Gaussian
STD_LOG_KSIZE      = 9      # ukuran kernel LoG (harus ganjil)
STD_ZC_THRESHOLD   = 0.01   # threshold zero-crossing

# ─── Parameter Improved LoG (artikel referensi) ──────────────────────────────
IMP_SIGMA          = 1.5    # sigma lebih kecil → detail lebih tajam
IMP_LOG_KSIZE      = 9      # ukuran kernel multi-arah
IMP_ZC_THRESHOLD   = 0.005  # threshold adaptif lebih sensitif
IMP_ENHANCE_SIGMA  = 0.8    # sigma untuk unsharp masking (simulasi NSCT)
IMP_ENHANCE_WEIGHT = 1.5    # bobot unsharp masking
IMP_MIN_CRACK_AREA = 20     # piksel minimum agar dianggap retakan (noise filter)

# ─── Parameter evaluasi ──────────────────────────────────────────────────────
EVAL_DILATION_RADIUS = 2    # toleransi (piksel) saat menghitung metrik tepi

# ─────────────────────────────────────────────────────────────────────────────
# 2. UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def load_image(path: Path) -> np.ndarray:
    """Muat gambar dan konversi ke grayscale float32 [0,1]."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"[ERROR] Gambar tidak ditemukan: {path}")
    return img_as_float(img)


def collect_images(directory: Path) -> list:
    """Kumpulkan semua path gambar dalam direktori (tidak rekursif)."""
    if not directory.exists():
        print(f"[PERINGATAN] Folder tidak ditemukan: {directory}")
        return []
    return sorted([
        p for p in directory.iterdir()
        if p.suffix.lower() in IMG_EXTENSIONS
    ])


def make_output_dirs():
    """Buat folder output jika belum ada."""
    for d in [OUTPUT_DIR, OUT_STANDARD, OUT_IMPROVED, OUT_COMPARE]:
        d.mkdir(parents=True, exist_ok=True)


def save_edge_image(edge_map: np.ndarray, out_path: Path):
    """Simpan edge map (boolean/float) sebagai PNG 8-bit."""
    arr = (edge_map.astype(np.float32) * 255).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(out_path), arr)


def dilate_edges(edge_map: np.ndarray, radius: int = 2) -> np.ndarray:
    """Dilatasi edge map untuk toleransi evaluasi (±radius piksel)."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv2.dilate(edge_map.astype(np.uint8), kernel) > 0


# ─────────────────────────────────────────────────────────────────────────────
# 3. PSEUDO-GROUND TRUTH (untuk citra tanpa anotasi manual)
# ─────────────────────────────────────────────────────────────────────────────

def generate_pseudo_gt(gray: np.ndarray, label: str) -> np.ndarray:
    """
    Buat pseudo ground-truth menggunakan Canny yang dikombinasikan dengan
    informasi intensitas, lalu difilter berdasarkan label (Retak / Normal).

    Untuk citra 'Retak'  → ambang Canny lebih rendah (tangkap lebih banyak tepi).
    Untuk citra 'Normal' → ground truth berisi sedikit / tanpa tepi utama.
    """
    img8 = img_as_ubyte(np.clip(gray, 0, 1))

    if label == "Retak":
        # Canny dengan ambang rendah untuk mendeteksi semua retakan
        low  = max(10, int(img8.mean() * 0.3))
        high = max(30, int(img8.mean() * 0.8))
        edges = cv2.Canny(img8, low, high)
        # Hapus tepi sangat kecil (kemungkinan noise)
        edges_bool = remove_small_objects(edges.astype(bool),
                                          min_size=IMP_MIN_CRACK_AREA)
    else:
        # Untuk gambar Normal, ground truth hampir kosong
        low  = max(60, int(img8.mean() * 0.8))
        high = max(120, int(img8.mean() * 1.5))
        edges = cv2.Canny(img8, low, high)
        edges_bool = remove_small_objects(edges.astype(bool), min_size=50)

    return edges_bool.astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# 4. METODE 1 – LoG STANDAR
# ─────────────────────────────────────────────────────────────────────────────

def build_log_kernel(ksize: int, sigma: float) -> np.ndarray:
    """
    Bangun kernel LoG (Laplacian of Gaussian) secara manual:
        LoG(x,y) = -[1 - (x²+y²)/(2σ²)] * exp(-(x²+y²)/(2σ²)) / (π σ⁴)
    Kernel dinormalisasi agar jumlah absolut = 1.
    """
    half  = ksize // 2
    y, x  = np.mgrid[-half:half+1, -half:half+1].astype(np.float64)
    r2    = x**2 + y**2
    sigma2 = sigma**2
    kernel = -(1 - r2 / (2 * sigma2)) * np.exp(-r2 / (2 * sigma2))
    kernel -= kernel.mean()            # agar jumlah = 0
    norm   = np.abs(kernel).sum()
    if norm > 0:
        kernel /= norm
    return kernel


def zero_crossing(log_response: np.ndarray,
                  threshold: float = 0.01) -> np.ndarray:
    """
    Deteksi zero-crossing pada respons LoG.
    Sebuah piksel dianggap tepi jika sign-nya berbeda dengan minimal satu
    tetangga (4-connectivity) DAN magnitude absolutnya melebihi threshold.
    """
    rows, cols = log_response.shape
    zc = np.zeros((rows, cols), dtype=bool)

    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted    = np.roll(np.roll(log_response, dr, axis=0), dc, axis=1)
        sign_diff  = (log_response * shifted) < 0          # tanda berbeda
        mag_check  = np.abs(log_response) > threshold
        zc        |= (sign_diff & mag_check)

    # Hapus batas padding yang timbul dari np.roll
    zc[:1, :] = zc[-1:, :] = zc[:, :1] = zc[:, -1:] = False
    return zc


def standard_log(gray: np.ndarray) -> np.ndarray:
    """
    Pipeline LoG Standar:
      1. Gaussian smoothing
      2. Konvolusi dengan kernel LoG
      3. Zero-crossing detection
    Mengembalikan edge map boolean.
    """
    # 1. Gaussian smoothing
    smoothed = gaussian(gray, sigma=STD_SIGMA)

    # 2. Konvolusi dengan kernel LoG kustom
    kernel  = build_log_kernel(STD_LOG_KSIZE, STD_SIGMA)
    log_resp = cv2.filter2D(smoothed.astype(np.float32), -1,
                            kernel.astype(np.float32))

    # 3. Zero-crossing
    edges = zero_crossing(log_resp.astype(np.float64), STD_ZC_THRESHOLD)
    return edges


# ─────────────────────────────────────────────────────────────────────────────
# 5. METODE 2 – IMPROVED LoG
# ─────────────────────────────────────────────────────────────────────────────

def nsct_like_enhancement(gray: np.ndarray,
                           sigma: float = IMP_ENHANCE_SIGMA,
                           weight: float = IMP_ENHANCE_WEIGHT) -> np.ndarray:
    """
    Simulasi tahap image enhancement dari NSCT (Non-Subsampled Contourlet
    Transform) menggunakan Unsharp Masking berbasis Gaussian.

    NSCT asli bekerja pada domain multi-skala multi-arah; versi yang
    disederhanakan ini:
      enhanced = original + weight × (original – Gaussian_blur)
    sehingga menguatkan komponen high-frequency (tepi, detail retakan).
    """
    blurred  = gaussian(gray, sigma=sigma)
    enhanced = gray + weight * (gray - blurred)
    return np.clip(enhanced, 0, 1)


def build_log_kernel_1d(ksize: int, sigma: float) -> np.ndarray:
    """LoG 1-D (dipakai untuk template horizontal/vertikal)."""
    half  = ksize // 2
    x     = np.arange(-half, half + 1, dtype=np.float64)
    sigma2 = sigma**2
    kernel = -(1 - x**2 / sigma2) * np.exp(-x**2 / (2 * sigma2))
    kernel -= kernel.mean()
    norm   = np.abs(kernel).sum()
    return kernel / norm if norm > 0 else kernel


def build_multidirectional_log_kernels(ksize: int,
                                        sigma: float) -> list:
    """
    Buat 4 template LoG multi-arah sesuai artikel referensi:
      0°   = horizontal
      90°  = vertikal
      45°  = diagonal ↗
      135° = diagonal ↘
    Setiap kernel dirotasi dari kernel isotropik menggunakan cv2.warpAffine.
    """
    base_kernel = build_log_kernel(ksize, sigma)  # isotropik 2-D
    center      = (ksize // 2, ksize // 2)
    kernels     = []

    for angle in [0, 90, 45, 135]:
        M   = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(base_kernel.astype(np.float32), M,
                              (ksize, ksize),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)
        # Normalisasi ulang setelah rotasi
        rot -= rot.mean()
        norm = np.abs(rot).sum()
        kernels.append(rot / norm if norm > 0 else rot)

    return kernels


def improved_zero_crossing(log_response: np.ndarray,
                            threshold: float = IMP_ZC_THRESHOLD) -> np.ndarray:
    """
    Zero-crossing yang dioptimalkan (8-connectivity + threshold adaptif).
    Menggunakan mean absolut respons sebagai threshold dasar jika threshold
    yang diberikan lebih kecil.
    """
    adaptive_thr = max(threshold, np.abs(log_response).mean() * 0.1)

    rows, cols = log_response.shape
    zc = np.zeros((rows, cols), dtype=bool)

    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            shifted   = np.roll(np.roll(log_response, dr, axis=0), dc, axis=1)
            sign_diff = (log_response * shifted) < 0
            mag_check = np.abs(log_response) > adaptive_thr
            zc       |= (sign_diff & mag_check)

    zc[:2, :] = zc[-2:, :] = zc[:, :2] = zc[:, -2:] = False
    return zc


def count_zero_crossings(edge_map: np.ndarray) -> int:
    """Hitung jumlah piksel zero-crossing (digunakan untuk filtering non-crack)."""
    return int(edge_map.sum())


def improved_log(gray: np.ndarray) -> np.ndarray:
    """
    Pipeline Improved LoG (berdasarkan artikel referensi Fang & He, 2023):

      Tahap 1 – Image Enhancement
        Simulasi NSCT via unsharp masking untuk menguatkan detail retakan.

      Tahap 2 – Multi-directional LoG
        Terapkan 4 kernel LoG (0°, 90°, 45°, 135°) secara terpisah.
        Kombinasikan respons dengan operasi maksimum absolut.

      Tahap 3 – Zero-crossing detection
        Deteksi zero-crossing adaptif (8-connectivity).

      Tahap 4 – Post-processing
        Hapus noise kecil (remove_small_objects) dan perkuat tepi dengan
        morphological closing agar retakan tersambung.

    Mengembalikan edge map boolean.
    """
    # ── Tahap 1: Image Enhancement (simulasi NSCT) ───────────────────────────
    enhanced = nsct_like_enhancement(gray)

    # ── Tahap 2: Multi-directional LoG ───────────────────────────────────────
    kernels = build_multidirectional_log_kernels(IMP_LOG_KSIZE, IMP_SIGMA)

    # Kombinasikan respons semua arah (maksimum absolut)
    combined_response = np.zeros_like(enhanced, dtype=np.float32)
    for kern in kernels:
        resp = cv2.filter2D(enhanced.astype(np.float32), -1, kern)
        combined_response = np.where(
            np.abs(resp) > np.abs(combined_response),
            resp,
            combined_response
        )

    # ── Tahap 3: Zero-crossing adaptif ───────────────────────────────────────
    edges = improved_zero_crossing(
        combined_response.astype(np.float64), IMP_ZC_THRESHOLD
    )

    # ── Tahap 4: Post-processing ──────────────────────────────────────────────
    # Hapus objek kecil (noise)
    edges = remove_small_objects(edges, min_size=IMP_MIN_CRACK_AREA)

    # Morphological closing untuk menyambungkan tepi retakan yang putus
    selem  = disk(1)
    edges  = binary_closing(edges, selem)

    return edges.astype(bool)


# ─────────────────────────────────────────────────────────────────────────────
# 6. EVALUASI METRIK
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(pred: np.ndarray,
                    gt: np.ndarray,
                    tolerance_radius: int = EVAL_DILATION_RADIUS
                    ) -> dict:
    """
    Hitung Precision, Recall, F1-Score antara prediksi (edge map) dan
    pseudo ground-truth.

    Toleransi ±tolerance_radius piksel diterapkan pada ground-truth untuk
    mengakomodasi ketidaktepatan posisi tepi (umum dalam evaluasi edge detector).
    """
    gt_dilated = dilate_edges(gt, tolerance_radius)

    pred_flat = pred.flatten().astype(int)
    gt_flat   = gt_dilated.flatten().astype(int)

    # Hindari ZeroDivisionError
    if pred_flat.sum() == 0 and gt_flat.sum() == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                "true_positive": 0, "false_positive": 0, "false_negative": 0,
                "edge_pixel_count": 0}

    precision = precision_score(gt_flat, pred_flat, zero_division=0)
    recall    = recall_score(gt_flat, pred_flat, zero_division=0)
    f1        = f1_score(gt_flat, pred_flat, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(gt_flat, pred_flat,
                                       labels=[0, 1]).ravel()

    return {
        "precision":        float(precision),
        "recall":           float(recall),
        "f1":               float(f1),
        "true_positive":    int(tp),
        "false_positive":   int(fp),
        "false_negative":   int(fn),
        "edge_pixel_count": int(pred.sum())
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. VISUALISASI
# ─────────────────────────────────────────────────────────────────────────────

def save_comparison(gray: np.ndarray,
                    std_edge: np.ndarray,
                    imp_edge: np.ndarray,
                    out_path: Path,
                    title: str = ""):
    """Simpan gambar perbandingan: Original | LoG Standar | Improved LoG."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#1a1a2e")

    panels = [
        (gray,      "Original (Grayscale)", "gray"),
        (std_edge,  "LoG Standar",          "gray"),
        (imp_edge,  "Improved LoG",         "gray"),
    ]

    for ax, (img, label, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(label, color="white", fontsize=12, fontweight="bold",
                     pad=8)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor("#e94560")
            spine.set_linewidth(1.5)

    fig.suptitle(title, color="#e94560", fontsize=11, y=1.02,
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=110, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_summary(records: list, out_path: Path):
    """
    Buat grafik ringkasan:
      - Bar chart rata-rata Precision / Recall / F1 per kelompok (Retak vs Normal)
      - Grafik distribusi F1-score seluruh citra (histogram)
      - Tabel ringkasan angka
    """
    retak_std  = [r for r in records if r["label"] == "Retak"]
    retak_imp  = [r for r in records if r["label"] == "Retak"]
    normal_std = [r for r in records if r["label"] == "Normal"]
    normal_imp = [r for r in records if r["label"] == "Normal"]

    def avg(lst, key):
        vals = [r[key] for r in lst]
        return float(np.mean(vals)) if vals else 0.0

    groups = ["Retak\n(LoG Std)", "Retak\n(Improved)", "Normal\n(LoG Std)", "Normal\n(Improved)"]
    prec   = [avg(retak_std,  "std_precision"),  avg(retak_imp,  "imp_precision"),
              avg(normal_std, "std_precision"),  avg(normal_imp, "imp_precision")]
    rec    = [avg(retak_std,  "std_recall"),     avg(retak_imp,  "imp_recall"),
              avg(normal_std, "std_recall"),     avg(normal_imp, "imp_recall")]
    f1s    = [avg(retak_std,  "std_f1"),         avg(retak_imp,  "imp_f1"),
              avg(normal_std, "std_f1"),         avg(normal_imp, "imp_f1")]

    # ── Semua F1 per citra untuk histogram ───────────────────────────────────
    all_std_f1 = [r["std_f1"] for r in records]
    all_imp_f1 = [r["imp_f1"] for r in records]

    # ── Layout ───────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 12), facecolor="#0f0f23")
    gs  = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, :2])   # bar chart rata-rata
    ax2 = fig.add_subplot(gs[0, 2])    # histogram F1
    ax3 = fig.add_subplot(gs[1, :])    # tabel ringkasan

    colors = {"precision": "#e94560", "recall": "#0f3460", "f1": "#16213e"}

    # ── 7.2.1 Bar chart ───────────────────────────────────────────────────────
    x    = np.arange(len(groups))
    w    = 0.25
    ax1.bar(x - w,   prec, w, label="Precision", color="#e94560", alpha=0.85)
    ax1.bar(x,       rec,  w, label="Recall",    color="#57c4e5", alpha=0.85)
    ax1.bar(x + w,   f1s,  w, label="F1-Score",  color="#a8e6cf", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, color="white", fontsize=9)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Nilai Metrik", color="white")
    ax1.set_title("Rata-rata Precision / Recall / F1 per Kelompok",
                  color="white", fontweight="bold")
    ax1.legend(facecolor="#1a1a2e", labelcolor="white", framealpha=0.8)
    ax1.set_facecolor("#1a1a2e")
    ax1.tick_params(colors="white")
    ax1.spines["bottom"].set_color("#555")
    ax1.spines["left"].set_color("#555")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    # nilai di atas bar
    for bars in [ax1.patches[i:i+len(groups)] for i in range(0, 3*len(groups), len(groups))]:
        for bar in bars:
            h = bar.get_height()
            if h > 0.01:
                ax1.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                         f"{h:.2f}", ha="center", va="bottom",
                         color="white", fontsize=7)

    # ── 7.2.2 Histogram F1 ────────────────────────────────────────────────────
    bins = np.linspace(0, 1, 21)
    ax2.hist(all_std_f1, bins=bins, alpha=0.75, color="#e94560",
             label="LoG Standar", edgecolor="white", linewidth=0.4)
    ax2.hist(all_imp_f1, bins=bins, alpha=0.75, color="#a8e6cf",
             label="Improved LoG", edgecolor="white", linewidth=0.4)
    ax2.set_title("Distribusi F1-Score", color="white", fontweight="bold")
    ax2.set_xlabel("F1-Score", color="white")
    ax2.set_ylabel("Jumlah Citra", color="white")
    ax2.legend(facecolor="#1a1a2e", labelcolor="white")
    ax2.set_facecolor("#1a1a2e")
    ax2.tick_params(colors="white")
    ax2.spines["bottom"].set_color("#555")
    ax2.spines["left"].set_color("#555")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ── 7.2.3 Tabel ringkasan ─────────────────────────────────────────────────
    ax3.axis("off")
    ax3.set_facecolor("#1a1a2e")

    n_retak  = len([r for r in records if r["label"] == "Retak"])
    n_normal = len([r for r in records if r["label"] == "Normal"])
    n_total  = len(records)

    def fmt(v):
        return f"{v:.4f}"

    table_data = [
        ["Kelompok",        "Metode",       "Avg Precision", "Avg Recall", "Avg F1-Score",  "N Citra"],
        ["Retak",           "LoG Standar",  fmt(avg(retak_std,  "std_precision")),
                                            fmt(avg(retak_std,  "std_recall")),
                                            fmt(avg(retak_std,  "std_f1")),          str(n_retak)],
        ["Retak",           "Improved LoG", fmt(avg(retak_imp,  "imp_precision")),
                                            fmt(avg(retak_imp,  "imp_recall")),
                                            fmt(avg(retak_imp,  "imp_f1")),          str(n_retak)],
        ["Normal",          "LoG Standar",  fmt(avg(normal_std, "std_precision")),
                                            fmt(avg(normal_std, "std_recall")),
                                            fmt(avg(normal_std, "std_f1")),          str(n_normal)],
        ["Normal",          "Improved LoG", fmt(avg(normal_imp, "imp_precision")),
                                            fmt(avg(normal_imp, "imp_recall")),
                                            fmt(avg(normal_imp, "imp_f1")),          str(n_normal)],
        ["KESELURUHAN",     "LoG Standar",  fmt(avg(records, "std_precision")),
                                            fmt(avg(records, "std_recall")),
                                            fmt(avg(records, "std_f1")),             str(n_total)],
        ["KESELURUHAN",     "Improved LoG", fmt(avg(records, "imp_precision")),
                                            fmt(avg(records, "imp_recall")),
                                            fmt(avg(records, "imp_f1")),             str(n_total)],
    ]

    tbl = ax3.table(cellText=table_data[1:], colLabels=table_data[0],
                    loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)

    # Warna header
    for j in range(len(table_data[0])):
        tbl[(0, j)].set_facecolor("#e94560")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    # Warna baris alternating
    for i in range(1, len(table_data)):
        bg = "#1a1a2e" if i % 2 == 0 else "#16213e"
        for j in range(len(table_data[0])):
            tbl[(i, j)].set_facecolor(bg)
            tbl[(i, j)].set_text_props(color="white")

    ax3.set_title("Tabel Ringkasan Evaluasi", color="white",
                  fontweight="bold", fontsize=12, pad=12)

    fig.suptitle(
        "Perbandingan LoG Standar vs Improved LoG\n"
        "Deteksi Tepi Retakan Permukaan Jalan – Kelompok 4 PCD UNESA 2026",
        color="#e94560", fontsize=13, fontweight="bold", y=0.98
    )

    plt.savefig(str(out_path), dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[INFO] Grafik evaluasi disimpan: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. PIPELINE UTAMA
# ─────────────────────────────────────────────────────────────────────────────

def process_single_image(img_path: Path,
                          label: str) -> dict:
    """
    Proses satu gambar:
      1. Load & preprocessing
      2. Jalankan LoG Standar → simpan output → hitung metrik
      3. Jalankan Improved LoG → simpan output → hitung metrik
      4. Simpan comparison image
      5. Return record (dict) untuk logging
    """
    stem = img_path.stem

    # ── Load ──────────────────────────────────────────────────────────────────
    gray = load_image(img_path)

    # ── Pseudo ground-truth ───────────────────────────────────────────────────
    gt = generate_pseudo_gt(gray, label)

    # ── LoG Standar ───────────────────────────────────────────────────────────
    t0       = time.perf_counter()
    std_edge = standard_log(gray)
    t_std    = time.perf_counter() - t0

    save_edge_image(std_edge, OUT_STANDARD / f"{stem}_standard.png")
    std_m = compute_metrics(std_edge.astype(np.uint8), gt)

    # ── Improved LoG ──────────────────────────────────────────────────────────
    t0       = time.perf_counter()
    imp_edge = improved_log(gray)
    t_imp    = time.perf_counter() - t0

    save_edge_image(imp_edge, OUT_IMPROVED / f"{stem}_improved.png")
    imp_m = compute_metrics(imp_edge.astype(np.uint8), gt)

    # ── Comparison image ──────────────────────────────────────────────────────
    save_comparison(
        gray, std_edge.astype(float), imp_edge.astype(float),
        OUT_COMPARE / f"{stem}_compare.png",
        title=f"[{label}] {img_path.name}"
    )

    return {
        "filename":        img_path.name,
        "label":           label,
        # LoG Standar
        "std_precision":   std_m["precision"],
        "std_recall":      std_m["recall"],
        "std_f1":          std_m["f1"],
        "std_tp":          std_m["true_positive"],
        "std_fp":          std_m["false_positive"],
        "std_fn":          std_m["false_negative"],
        "std_edge_px":     std_m["edge_pixel_count"],
        "std_time_ms":     round(t_std * 1000, 2),
        # Improved LoG
        "imp_precision":   imp_m["precision"],
        "imp_recall":      imp_m["recall"],
        "imp_f1":          imp_m["f1"],
        "imp_tp":          imp_m["true_positive"],
        "imp_fp":          imp_m["false_positive"],
        "imp_fn":          imp_m["false_negative"],
        "imp_edge_px":     imp_m["edge_pixel_count"],
        "imp_time_ms":     round(t_imp * 1000, 2),
    }


def run():
    """Fungsi utama — jalankan seluruh pipeline."""
    print("=" * 70)
    print("  PROJECT AKHIR PENGOLAHAN CITRA DIGITAL – KELOMPOK 4")
    print("  Perbandingan LoG Standar vs Improved LoG")
    print("  Universitas Negeri Surabaya (UNESA) 2026")
    print("=" * 70)

    # ── Validasi folder ───────────────────────────────────────────────────────
    if not DATASET_DIR.exists():
        print(f"\n[ERROR] Folder dataset tidak ditemukan: {DATASET_DIR}")
        print("  Pastikan struktur folder:")
        print("    PCD UAS KELOMPOK/")
        print("    ├── Dataset/")
        print("    │   ├── Normal/")
        print("    │   └── Retak/")
        print("    └── main.py")
        sys.exit(1)

    make_output_dirs()

    # ── Kumpulkan gambar ──────────────────────────────────────────────────────
    retak_imgs  = collect_images(RETAK_DIR)
    normal_imgs = collect_images(NORMAL_DIR)

    print(f"\n[INFO] Gambar ditemukan:")
    print(f"  └─ Retak  : {len(retak_imgs)} gambar  (target: 50)")
    print(f"  └─ Normal : {len(normal_imgs)} gambar  (target: 20)")

    if len(retak_imgs) == 0 and len(normal_imgs) == 0:
        print("\n[ERROR] Tidak ada gambar di kedua folder. Program berhenti.")
        sys.exit(1)

    # ── Proses semua gambar ───────────────────────────────────────────────────
    all_records = []

    print(f"\n[PROSES] Mengolah {len(retak_imgs)} citra Retak ...")
    for img_path in tqdm(retak_imgs, desc="  Retak ", unit="img",
                          bar_format="{l_bar}{bar:30}{r_bar}"):
        try:
            rec = process_single_image(img_path, label="Retak")
            all_records.append(rec)
        except Exception as e:
            print(f"\n  [SKIP] {img_path.name}: {e}")

    print(f"\n[PROSES] Mengolah {len(normal_imgs)} citra Normal ...")
    for img_path in tqdm(normal_imgs, desc="  Normal", unit="img",
                          bar_format="{l_bar}{bar:30}{r_bar}"):
        try:
            rec = process_single_image(img_path, label="Normal")
            all_records.append(rec)
        except Exception as e:
            print(f"\n  [SKIP] {img_path.name}: {e}")

    if not all_records:
        print("\n[ERROR] Tidak ada gambar yang berhasil diproses.")
        sys.exit(1)

    # ── Simpan CSV ────────────────────────────────────────────────────────────
    csv_path = OUTPUT_DIR / "metrics_log.csv"
    fieldnames = list(all_records[0].keys())

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)
    print(f"\n[INFO] Log metrik disimpan: {csv_path}")

    # ── Grafik ringkasan ──────────────────────────────────────────────────────
    plot_summary(all_records, OUTPUT_DIR / "hasil_evaluasi.png")

    # ── Cetak ringkasan ke konsol ─────────────────────────────────────────────
    def avg_key(lst, k):
        return np.mean([r[k] for r in lst]) if lst else 0.0

    retak_recs  = [r for r in all_records if r["label"] == "Retak"]
    normal_recs = [r for r in all_records if r["label"] == "Normal"]

    print("\n" + "=" * 70)
    print("  RINGKASAN HASIL EVALUASI")
    print("=" * 70)

    headers = f"  {'Kelompok':<12} {'Metode':<16} {'Precision':>10} {'Recall':>8} {'F1-Score':>10} {'N':>4}"
    print(headers)
    print("  " + "-" * 66)

    rows = [
        ("Retak",       "LoG Standar",  retak_recs,  "std_precision",  "std_recall",  "std_f1"),
        ("Retak",       "Improved LoG", retak_recs,  "imp_precision",  "imp_recall",  "imp_f1"),
        ("Normal",      "LoG Standar",  normal_recs, "std_precision",  "std_recall",  "std_f1"),
        ("Normal",      "Improved LoG", normal_recs, "imp_precision",  "imp_recall",  "imp_f1"),
        ("SEMUA",       "LoG Standar",  all_records, "std_precision",  "std_recall",  "std_f1"),
        ("SEMUA",       "Improved LoG", all_records, "imp_precision",  "imp_recall",  "imp_f1"),
    ]

    for grp, met, recs, pk, rk, fk in rows:
        p = avg_key(recs, pk)
        r = avg_key(recs, rk)
        f = avg_key(recs, fk)
        n = len(recs)
        line = f"  {grp:<12} {met:<16} {p:>10.4f} {r:>8.4f} {f:>10.4f} {n:>4}"
        if grp == "SEMUA":
            print("  " + "-" * 66)
            print("\033[1m" + line + "\033[0m")   # bold di terminal yang mendukung
        else:
            print(line)

    print("=" * 70)
    print("\n[SELESAI] Semua output tersimpan di folder:")
    print(f"  {OUTPUT_DIR.resolve()}")
    print("  ├── standard_log/       – edge maps LoG Standar")
    print("  ├── improved_log/        – edge maps Improved LoG")
    print("  ├── comparison/          – perbandingan side-by-side")
    print("  ├── metrics_log.csv      – log metrik per citra")
    print("  └── hasil_evaluasi.png   – grafik ringkasan")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 9. ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run()