import cv2
import numpy as np
import os
import glob

# ==========================================
# 1. FUNGSI INTI IMPROVED LoG
# ==========================================
def proses_improved_log(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Tahap 1: Image Enhancement (Menggunakan Bilateral Filter sebagai pendekatan NSCT)
    enhanced = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Tahap 2: Filter LoG Multi-Arah
    kernel_v = np.array([[ 0,  1,  0], [ 0, -2,  0], [ 0,  1,  0]])
    kernel_h = np.array([[ 0,  0,  0], [ 1, -2,  1], [ 0,  0,  0]])
    kernel_45 = np.array([[ 0,  0,  1], [ 0, -2,  0], [ 1,  0,  0]])
    kernel_135 = np.array([[ 1,  0,  0], [ 0, -2,  0], [ 0,  0,  1]])
    
    log_v = cv2.filter2D(enhanced, cv2.CV_64F, kernel_v)
    log_h = cv2.filter2D(enhanced, cv2.CV_64F, kernel_h)
    log_45 = cv2.filter2D(enhanced, cv2.CV_64F, kernel_45)
    log_135 = cv2.filter2D(enhanced, cv2.CV_64F, kernel_135)
    
    improved_log = np.abs(log_v) + np.abs(log_h) + np.abs(log_45) + np.abs(log_135)
    
    # Deteksi Zero Crossing & Thresholding
    improved_log_8bit = cv2.convertScaleAbs(improved_log)
    _, binary_crack = cv2.threshold(improved_log_8bit, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Morphological Operations (Membersihkan Noise Aspal)
    kernel_morph = np.ones((3,3), np.uint8)
    bersih_awal = cv2.morphologyEx(binary_crack, cv2.MORPH_OPEN, kernel_morph, iterations=1)
    retakan_final = cv2.morphologyEx(bersih_awal, cv2.MORPH_CLOSE, kernel_morph, iterations=2)
    
    # Tahap 3 & 4: Hitung Tnum, Xnum, Ynum
    Tnum = cv2.countNonZero(retakan_final)
    
    # Klasifikasi Bebas Retakan (Threshold diatur ke 300 untuk SDNET)
    BATAS_RETAKAN = 300
    if Tnum <= BATAS_RETAKAN:
        return {"tebakan": "Normal", "Tnum": Tnum, "Xnum": 0, "Ynum": 0}
        
    retakan_biner = retakan_final / 255.0
    proyeksi_vertikal = np.sum(retakan_biner, axis=0)
    proyeksi_horizontal = np.sum(retakan_biner, axis=1)
    
    Xnum = round(np.max(proyeksi_horizontal) - np.min(proyeksi_horizontal), 2)
    Ynum = round(np.max(proyeksi_vertikal) - np.min(proyeksi_vertikal), 2)
    
    return {"tebakan": "Retak", "Tnum": Tnum, "Xnum": Xnum, "Ynum": Ynum}

# ==========================================
# 2. PROSES FOLDER & EVALUASI METRIK
# ==========================================
folder_dataset = "Dataset"
kategori = ["Retak", "Normal"]

# Variabel untuk menghitung Akurasi
TP = 0 # True Positive (Jalan Retak ditebak Retak)
TN = 0 # True Negative (Jalan Normal ditebak Normal)
FP = 0 # False Positive (Jalan Normal ditebak Retak)
FN = 0 # False Negative (Jalan Retak ditebak Normal)

print("=== MEMULAI ANALISIS DATASET SDNET2018 ===")

for kat in kategori:
    path_folder = os.path.join(folder_dataset, kat, "*.jpg")
    daftar_gambar = glob.glob(path_folder)
    
    print(f"\nMemproses {len(daftar_gambar)} gambar dari folder: [{kat}]...")
    
    for path_gambar in daftar_gambar:
        hasil = proses_improved_log(path_gambar)
        
        if hasil is not None:
            label_asli = kat
            tebakan_sistem = hasil['tebakan']
            
            # Evaluasi Logika
            if label_asli == "Retak" and tebakan_sistem == "Retak":
                TP += 1
            elif label_asli == "Normal" and tebakan_sistem == "Normal":
                TN += 1
            elif label_asli == "Normal" and tebakan_sistem == "Retak":
                FP += 1
            elif label_asli == "Retak" and tebakan_sistem == "Normal":
                FN += 1

print("\n=== HASIL EVALUASI METRIK (Sesuai Proposal) ===")
# Menghitung Precision, Recall, dan F1-Score
try:
    precision = TP / (TP + FP)
except ZeroDivisionError:
    precision = 0.0

try:
    recall = TP / (TP + FN)
except ZeroDivisionError:
    recall = 0.0

try:
    f1_score = 2 * (precision * recall) / (precision + recall)
except ZeroDivisionError:
    f1_score = 0.0

print(f"Total True Positive (TP)  : {TP} gambar")
print(f"Total True Negative (TN)  : {TN} gambar")
print(f"Total False Positive (FP) : {FP} gambar (Salah nebak normal jadi retak)")
print(f"Total False Negative (FN) : {FN} gambar (Gagal mendeteksi retakan)")
print("-" * 40)
print(f"PRECISION : {precision:.2f} ({(precision*100):.1f}%)")
print(f"RECALL    : {recall:.2f} ({(recall*100):.1f}%)")
print(f"F1-SCORE  : {f1_score:.2f} ({(f1_score*100):.1f}%)")
print("===============================================")