# Klasifikasi Penyakit Daun Padi Berbasis Pengolahan Citra & Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kaisaragess/Pengolahan-Citra-Penyakit-Daun-Padi-/blob/main/LeafRiceDisease_Classification.ipynb)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.14-green)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6-orange)

> End-to-end Google Colab image processing & ML experiment for rice leaf disease classification: 2-stage segmentation, Gray World & CLAHE Lab, 140 handcrafted features, 25-fold CV, statistical tests, and robustness analysis.

Proyek ini merupakan implementasi eksperimen *end-to-end* pengolahan citra digital klasik dan *machine learning* di **Google Colab** ([`LeafRiceDisease_Classification.ipynb`](LeafRiceDisease_Classification.ipynb)) menggunakan **Rice Leaf Diseases Dataset** (`vbookshelf/rice-leaf-diseases`, 120 citra, 3 kelas seimbang: *Bacterial leaf blight*, *Brown spot*, dan *Leaf smut*). Eksperimen dirancang secara ketat dengan prinsip *reproducibility* (`SEED = 5`) dan *zero data leakage* untuk kebutuhan publikasi ilmiah (target jurnal SINTA 5 / J-ALU) serta ekspor bundel model ke REST API **FastAPI**. Dataset ([`https://www.kaggle.com/datasets/raihan150146/rice-leaf-diseases-dataset`])(https://www.kaggle.com/datasets/raihan150146/rice-leaf-diseases-dataset).

---

## 1. Arsitektur Pengolahan Citra (4 Skenario Pipeline + Ablation)

| Pipeline | Deskripsi Tahapan | Fitur Aktif | Waktu Preprocessing / Citra |
| :--- | :--- | :---: | :---: |
| **B0 (Baseline)** | Resize proporsional `(384 × 128)` piksel | 128 / 140 | `35.81 ms` |
| **B1 (Gray World)** | Resize + normalisasi pencahayaan *Damped Gray World* (gain clamping `0.80–1.20`) | 128 / 140 | `36.62 ms` |
| **B2 (CLAHE Lab)** | Resize + peningkatan kontras lokal *CLAHE* pada kanal Luminance (`L`) CIELAB | 128 / 140 | `37.50 ms` |
| **P1 (Metode Usulan)** | **2-Stage Segmentation** + *ROI-based Damped Gray World & CLAHE Lab* + *Lesion Mask* | **140 / 140** | `38.44 ms` |
| **P1_NoSeg (Ablation)** | Varian ablasi tanpa segmentasi 2 tahap untuk mengukur kontribusi segmentasi | — | — |

### Detail Pipeline Usulan (`P1 — 2-Stage Segmentation`)
1. **Tahap 1 — Segmentasi Daun Anti-Bayangan (ROI Mask):** Memisahkan tubuh daun dari latar belakang menggunakan kombinasi *Otsu Thresholding* (kanal `S` HSV dan `b` CIELAB), penekan bayangan (*shadow suppressor* `S > 35` & `b > 133`), morfologi *opening–closing*, pemilihan komponen terbesar terpusat, dan *hole filling*.
2. **Perbaikan Warna & Kontras Berbasis ROI:** Penerapan *Damped Gray World* khusus pada piksel daun (ROI) diikuti *CLAHE* pada ruang warna CIELAB.
3. **Tahap 2 — Isolasi Bercak Penyakit (*Lesion Mask*):** Pengikisan tepi vertikal daun (`3 × 9`) dan deteksi adaptif bercak nekrosis/coklat/hitam menggunakan ambang batas statistik median dan simpangan baku pada kanal `H`, `S`, `L`, dan `a`.

---

## 2. Ekstraksi Fitur Handcrafted (Total 140 Fitur)

1. **Histogram Warna HSV Ter-masking (38 fitur):** Kanal Hue (18 bin), Saturation (12 bin), dan Value (8 bin).
2. **Momen Warna HSV & CIELAB (30 fitur):** Mean, Std, Skewness, Persentil ke-15, dan Persentil ke-85 pada 6 kanal warna.
3. **Tekstur GLCM Multi-Jarak & Multi-Sudut (60 fitur):** Jarak `d = [1, 2, 4]` dan sudut `[0°, 45°, 90°, 135°]` untuk properti *contrast*, *dissimilarity*, *homogeneity*, *energy*, dan *correlation*.
4. **Geometri & Karakteristik Lesi Penyakit (12 fitur):** Rasio luas daun, rasio luas bercak (*lesion severity*), warna rata-rata area bercak, kepadatan bintik (*blob density*), serta ukuran rata-rata dan maksimum bintik penyakit.

---

## 3. Skema Evaluasi & Ringkasan Hasil

- **Audit Data:** Pengecekan distribusi kelas, resolusi citra, file rusak (*corrupt* = `0`), duplikat identik MD5 (`0`), dan indikasi *near-duplicate* aHash (`13`).
- **Validasi (*Zero Data Leakage*):** *Repeated Stratified 5-Fold Cross-Validation* (`5 repeats = 25 fold`, `SEED = 5`). Seluruh tahap `VarianceThreshold`, `StandardScaler`, dan `SelectKBest (ANOVA F-value)` dibungkus di dalam `sklearn.pipeline.Pipeline` pada setiap fold.
- **5 Algoritma Classifier:** `KNN`, `SVM`, `RandomForest`, `ExtraTrees`, dan `Ensemble_Voting` (*Soft Voting*).

### Perbandingan Macro-F1 (25-Fold CV, 95% CI)

| Classifier | B0 (Baseline) | B1 (Gray World) | B2 (CLAHE Lab) | **P1 (Usulan)** | 95% CI (`P1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ExtraTrees** | `0.8168 ± 0.0697` | `0.8285 ± 0.0845` | `0.8182 ± 0.0550` | **`0.8627 ± 0.0712`** | `[0.8333, 0.8920]` |
| **SVM** | `0.7774 ± 0.0764` | `0.8104 ± 0.0945` | `0.7770 ± 0.0902` | **`0.8610 ± 0.0653`** | `[0.8340, 0.8880]` |
| **Ensemble_Voting** | `0.8450 ± 0.0653` | `0.8573 ± 0.0628` | `0.8215 ± 0.0714` | **`0.8542 ± 0.0735`** | `[0.8239, 0.8846]` |
| **RandomForest** | `0.8101 ± 0.0678` | `0.8201 ± 0.0786` | `0.8187 ± 0.0669` | **`0.8391 ± 0.0765`** | `[0.8075, 0.8706]` |
| **KNN** | `0.7444 ± 0.0898` | `0.7427 ± 0.0901` | `0.7073 ± 0.0883` | **`0.8270 ± 0.0620`** | `[0.8014, 0.8526]` |

### Temuan Tambahan
- **Uji Statistik (Friedman & Post-Hoc Wilcoxon + Holm-Bonferroni):** Pipeline `P1` memberikan peningkatan signifikan secara statistik (`p_Holm < 0.05`) terhadap baseline pada `KNN` (vs `B0`, `B1`, `B2`, dan `P1_NoSeg`), `SVM` (vs `B0` dan `B2`), serta `ExtraTrees` (vs `B0` dan `B2`).
- **Uji Ketahanan (*Robustness Test*):** Pada gangguan pencahayaan (`Brightness ±20%`), saturasi (`±15%`), dan *Gaussian Blur* ringan, `P1 + Ensemble_Voting` mencatat penurunan rata-rata terkecil di antara pipeline `P1` (`Mean Drop = -0.0313`), disusul `P1 + SVM` (`-0.0405`).
- **Validasi Eksternal (*Cross-Dataset*):** Pengujian pada dataset eksternal (`jay7080dev/rice-plant-diseases-dataset`) tersimpan di [`hasil_validasi_eksternal.csv`](hasil_validasi_eksternal.csv) (`P1 + KNN` Macro-F1 `0.3367`, `P1 + SVM` Balanced Accuracy `0.3800`), menunjukkan adanya *domain shift* latar belakang lapangan yang menjadi catatan penting pengembangan lanjutan.

---

## 4. Visualisasi Hasil Eksperimen

### A. 7 Tahapan Pipeline Pengolahan Citra (`B1`, `B2`, dan `P1`)
Perbandingan visual mulai dari citra asli, normalisasi warna *Gray World*, peningkatan kontras *CLAHE Lab*, *Mask Daun (ROI)*, *Mask Bercak*, hingga *Overlay Deteksi Bercak (P1)* untuk ketiga kelas penyakit:

![Tahapan Pipeline Pengolahan Citra](image/Screenshot%202026-12-06%20161143.png)

### B. Confusion Matrix (`P1 + Ensemble_Voting`)
Distribusi prediksi benar dan kesalahan klasifikasi (jumlah citra & persentase per kelas):

<p align="center">
  <img src="image/Screenshot%202026-12-06%20161246.png" width="520" alt="Confusion Matrix Pipeline P1 - Ensemble_Voting" />
</p>

### C. Uji Ketahanan (*Robustness Test*) terhadap Pencahayaan, Saturasi, & Blur
Perbandingan stabilitas Macro-F1 keempat pipeline (`B0`, `B1`, `B2`, `P1`) dengan `Ensemble_Voting` di berbagai kondisi gangguan citra uji:

![Perbandingan Ketahanan Pipeline terhadap Pencahayaan dan Blur](image/RobustnessTest.png)

### D. Contoh Prediksi Benar Representatif (4 Panel — Pipeline `P1`)
Visualisasi citra input, overlay prediksi, *Mask Daun (ROI)*, dan *Mask Bercak* pada sampel uji:

![5 Prediksi Benar Representatif Pipeline P1](image/download.png)

---

## 5. Struktur Repositori

```text
Pengolahan-Citra-Penyakit-Daun-Padi-/
├── LeafRiceDisease_Classification.ipynb     # Notebook utama eksperimen Google Colab
├── README.md                                # Dokumentasi eksperimen & ringkasan hasil
├── requirements.txt                         # Dependensi Python utama
├── hasil_validasi_eksternal.csv             # Hasil evaluasi cross-dataset eksternal
├── image/                                   # Visualisasi tahapan pipeline, confusion matrix, & robustness
├── split/
│   └── repeated_5fold_splits.csv            # Indeks split 25-fold untuk reproducibility
└── eksperimen_results/
    └── results/                             # Log CSV lengkap seluruh eksperimen
        ├── audit_data_log.csv
        ├── eksperimen_25fold_lengkap.csv
        ├── eksperimen_25fold_lengkap_dengan_ablation.csv
        ├── ringkasan_95CI_macro_f1.csv
        ├── metrik_per_kelas_25fold.csv
        ├── metrik_lengkap_per_kelas_25fold.csv
        ├── skor_mcc_25fold.csv
        ├── uji_statistik_friedman_wilcoxon_lengkap.csv
        ├── hasil_robustness_test.csv
        ├── log_robustness_per_fold.csv
        ├── prediksi_oof_repeat1.csv
        ├── daftar_10_kesalahan_penting.csv
        ├── analisis_10_kesalahan_terkategori.csv
        └── rekap_waktu_dan_jumlah_fitur.csv
```

---

## 6. Cara Menjalankan

### Opsi 1 — Google Colab (Rekomendasi)
1. Klik tombol **Open in Colab** di bagian atas halaman ini untuk membuka [`LeafRiceDisease_Classification.ipynb`](LeafRiceDisease_Classification.ipynb).
2. Jalankan sel secara berurutan (*Runtime → Run all*). Dataset akan diunduh otomatis melalui `kagglehub`.

### Opsi 2 — Lingkungan Lokal
```bash
python -m venv .venv
# Aktifkan virtual environment (.venv\Scripts\activate di Windows atau source .venv/bin/activate di Linux/macOS)
pip install -r requirements.txt
jupyter notebook LeafRiceDisease_Classification.ipynb
```

---

## 7. Spesifikasi Lingkungan Eksperimen

- **Python:** `3.13.16`
- **NumPy:** `2.4.6`
- **Pandas:** `2.2.3`
- **OpenCV:** `4.14.0`
- **Scikit-Learn:** `1.6.1`
- **Scikit-Image:** `0.25.2`
- **SciPy:** `1.16.3`
- **Joblib:** `1.6.0`
- **Random Seed:** `5`

---

## 8. Catatan Etika & Batasan

Model ini dilatih pada dataset terbatas (120 citra dengan latar belakang relatif terkontrol) dan ditujukan sebagai **purwarupa penelitian akademik**, bukan alat diagnosis lapangan siap pakai. Seperti ditunjukkan pada hasil validasi eksternal, diperlukan perluasan dataset dengan kondisi lapangan beragam (*in-the-wild*) sebelum digunakan pada skenario produksi pertanian nyata.
