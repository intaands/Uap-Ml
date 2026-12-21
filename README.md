# Klasifikasi Citra Tutupan Lahan Berbasis Satelit Menggunakan Convolutional Neural Network (CNN) dan MobileNetV2 Berbasis Web

**Tema:** Farm (Pertanian & Pemantauan Lahan Berkelanjutan)  
**Mata Kuliah:** Machine Learning — Module Final Exam (Informatics Laboratory, University of Muhammadiyah Malang)  
**Dataset:** [EuroSAT Dataset (Sentinel-2 RGB) — Kaggle `apollo2506/eurosat-dataset`](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset)

---

## 1. Project Description

### Latar Belakang
Pemantauan tutupan lahan (*land cover classification*) dari citra satelit Sentinel-2 berperan penting dalam pengelolaan pertanian modern (*smart farming*). Pemetaan otomatis membantu mengidentifikasi area pertanian aktif (`AnnualCrop`, `PermanentCrop`, `Pasture`), sumber irigasi (`River`, `SeaLake`), kawasan penyangga ekologis (`Forest`, `HerbaceousVegetation`), serta mendeteksi potensi alih fungsi lahan menjadi kawasan terbangun (`Residential`, `Industrial`, `Highway`).

### Tujuan Pengembangan
1. Membangun dan membandingkan dua model *Deep Learning* (**Custom CNN** dan **MobileNetV2**) pada citra satelit EuroSAT (27.000 citra RGB, 10 kelas tutupan lahan).
2. Menganalisis performa kedua model secara objektif menggunakan metrik klasifikasi lengkap (Accuracy, Precision, Recall, Macro & Weighted F1-Score, 95% Bootstrap Confidence Interval, Confusion Matrix) serta *trade-off* operasional (jumlah parameter, ukuran model, dan latensi inferensi).
3. Menerapkan **Explainable AI (Grad-CAM)** agar pengguna dapat melihat area citra yang memengaruhi prediksi model.
4. Menyajikan hasil model ke dalam aplikasi **Web berbasis Flask** yang interaktif, responsif, dan dilengkapi rekomendasi pengelolaan lahan bertema *Farm*.

---

## 2. Installation Steps

### Prasyarat
- Python 3.10+
- File model & hasil evaluasi pada folder `results/` (sudah disertakan di `results/saved_models/`, `results/reports/`, dan `results/plots/`).

### Langkah Instalasi & Menjalankan Aplikasi Web (Lokal)

1. **Clone repository atau masuk ke folder proyek `uap`:**
   ```bash
   cd uap
   ```

2. **Buat dan aktifkan virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi Web Flask:**
   ```bash
   python app.py
   ```

5. **Buka di browser:**  
   Akses `http://127.0.0.1:5000` (atau `http://localhost:5000`).

---

## 3. Model Description

Seluruh eksperimen pelatihan dan evaluasi terdokumentasi di [eurosat_cnn_mobilenetv2.ipynb](eurosat_cnn_mobilenetv2.ipynb) menggunakan pembagian data terstandar (**18.900 Train / 5.400 Validation / 2.700 Test**, dengan 0 overlap antar-split) dan augmentasi *on-the-fly* hanya pada data latih (`RandomFlip`, `RandomRotation`, `RandomContrast`) dalam batas rasio $\le 1:4$.

### Model 1: Custom CNN (*From Scratch*)
- **Arsitektur:** 4 blok konvolusi bertingkat (32 → 64 → 128 → 256 filter) dengan pola `Conv2D -> BatchNormalization -> ReLU -> MaxPooling2D -> Dropout`, diikuti `GlobalAveragePooling2D`, `Dense(256, relu)`, `Dropout(0.40)`, dan `Dense(10, softmax)`.
- **Preprocessing:** `Rescaling(1./255)` untuk input citra RGB $96 \times 96 \times 3$.
- **Kompleksitas:** **652.650 parameter** (**7,59 MB**).

### Model 2: MobileNetV2 (*Transfer Learning + Fine-Tuning*)
- **Arsitektur:** Menggunakan *backbone* `MobileNetV2` *pre-trained* ImageNet (`include_top=False`) dengan lapisan normalisasi `Rescaling(1./127.5, offset=-1.0)`, dilanjutkan `GlobalAveragePooling2D`, `Dropout(0.35)`, `Dense(256, relu)`, `Dropout(0.25)`, dan `Dense(10, softmax)`.
- **Strategi Pelatihan 2 Tahap:**
  1. *Feature Extraction* (`lr = 1e-3`, backbone dibekukan).
  2. *Fine-Tuning* 45 layer teratas (`lr = 1e-5`, dengan `BatchNormalization` tetap dibekukan).
- **Kompleksitas:** **2.588.490 parameter** (**26,13 MB**).

---

## 4. Results and Analysis

### Perbandingan Metrik Evaluasi (Test Set: 2.700 Citra)

*Naive Majority Class Baseline* menghasilkan **11,11% Accuracy** dan **0,0200 Macro F1-Score**. Kedua model *Deep Learning* jauh melampaui acuan tersebut:

| Model | Test Accuracy | Acc 95% CI | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1 95% CI | Params | Size | Train Time | Inference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** | **96,96%** | `[0.9633, 0.9758]` | **0,9694** | **0,9676** | **0,9684** | `[0.9617, 0.9748]` | **652.650** | **7,59 MB** | 1183,7 s | **3,31 ms/img** |
| **MobileNetV2** | 95,41% | `[0.9467, 0.9613]` | 0,9512 | 0,9529 | 0,9518 | `[0.9439, 0.9592]` | 2.588.490 | 26,13 MB | 1223,0 s | 7,58 ms/img |

### F1-Score per Kelas Tutupan Lahan

| Kelas | Custom CNN F1 | MobileNetV2 F1 | Selisih (MNV2 - CNN) |
| :--- | :---: | :---: | :---: |
| `AnnualCrop` | **0,9666** | 0,9627 | -0,0038 |
| `Forest` | **0,9836** | 0,9804 | -0,0032 |
| `HerbaceousVegetation` | **0,9589** | 0,9390 | -0,0200 |
| `Highway` | **0,9535** | 0,8994 | -0,0542 |
| `Industrial` | **0,9679** | 0,9667 | -0,0011 |
| `Pasture` | **0,9521** | 0,9369 | -0,0152 |
| `PermanentCrop` | **0,9619** | 0,9222 | -0,0398 |
| `Residential` | 0,9868 | **0,9934** | +0,0065 |
| `River` | **0,9590** | 0,9304 | -0,0286 |
| `SeaLake` | **0,9933** | 0,9865 | -0,0068 |

### Analisis Performa & Temuan Utama
1. **Custom CNN Mengungguli MobileNetV2 Secara Signifikan:** Custom CNN mencapai akurasi **96,96%** (hanya 82 kesalahan dari 2.700 citra uji) dibanding MobileNetV2 **95,41%** (124 kesalahan), dengan interval kepercayaan 95% yang tidak saling tumpang tindih.
2. **Efisiensi Deployment Web:** Custom CNN berukuran **3,4× lebih kecil** (7,59 MB vs. 26,13 MB) dan **2,3× lebih cepat** saat inferensi (3,31 ms vs. 7,58 ms per citra), menjadikannya sangat ideal untuk deployment web.
3. **Alasan Teknis:** Citra satelit EuroSAT memiliki resolusi asli $64 \times 64$ dengan perspektif nadir (*top-down*). Fitur tekstur lokal petak lahan pertanian dan batas vegetasi dipelajari lebih presisi oleh Custom CNN yang dilatih langsung pada domain satelit, dibandingkan *backbone* ImageNet pada MobileNetV2 yang awalnya dioptimalkan untuk foto objek alami beresolusi lebih tinggi.
4. **Analisis Kesalahan (*Error Analysis*):** Kesalahan terbanyak pada MobileNetV2 terjadi pada kelas linear `River` ↔ `Highway` (11 & 10 kasus) serta kelas vegetasi/pertanian yang mirip secara spektral (`PermanentCrop` ↔ `HerbaceousVegetation` sebanyak 8 kasus, `AnnualCrop` ↔ `PermanentCrop` sebanyak 6 kasus).

### Grafik Evaluasi & Explainable AI (Grad-CAM)

| Confusion Matrix | Perbandingan F1-Score per Kelas |
| :---: | :---: |
| ![Confusion Matrices](results/plots/confusion_matrices_comparison.png) | ![Per-Class F1](results/plots/per_class_f1_comparison.png) |

| Kurva Pelatihan Custom CNN | Kurva Pelatihan MobileNetV2 |
| :---: | :---: |
| ![CNN Curves](results/plots/cnn_learning_curves.png) | ![MobileNetV2 Curves](results/plots/mobilenetv2_learning_curves.png) |

| Visualisasi Grad-CAM (XAI) |
| :---: |
| ![Grad-CAM Comparison](results/plots/gradcam_comparison.png) |

---

## 5. Live Demo Link

- **Aplikasi Web Lokal:** Jalankan `python app.py` lalu buka `http://127.0.0.1:5000`.
- **Deployment Publik (Render / Railway / Hugging Face Spaces):** Proyek ini telah dilengkapi file `Procfile` (`web: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120`) dan `requirements.txt` sehingga siap di-deploy.  
  *(Tambahkan tautan live demo Anda di sini setelah proses deploy ke layanan cloud selesai, misalnya: `https://eurosat-farm-classifier.onrender.com`)*
