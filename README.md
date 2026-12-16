# YOLO26 Object Detection & MLflow Experiment Tracking

Proyek ini merupakan implementasi **Object Detection menggunakan YOLO26n** dengan pencatatan dan pemantauan eksperimen menggunakan **MLflow**.

Proyek dilakukan untuk membandingkan beberapa konfigurasi pelatihan model, mengevaluasi performa deteksi objek, serta mendokumentasikan hasil eksperimen agar dapat dianalisis dan dibandingkan.

## Identitas

| Keterangan | Detail |
|---|---|
| Nama | Rasyid Gibran Shalihat |
| NIM | 4222401059 |
| Institusi | Politeknik Negeri Batam |
| Mata Kuliah | MLOps |
| Model | YOLO26n |
| Experiment Tracking | MLflow |

## Deskripsi Proyek

Proyek ini menggunakan dataset objek dengan tiga kelas:

1. `blue_earth_block`
2. `red_earth_block`
3. `sky_block`

Tahapan pengerjaan meliputi pemeriksaan anotasi, konversi format dataset, pembagian dataset, pelatihan model, evaluasi, dan pencatatan hasil eksperimen menggunakan MLflow.

## Dataset

Dataset dibagi menjadi tiga bagian:

| Pembagian | Jumlah Gambar |
|---|---:|
| Training | 3.144 |
| Validation | 888 |
| Testing | 444 |
| **Total** | **4.476** |

Dataset tidak disertakan dalam repository karena ukuran file yang besar. Pengguna perlu menyiapkan dataset secara terpisah sebelum menjalankan proses training.

## Struktur Repository

```text
MLops-Experiment-tracking/
│
├── README.md
├── requirements.txt
├── .gitignore
├── dataset_bbox_split_e4.yaml
│
├── 00_ambil_subset_coco.py
├── 01_cek_anotasi.py
├── 02_yolo_ke_coco.py
├── 03_coco_ke_yolo.py
├── 05_split_dataset_yolo.py
├── 06_latih_bandingkan.py
├── 08_catat_mlflow.py
├── 09_latih_e4.py
│
├── hasil_praktik/
│   ├── E1_pretrained/
│   ├── E2_scratch/
│   ├── E3_tuning/
│   └── E4_epochs50/
│
├── hasil_praktik_4222401059.csv
└── hasil_praktik_4222401059.txt
```

## Tahapan Eksperimen

Empat eksperimen dilakukan untuk membandingkan performa model.

| Eksperimen | Konfigurasi | Validation mAP50-95 |
|---|---|---:|
| E1 | Pretrained, 30 epoch | 0.9495 |
| E2 | Training from scratch, 30 epoch | 0.9236 |
| E3 | Pretrained, ukuran gambar 480 | 0.9533 |
| E4 | YOLO26n pretrained, 50 epoch, imgsz 640, batch 4 | **0.95815** |

Berdasarkan hasil validation, E4 memperoleh nilai mAP50-95 tertinggi di antara empat eksperimen.

### Detail Eksperimen E4

Konfigurasi pelatihan:

| Parameter | Nilai |
|---|---|
| Model | YOLO26n |
| Pretrained | Yes |
| Epoch | 50 |
| Image Size | 640 |
| Batch Size | 4 |
| Device | CPU |
| Workers | 2 |
| Patience | 50 |

### Hasil Evaluasi E4

Hasil pengujian pada dataset test:

| Metrik | Hasil |
|---|---:|
| Precision | 0.999 |
| Recall | 1.000 |
| mAP50 | 1.000 |
| mAP50-95 | 0.9441 |
| FPS | 19.3 |
| Average Latency | 51.7 ms |
| P95 Latency | 54.2 ms |

Hasil mAP50-95 per kelas pada dataset test:

| Kelas | mAP50-95 |
|---|---:|
| blue_earth_block | 0.983 |
| red_earth_block | 0.948 |
| sky_block | 0.902 |

**Catatan:** Nilai validation dan test merupakan hasil evaluasi pada pembagian dataset yang berbeda. E4 memiliki nilai validation mAP50-95 tertinggi, tetapi hasil test E4 tidak boleh disamakan dengan hasil validation.

## Visualisasi Hasil E4

### Training Results

![E4 Training Results](hasil_praktik/E4_epochs50/results.png)

### Confusion Matrix

![E4 Confusion Matrix](hasil_praktik/E4_epochs50/confusion_matrix_normalized.png)

### Precision-Recall Curve

![E4 Precision Recall Curve](hasil_praktik/E4_epochs50/BoxPR_curve.png)

## Tools dan Teknologi

- Python 3.12
- PyTorch
- Ultralytics YOLO26
- MLflow
- OpenCV
- PyYAML
- Ubuntu 24.04

## Instalasi

Clone repository:

```bash
git clone https://github.com/Gibran106/MLops-Experiment-tracking.git
cd MLops-Experiment-tracking
```

Buat virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Instal dependensi:

```bash
pip install -r requirements.txt
```

PyTorch perlu disesuaikan dengan perangkat yang digunakan. Pada eksperimen ini, pelatihan E4 dilakukan menggunakan CPU.

## Menjalankan Eksperimen E4

Pastikan dataset sudah tersedia dan konfigurasi path pada `dataset_bbox_split_e4.yaml` sudah disesuaikan dengan lokasi dataset.

Kemudian jalankan:

```bash
python 09_latih_e4.py
```

Hasil training akan tersimpan pada folder:

```text
hasil_praktik_e4/
```

## MLflow Experiment Tracking

MLflow digunakan untuk mencatat parameter, metrik, dan artefak eksperimen.

Untuk menjalankan MLflow UI:

```bash
mlflow ui
```

Kemudian buka alamat berikut melalui browser:

```text
http://127.0.0.1:5000
```

Database dan artefak tracking MLflow disimpan secara lokal dan tidak disertakan dalam repository.

## Dokumentasi Hasil

Hasil eksperimen dapat ditemukan pada folder `hasil_praktik/`, termasuk:

- Grafik hasil training.
- Kurva Precision dan Recall.
- Confusion Matrix.
- File `results.csv`.
- Konfigurasi eksperimen `args.yaml`.

## Kesimpulan

Berdasarkan empat eksperimen yang telah dilakukan, E4 menghasilkan nilai validation mAP50-95 tertinggi sebesar 0.95815.

Pada pengujian test, E4 memperoleh precision 0.999, recall 1.000, dan mAP50-95 sebesar 0.9441. Hasil tersebut menunjukkan performa deteksi yang baik pada dataset pengujian.

Penggunaan MLflow membantu proses pencatatan parameter, metrik, dan artefak sehingga hasil eksperimen dapat dipantau serta dibandingkan secara lebih terstruktur.

---

**Author:** Rasyid Gibran Shalihat  
**NIM:** 4222401059  
**GitHub:** Gibran106
