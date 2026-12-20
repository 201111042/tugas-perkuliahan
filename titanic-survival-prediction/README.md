# Titanic Survival Prediction

Proyek MVP **Pengembangan Sistem Prediksi Kelangsungan Hidup Penumpang Titanic Menggunakan Algoritma Machine Learning** untuk demonstrasi Pembelajaran Mesin. Aplikasi menjalankan pipeline terlatih untuk memperkirakan kelas survival berdasarkan karakteristik penumpang.

## Tujuan

Menganalisis data historis Titanic dan membandingkan Logistic Regression dengan Random Forest untuk klasifikasi `Survived` (0 = tidak selamat, 1 = selamat). Hasil aplikasi merupakan estimasi model, bukan kepastian historis.

## Dataset

Data berasal dari [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data), file `train.csv`. Dataset berisi 891 baris dan 12 kolom. Salinan lokal ditempatkan di `data/train.csv`; tidak dibuat data sintetis.

Karena Kaggle menandai data sebagai subject to competition rules, aturan kompetisi membatasi penggunaan untuk akademik/non-komersial dan melarang redistribusi. Oleh karena itu, `data/train.csv` sengaja dikecualikan dari Git. Unduh file dari Kaggle setelah menerima ketentuannya untuk menjalankan ulang proses training.

Kolom target `Survived` memiliki label 0 dan 1. `Age`, `Cabin`, dan `Embarked` mengandung nilai kosong; fitur `Cabin` tidak digunakan dalam model.

## Metodologi

- Fitur model: `Age`, `SibSp`, `Parch`, `Fare`, `Pclass`, `Sex`, `Embarked`.
- Split train/test 80/20 dengan stratifikasi, `random_state=42`.
- Imputasi median untuk numerik; scaling numerik; imputasi modus dan one-hot encoding kategorikal. Seluruh transformasi berada dalam `ColumnTransformer`/`Pipeline` dan dipelajari hanya pada data training tiap fold.
- Model dibandingkan menggunakan 5-fold stratified cross-validation pada data training dan metrik holdout test: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, serta classification report.
- Model dipilih berdasarkan rata-rata F1 5-fold stratified cross-validation pada data training. Data holdout test digunakan untuk mengevaluasi performa akhir model terpilih.
- Pipeline model terpilih disimpan bersama metadata di `models/model.joblib`.

## Hasil Evaluasi Aktual

Angka berikut dihasilkan dari proses training dan evaluasi proyek menggunakan pembagian dataset yang telah ditentukan.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV F1 (mean ± std) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8045 | 0.7931 | 0.6667 | 0.7244 | 0.8427 | 0.7301 ± 0.0217 |
| Random Forest | 0.8045 | 0.7576 | 0.7246 | 0.7407 | 0.8350 | 0.7583 ± 0.0288 |

Random Forest terpilih karena memiliki rata-rata F1 5-fold cross-validation pada data training yang lebih tinggi, yaitu 0.7583 ± 0.0288 dibandingkan Logistic Regression sebesar 0.7301 ± 0.0217.

Pada holdout test, Random Forest juga memperoleh nilai F1 lebih tinggi, yaitu 0.7407 dibandingkan Logistic Regression sebesar 0.7244.

Nilai evaluasi dan detail confusion matrix tersimpan di `reports/model_comparison.csv` dan `reports/evaluation_summary.json`.

## Instalasi dan Menjalankan

Gunakan Python 3.10 atau lebih baru. Jalankan perintah berikut dari direktori proyek:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Jika lingkungan virtual sudah tersedia, aktifkan lingkungan tersebut dan lewati proses pembuatan virtual environment.

Untuk menjalankan ulang proses training model:

```powershell
python -m src.train
```

Untuk menjalankan aplikasi Streamlit:

```powershell
streamlit run app/app.py
```

Untuk menjalankan pengujian:

```powershell
python -m unittest discover -v
```

Aplikasi membaca model yang telah disimpan di `models/model.joblib` dan tidak melakukan training ulang saat startup.

Jika `pytest` tersedia, perintah `python -m pytest -q` juga dapat digunakan untuk menjalankan tes `unittest` yang sama.

**Catatan dataset:** Untuk menjalankan fitur Dashboard dan Eksplorasi Dataset serta melakukan training ulang, pastikan file Kaggle `train.csv` sudah diunduh dan ditempatkan di `data/train.csv`.

## Struktur Proyek

```text
titanic-survival-prediction/
│
├── app/
│   └── app.py                       Aplikasi Streamlit berbahasa Indonesia
│
├── data/
│   └── train.csv                    Dataset Kaggle asli (tidak disertakan di Git)
│
├── models/
│   └── model.joblib                 Pipeline model terlatih terpilih
│
├── notebooks/
│   └── titanic_analysis.ipynb       Analisis, visualisasi, training, dan evaluasi
│
├── reports/
│   ├── evaluation_summary.json      Ringkasan hasil evaluasi
│   ├── model_comparison.csv         Perbandingan performa model
│   └── screenshots/                 Dokumentasi tampilan aplikasi
│
├── src/
│   ├── train.py                     Pipeline, training, evaluasi, dan penyimpanan model
│   └── evaluate.py                  Utilitas pemuatan artefak model
│
├── tests/
│   └── test_model.py                Pengujian model, probabilitas, input, dan dataset
│
├── proposal/                        Dokumen proposal proyek
├── laporan/                         Dokumen laporan akhir proyek
├── poster/                          Materi poster pameran
├── trailer/                         Materi video trailer proyek
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Dokumentasi Screenshot Aplikasi

Screenshot aplikasi untuk dokumentasi dan bukti demonstrasi tersedia di `reports/screenshots/`, meliputi:

1. Dashboard.
2. Prediksi penumpang dengan hasil selamat.
3. Prediksi penumpang dengan hasil tidak selamat.
4. Eksplorasi dataset.
5. Evaluasi model.
6. Tentang proyek.

## Status Pengembangan

Pengembangan MVP aplikasi, implementasi model Machine Learning, pengujian, dokumentasi teknis, dan pengambilan screenshot aplikasi telah dilakukan.

Dokumen proposal, laporan akhir, poster, dan trailer masih dalam tahap pengerjaan sebagai bagian dari kelengkapan artefak pameran proyek.
