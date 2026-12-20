# Titanic Survival Prediction

Proyek MVP **Pengembangan Sistem Prediksi Kelangsungan Hidup Penumpang Titanic Menggunakan Algoritma Machine Learning** untuk demonstrasi Pembelajaran Mesin. Aplikasi menjalankan pipeline terlatih untuk memperkirakan kelas survival dari karakteristik penumpang.

## Tujuan

Menganalisis data historis Titanic dan membandingkan Logistic Regression dengan Random Forest untuk klasifikasi `Survived` (0 = tidak selamat, 1 = selamat). Hasil aplikasi adalah estimasi model, bukan kepastian historis.

## Dataset

Data berasal dari [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data), file `train.csv`. Dataset berisi 891 baris dan 12 kolom. Salinan lokal ditempatkan di `data/train.csv`; tidak dibuat data sintetis. Karena Kaggle menandai data sebagai subject to competition rules, aturan kompetisi membatasi penggunaan untuk akademik/non-komersial dan melarang redistribusi, sehingga `data/train.csv` sengaja dikecualikan dari Git. Unduh file dari Kaggle setelah menerima ketentuannya untuk menjalankan ulang training. Kolom target `Survived` memiliki label 0 dan 1. `Age`, `Cabin`, dan `Embarked` mengandung nilai kosong; fitur `Cabin` tidak digunakan dalam model.

## Metodologi

- Fitur model: `Age`, `SibSp`, `Parch`, `Fare`, `Pclass`, `Sex`, `Embarked`.
- Split train/test 80/20 dengan stratifikasi, `random_state=42`.
- Imputasi median untuk numerik; scaling numerik; imputasi modus dan one-hot encoding kategorikal. Seluruh transformasi berada dalam `ColumnTransformer`/`Pipeline` dan dipelajari hanya pada data train tiap fold.
- Model dibandingkan dengan 5-fold stratified cross-validation pada data train dan metrik holdout test: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, serta classification report.
- Model dipilih menurut rata-rata F1 5-fold CV pada data training; holdout F1 menjadi tie-break. Holdout tetap dipakai untuk evaluasi final. Pipeline pemenang disimpan bersama metadata di `models/model.joblib`.

## Hasil evaluasi aktual

Angka ini dihasilkan dari run proyek pada split yang ditentukan di atas.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV F1 (mean ± std) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8045 | 0.7931 | 0.6667 | 0.7244 | 0.8427 | 0.7301 ± 0.0217 |
| Random Forest | 0.8045 | 0.7576 | 0.7246 | 0.7407 | 0.8350 | 0.7583 ± 0.0288 |

Random Forest terpilih karena memiliki rata-rata F1 5-fold cross-validation pada data training yang lebih tinggi (0.7583 ± 0.0288 dibanding 0.7301 ± 0.0217). Pada holdout test, F1 Random Forest juga lebih tinggi (0.7407 dibanding 0.7244). Nilai dan detail confusion matrix tersimpan di `reports/model_comparison.csv` dan `reports/evaluation_summary.json`.

## Instalasi dan menjalankan

Gunakan Python 3.10 atau lebih baru. Dari direktori proyek:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Jika lingkungan virtual sudah tersedia, aktifkan lingkungan tersebut dan lewati pembuatan venv. Latih ulang model:

```powershell
python -m src.train
```

Jalankan aplikasi:

```powershell
streamlit run app/app.py
```

Jalankan tes:

```powershell
python -m unittest discover -v
```

Aplikasi membaca `models/model.joblib` dan tidak melakukan training saat startup. Jika `pytest` tersedia, `python -m pytest -q` juga dapat menjalankan tes `unittest` yang sama.

## Struktur

```text
app/app.py                     Aplikasi Streamlit berbahasa Indonesia
data/train.csv                 Dataset Kaggle asli
models/model.joblib            Pipeline terlatih terpilih
notebooks/titanic_analysis.ipynb Analisis, visualisasi, training, dan evaluasi
reports/                       Perbandingan dan ringkasan evaluasi aktual
src/train.py                   Pipeline, training, evaluasi, penyimpanan
src/evaluate.py                Pemuatan artefak model
tests/test_model.py            Tes model, probabilitas, input, dan dataset
proposal/ laporan/ poster/ trailer/ Placeholder status artefak pameran
```

Proposal, laporan akhir, poster, dan trailer masih dalam tahap pengerjaan. Screenshot aplikasi belum disertakan.
