# Dataset

`train.csv` adalah data training kompetisi Titanic dari Kaggle: https://www.kaggle.com/competitions/titanic/data

Data yang digunakan berisi 891 baris dan 12 kolom, termasuk target `Survived` (0 = tidak selamat, 1 = selamat). File sumber dipertahankan apa adanya. `Age`, `Cabin`, dan `Embarked` memiliki nilai kosong; pipeline mengimputasi fitur yang digunakan saat fit pada data training. Kolom `Cabin` tidak dipakai model.
