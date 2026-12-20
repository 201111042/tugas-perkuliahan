"""Aplikasi Streamlit untuk demo prediksi Titanic."""
from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
DATA_PATH = ROOT / "data" / "train.csv"

st.set_page_config(page_title="Titanic Survival Prediction", page_icon="⚓", layout="wide")
st.markdown("""
<style>
.stApp {background: linear-gradient(145deg,#07182d 0%,#0c2543 42%,#f4f7fb 42%);}
[data-testid="stSidebar"] {background:#07182d;}
[data-testid="stSidebar"] * {color:#edf5ff;}
.hero {padding:2.2rem 2.5rem; border:1px solid #ffffff30; border-radius:22px;
background:linear-gradient(115deg,#09213cdd,#174e7bdd); color:white; margin-bottom:1.4rem;}
.hero h1 {font-size:2.6rem; margin:0; color:white; letter-spacing:.02em;}
.hero p {font-size:1.05rem; color:#d7eaff; margin:.6rem 0 0;}
.metric-card {background:white; padding:1rem 1.2rem; border-radius:16px;
box-shadow:0 8px 26px #09213c12; border:1px solid #e7edf5;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

artifact = load_artifact()
with st.sidebar:
    st.markdown("## ⚓ Navigasi")
    page = st.radio("Pilih halaman", ["Dashboard", "Prediksi Penumpang", "Eksplorasi Dataset", "Evaluasi Model", "Tentang Proyek"], label_visibility="collapsed")
    st.markdown("---")
    if artifact:
        st.caption(f"Model aktif: {artifact['model_name']}")
    else:
        st.error("Model belum tersedia. Jalankan training terlebih dahulu.")

def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

if page == "Dashboard":
    hero("TITANIC SURVIVAL PREDICTION", "Mempelajari pola keselamatan penumpang melalui machine learning.")
    st.write("Aplikasi demonstrasi ini menggunakan pipeline klasifikasi yang dilatih pada dataset historis kompetisi Titanic Kaggle.")
    d = load_dataset()
    metrics = artifact["metrics"] if artifact else {}
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Data latih", "Fitur prediksi", "Model aktif", "F1 test"],
                                  [f"{len(d):,} baris", "7 fitur", artifact["model_name"] if artifact else "Belum dilatih", f"{metrics.get('f1', float('nan')):.3f}" if metrics else "—"]):
        with col:
            st.markdown(f'<div class="metric-card"><small>{label}</small><h3>{value}</h3></div>', unsafe_allow_html=True)
    st.subheader("Tentang Titanic")
    st.write("RMS Titanic tenggelam pada April 1912 dalam pelayaran perdananya. Data penumpang ini dipakai untuk mempelajari bagaimana faktor seperti kelas, usia, dan jenis kelamin berkaitan dengan kelangsungan hidup.")
    st.info("Mulai dari **Prediksi Penumpang** untuk mencoba model, atau buka Eksplorasi dan Evaluasi untuk melihat data serta hasil eksperimen.")

elif page == "Prediksi Penumpang":
    hero("Prediksi penumpang", "Masukkan karakteristik penumpang untuk memperoleh estimasi model.")
    with st.form("passenger_form"):
        c1, c2 = st.columns(2)
        with c1:
            sex = st.selectbox("Jenis kelamin", ["female", "male"], format_func=lambda x: "Perempuan" if x == "female" else "Laki-laki")
            age = st.number_input("Usia (tahun)", min_value=0.0, max_value=100.0, value=29.0, step=1.0)
            pclass = st.selectbox("Kelas tiket", [1, 2, 3], format_func=lambda x: f"Kelas {x}")
            sibsp = st.number_input("Saudara/pasangan (SibSp)", min_value=0, max_value=10, value=0, step=1)
        with c2:
            parch = st.number_input("Orang tua/anak (Parch)", min_value=0, max_value=10, value=0, step=1)
            fare = st.number_input("Tarif tiket", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
            embarked = st.selectbox("Pelabuhan keberangkatan", ["S", "C", "Q"], format_func=lambda x: {"S":"Southampton", "C":"Cherbourg", "Q":"Queenstown"}[x])
        submitted = st.form_submit_button("⚓ Prediksi kelangsungan hidup", type="primary", use_container_width=True)
    if submitted:
        if artifact is None:
            st.error("Model tidak ditemukan. Jalankan `python -m src.train` dari folder proyek.")
        elif not (0 <= age <= 100 and fare >= 0 and sibsp >= 0 and parch >= 0):
            st.error("Periksa kembali nilai usia, tarif, dan jumlah anggota keluarga.")
        else:
            row = pd.DataFrame([{"Age": age, "SibSp": sibsp, "Parch": parch, "Fare": fare,
                                 "Pclass": pclass, "Sex": sex, "Embarked": embarked}])
            model = artifact["pipeline"]
            predicted = int(model.predict(row)[0])
            probs = model.predict_proba(row)[0]
            st.success("Hasil prediksi: **Selamat**" if predicted == 1 else "Hasil prediksi: **Tidak selamat**")
            probability_df = pd.DataFrame({"Kelas": ["Tidak selamat", "Selamat"], "Probabilitas (%)": probs * 100})
            st.bar_chart(probability_df.set_index("Kelas"), horizontal=True, color="#2f80ed")
            a, b = st.columns(2)
            a.metric("Tidak selamat", f"{probs[0]:.1%}")
            b.metric("Selamat", f"{probs[1]:.1%}")
            st.caption("Hasil merupakan estimasi model statistik, bukan kepastian atau kesimpulan historis untuk individu tertentu.")
            with st.expander("Ringkasan input"):
                st.dataframe(row, hide_index=True, use_container_width=True)

elif page == "Eksplorasi Dataset":
    hero("Eksplorasi dataset", "Ringkasan dan pola yang terlihat pada data training Kaggle.")
    data = load_dataset()
    st.subheader("Pratinjau")
    st.dataframe(data.head(12), use_container_width=True)
    with st.expander("Statistik deskriptif"):
        st.dataframe(data.describe(include="all").transpose(), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Distribusi survival")
        st.bar_chart(data["Survived"].value_counts().sort_index().rename(index={0:"Tidak selamat",1:"Selamat"}))
        st.subheader("Survival menurut gender")
        st.bar_chart(data.groupby("Sex")["Survived"].mean())
    with right:
        st.subheader("Survival menurut kelas")
        st.bar_chart(data.groupby("Pclass")["Survived"].mean())
        st.subheader("Distribusi usia")
        st.line_chart(data["Age"].dropna().value_counts(bins=12, sort=False))
    st.subheader("Missing values")
    st.dataframe(data.isna().sum().rename("Jumlah kosong").to_frame(), use_container_width=True)

elif page == "Evaluasi Model":
    hero("Evaluasi model", "Perbandingan yang dihitung dari holdout test set stratified.")
    report = ROOT / "reports" / "model_comparison.csv"
    summary = ROOT / "reports" / "evaluation_summary.json"
    if not report.exists() or not summary.exists():
        st.warning("Hasil evaluasi belum tersedia. Jalankan training terlebih dahulu.")
    else:
        scores = pd.read_csv(report)
        st.dataframe(scores, hide_index=True, use_container_width=True)
        st.bar_chart(scores.set_index("model")[["accuracy", "precision", "recall", "f1", "roc_auc"]])
        import json
        details = json.loads(summary.read_text(encoding="utf-8"))["results"]
        for name, result in details.items():
            with st.expander(f"Confusion matrix — {name}"):
                st.write("Urutan label: baris aktual [0, 1], kolom prediksi [0, 1].")
                st.dataframe(pd.DataFrame(result["confusion_matrix"], index=["Aktual 0", "Aktual 1"], columns=["Prediksi 0", "Prediksi 1"]), use_container_width=True)
        st.caption("Cross-validation F1 dihitung hanya pada data training. Holdout test dipakai satu kali untuk perbandingan akhir.")

else:
    hero("Tentang proyek", "MVP pembelajaran mesin untuk pameran mata kuliah.")
    st.markdown("""
    **Judul:** Pengembangan Sistem Prediksi Kelangsungan Hidup Penumpang Titanic Menggunakan Algoritma Machine Learning.

    **Tujuan:** membandingkan Logistic Regression dan Random Forest pada klasifikasi biner survival.

    **Metodologi:** stratified train-test split, imputasi median/modus dan one-hot encoding di dalam scikit-learn Pipeline, cross-validation pada data training, lalu evaluasi pada holdout test.

    **Teknologi:** Python, Pandas, NumPy, scikit-learn, Joblib, Streamlit, Matplotlib, Seaborn.

    **Sumber dataset:** [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data), file `train.csv`.

    Proposal, laporan akhir, poster, dan trailer masih dalam tahap pengerjaan. Prediksi aplikasi adalah estimasi model, bukan kepastian historis.
    """)
