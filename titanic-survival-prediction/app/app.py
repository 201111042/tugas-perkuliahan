
"""Aplikasi Streamlit untuk demo prediksi Titanic."""
from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
DATA_PATH = ROOT / "data" / "train.csv"

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="⚓",
    layout="wide"
)

st.markdown("""
<style>
:root {
    --navy: #102a43;
    --navy-deep: #0b1f33;
    --blue: #2563a6;
    --ink: #172b3f;
    --muted: #526477;
    --line: #d8e0e8;
    --surface: #ffffff;
    --canvas: #f3f6f9;
}

.stApp { background: var(--canvas); color: var(--ink); }
[data-testid="stHeader"] { background: rgba(243, 246, 249, .96); }
[data-testid="stExpandSidebarButton"] {
    position: fixed !important;
    top: .65rem !important;
    left: .7rem !important;
    z-index: 100002 !important;
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    width: 2.65rem !important;
    height: 2.65rem !important;
    align-items: center !important;
    justify-content: center !important;
    color: #ffffff !important;
    background: var(--navy) !important;
    border: 1px solid #58728b !important;
    border-radius: 9px !important;
    box-shadow: 0 2px 8px rgba(11, 31, 51, .2) !important;
}
[data-testid="stExpandSidebarButton"] svg {
    color: #ffffff !important;
    fill: #ffffff !important;
}
[data-testid="stExpandSidebarButton"]:hover {
    color: #ffffff !important;
    background: #1d4b73 !important;
    border-color: #8ba6bf !important;
}
[data-testid="stExpandSidebarButton"]:focus-visible,
[data-testid="stSidebarCollapseButton"] button:focus-visible {
    outline: 3px solid #f2c66d !important;
    outline-offset: 2px !important;
}
[data-testid="stMainBlockContainer"] {
    max-width: 1200px;
    padding: 2rem 2.2rem 3rem;
}
[data-testid="stAppViewContainer"] { background: var(--canvas); }
[data-testid="stMain"] *, [data-testid="stSidebar"] * {
    font-family: "Aptos", "Segoe UI", sans-serif;
}
[data-testid="stMain"] { color: var(--ink); }
[data-testid="stMain"] p, [data-testid="stMain"] li,
[data-testid="stMain"] label, [data-testid="stMain"] small,
[data-testid="stMain"] [data-testid="stCaptionContainer"] {
    color: var(--ink);
}
[data-testid="stMain"] h1, [data-testid="stMain"] h2,
[data-testid="stMain"] h3, [data-testid="stMain"] h4 {
    color: var(--navy);
    letter-spacing: -.015em;
}

[data-testid="stSidebar"] {
    background: var(--navy-deep);
    border-right: 1px solid #203850;
}
[data-testid="stSidebarCollapseButton"] button {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    align-items: center !important;
    justify-content: center !important;
    color: #ffffff !important;
    background: #203d58 !important;
    border: 1px solid #52708b !important;
    border-radius: 8px !important;
    box-shadow: 0 1px 5px rgba(0, 0, 0, .2) !important;
}
[data-testid="stSidebarCollapseButton"] button svg {
    color: #ffffff !important;
    fill: #ffffff !important;
}
[data-testid="stSidebarCollapseButton"] button:hover {
    color: #ffffff !important;
    background: #2b5376 !important;
    border-color: #91a8bc !important;
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] small,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #f4f7fb !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: .42rem .55rem;
    margin: .1rem 0;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #183650;
    border-color: #37536b;
}
[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: #f4f7fb !important;
    font-weight: 550;
}

.hero {
    padding: 1.9rem 2rem;
    border: 1px solid #294b69;
    border-radius: 18px;
    background: var(--navy);
    color: #ffffff;
    margin: .1rem 0 1.5rem;
    box-shadow: 0 8px 24px rgba(16, 42, 67, .12);
}
.hero h1 {
    font-size: clamp(1.8rem, 3vw, 2.55rem);
    line-height: 1.16;
    margin: 0;
    color: #ffffff !important;
    letter-spacing: .015em;
}
.hero p {
    font-size: 1.05rem;
    line-height: 1.55;
    color: #e5edf5 !important;
    margin: .65rem 0 0;
}
.metric-card {
    min-height: 106px;
    background: var(--surface);
    padding: 1rem 1.1rem;
    border-radius: 13px;
    box-shadow: 0 3px 12px rgba(16, 42, 67, .055);
    border: 1px solid var(--line);
}
.metric-card small {
    color: var(--muted) !important;
    font-size: .82rem;
    font-weight: 600;
}
.metric-card h3 {
    color: var(--navy) !important;
    font-size: clamp(1.08rem, 1.65vw, 1.38rem);
    line-height: 1.3;
    margin: .38rem 0 0;
    overflow-wrap: anywhere;
}

/* Inputs stay white with dark values across Streamlit's BaseWeb widgets. */
[data-testid="stMain"] input,
[data-testid="stMain"] textarea,
[data-testid="stMain"] [data-baseweb="select"] > div {
    color: #172b3f !important;
    background: #ffffff !important;
    border-color: #aab8c6 !important;
    border-radius: 8px !important;
}
[data-testid="stMain"] input::placeholder,
[data-testid="stMain"] textarea::placeholder { color: #596b7d !important; }
[data-baseweb="popover"] *, [role="listbox"] * { color: #172b3f !important; }
[role="option"] { background: #ffffff !important; }
[role="option"]:hover { background: #eaf1f7 !important; }

[data-testid="stMain"] button[kind="primary"],
[data-testid="stMain"] button[kind="secondary"],
[data-testid="stMain"] button[data-testid="baseButton-primary"] {
    min-height: 2.7rem;
    border-radius: 9px;
    font-weight: 650;
}
[data-testid="stMain"] button[kind="primary"] {
    color: #ffffff !important;
    background: var(--blue) !important;
    border: 1px solid var(--blue) !important;
}
[data-testid="stMain"] button[kind="primary"]:hover {
    background: #174d83 !important;
    border-color: #174d83 !important;
}
[data-testid="stMain"] button[kind="secondary"] {
    color: var(--navy) !important;
    background: #ffffff !important;
    border: 1px solid #aab8c6 !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 10px;
    overflow: hidden;
}
[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 10px;
}
[data-testid="stAlert"] { border-radius: 10px; }
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: .8rem 1rem;
}
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
    color: var(--navy) !important;
}

@media (max-width: 760px) {
    [data-testid="stMainBlockContainer"] { padding: 1.1rem 1rem 2rem; }
    .hero { padding: 1.35rem 1.25rem; border-radius: 14px; }
    .hero p { font-size: .97rem; }
    .metric-card { min-height: 90px; padding: .8rem; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None

    return pd.read_csv(DATA_PATH)


artifact = load_artifact()

with st.sidebar:
    st.markdown("## ⚓ Navigasi")
    page = st.radio(
        "Pilih halaman",
        [
            "Dashboard",
            "Prediksi Penumpang",
            "Eksplorasi Dataset",
            "Evaluasi Model",
            "Tentang Proyek"
        ],
        label_visibility="collapsed"
    )
    st.markdown("---")

    if artifact:
        st.caption(f"Model aktif: {artifact['model_name']}")
    else:
        st.error("Model belum tersedia. Jalankan training terlebih dahulu.")


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )


if page == "Dashboard":
    hero(
        "TITANIC SURVIVAL PREDICTION",
        "Mempelajari pola keselamatan penumpang melalui machine learning."
    )

    st.write(
        "Aplikasi demonstrasi ini menggunakan pipeline klasifikasi "
        "yang dilatih pada dataset historis kompetisi Titanic Kaggle."
    )

    d = load_dataset()
    metrics = artifact["metrics"] if artifact else {}

    jumlah_data = f"{len(d):,} baris" if d is not None else "Belum tersedia"

    cols = st.columns(4)
    values = [
        jumlah_data,
        "7 fitur",
        artifact["model_name"] if artifact else "Belum dilatih",
        f"{metrics.get('f1', float('nan')):.3f}" if metrics else "—"
    ]

    for col, label, value in zip(
        cols,
        ["Data latih", "Fitur prediksi", "Model aktif", "F1 test"],
        values
    ):
        with col:
            st.markdown(
                f'<div class="metric-card"><small>{label}</small>'
                f'<h3>{value}</h3></div>',
                unsafe_allow_html=True
            )

    if d is None:
        st.warning(
            "Dataset train.csv belum tersedia. Unduh dataset Titanic dari "
            "Kaggle, lalu letakkan file train.csv di dalam folder data/ "
            "untuk mengaktifkan informasi dataset."
        )

    st.subheader("Tentang Titanic")
    st.write(
        "RMS Titanic tenggelam pada April 1912 dalam pelayaran perdananya. "
        "Data penumpang ini dipakai untuk mempelajari bagaimana faktor "
        "seperti kelas, usia, dan jenis kelamin berkaitan dengan "
        "kelangsungan hidup."
    )
    st.info(
        "Mulai dari **Prediksi Penumpang** untuk mencoba model, "
        "atau buka Eksplorasi dan Evaluasi untuk melihat data "
        "serta hasil eksperimen."
    )


elif page == "Prediksi Penumpang":
    hero(
        "Prediksi penumpang",
        "Masukkan karakteristik penumpang untuk memperoleh estimasi model."
    )

    with st.form("passenger_form"):
        c1, c2 = st.columns(2)

        with c1:
            sex = st.selectbox(
                "Jenis kelamin",
                ["female", "male"],
                format_func=lambda x: "Perempuan" if x == "female" else "Laki-laki"
            )
            age = st.number_input(
                "Usia (tahun)",
                min_value=0.0,
                max_value=100.0,
                value=29.0,
                step=1.0
            )
            pclass = st.selectbox(
                "Kelas tiket",
                [1, 2, 3],
                format_func=lambda x: f"Kelas {x}"
            )
            sibsp = st.number_input(
                "Saudara/pasangan (SibSp)",
                min_value=0,
                max_value=10,
                value=0,
                step=1
            )

        with c2:
            parch = st.number_input(
                "Orang tua/anak (Parch)",
                min_value=0,
                max_value=10,
                value=0,
                step=1
            )
            fare = st.number_input(
                "Tarif tiket",
                min_value=0.0,
                max_value=600.0,
                value=32.0,
                step=1.0
            )
            embarked = st.selectbox(
                "Pelabuhan keberangkatan",
                ["S", "C", "Q"],
                format_func=lambda x: {
                    "S": "Southampton",
                    "C": "Cherbourg",
                    "Q": "Queenstown"
                }[x]
            )

        submitted = st.form_submit_button(
            "⚓ Prediksi kelangsungan hidup",
            type="primary",
            use_container_width=True
        )

    if submitted:
        if artifact is None:
            st.error(
                "Model tidak ditemukan. Jalankan "
                "`python -m src.train` dari folder proyek."
            )
        elif not (0 <= age <= 100 and fare >= 0 and sibsp >= 0 and parch >= 0):
            st.error(
                "Periksa kembali nilai usia, tarif, dan jumlah anggota keluarga."
            )
        else:
            row = pd.DataFrame([{
                "Age": age,
                "SibSp": sibsp,
                "Parch": parch,
                "Fare": fare,
                "Pclass": pclass,
                "Sex": sex,
                "Embarked": embarked
            }])

            model = artifact["pipeline"]
            predicted = int(model.predict(row)[0])
            probs = model.predict_proba(row)[0]

            st.success(
                "Hasil prediksi: **Selamat**"
                if predicted == 1
                else "Hasil prediksi: **Tidak selamat**"
            )

            probability_df = pd.DataFrame({
                "Kelas": ["Tidak selamat", "Selamat"],
                "Probabilitas (%)": probs * 100
            })

            st.bar_chart(
                probability_df.set_index("Kelas"),
                horizontal=True,
                color="#2f80ed"
            )

            a, b = st.columns(2)
            a.metric("Tidak selamat", f"{probs[0]:.1%}")
            b.metric("Selamat", f"{probs[1]:.1%}")

            st.caption(
                "Hasil merupakan estimasi model statistik, bukan kepastian "
                "atau kesimpulan historis untuk individu tertentu."
            )

            with st.expander("Ringkasan input"):
                st.dataframe(row, hide_index=True, use_container_width=True)


elif page == "Eksplorasi Dataset":
    hero(
        "Eksplorasi dataset",
        "Ringkasan dan pola yang terlihat pada data training Kaggle."
    )

    data = load_dataset()

    if data is None:
        st.warning(
            "Dataset train.csv belum tersedia. Unduh dataset Titanic dari "
            "Kaggle, lalu letakkan file train.csv di dalam folder data/ "
            "untuk menggunakan fitur eksplorasi dataset."
        )
    else:
        st.subheader("Pratinjau")
        st.dataframe(data.head(12), use_container_width=True)

        with st.expander("Statistik deskriptif"):
            st.dataframe(
                data.describe(include="all").transpose(),
                use_container_width=True
            )

        left, right = st.columns(2)

        with left:
            st.subheader("Distribusi survival")
            st.bar_chart(
                data["Survived"].value_counts().sort_index().rename(
                    index={0: "Tidak selamat", 1: "Selamat"}
                )
            )

            st.subheader("Survival menurut gender")
            st.bar_chart(data.groupby("Sex")["Survived"].mean())

        with right:
            st.subheader("Survival menurut kelas")
            st.bar_chart(data.groupby("Pclass")["Survived"].mean())

            st.subheader("Distribusi usia")
            st.line_chart(
                data["Age"].dropna().value_counts(bins=12, sort=False)
            )

        st.subheader("Missing values")
        st.dataframe(
            data.isna().sum().rename("Jumlah kosong").to_frame(),
            use_container_width=True
        )


elif page == "Evaluasi Model":
    hero(
        "Evaluasi model",
        "Perbandingan yang dihitung dari holdout test set stratified."
    )

    report = ROOT / "reports" / "model_comparison.csv"
    summary = ROOT / "reports" / "evaluation_summary.json"

    if not report.exists() or not summary.exists():
        st.warning(
            "Hasil evaluasi belum tersedia. Jalankan training terlebih dahulu."
        )
    else:
        scores = pd.read_csv(report)
        st.dataframe(scores, hide_index=True, use_container_width=True)

        st.bar_chart(
            scores.set_index("model")[
                ["accuracy", "precision", "recall", "f1", "roc_auc"]
            ]
        )

        import json

        details = json.loads(
            summary.read_text(encoding="utf-8")
        )["results"]

        for name, result in details.items():
            with st.expander(f"Confusion matrix — {name}"):
                st.write(
                    "Urutan label: baris aktual [0, 1], "
                    "kolom prediksi [0, 1]."
                )
                st.dataframe(
                    pd.DataFrame(
                        result["confusion_matrix"],
                        index=["Aktual 0", "Aktual 1"],
                        columns=["Prediksi 0", "Prediksi 1"]
                    ),
                    use_container_width=True
                )

        st.caption(
            "Cross-validation F1 dihitung hanya pada data training. "
            "Holdout test dipakai satu kali untuk perbandingan akhir."
        )


else:
    hero(
        "Tentang proyek",
        "MVP pembelajaran mesin untuk pameran mata kuliah."
    )

    st.markdown("""
    **Judul:** Pengembangan Sistem Prediksi Kelangsungan Hidup Penumpang Titanic Menggunakan Algoritma Machine Learning.

    **Tujuan:** membandingkan Logistic Regression dan Random Forest pada klasifikasi biner survival.

    **Metodologi:** stratified train-test split, imputasi median/modus dan one-hot encoding di dalam scikit-learn Pipeline, cross-validation pada data training, lalu evaluasi pada holdout test.

    **Teknologi:** Python, Pandas, NumPy, scikit-learn, Joblib, Streamlit, Matplotlib, Seaborn.

    **Sumber dataset:** [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data), file `train.csv`.

    Proposal, laporan akhir, poster, dan trailer masih dalam tahap pengerjaan. Prediksi aplikasi adalah estimasi model, bukan kepastian historis.
    """)
