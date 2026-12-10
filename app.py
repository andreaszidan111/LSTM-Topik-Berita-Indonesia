"""Streamlit web application for Indonesian News Topic Classification using LSTM."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List

import plotly.express as px
import streamlit as st

from prediction import (
    ModelArtifactNotFoundError,
    ModelArtifacts,
    PredictionExecutionError,
    PredictionResult,
    load_artifacts,
    predict_topic,
)
from preprocessing import NEGATION_WORDS, PreprocessingValidationError

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"

SAMPLE_NEWS: Dict[str, str] = {
    "Pilih contoh teks berita...": "",
    "Contoh 1: Olahraga / Sepak Bola": (
        "Timnas Indonesia berhasil meraih kemenangan penting dalam pertandingan kualifikasi "
        "setelah mencetak dua gol pada babak kedua. Pelatih memuji kerja sama para pemain di lini "
        "tengah serta pertahanan yang disiplin hingga peluit akhir berbunyi."
    ),
    "Contoh 2: Berita Nasional / Kebijakan": (
        "Pemerintah bersama kementerian terkait menggelar rapat koordinasi di Jakarta untuk "
        "membahas percepatan distribusi bantuan sosial dan penguatan layanan publik di berbagai "
        "daerah menjelang akhir tahun."
    ),
    "Contoh 3: Ekonomi & Pasar": (
        "Indeks harga saham gabungan ditutup menguat pada perdagangan sore ini seiring "
        "meningkatnya minat investor terhadap sektor perbankan dan energi. Pelaku pasar juga "
        "mencermati laporan inflasi bulanan serta stabilitas nilai tukar rupiah."
    ),
    "Contoh 4: Teknologi & Digital": (
        "Perusahaan teknologi meluncurkan pembaruan sistem operasi terbaru yang menghadirkan "
        "fitur keamanan data berbasis kecerdasan buatan serta efisiensi baterai yang lebih baik "
        "untuk perangkat ponsel pintar generasi terbaru."
    ),
    "Contoh 5: Otomotif": (
        "Produsen kendaraan meluncurkan mobil listrik terbaru dengan jarak tempuh hingga empat "
        "ratus kilometer dalam satu kali pengisian daya. Model ini dilengkapi fitur keselamatan "
        "aktif dan sistem pengereman regeneratif."
    ),
}


st.set_page_config(
    page_title="Klasifikasi Topik Berita Berbahasa Indonesia (LSTM)",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "📰",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_styles() -> None:
    """Apply clean, responsive styling without altering Streamlit accessibility."""
    st.markdown(
        """
        <style>
        .main-header {
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            color: #f8fafc;
            margin-bottom: 1rem;
        }
        .main-header h1 {
            color: #ffffff;
            font-size: 1.75rem;
            margin: 0 0 0.4rem 0;
            line-height: 1.3;
        }
        .main-header p {
            color: #e2e8f0;
            margin: 0;
            font-size: 0.98rem;
        }
        .pred-card {
            padding: 1.1rem 1.25rem;
            border-radius: 12px;
            border: 1px solid rgba(59, 130, 246, 0.35);
            background-color: rgba(59, 130, 246, 0.08);
            margin-bottom: 0.75rem;
        }
        .pred-label {
            font-size: 1.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin: 0.25rem 0;
        }
        .disclaimer-box {
            padding: 0.85rem 1rem;
            border-radius: 10px;
            border-left: 4px solid #f59e0b;
            background-color: rgba(245, 158, 11, 0.10);
            font-size: 0.92rem;
            margin: 0.75rem 0 1rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Memuat model LSTM dan artefak preprocessing...")
def get_loaded_artifacts() -> ModelArtifacts:
    """Load trained artifacts once per app server lifecycle (no retraining)."""
    return load_artifacts()


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "news_input" not in st.session_state:
        st.session_state["news_input"] = ""
    if "sample_choice" not in st.session_state:
        st.session_state["sample_choice"] = "Pilih contoh teks berita..."
    if "latest_result" not in st.session_state:
        st.session_state["latest_result"] = None
    if "history" not in st.session_state:
        st.session_state["history"] = []


def handle_sample_change() -> None:
    """Populate the text area when the user selects a sample article."""
    choice = st.session_state.get("sample_choice", "Pilih contoh teks berita...")
    sample_text = SAMPLE_NEWS.get(choice, "")
    if sample_text:
        st.session_state["news_input"] = sample_text
        st.session_state["latest_result"] = None


def handle_clear_input() -> None:
    """Clear the news input box and the current displayed prediction."""
    st.session_state["news_input"] = ""
    st.session_state["sample_choice"] = "Pilih contoh teks berita..."
    st.session_state["latest_result"] = None


def render_header(artifacts: ModelArtifacts | None) -> None:
    """Render the page header and model summary."""
    col_logo, col_title = st.columns([1, 9], vertical_alignment="center")
    with col_logo:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=76)
        else:
            st.markdown("## 📰")
    with col_title:
        st.markdown(
            """
            <div class="main-header">
                <h1>Klasifikasi Topik Berita Berbahasa Indonesia Menggunakan LSTM</h1>
                <p>
                    Aplikasi web berbasis <strong>Deep Learning Long Short-Term Memory (LSTM)</strong>
                    untuk memprediksi kategori topik berita berbahasa Indonesia secara otomatis
                    berdasarkan model terlatih.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if artifacts is not None:
        categories_text = ", ".join(f"`{c}`" for c in artifacts.class_names)
        st.caption(
            f"Model aktif menggunakan metode Deep Learning LSTM dengan "
            f"{len(artifacts.class_names)} kategori dari label encoder: {categories_text}."
        )


def render_sidebar(artifacts: ModelArtifacts | None) -> None:
    """Render sidebar with architecture, preprocessing info, and session history."""
    with st.sidebar:
        st.header("Informasi Sistem")
        with st.expander("Cara Kerja LSTM", expanded=True):
            st.markdown(
                """
                Model **Long Short-Term Memory (LSTM)** adalah arsitektur *Recurrent Neural Network* (RNN)
                yang mampu menangkap konteks dan urutan kata pada teks berita:
                1. **Input Sequence**: Teks berita diubah menjadi barisan indeks token.
                2. **Embedding (128 dimensi)**: Merepresentasikan setiap token menjadi vektor padat.
                3. **LSTM (64 unit, dropout internal 0,2)**: Mempelajari ketergantungan urutan kata.
                4. **Dropout (0,3)**: Mengurangi risiko *overfitting*.
                5. **Dense + Softmax**: Menghasilkan distribusi probabilitas untuk seluruh kategori.
                """
            )

        with st.expander("Tahapan Preprocessing", expanded=False):
            negation_list = ", ".join(sorted(NEGATION_WORDS))
            st.markdown(
                f"""
                Teks masukan diproses secara konsisten dengan notebook training:
                1. **Case folding** (*lowercase*).
                2. **Text cleaning**: menghapus tag HTML, URL, email, dan karakter non-alfanumerik.
                3. **Normalisasi kata tidak baku** menggunakan kamus normalisasi dari artefak training.
                4. **Tokenisasi** berbasis spasi.
                5. **Stopword removal** Sastrawi dengan tetap mempertahankan kata negasi ({negation_list}).
                6. **Stemming** ke bentuk kata dasar menggunakan **Sastrawi**.
                """
            )

        if artifacts is not None:
            with st.expander("Konfigurasi Artefak Terlatih", expanded=False):
                st.write(f"- **Panjang Sequence (`MAX_LEN`)**: {artifacts.max_len}")
                st.write(f"- **Maksimum Vocabulary**: {artifacts.max_vocab:,}")
                st.write(f"- **Dimensi Embedding**: {artifacts.embedding_dim}")
                st.write(f"- **Jumlah Kategori**: {len(artifacts.class_names)}")
                st.write(f"- **Daftar Kategori**: {', '.join(artifacts.class_names)}")
                st.write(f"- **Jumlah Kata Normalisasi**: {len(artifacts.normalization_dict)}")
                st.write(f"- **Jumlah Stopword Aktif**: {len(artifacts.stop_words)}")

        st.divider()
        st.subheader("Riwayat Prediksi Sesi")
        history: List[dict] = st.session_state.get("history", [])
        if not history:
            st.caption("Belum ada riwayat klasifikasi pada sesi ini.")
        else:
            if st.button("Hapus Riwayat", use_container_width=True):
                st.session_state["history"] = []
                st.rerun()
            for idx, item in enumerate(reversed(history), start=1):
                st.markdown(
                    f"**{idx}. `{item['predicted_label'].upper()}`** "
                    f"({item['predicted_probability'] * 100:.2f}%)  \n"
                    f"<small>{item['timestamp']} — {item['preview']}</small>",
                    unsafe_allow_html=True,
                )


def render_prediction_result(result: PredictionResult) -> None:
    """Display classification output, probability table, and sorted bar chart."""
    st.subheader("Hasil Klasifikasi Topik Berita")

    col_pred, col_prob = st.columns([2, 1])
    with col_pred:
        st.markdown(
            f"""
            <div class="pred-card">
                <div>Kategori Prediksi Utama</div>
                <div class="pred-label">{result.predicted_label}</div>
                <div>Probabilitas Kategori Utama: <strong>{result.predicted_probability * 100:.2f}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_prob:
        st.metric(
            label="Probabilitas Tertinggi",
            value=f"{result.predicted_probability * 100:.2f}%",
            delta=f"Kategori: {result.predicted_label}",
        )

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Catatan Penting:</strong> Hasil di atas merupakan <strong>prediksi model LSTM</strong>
            berdasarkan pola teks dan probabilitas, <strong>bukan keputusan yang selalu benar</strong>.
            Verifikasi manual tetap disarankan untuk kebutuhan editorial atau pengambilan keputusan penting.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Teks Berita yang Dimasukkan", expanded=True):
        st.write(result.raw_text)

    col_chart, col_table = st.columns([3, 2], vertical_alignment="top")
    with col_chart:
        st.markdown("**Grafik Probabilitas Setiap Kategori (Tertinggi ke Terendah)**")
        chart_df = result.probabilities_df.copy()
        fig = px.bar(
            chart_df,
            x="Persentase",
            y="Kategori",
            orientation="h",
            text=chart_df["Persentase"].map(lambda v: f"{v:.2f}%"),
            color="Persentase",
            color_continuous_scale="Blues",
        )
        fig.update_layout(
            yaxis={"categoryorder": "total ascending", "title": "Kategori"},
            xaxis={"title": "Probabilitas (%)", "range": [0, 122]},
            coloraxis_showscale=False,
            height=max(260, 48 * len(chart_df) + 80),
            margin={"l": 10, "r": 45, "t": 10, "b": 10},
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(fig, use_container_width=True)

    with col_table:
        st.markdown("**Tabel Probabilitas Seluruh Kategori**")
        display_df = result.probabilities_df.copy()
        display_df["Probabilitas (Desimal)"] = display_df["Probabilitas"].map(lambda v: f"{v:.6f}")
        display_df["Persentase (%)"] = display_df["Persentase"].map(lambda v: f"{v:.2f}%")
        st.dataframe(
            display_df[["Kategori", "Persentase (%)", "Probabilitas (Desimal)"]],
            use_container_width=True,
            hide_index=True,
        )
        total_prob = float(result.probabilities_df["Probabilitas"].sum())
        st.caption(f"Total probabilitas seluruh kategori: {total_prob * 100:.2f}%")

    with st.expander("Detail Preprocessing & Representasi Sequence"):
        st.write("**Teks setelah preprocessing:**")
        st.code(result.cleaned_text, language="text")
        st.write(
            f"Jumlah token masuk ke sequence: **{result.sequence_token_count}** token "
            f"(token di luar kosakata / `<OOV>`: **{result.oov_token_count}**)."
        )


def main() -> None:
    """Run the Streamlit application."""
    inject_custom_styles()
    init_session_state()

    artifacts: ModelArtifacts | None = None
    load_error: str | None = None
    try:
        artifacts = get_loaded_artifacts()
    except (ModelArtifactNotFoundError, PredictionExecutionError) as exc:
        load_error = str(exc)
    except Exception as exc:
        load_error = f"Terjadi kesalahan tak terduga saat memuat artefak model: {exc}"

    render_header(artifacts)
    render_sidebar(artifacts)

    if load_error is not None:
        st.error(load_error)
        st.info(
            "Pastikan keempat artefak berikut tersedia di folder `models/`: "
            "`model_lstm_berita.keras`, `tokenizer_berita.json`, "
            "`label_encoder_berita.joblib`, dan `config_preprocessing_berita.joblib`."
        )
        st.stop()

    assert artifacts is not None

    st.subheader("Masukkan Teks Berita")
    st.selectbox(
        "Atau coba contoh teks berita:",
        options=list(SAMPLE_NEWS.keys()),
        key="sample_choice",
        on_change=handle_sample_change,
    )

    user_text = st.text_area(
        "Teks Berita Berbahasa Indonesia",
        key="news_input",
        height=200,
        placeholder="Tempel atau ketik isi berita berbahasa Indonesia di sini...",
    )

    char_count = len(user_text)
    word_count = len(user_text.split()) if user_text.strip() else 0
    st.caption(f"Panjang input: {char_count} karakter | {word_count} kata")

    col_btn_predict, col_btn_clear, _ = st.columns([2, 1.5, 4.5])
    with col_btn_predict:
        classify_clicked = st.button(
            "Klasifikasikan Berita",
            type="primary",
            use_container_width=True,
        )
    with col_btn_clear:
        st.button(
            "Hapus Input",
            type="secondary",
            use_container_width=True,
            on_click=handle_clear_input,
        )

    if classify_clicked:
        try:
            with st.spinner("Memproses teks dan menjalankan prediksi model LSTM..."):
                result = predict_topic(user_text, artifacts)
            st.session_state["latest_result"] = result
            preview = result.raw_text.strip().replace("\n", " ")
            if len(preview) > 75:
                preview = preview[:75] + "..."
            st.session_state["history"].append(
                {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "predicted_label": result.predicted_label,
                    "predicted_probability": result.predicted_probability,
                    "preview": preview,
                }
            )
        except PreprocessingValidationError as exc:
            st.session_state["latest_result"] = None
            st.warning(str(exc))
        except PredictionExecutionError as exc:
            st.session_state["latest_result"] = None
            st.error(str(exc))
        except Exception as exc:
            st.session_state["latest_result"] = None
            st.error(f"Terjadi kesalahan tak terduga saat melakukan prediksi: {exc}")

    if st.session_state.get("latest_result") is not None:
        st.divider()
        render_prediction_result(st.session_state["latest_result"])


if __name__ == "__main__":
    main()
