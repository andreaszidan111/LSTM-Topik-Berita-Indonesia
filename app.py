"""Streamlit web application for Indonesian News Topic Classification using LSTM."""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go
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

MODEL_EVALUATION: Dict[str, object] = {
    "test_samples": 1694,
    "clean_dataset_samples": 8466,
    "test_loss": 0.2826,
    "accuracy": 0.9138,
    "macro_precision": 0.8928,
    "macro_recall": 0.8873,
    "macro_f1": 0.8898,
    "weighted_precision": 0.9150,
    "weighted_recall": 0.9138,
    "weighted_f1": 0.9142,
    "per_class": [
        {"Kategori": "bisnis", "Precision": 0.8414, "Recall": 0.8868, "F1-score": 0.8635, "Support": 371},
        {"Kategori": "bola", "Precision": 0.9757, "Recall": 0.9574, "F1-score": 0.9665, "Support": 587},
        {"Kategori": "news", "Precision": 0.9123, "Recall": 0.9072, "F1-score": 0.9098, "Support": 539},
        {"Kategori": "otomotif", "Precision": 0.8462, "Recall": 0.8250, "F1-score": 0.8354, "Support": 40},
        {"Kategori": "tekno", "Precision": 0.8882, "Recall": 0.8599, "F1-score": 0.8738, "Support": 157},
    ],
}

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


@st.cache_data
def load_logo_base64(path: Path) -> str:
    """Read logo image as base64 string for unified header rendering."""
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def inject_custom_styles() -> None:
    """Apply clean, responsive styling across light and dark themes."""
    st.markdown(
        """
        <style>
        .main-header {
            display: flex;
            align-items: center;
            gap: 1.15rem;
            padding: 1.35rem 1.6rem;
            border-radius: 16px;
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 65%, #2563eb 100%);
            color: #f8fafc;
            margin-bottom: 0.9rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        }
        .main-header-logo {
            width: 64px;
            height: 64px;
            border-radius: 14px;
            flex-shrink: 0;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        }
        .main-header h1 {
            color: #ffffff;
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }
        .main-header p {
            color: #dbeafe;
            margin: 0;
            font-size: 0.95rem;
            line-height: 1.45;
        }
        .pred-card {
            padding: 1.15rem 1.35rem;
            border-radius: 14px;
            border: 1px solid rgba(37, 99, 235, 0.35);
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.10) 0%, rgba(59, 130, 246, 0.04) 100%);
            margin-bottom: 0.75rem;
        }
        .pred-eyebrow {
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.78;
        }
        .pred-label-row {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            flex-wrap: wrap;
            margin: 0.35rem 0 0.25rem 0;
        }
        .pred-label {
            font-size: 1.85rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #1d4ed8;
        }
        .pred-pill {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 700;
            background-color: #2563eb;
            color: #ffffff;
        }
        .pred-subtext {
            font-size: 0.92rem;
            opacity: 0.88;
        }
        .disclaimer-box {
            padding: 0.85rem 1.05rem;
            border-radius: 10px;
            border-left: 4px solid #f59e0b;
            background-color: rgba(245, 158, 11, 0.10);
            font-size: 0.90rem;
            margin: 0.5rem 0 1rem 0;
            line-height: 1.45;
        }
        .prep-step-label {
            font-size: 0.84rem;
            font-weight: 600;
            margin-top: 0.5rem;
            margin-bottom: 0.2rem;
        }
        @media (max-width: 640px) {
            .main-header {
                flex-direction: column;
                align-items: flex-start;
                padding: 1.1rem;
            }
            .main-header h1 {
                font-size: 1.35rem;
            }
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
    """Render unified banner header and active category pills."""
    logo_b64 = load_logo_base64(LOGO_PATH)
    logo_html = (
        f'<img class="main-header-logo" src="data:image/png;base64,{logo_b64}" alt="Logo LSTM Berita" />'
        if logo_b64
        else '<div style="font-size:2.4rem;">📰</div>'
    )

    st.markdown(
        f"""
        <div class="main-header">
            {logo_html}
            <div>
                <h1>Klasifikasi Topik Berita Berbahasa Indonesia Menggunakan LSTM</h1>
                <p>
                    Aplikasi web berbasis <strong>Deep Learning Long Short-Term Memory (LSTM)</strong>
                    untuk memprediksi kategori topik berita berbahasa Indonesia secara otomatis
                    berdasarkan model terlatih.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if artifacts is not None:
        categories_text = ", ".join(f"`{c}`" for c in artifacts.class_names)
        st.caption(
            f"Model aktif menggunakan metode Deep Learning LSTM dengan "
            f"**{len(artifacts.class_names)} kategori** dari label encoder: {categories_text}."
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

            with st.expander("Hasil Evaluasi Model", expanded=True):
                col_eval_1, col_eval_2 = st.columns(2)
                with col_eval_1:
                    st.metric("Test Accuracy", f"{float(MODEL_EVALUATION['accuracy']) * 100:.2f}%")
                    st.metric("Macro Precision", f"{float(MODEL_EVALUATION['macro_precision']) * 100:.2f}%")
                    st.metric("Macro F1-score", f"{float(MODEL_EVALUATION['macro_f1']) * 100:.2f}%")
                with col_eval_2:
                    st.metric("Test Loss", f"{float(MODEL_EVALUATION['test_loss']):.4f}")
                    st.metric("Macro Recall", f"{float(MODEL_EVALUATION['macro_recall']) * 100:.2f}%")
                    st.metric("Weighted F1", f"{float(MODEL_EVALUATION['weighted_f1']) * 100:.2f}%")

                st.markdown("**F1-score per Kategori:**")
                per_class_lines = "\n".join(
                    f"- `{row['Kategori']}`: F1 **{row['F1-score'] * 100:.2f}%** "
                    f"(P {row['Precision']:.4f} | R {row['Recall']:.4f} | n={row['Support']})"
                    for row in MODEL_EVALUATION["per_class"]
                )
                st.markdown(per_class_lines)
                st.caption(
                    f"Evaluasi pada **{MODEL_EVALUATION['test_samples']:,} data test set** "
                    "(20% *stratified split*, tanpa Random Oversampling). "
                    "Lihat tab **Hasil Evaluasi Model** di area utama untuk grafik & tabel lengkap."
                )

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


def build_probability_chart(result: PredictionResult) -> go.Figure:
    """Create a clean, readable horizontal bar chart sorted highest to lowest."""
    chart_df = result.probabilities_df.copy()
    categories = chart_df["Kategori"].tolist()
    percentages = chart_df["Persentase"].tolist()
    raw_probs = chart_df["Probabilitas"].tolist()

    colors = ["#2563EB" if idx == 0 else "#94A3B8" for idx in range(len(categories))]
    labels = [f" {pct:.2f}%" for pct in percentages]

    fig = go.Figure(
        go.Bar(
            x=percentages,
            y=categories,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=labels,
            textposition="outside",
            textfont=dict(size=13),
            cliponaxis=False,
            customdata=raw_probs,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Probabilitas: %{x:.2f}%<br>"
                "Skor desimal: %{customdata:.6f}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        yaxis=dict(
            autorange="reversed",
            title="",
            fixedrange=True,
            tickfont=dict(size=13),
        ),
        xaxis=dict(
            title="Probabilitas (%)",
            range=[0, 118],
            tickvals=[0, 25, 50, 75, 100],
            ticksuffix="%",
            fixedrange=True,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.22)",
            zeroline=False,
        ),
        height=max(260, 52 * len(categories) + 70),
        margin=dict(l=12, r=36, t=12, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        bargap=0.34,
    )
    return fig


def render_prediction_result(result: PredictionResult, artifacts: ModelArtifacts) -> None:
    """Display classification output, metrics, sorted bar chart, table, and preprocessing trace."""
    st.subheader("Hasil Klasifikasi Topik Berita")

    probs_df = result.probabilities_df
    has_runner_up = len(probs_df) >= 2
    runner_up_label = str(probs_df.iloc[1]["Kategori"]) if has_runner_up else "-"
    runner_up_prob = float(probs_df.iloc[1]["Probabilitas"]) if has_runner_up else 0.0
    margin_pct = (result.predicted_probability - runner_up_prob) * 100.0

    col_pred, col_margin, col_tokens = st.columns([2.2, 1.1, 1.1], vertical_alignment="center")
    with col_pred:
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-eyebrow">Kategori Prediksi Utama</div>
                <div class="pred-label-row">
                    <span class="pred-label">{result.predicted_label}</span>
                    <span class="pred-pill">{result.predicted_probability * 100:.2f}%</span>
                </div>
                <div class="pred-subtext">
                    Dipilih sebagai kategori dengan probabilitas tertinggi dari {len(artifacts.class_names)} kelas.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_margin:
        st.metric(
            label="Selisih dengan Peringkat #2",
            value=f"+{margin_pct:.2f}%",
            delta=f"vs {runner_up_label} ({runner_up_prob * 100:.2f}%)" if has_runner_up else None,
            delta_color="off",
        )
    with col_tokens:
        st.metric(
            label="Token Masuk Sequence",
            value=f"{result.sequence_token_count} / {artifacts.max_len}",
            delta=f"OOV (<OOV>): {result.oov_token_count} token",
            delta_color="off",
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

    col_chart, col_table = st.columns([1.25, 1.0], vertical_alignment="top")
    with col_chart:
        st.markdown("**Grafik Probabilitas Setiap Kategori (Tertinggi ke Terendah)**")
        fig = build_probability_chart(result)
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )

    with col_table:
        st.markdown("**Tabel Probabilitas Seluruh Kategori**")
        display_df = probs_df.copy()
        display_df.insert(0, "Rank", range(1, len(display_df) + 1))
        st.dataframe(
            display_df[["Rank", "Kategori", "Persentase", "Probabilitas"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Rank": st.column_config.NumberColumn("#", format="%d", width="small"),
                "Kategori": st.column_config.TextColumn("Kategori", width="small"),
                "Persentase": st.column_config.ProgressColumn(
                    "Probabilitas (%)",
                    format="%.2f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "Probabilitas": st.column_config.NumberColumn(
                    "Skor",
                    format="%.6f",
                    width="small",
                ),
            },
        )
        total_prob = float(probs_df["Probabilitas"].sum())
        st.caption(f"Total probabilitas seluruh kategori: **{total_prob * 100:.2f}%**")

    with st.expander("Detail Tahapan Preprocessing & Representasi Sequence"):
        details = result.preprocessing_details
        st.markdown('<div class="prep-step-label">1. Setelah Case Folding & Cleaning</div>', unsafe_allow_html=True)
        st.code(details.cleaned_before_tokens, language="text")

        st.markdown('<div class="prep-step-label">2. Setelah Normalisasi & Stopword Removal (Negasi Dipertahankan)</div>', unsafe_allow_html=True)
        st.code(" ".join(details.tokens_after_stopword_removal), language="text")

        st.markdown('<div class="prep-step-label">3. Hasil Akhir Setelah Stemming Sastrawi (Masuk ke Tokenizer)</div>', unsafe_allow_html=True)
        st.code(result.cleaned_text, language="text")

        st.caption(
            f"Jumlah token masuk ke sequence model: **{result.sequence_token_count}** "
            f"(maksimum `MAX_LEN = {artifacts.max_len}`), token `<OOV>`: **{result.oov_token_count}**."
        )


def build_evaluation_chart(per_class_df: pd.DataFrame) -> go.Figure:
    """Create a grouped bar chart of Precision, Recall, and F1-score per category."""
    categories = per_class_df["Kategori"].tolist()
    metrics = [
        ("Precision", "#2563EB"),
        ("Recall", "#0EA5E9"),
        ("F1-score", "#10B981"),
    ]

    fig = go.Figure()
    for metric_name, color in metrics:
        percentages = (per_class_df[metric_name] * 100.0).tolist()
        fig.add_trace(
            go.Bar(
                name=metric_name,
                x=categories,
                y=percentages,
                marker_color=color,
                text=[f"{val:.2f}%" for val in percentages],
                textposition="outside",
                textfont=dict(size=11),
                cliponaxis=False,
                customdata=per_class_df[metric_name].tolist(),
                hovertemplate=(
                    f"<b>%{{x}}</b> — {metric_name}<br>"
                    "Persentase: %{y:.2f}%<br>"
                    "Skor desimal: %{customdata:.4f}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        xaxis=dict(title="Kategori Berita", fixedrange=True, tickfont=dict(size=13)),
        yaxis=dict(
            title="Skor (%)",
            range=[0, 112],
            tickvals=[0, 25, 50, 75, 100],
            ticksuffix="%",
            fixedrange=True,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.22)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=390,
        margin=dict(l=16, r=16, t=42, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        bargap=0.22,
        bargroupgap=0.08,
    )
    return fig


def render_model_evaluation() -> None:
    """Render full test-set evaluation metrics, chart, and classification report."""
    st.subheader("Evaluasi Model LSTM pada Test Set")
    st.caption(
        f"Evaluasi dilakukan pada **{MODEL_EVALUATION['test_samples']:,} data test set** "
        f"(20% *stratified split* dari {MODEL_EVALUATION['clean_dataset_samples']:,} artikel berita bersih; "
        "test set tidak melalui proses *Random Oversampling*)."
    )

    col_acc, col_loss, col_prec, col_rec, col_f1 = st.columns(5)
    col_acc.metric("Test Accuracy", f"{float(MODEL_EVALUATION['accuracy']) * 100:.2f}%", delta=f"{float(MODEL_EVALUATION['accuracy']):.4f}", delta_color="off")
    col_loss.metric("Test Loss", f"{float(MODEL_EVALUATION['test_loss']):.4f}")
    col_prec.metric("Macro Precision", f"{float(MODEL_EVALUATION['macro_precision']) * 100:.2f}%", delta=f"{float(MODEL_EVALUATION['macro_precision']):.4f}", delta_color="off")
    col_rec.metric("Macro Recall", f"{float(MODEL_EVALUATION['macro_recall']) * 100:.2f}%", delta=f"{float(MODEL_EVALUATION['macro_recall']):.4f}", delta_color="off")
    col_f1.metric("Macro F1-score", f"{float(MODEL_EVALUATION['macro_f1']) * 100:.2f}%", delta=f"{float(MODEL_EVALUATION['macro_f1']):.4f}", delta_color="off")

    per_class_df = pd.DataFrame(MODEL_EVALUATION["per_class"])
    summary_rows = pd.DataFrame(
        [
            {
                "Kategori": "accuracy",
                "Precision": None,
                "Recall": None,
                "F1-score": float(MODEL_EVALUATION["accuracy"]),
                "Support": int(MODEL_EVALUATION["test_samples"]),
            },
            {
                "Kategori": "macro avg",
                "Precision": float(MODEL_EVALUATION["macro_precision"]),
                "Recall": float(MODEL_EVALUATION["macro_recall"]),
                "F1-score": float(MODEL_EVALUATION["macro_f1"]),
                "Support": int(MODEL_EVALUATION["test_samples"]),
            },
            {
                "Kategori": "weighted avg",
                "Precision": float(MODEL_EVALUATION["weighted_precision"]),
                "Recall": float(MODEL_EVALUATION["weighted_recall"]),
                "F1-score": float(MODEL_EVALUATION["weighted_f1"]),
                "Support": int(MODEL_EVALUATION["test_samples"]),
            },
        ]
    )
    report_df = pd.concat([per_class_df, summary_rows], ignore_index=True)

    col_chart, col_table = st.columns([1.2, 1.0], vertical_alignment="top")
    with col_chart:
        st.markdown("**Perbandingan Precision, Recall, dan F1-score per Kategori**")
        st.plotly_chart(
            build_evaluation_chart(per_class_df),
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )
    with col_table:
        st.markdown("**Classification Report Lengkap**")
        st.dataframe(
            report_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Kategori": st.column_config.TextColumn("Kategori / Ringkasan"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "F1-score": st.column_config.NumberColumn("F1-score", format="%.4f"),
                "Support": st.column_config.NumberColumn("Support", format="%d"),
            },
        )
        st.caption(
            "Catatan: Kategori `bola` meraih F1-score tertinggi (`0.9665`, n=587), sedangkan "
            "`otomotif` memiliki jumlah sampel uji paling sedikit (`n=40`, F1-score `0.8354`)."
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

    tab_classify, tab_eval = st.tabs(["Klasifikasi Berita", "Hasil Evaluasi Model"])

    with tab_classify:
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
            height=180,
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
            render_prediction_result(st.session_state["latest_result"], artifacts)

    with tab_eval:
        render_model_evaluation()


if __name__ == "__main__":
    main()
