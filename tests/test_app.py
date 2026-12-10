"""Automated verification tests for preprocessing, model loading, and LSTM prediction."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from prediction import (
    ModelArtifactNotFoundError,
    load_artifacts,
    predict_topic,
    texts_to_padded_sequences,
)
from preprocessing import (
    EmptyAfterPreprocessingError,
    EmptyInputError,
    SymbolOnlyInputError,
    preprocess_text,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


@pytest.fixture(scope="module")
def artifacts():
    """Load real trained artifacts once for the test module."""
    return load_artifacts(MODELS_DIR)


def test_artifacts_loaded_and_valid(artifacts):
    """1. All 4 artifacts load cleanly without retraining and match model shapes."""
    assert artifacts.model is not None
    assert artifacts.tokenizer is not None
    assert artifacts.label_encoder is not None
    assert len(artifacts.class_names) == len(artifacts.label_encoder.classes_)
    assert artifacts.max_len > 0
    assert artifacts.embedding_dim == 128

    output_shape = artifacts.model.output_shape
    assert output_shape[-1] == len(artifacts.class_names)


def test_missing_artifact_raises_clear_error(tmp_path):
    """Missing model artifacts raise ModelArtifactNotFoundError."""
    with pytest.raises(ModelArtifactNotFoundError):
        load_artifacts(tmp_path)


def test_preprocessing_steps_and_negations(artifacts):
    """2. Preprocessing runs case folding, cleaning, normalization, stopword removal, stemming, and keeps negations."""
    raw = (
        "<b>Berita!</b> Cek https://example.com dan email redaksi@contoh.co.id: "
        "Tim yg bertanding tdk pernah menyerah dan bukan tanpa alasan belum menang."
    )
    cleaned = preprocess_text(
        raw,
        normalization_dict=artifacts.normalization_dict,
        stop_words=artifacts.stop_words,
        stemmer=artifacts.stemmer,
    )
    assert "http" not in cleaned
    assert "redaksi" not in cleaned
    assert "<b>" not in cleaned
    assert "yg" not in cleaned
    assert "tdk" not in cleaned
    for neg in ("tidak", "bukan", "tanpa", "belum"):
        assert neg in cleaned.split()


def test_validation_errors():
    """Validation catches empty text, symbol/URL-only text, and stopword-only text."""
    with pytest.raises(EmptyInputError):
        from preprocessing import analyze_preprocessing

        analyze_preprocessing("   ")

    with pytest.raises(SymbolOnlyInputError):
        from preprocessing import analyze_preprocessing

        analyze_preprocessing("!!! ??? https://contoh.id <div></div> a@b.com")

    with pytest.raises(EmptyAfterPreprocessingError):
        from preprocessing import analyze_preprocessing

        analyze_preprocessing("yang dan di ke dari untuk pada")


def test_tokenizer_and_padding_match_model_input(artifacts):
    """3 & 4. Tokenizer converts text to sequences and padding matches model input length."""
    sample = "timnas indonesia cetak gol menang tanding sepak bola"
    padded = texts_to_padded_sequences([sample], artifacts.tokenizer, artifacts.max_len)
    assert padded.shape == (1, artifacts.max_len)
    assert padded.dtype in (np.int32, np.int64)


def test_prediction_probabilities_and_sorting(artifacts):
    """5, 6, 7. Model outputs probabilities matching class count, summing to ~1.0, sorted descending."""
    sample = (
        "Timnas Indonesia berhasil meraih kemenangan dalam pertandingan sepak bola "
        "setelah mencetak gol pada babak kedua."
    )
    result = predict_topic(sample, artifacts)
    probs = result.probabilities_df["Probabilitas"].to_numpy()

    assert len(probs) == len(artifacts.class_names)
    assert np.isclose(probs.sum(), 1.0, atol=1e-4)
    assert list(probs) == sorted(list(probs), reverse=True)
    assert result.predicted_label == result.probabilities_df.iloc[0]["Kategori"]
    assert np.isclose(result.predicted_probability, probs[0])


def test_multiple_news_categories(artifacts):
    """8. Predict several news examples across distinct topics."""
    samples = [
        "Timnas Indonesia menang telak dalam laga kualifikasi piala dunia sepak bola di stadion utama.",
        "IHSG ditutup menguat seiring kenaikan saham perbankan dan laporan inflasi ekonomi nasional.",
        "Perusahaan teknologi meluncurkan ponsel pintar baru dengan prosesor cepat dan sistem operasi terbaru.",
        "Produsen otomotif merilis mobil listrik terbaru dengan baterai jarak tempuh empat ratus kilometer.",
        "Pemerintah dan DPR menggelar rapat koordinasi terkait kebijakan pelayanan publik di Jakarta.",
    ]
    for text in samples:
        res = predict_topic(text, artifacts)
        assert res.predicted_label in artifacts.class_names
        assert 0.0 < res.predicted_probability <= 1.0


def test_no_retraining_and_notebook_equivalence(artifacts):
    """9 & 10. Prediction matches direct notebook pipeline execution identically."""
    sample = (
        "Timnas Indonesia berhasil meraih kemenangan dalam pertandingan sepak bola "
        "setelah mencetak gol pada babak kedua."
    )

    # Notebook-style inline prediction using the exact saved artifacts
    vocab_size_before = len(artifacts.tokenizer.word_index)
    cleaned_nb = preprocess_text(
        sample,
        normalization_dict=artifacts.normalization_dict,
        stop_words=artifacts.stop_words,
        stemmer=artifacts.stemmer,
    )
    seq_nb = artifacts.tokenizer.texts_to_sequences([cleaned_nb])
    pad_nb = tf.keras.preprocessing.sequence.pad_sequences(
        seq_nb, maxlen=artifacts.max_len, padding="post", truncating="post"
    )
    raw_model = tf.keras.models.load_model(MODELS_DIR / "model_lstm_berita.keras")
    probs_nb = raw_model.predict(pad_nb, verbose=0)[0]
    pred_nb = artifacts.class_names[int(np.argmax(probs_nb))]

    app_result = predict_topic(sample, artifacts)
    vocab_size_after = len(artifacts.tokenizer.word_index)

    assert vocab_size_before == vocab_size_after
    assert app_result.cleaned_text == cleaned_nb
    assert app_result.predicted_label == pred_nb

    app_probs_by_class = dict(
        zip(
            app_result.probabilities_df["Kategori"],
            app_result.probabilities_df["Probabilitas"],
        )
    )
    for idx, cls_name in enumerate(artifacts.class_names):
        assert np.isclose(app_probs_by_class[cls_name], float(probs_nb[idx]), atol=1e-6)
