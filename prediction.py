"""Model loading and LSTM prediction module for Indonesian news topic classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

from preprocessing import (
    PreprocessingResult,
    PreprocessingValidationError,
    analyze_preprocessing,
    build_stemmer,
    prepare_stop_words,
)

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"

ARTIFACT_FILENAMES = {
    "model": "model_lstm_berita.keras",
    "tokenizer": "tokenizer_berita.json",
    "label_encoder": "label_encoder_berita.joblib",
    "config": "config_preprocessing_berita.joblib",
}


class ModelArtifactNotFoundError(FileNotFoundError):
    """Raised when one or more required model artifacts are missing."""


class PredictionExecutionError(RuntimeError):
    """Raised when loading artifacts or executing model inference fails."""


@dataclass
class ModelArtifacts:
    """Loaded model, tokenizer, label encoder, and preprocessing config."""

    model: Any
    tokenizer: Any
    label_encoder: Any
    config: Dict[str, Any]
    max_len: int
    max_vocab: int
    embedding_dim: int
    class_names: List[str]
    normalization_dict: Dict[str, str]
    stop_words: set[str]
    stemmer: Any


@dataclass
class PredictionResult:
    """Prediction output returned to the UI or caller."""

    raw_text: str
    cleaned_text: str
    predicted_label: str
    predicted_probability: float
    probabilities_df: pd.DataFrame
    sequence_token_count: int
    oov_token_count: int
    preprocessing_details: PreprocessingResult


def resolve_artifact_paths(models_dir: Optional[Path | str] = None) -> Dict[str, Path]:
    """Return expected file paths for all model and preprocessing artifacts."""
    base_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    return {key: base_dir / filename for key, filename in ARTIFACT_FILENAMES.items()}


def load_artifacts(models_dir: Optional[Path | str] = None) -> ModelArtifacts:
    """Load trained Keras model, tokenizer JSON, label encoder, and preprocessing config."""
    paths = resolve_artifact_paths(models_dir)
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        missing_list = ", ".join(missing)
        raise ModelArtifactNotFoundError(
            f"Artefak model tidak ditemukan: {missing_list}. "
            "Pastikan seluruh file model berada di folder models/."
        )

    try:
        model = tf.keras.models.load_model(paths["model"], compile=False)
        with open(paths["tokenizer"], "r", encoding="utf-8") as f:
            tokenizer = tokenizer_from_json(f.read())

        label_encoder = joblib.load(paths["label_encoder"])
        config = joblib.load(paths["config"])
    except Exception as exc:
        raise PredictionExecutionError(
            f"Gagal memuat artefak model atau konfigurasi preprocessing: {exc}"
        ) from exc

    if not hasattr(label_encoder, "classes_") or len(label_encoder.classes_) == 0:
        raise PredictionExecutionError("Label encoder tidak memiliki daftar kelas yang valid.")

    class_names = [str(c) for c in label_encoder.classes_]
    max_len = int(config["max_len"])
    max_vocab = int(config["max_vocab"])
    embedding_dim = int(config["embedding_dim"])
    normalization_dict = dict(config["normalization_dict"])
    stop_words = prepare_stop_words(config["stop_words"])

    # Validate consistency between loaded model and metadata.
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        output_shape = output_shape[0]
    model_num_classes = int(output_shape[-1])
    if model_num_classes != len(class_names):
        raise PredictionExecutionError(
            f"Jumlah output model ({model_num_classes}) tidak sesuai dengan jumlah kelas pada label encoder ({len(class_names)})."
        )

    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if input_shape[-1] is not None and int(input_shape[-1]) != max_len:
        raise PredictionExecutionError(
            f"Panjang sequence input model ({input_shape[-1]}) tidak sesuai dengan MAX_LEN ({max_len})."
        )

    return ModelArtifacts(
        model=model,
        tokenizer=tokenizer,
        label_encoder=label_encoder,
        config=config,
        max_len=max_len,
        max_vocab=max_vocab,
        embedding_dim=embedding_dim,
        class_names=class_names,
        normalization_dict=normalization_dict,
        stop_words=stop_words,
        stemmer=build_stemmer(),
    )


def texts_to_padded_sequences(texts: Sequence[str], tokenizer: Any, max_len: int) -> np.ndarray:
    """Convert preprocessed texts into post-padded integer sequences matching the notebook."""
    sequences = tokenizer.texts_to_sequences(list(texts))
    return pad_sequences(
        sequences,
        maxlen=max_len,
        padding="post",
        truncating="post",
    )


def predict_topic(text: str, artifacts: ModelArtifacts) -> PredictionResult:
    """Preprocess an Indonesian news article and predict its topic probabilities."""
    prep_result = analyze_preprocessing(
        text=text,
        normalization_dict=artifacts.normalization_dict,
        stop_words=artifacts.stop_words,
        stemmer=artifacts.stemmer,
    )

    try:
        sequences = artifacts.tokenizer.texts_to_sequences([prep_result.clean_text])
        raw_seq = sequences[0] if sequences else []
        padded = pad_sequences(
            sequences,
            maxlen=artifacts.max_len,
            padding="post",
            truncating="post",
        )
        probabilities = artifacts.model.predict(padded, verbose=0)[0]
    except PreprocessingValidationError:
        raise
    except Exception as exc:
        raise PredictionExecutionError(
            f"Terjadi kesalahan saat menjalankan prediksi model LSTM: {exc}"
        ) from exc

    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape[0] != len(artifacts.class_names):
        raise PredictionExecutionError(
            "Jumlah probabilitas hasil prediksi tidak sesuai dengan jumlah kategori pada label encoder."
        )

    predicted_index = int(np.argmax(probabilities))
    predicted_label = artifacts.class_names[predicted_index]
    predicted_probability = float(probabilities[predicted_index])

    probabilities_df = (
        pd.DataFrame(
            {
                "Kategori": artifacts.class_names,
                "Probabilitas": probabilities,
            }
        )
        .sort_values("Probabilitas", ascending=False)
        .reset_index(drop=True)
    )
    probabilities_df["Persentase"] = probabilities_df["Probabilitas"] * 100.0

    oov_token = getattr(artifacts.tokenizer, "oov_token", None)
    oov_index = artifacts.tokenizer.word_index.get(oov_token) if oov_token else None
    oov_count = sum(1 for idx in raw_seq if oov_index is not None and idx == oov_index)

    return PredictionResult(
        raw_text=prep_result.raw_text,
        cleaned_text=prep_result.clean_text,
        predicted_label=predicted_label,
        predicted_probability=predicted_probability,
        probabilities_df=probabilities_df,
        sequence_token_count=min(len(raw_seq), artifacts.max_len),
        oov_token_count=oov_count,
        preprocessing_details=prep_result,
    )
