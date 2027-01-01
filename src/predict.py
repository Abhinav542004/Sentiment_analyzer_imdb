"""Inference utilities and CLI for the fine-tuned sentiment classifier."""

import argparse
import html
import inspect
import json
import os
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_ID = "Abhik542004/imdb-distilbert-sentiment"
DEFAULT_ONNX_MODEL_ID = "Abhik542004/imdb-distilbert-sentiment-onnx"
MODEL_ID_ENV_VAR = "SENTIMENT_MODEL_ID"
ONNX_MODEL_ID_ENV_VAR = "SENTIMENT_ONNX_MODEL_ID"
ONNX_MODEL_FILENAME = "model_int8.onnx"
DEFAULT_MAX_LENGTH = 256

HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")
HUB_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def is_hub_model_id(model_source: Path | str) -> bool:
    """Return True when ``model_source`` looks like a Hugging Face repo id."""
    source = str(model_source)
    return not Path(source).expanduser().is_dir() and bool(
        HUB_REPO_ID_RE.match(source)
    )


def resolve_model_source(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    model_id: str | None = None,
) -> Path | str:
    """Choose which model to load: local checkpoint first, then Hub.

    Args:
        model_dir: Local directory that may contain a trained checkpoint.
        model_id: Optional Hugging Face model repo id override.

    Returns:
        The local checkpoint directory when it contains ``config.json``;
        otherwise the Hub model id from ``model_id``, the
        ``SENTIMENT_MODEL_ID`` environment variable, or
        ``DEFAULT_MODEL_ID``.
    """
    local_dir = Path(model_dir).expanduser()
    if (local_dir / "config.json").exists():
        return local_dir
    return model_id or os.environ.get(MODEL_ID_ENV_VAR) or DEFAULT_MODEL_ID


@dataclass(frozen=True)
class SentimentPrediction:
    """Structured sentiment prediction result for a single input text."""

    text: str
    label: str
    label_id: int
    confidence: float
    probabilities: dict[str, float]


def normalize_text(text: str) -> str:
    """Clean raw HTML tags and extra whitespace to match training inputs."""
    cleaned = html.unescape(text)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


class SentimentPredictor:
    """Loads a saved Hugging Face classifier and runs sentiment inference."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: str | None = None,
    ) -> None:
        """Initialize tokenizer and model from a local dir or Hub repo id.

        Args:
            model_dir: Local directory containing saved model weights and
                tokenizer, or a Hugging Face Hub model id such as
                ``"Abhik542004/imdb-distilbert-sentiment"``.
            max_length: Maximum token length for truncation.
            device: Explicit torch device (e.g., ``"cuda"`` or ``"cpu"``).
                Defaults to CUDA when available.

        Raises:
            FileNotFoundError: If a local ``model_dir`` or its
                ``config.json`` is missing.
        """
        self.model_source = str(model_dir)
        local_path = Path(self.model_source).expanduser()
        self.model_dir: Path | None = None

        if local_path.is_dir():
            self.model_dir = local_path
            if not (local_path / "config.json").exists():
                raise FileNotFoundError(
                    f"No trained model found in {local_path}. "
                    "Run `python src/train.py` first."
                )
            source: Path | str = local_path
        elif is_hub_model_id(self.model_source):
            source = self.model_source
        else:
            raise FileNotFoundError(
                f"No trained model found in {local_path}. "
                "Run `python src/train.py` first, or point to a "
                "Hugging Face model id."
            )

        target_device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(target_device)
        self.max_length = max_length
        self.backend = "torch"
        self.onnx_model_id: str | None = None
        self.model = None
        self._onnx_session = None
        self._onnx_input_names: set[str] = set()

        if is_hub_model_id(source):
            onnx_repo_id = os.environ.get(
                ONNX_MODEL_ID_ENV_VAR, DEFAULT_ONNX_MODEL_ID
            )
            if onnx_repo_id:
                try:
                    self._load_onnx(onnx_repo_id)
                    return
                except Exception as exc:  # noqa: BLE001 - fall back to PyTorch
                    warnings.warn(
                        f"Could not load ONNX model '{onnx_repo_id}' "
                        f"({exc}); falling back to PyTorch.",
                        stacklevel=2,
                    )

        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source,
            low_cpu_mem_usage=True,
            dtype=torch.float32,
        ).to(self.device)
        self.model.eval()

        raw_id2label = getattr(self.model.config, "id2label", None) or {
            0: "Negative",
            1: "Positive",
        }
        self.id2label = {int(k): str(v) for k, v in raw_id2label.items()}

    def _load_onnx(self, repo_id: str) -> None:
        """Load the quantized ONNX model and tokenizer from a Hub repo."""
        import onnxruntime as ort

        model_path = hf_hub_download(
            repo_id=repo_id, filename=ONNX_MODEL_FILENAME
        )
        config_path = hf_hub_download(repo_id=repo_id, filename="config.json")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        raw_id2label = config.get("id2label") or {
            0: "Negative",
            1: "Positive",
        }

        self.tokenizer = AutoTokenizer.from_pretrained(repo_id)
        self._onnx_session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self._onnx_input_names = {
            item.name for item in self._onnx_session.get_inputs()
        }
        self.device = torch.device("cpu")
        self.onnx_model_id = repo_id
        self.backend = "onnx"
        self.id2label = {int(k): str(v) for k, v in raw_id2label.items()}

    def _build_predictions(
        self,
        texts: Sequence[str],
        probs: np.ndarray,
    ) -> list[SentimentPrediction]:
        """Convert a batch of class probabilities into prediction objects."""
        results: list[SentimentPrediction] = []
        for text_item, prob_row in zip(texts, probs):
            label_id = int(np.argmax(prob_row))
            label = self.id2label.get(label_id, str(label_id))
            confidence = float(prob_row[label_id])
            prob_map = {
                self.id2label.get(idx, str(idx)): float(val)
                for idx, val in enumerate(prob_row)
            }
            results.append(
                SentimentPrediction(
                    text=text_item,
                    label=label,
                    label_id=label_id,
                    confidence=confidence,
                    probabilities=prob_map,
                )
            )
        return results

    def predict(self, text: str) -> SentimentPrediction:
        """Predict sentiment for a single review string."""
        if not isinstance(text, str) or not normalize_text(text):
            raise ValueError("Input text must be a non-empty string.")
        return self.predict_batch([text])[0]

    @torch.inference_mode()
    def predict_batch(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        *,
        normalized: bool = False,
    ) -> list[SentimentPrediction]:
        """Predict sentiment for a sequence of review strings.

        Args:
            texts: Sequence of non-empty input strings.
            batch_size: Number of inputs processed per forward pass.
            normalized: Set True when ``texts`` were already passed through
                ``normalize_text`` to skip repeated cleaning.

        Returns:
            List of ``SentimentPrediction`` instances matching ``texts``.

        Raises:
            ValueError: If ``texts`` is empty or contains blank strings.
        """
        if not texts:
            raise ValueError("texts must contain at least one item.")

        cleaned_texts = (
            list(texts)
            if normalized
            else [normalize_text(item) for item in texts]
        )
        if any(not item for item in cleaned_texts):
            raise ValueError("All input texts must be non-empty.")

        results: list[SentimentPrediction] = []
        for start in range(0, len(cleaned_texts), batch_size):
            chunk = cleaned_texts[start : start + batch_size]
            if self.backend == "onnx":
                encoded_np = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="np",
                )
                feed = {
                    key: np.asarray(value)
                    for key, value in encoded_np.items()
                    if key in self._onnx_input_names
                }
                logits = self._onnx_session.run(None, feed)[0]
                shifted = logits - logits.max(axis=-1, keepdims=True)
                exp_logits = np.exp(shifted)
                probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)
            else:
                encoded = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                accepted = set(
                    inspect.signature(self.model.forward).parameters
                )
                encoded = {
                    key: value.to(self.device)
                    for key, value in encoded.items()
                    if key in accepted
                }
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

            results.extend(self._build_predictions(chunk, probs))

        return results


def predict_dataframe(
    df: pd.DataFrame,
    text_column: str,
    predictor: SentimentPredictor,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Append sentiment predictions and class probabilities to a DataFrame.

    Args:
        df: Input DataFrame containing a text column to score.
        text_column: Name of the column containing review texts.
        predictor: Loaded ``SentimentPredictor`` instance.
        batch_size: Batch size passed to ``predictor.predict_batch``.

    Returns:
        Copy of ``df`` with ``predicted_sentiment``, ``confidence``,
        ``prob_positive``, and ``prob_negative`` columns appended.

    Raises:
        ValueError: If ``df`` is empty or ``text_column`` does not exist.
    """
    if df.empty:
        raise ValueError("Uploaded CSV contains no rows.")
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' was not found in CSV.")

    result_df = df.copy()
    raw_texts = result_df[text_column].fillna("").astype(str).tolist()
    normalized = [normalize_text(item) for item in raw_texts]

    valid_indices = [idx for idx, text in enumerate(normalized) if text]
    labels: list[str] = ["Skipped (empty)"] * len(result_df)
    confidences: list[float | None] = [None] * len(result_df)
    pos_probs: list[float | None] = [None] * len(result_df)
    neg_probs: list[float | None] = [None] * len(result_df)

    if valid_indices:
        valid_texts = [normalized[idx] for idx in valid_indices]
        predictions = predictor.predict_batch(
            valid_texts,
            batch_size=batch_size,
            normalized=True,
        )
        for row_idx, pred in zip(valid_indices, predictions):
            labels[row_idx] = pred.label
            confidences[row_idx] = pred.confidence
            pos_probs[row_idx] = pred.probabilities.get("Positive", 0.0)
            neg_probs[row_idx] = pred.probabilities.get("Negative", 0.0)

    result_df["predicted_sentiment"] = labels
    result_df["confidence"] = confidences
    result_df["prob_positive"] = pos_probs
    result_df["prob_negative"] = neg_probs
    return result_df


def load_training_metrics(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
) -> dict[str, float | int | str] | None:
    """Load saved evaluation metrics JSON for a local or Hub checkpoint."""
    source = str(model_dir)
    metrics_path = Path(source).expanduser() / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    if not is_hub_model_id(source):
        return None
    try:
        downloaded = hf_hub_download(repo_id=source, filename="metrics.json")
        return json.loads(Path(downloaded).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - metrics are optional
        return None


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for sentiment inference."""
    parser = argparse.ArgumentParser(
        description="Run sentiment prediction on input text."
    )
    parser.add_argument(
        "text",
        type=str,
        help="Input review text to classify.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(resolve_model_source()),
        help=(
            "Local directory containing the fine-tuned model, or a Hugging "
            f"Face model id (default: local models/ if present, else "
            f"{DEFAULT_MODEL_ID})."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Run CLI sentiment inference."""
    args = parse_args()
    predictor = SentimentPredictor(model_dir=args.model_dir)
    prediction = predictor.predict(args.text)
    print(f"Sentiment  : {prediction.label}")
    print(f"Confidence : {prediction.confidence:.2%}")
    print(f"Scores     : {prediction.probabilities}")


if __name__ == "__main__":
    main()
