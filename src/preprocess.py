"""Data preprocessing pipeline for the IMDB sentiment analysis dataset.

Loads a balanced subset of the Hugging Face ``imdb`` dataset, cleans raw
HTML and whitespace from review text, and writes an 80/20 stratified
train-test split to ``data/train.csv`` and ``data/test.csv``.
"""

import argparse
import html
import logging
from pathlib import Path
import re

from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger(__name__)

DEFAULT_DATASET_NAME = "stanfordnlp/imdb"
DEFAULT_NUM_SAMPLES = 5000
DEFAULT_TEST_SIZE = 0.2
DEFAULT_SEED = 42
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Strip HTML tags, unescape entities, and normalize whitespace.

    Args:
        text: Raw review text string.

    Returns:
        Cleaned single-line review text.
    """
    if not isinstance(text, str):
        return ""

    # Unescape HTML entities first so entity-encoded tags are also stripped.
    cleaned = html.unescape(text)
    # Replace tags with spaces so adjacent words around <br /> do not merge.
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def load_balanced_imdb_subset(
    num_samples: int = DEFAULT_NUM_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Load a balanced binary-class subset from the IMDB training split.

    Args:
        num_samples: Total number of rows to sample (must be positive and
            even so negative and positive classes remain balanced).
        seed: Random seed for reproducible sampling and shuffling.

    Returns:
        DataFrame with ``text`` and ``label`` columns.

    Raises:
        ValueError: If ``num_samples`` is not a positive even integer or
            exceeds available samples per class.
    """
    if num_samples <= 0 or num_samples % 2 != 0:
        raise ValueError("num_samples must be a positive even integer.")

    per_class = num_samples // 2
    LOGGER.info(
        "Loading %s dataset from Hugging Face Hub...",
        DEFAULT_DATASET_NAME,
    )
    dataset = load_dataset(DEFAULT_DATASET_NAME, split="train")
    full_df = dataset.to_pandas()[["text", "label"]]

    # Sample each label separately because the raw IMDB split is sorted by
    # label; slicing directly would skew class balance.
    sampled_parts: list[pd.DataFrame] = []
    for label_value in (0, 1):
        class_df = full_df[full_df["label"] == label_value]
        if len(class_df) < per_class:
            raise ValueError(
                f"Requested {per_class} rows for label {label_value}, "
                f"but only {len(class_df)} are available."
            )
        sampled_parts.append(
            class_df.sample(n=per_class, random_state=seed)
        )

    balanced_df = (
        pd.concat(sampled_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    LOGGER.info(
        "Sampled %d balanced rows (label counts: %s).",
        len(balanced_df),
        balanced_df["label"].value_counts().to_dict(),
    )
    return balanced_df


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean review text and drop rows that become empty after cleaning.

    Args:
        df: Input DataFrame containing ``text`` and ``label`` columns.

    Returns:
        Cleaned DataFrame with integer labels and non-empty text.
    """
    processed = df.copy()
    processed["text"] = processed["text"].map(clean_text)
    processed["label"] = processed["label"].astype(int)

    initial_count = len(processed)
    processed = processed[processed["text"].str.len() > 0].reset_index(
        drop=True
    )
    dropped = initial_count - len(processed)
    if dropped > 0:
        LOGGER.warning("Dropped %d empty rows after text cleaning.", dropped)

    return processed


def split_and_save(
    df: pd.DataFrame,
    output_dir: Path = DEFAULT_DATA_DIR,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[Path, Path]:
    """Perform a stratified train-test split and save CSV files.

    Args:
        df: Cleaned DataFrame containing ``text`` and ``label`` columns.
        output_dir: Directory where ``train.csv`` and ``test.csv`` are saved.
        test_size: Fraction of rows allocated to the test split.
        seed: Random seed for reproducible splitting.

    Returns:
        Tuple of ``(train_path, test_path)``.

    Raises:
        ValueError: If ``test_size`` is not strictly between 0 and 1.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0.0 and 1.0.")

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    LOGGER.info(
        "Saved %d train rows (counts: %s) to %s",
        len(train_df),
        train_df["label"].value_counts().to_dict(),
        train_path,
    )
    LOGGER.info(
        "Saved %d test rows (counts: %s) to %s",
        len(test_df),
        test_df["label"].value_counts().to_dict(),
        test_path,
    )
    return train_path, test_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for dataset preprocessing."""
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a balanced, cleaned IMDB subset and save stratified "
            "train/test CSV splits."
        )
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help="Total balanced rows to sample from IMDB (default: 5000).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Proportion of rows reserved for the test split (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for sampling and splitting (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Output directory for train.csv and test.csv.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the end-to-end preprocessing pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()

    raw_df = load_balanced_imdb_subset(
        num_samples=args.num_samples,
        seed=args.seed,
    )
    cleaned_df = preprocess_dataframe(raw_df)
    split_and_save(
        df=cleaned_df,
        output_dir=args.output_dir,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
