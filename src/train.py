"""Fine-tune a DistilBERT sentiment classifier on the preprocessed IMDB data.

Reads ``data/train.csv`` and ``data/test.csv``, trains a sequence
classification model on GPU (with mixed precision when CUDA is available)
or CPU, evaluates accuracy/F1 on the test set each epoch, and saves the
best checkpoint plus ``metrics.json`` into ``models/``.
"""

import argparse
import json
import logging
import random
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_NAME = "distilbert-base-uncased"

DEFAULT_EPOCHS = 3
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_LENGTH = 256
DEFAULT_LR = 2e-5
DEFAULT_SEED = 42

ID2LABEL = {0: "Negative", 1: "Positive"}
LABEL2ID = {"Negative": 0, "Positive": 1}


class SentimentDataset(Dataset):
    """Map-style dataset of pre-tokenized texts and integer labels."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: AutoTokenizer,
        max_length: int,
    ) -> None:
        """Tokenize all texts upfront for fast epoch iteration."""
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
        )
        self.labels = labels

    def __len__(self) -> int:
        """Return total number of examples."""
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, list[int] | int]:
        """Return tokenized features and label for a single index."""
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def set_seed(seed: int) -> None:
    """Set random seeds across Python and PyTorch for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_splits(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test CSV files and validate required columns."""
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing train.csv or test.csv in {data_dir}. "
            "Run `python src/preprocess.py` first."
        )

    train_df = pd.read_csv(train_path).dropna(subset=["text", "label"])
    test_df = pd.read_csv(test_path).dropna(subset=["text", "label"])
    train_df["text"] = train_df["text"].astype(str)
    test_df["text"] = test_df["text"].astype(str)
    train_df["label"] = train_df["label"].astype(int)
    test_df["label"] = test_df["label"].astype(int)
    return train_df, test_df


def build_dataloaders(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    max_length: int,
    batch_size: int,
) -> tuple[DataLoader, DataLoader]:
    """Create PyTorch DataLoaders with dynamic padding."""
    train_dataset = SentimentDataset(
        texts=train_df["text"].tolist(),
        labels=train_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )
    test_dataset = SentimentDataset(
        texts=test_df["text"].tolist(),
        labels=test_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


def resolve_amp_config(device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Return (use_amp, amp_dtype, use_grad_scaler) for the target device."""
    if device.type != "cuda":
        return False, torch.float32, False
    # Blackwell and Ampere+ GPUs support native bfloat16 without a GradScaler.
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Move all tensor values in a batch dictionary to ``device``."""
    return {
        key: val.to(device, non_blocking=True)
        for key, val in batch.items()
    }


def train_one_epoch(
    model: AutoModelForSequenceClassification,
    dataloader: DataLoader,
    optimizer: AdamW,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
) -> float:
    """Run one training epoch and return the average training loss."""
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        batch = move_batch_to_device(batch, device)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            outputs = model(**batch)
            loss = outputs.loss

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()
        total_loss += float(loss.item())

    return total_loss / max(len(dataloader), 1)


@torch.inference_mode()
def evaluate(
    model: AutoModelForSequenceClassification,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """Evaluate model on a validation/test DataLoader."""
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for batch in dataloader:
        labels = batch["labels"]
        batch = move_batch_to_device(batch, device)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            outputs = model(**batch)

        total_loss += float(outputs.loss.item())
        preds = outputs.logits.argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())

    return {
        "loss": total_loss / max(len(dataloader), 1),
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "f1": float(f1_score(all_labels, all_preds)),
        "precision": float(precision_score(all_labels, all_preds)),
        "recall": float(recall_score(all_labels, all_preds)),
    }


def save_artifacts(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    output_dir: Path,
    metrics: dict[str, float | int | str],
) -> None:
    """Save model weights, tokenizer files, and evaluation metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def train(args: argparse.Namespace) -> dict[str, float | int | str]:
    """Execute end-to-end model training and evaluation."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = resolve_amp_config(device)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    LOGGER.info(
        "Training on device=%s (amp=%s, dtype=%s)",
        device,
        use_amp,
        amp_dtype,
    )

    train_df, test_df = load_splits(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    train_loader, test_loader = build_dataloaders(
        train_df=train_df,
        test_df=test_df,
        tokenizer=tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * 0.1)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_f1 = -1.0
    best_metrics: dict[str, float | int | str] = {}

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
        )
        eval_metrics = evaluate(
            model=model,
            dataloader=test_loader,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        LOGGER.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | "
            "accuracy=%.4f | f1=%.4f",
            epoch,
            args.epochs,
            train_loss,
            eval_metrics["loss"],
            eval_metrics["accuracy"],
            eval_metrics["f1"],
        )

        if eval_metrics["f1"] > best_f1:
            best_f1 = eval_metrics["f1"]
            best_metrics = {
                "model_name": args.model_name,
                "best_epoch": epoch,
                "epochs": args.epochs,
                "max_length": args.max_length,
                "train_samples": len(train_df),
                "test_samples": len(test_df),
                **eval_metrics,
            }
            save_artifacts(
                model=model,
                tokenizer=tokenizer,
                output_dir=args.output_dir,
                metrics=best_metrics,
            )
            LOGGER.info(
                "Saved new best checkpoint to %s (f1=%.4f).",
                args.output_dir,
                best_f1,
            )

    return best_metrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for model training."""
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT on preprocessed IMDB sentiment data."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=(
            "Pretrained Hugging Face model name "
            "(default: distilbert-base-uncased)."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing train.csv and test.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Directory where the fine-tuned model is saved.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Number of training epochs (default: 3).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Training batch size (default: 16).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help="Maximum token sequence length (default: 256).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help="Learning rate for AdamW (default: 2e-5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the training CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    best_metrics = train(args)
    LOGGER.info("Training complete. Best metrics: %s", best_metrics)


if __name__ == "__main__":
    main()
