# Sentiment Analyzer

End-to-end text sentiment analysis project built with Hugging Face Transformers, PyTorch, scikit-learn, and Streamlit.

## Project Structure

```text
Sentiment_Analysis/
├── data/               # Preprocessed CSV datasets (gitignored)
├── notebooks/          # Exploratory data analysis and evaluation notebooks
├── src/
│   ├── preprocess.py   # Dataset loading, cleaning, and stratified splitting
│   ├── train.py        # DistilBERT fine-tuning and evaluation script
│   └── predict.py      # Inference utilities and CLI
├── app/
│   └── main.py         # Streamlit web application
├── deploy/
│   └── space/README.md # Hugging Face Space metadata and card
├── scripts/
│   └── deploy_hf.py    # Upload model + create/update the Docker Space
├── models/             # Saved model checkpoints (gitignored)
├── requirements.txt        # Cloud/runtime deps (CPU-only PyTorch, pinned)
├── requirements-local.txt  # Local dev + GPU training deps (CUDA 12.8 PyTorch)
├── Dockerfile              # Optional container image for any host
└── README.md
```

## Setup (Windows + NVIDIA RTX 5050)

1. Create and activate a virtual environment (Python 3.10–3.12 recommended for PyTorch CUDA wheels):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install local development + GPU training dependencies:

   ```powershell
   pip install -r requirements-local.txt
   ```

   `requirements-local.txt` pins CUDA 12.8 PyTorch and includes the training
   extras (`datasets`, `scikit-learn`). `requirements.txt` is the CPU-only
   pinned set used by Streamlit Community Cloud, Docker, and CI.

## Usage

### 1. Preprocess Dataset

Loads a 5,000-row balanced subset of the IMDB dataset, cleans HTML tags and whitespace, and creates an 80/20 stratified train/test split in `data/`:

```powershell
python src/preprocess.py
```

### 2. Train the Model

Fine-tunes `distilbert-base-uncased` on `data/train.csv` with mixed precision on CUDA and saves the best checkpoint to `models/`:

```powershell
python src/train.py
```

### 3. Run CLI Inference

```powershell
python src/predict.py "An unforgettable movie with great performances!"
```

### 4. Launch the Streamlit App

Supports both single-review analysis and batch CSV upload with downloadable predictions:

```powershell
streamlit run app/main.py
```

### 5. Explore EDA & Evaluation Notebook

Open `notebooks/01_eda_and_evaluation.ipynb` in your IDE (install `ipykernel` in `.venv` if prompted to select a Jupyter kernel):

```powershell
pip install ipykernel
```

## Model Metrics & Tuned Configuration

### Best Checkpoint Metrics (`models/metrics.json`)

Evaluated on the held-out 1,000-row stratified test split (`data/test.csv`) using `distilbert-base-uncased` (best checkpoint selected by F1 at epoch 3):

| Metric | Value |
| --- | --- |
| Validation Accuracy | `88.80%` |
| Validation F1 Score | `88.50%` |
| Validation Precision | `90.93%` |
| Validation Recall | `86.20%` |
| Validation Loss | `0.3598` |

### Per-Epoch Training Log

| Epoch | Train Loss | Val Loss | Val Accuracy | Val F1 |
| --- | --- | --- | --- | --- |
| 1 / 3 | `0.4395` | `0.3107` | `87.80%` | `88.22%` |
| 2 / 3 | `0.2123` | `0.3234` | `89.00%` | `88.49%` |
| 3 / 3 | `0.1265` | `0.3598` | `88.80%` | `88.50%` |

### Inference Evaluation (`notebooks/01_eda_and_evaluation.ipynb`)

Running full-precision (`float32`) inference via `src/predict.py` on `data/test.csv` (`1,000` reviews):

- **Test Accuracy**: `88.70%` (`113 / 1,000` misclassified)
- **Negative (`500` rows)**: Precision `0.8672`, Recall `0.9140`, F1 `0.8900`
- **Positive (`500` rows)**: Precision `0.9091`, Recall `0.8600`, F1 `0.8839`
- **Confusion Matrix (`Actual \ Predicted`)**:
  - `Negative`: `457` predicted Negative, `43` predicted Positive
  - `Positive`: `70` predicted Negative, `430` predicted Positive

### Key Tweaks & Hyperparameters

- **Balanced Subset (`src/preprocess.py`)**: `5,000` reviews (`2,500` Negative / `2,500` Positive) sampled from `stanfordnlp/imdb` with `seed=42`, HTML entities unescaped, HTML tags (e.g., `<br />`) stripped, whitespace normalized, and split `80/20` stratified (`4,000` train / `1,000` test).
- **Model & Tokenization (`src/train.py`)**: `distilbert-base-uncased` with `max_length=256` and `DataCollatorWithPadding` (dynamic batch padding).
- **Training Setup**: `epochs=3`, `batch_size=16` (train) / `32` (eval), `AdamW` (`lr=2e-5`, `weight_decay=0.01`), `10%` linear warmup + linear decay, gradient norm clipping at `1.0`.
- **GPU Acceleration**: Mixed precision (`torch.bfloat16` via `torch.amp.autocast`) on NVIDIA GeForce RTX 5050 Laptop GPU (`8.55 GB` VRAM, CUDA `12.8`).

## Deployment

Live app: <https://sentimentanalyzerimdb.streamlit.app/>

The app automatically loads the trained model in this order:

1. Local checkpoint in `models/` (if `models/config.json` exists)
2. Hugging Face model id from the `SENTIMENT_MODEL_ID` environment variable
3. Default Hub model id: `Abhik542004/imdb-distilbert-sentiment`

Trained weights are too large for plain GitHub, so they are hosted on the
Hugging Face Hub instead:
<https://huggingface.co/Abhik542004/imdb-distilbert-sentiment>.

When loading from the Hub, the app uses the INT8-quantized ONNX model
(<https://huggingface.co/Abhik542004/imdb-distilbert-sentiment-onnx>, ~67 MB,
~2× faster on CPU) and automatically falls back to the PyTorch checkpoint if
the ONNX repo is unavailable. Local `models/` checkpoints always use PyTorch.
Set `SENTIMENT_ONNX_MODEL_ID` to another repo id to override, or to an empty
string to disable the ONNX backend.

### Streamlit Community Cloud (free, recommended)

The app deploys directly from the `main` branch. `requirements.txt` is
CPU-only and pinned, so every push to `main` rebuilds the live app with a
lightweight dependency set.

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `Abhinav542004/Sentiment_analyzer_imdb`
   - **Branch:** `main`
   - **Main file path:** `app/main.py`
   - **Python version:** `3.12` (or your default; 3.14 also works)
4. Click **Deploy**. First boot takes a few minutes while dependencies
   install and the model downloads from the Hugging Face Hub.

Changes pushed to `main` redeploy automatically. Optionally add a read-only
`HF_TOKEN` under **Settings → Secrets** to raise Hugging Face Hub rate limits.

### Hugging Face Hub (model hosting) and Spaces

The model is already uploaded to the Hub. Hugging Face no longer supports
`streamlit` as a Space SDK, and Docker Spaces now require a paid **PRO**
plan. If you have PRO, `scripts/deploy_hf.py` can still publish it as a
Docker Space:

```powershell
.\.venv\Scripts\Activate.ps1
hf auth login                     # paste a Write token
python scripts/deploy_hf.py --skip-model
```

Useful flags:

```powershell
python scripts/deploy_hf.py                      # upload model + create/update Space
python scripts/deploy_hf.py --skip-model         # only update the Space
python scripts/deploy_hf.py --skip-space         # only re-upload the model
python scripts/deploy_hf.py --private            # private repo + Space
```

### Configuration

- `SENTIMENT_MODEL_ID` overrides the Hub model id (default
  `Abhik542004/imdb-distilbert-sentiment`).
- A local `models/config.json` always takes precedence over the Hub id, so
  to test the Hub-backed path locally, temporarily rename `models/` or run
  from a clone that has no `models/` folder:

  ```powershell
  Rename-Item models models_local
  streamlit run app/main.py
  Rename-Item models_local models
  ```

### Docker (optional, any host)

```powershell
docker build -t sentiment-analyzer .
docker run -p 8501:8501 sentiment-analyzer
```

Then open <http://localhost:8501>. The image downloads the model from the
Hugging Face Hub at startup (`SENTIMENT_MODEL_ID` build arg/env).
