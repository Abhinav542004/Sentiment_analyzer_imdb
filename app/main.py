"""Streamlit web interface for IMDB text sentiment analysis."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    SentimentPredictor,
    load_training_metrics,
    predict_dataframe,
)

SAMPLE_REVIEWS = {
    "positive": (
        "An unforgettable film with brilliant performances, sharp writing, "
        "and gorgeous cinematography from start to finish."
    ),
    "negative": (
        "The plot was painfully predictable, the pacing dragged endlessly, "
        "and the dialogue felt completely lifeless."
    ),
}


@st.cache_resource
def get_predictor(model_dir_str: str) -> SentimentPredictor:
    """Load and cache the fine-tuned sentiment predictor across reruns."""
    return SentimentPredictor(model_dir=Path(model_dir_str))


def set_sample_text(text: str) -> None:
    """Populate the review input box from a quick-fill button."""
    st.session_state["review_input"] = text


st.set_page_config(
    page_title="Sentiment analyzer",
    page_icon=":material/analytics:",
    layout="centered",
)

st.session_state.setdefault("review_input", "")
st.session_state.setdefault("batch_results", None)
st.session_state.setdefault("batch_file_sig", None)

st.title("Sentiment analyzer")
st.caption(
    "Classify movie reviews as positive or negative using fine-tuned "
    "DistilBERT."
)

model_config_path = DEFAULT_MODEL_DIR / "config.json"
model_ready = model_config_path.exists()
metrics = load_training_metrics(DEFAULT_MODEL_DIR) if model_ready else None

with st.sidebar:
    st.subheader("Model status")
    if model_ready:
        predictor = get_predictor(str(DEFAULT_MODEL_DIR))
        st.success(
            f"Loaded on {predictor.device.type.upper()}",
            title="Model ready",
            icon=":material/check_circle:",
        )
        if metrics:
            st.metric(
                "Validation accuracy",
                f"{float(metrics['accuracy']):.2%}",
                border=True,
            )
            st.metric(
                "Validation F1 score",
                f"{float(metrics['f1']):.2%}",
                border=True,
            )
            st.caption(
                f"Base model: `{metrics.get('model_name', 'distilbert')}` "
                f"(epoch {metrics.get('best_epoch', '-')})"
            )
    else:
        st.warning(
            "Run `python src/train.py` first to train and save the model.",
            title="Model not found",
            icon=":material/warning:",
        )

if not model_ready:
    st.warning(
        "No trained model checkpoint was found in `models/`. Run "
        "`python src/preprocess.py` (if not done) followed by "
        "`python src/train.py` in your terminal, then refresh this page.",
        title="Model not trained yet",
        icon=":material/model_training:",
    )
    st.stop()

mode = st.segmented_control(
    "Analysis mode",
    options=["Single review", "Batch CSV"],
    default="Single review",
    key="analysis_mode",
)

if mode == "Batch CSV":
    st.caption(
        "Upload a CSV file, select the text column, and download sentiment "
        "predictions for every row."
    )
    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        key="batch_csv_uploader",
    )

    if uploaded_file is not None:
        file_sig = (uploaded_file.name, uploaded_file.size)
        if st.session_state["batch_file_sig"] != file_sig:
            st.session_state["batch_file_sig"] = file_sig
            st.session_state["batch_results"] = None

        try:
            input_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(
                f"Could not read the uploaded CSV file: {exc}",
                title="Invalid CSV file",
                icon=":material/error:",
            )
            st.stop()

        if input_df.empty:
            st.warning(
                "The uploaded CSV file has no rows to analyze.",
                title="Empty CSV file",
                icon=":material/info:",
            )
            st.stop()

        columns = input_df.columns.tolist()
        default_col_idx = 0
        for preferred in ("text", "review", "comment", "sentence"):
            if preferred in columns:
                default_col_idx = columns.index(preferred)
                break

        with st.container(horizontal=True, vertical_alignment="bottom"):
            text_col = st.selectbox(
                "Text column",
                options=columns,
                index=default_col_idx,
                key="batch_text_col",
            )
            run_batch = st.button(
                "Run batch predictions",
                type="primary",
                icon=":material/play_arrow:",
                key="run_batch_btn",
            )

        st.caption(
            f"Loaded `{uploaded_file.name}` ({len(input_df):,} rows, "
            f"{len(columns)} columns)."
        )

        if run_batch:
            with st.spinner("Scoring rows with DistilBERT..."):
                scored_df = predict_dataframe(
                    df=input_df,
                    text_column=text_col,
                    predictor=predictor,
                )
            st.session_state["batch_results"] = scored_df

        results_df = st.session_state["batch_results"]
        if results_df is not None:
            total_rows = len(results_df)
            pos_count = int(
                (results_df["predicted_sentiment"] == "Positive").sum()
            )
            neg_count = int(
                (results_df["predicted_sentiment"] == "Negative").sum()
            )

            col_total, col_pos, col_neg = st.columns(3)
            col_total.metric(
                "Total rows",
                f"{total_rows:,}",
                border=True,
                height="stretch",
            )
            col_pos.metric(
                "Positive",
                f"{pos_count:,}",
                border=True,
                height="stretch",
            )
            col_neg.metric(
                "Negative",
                f"{neg_count:,}",
                border=True,
                height="stretch",
            )

            summary_df = (
                results_df["predicted_sentiment"]
                .value_counts()
                .rename_axis("Sentiment")
                .reset_index(name="Count")
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": summary_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "Sentiment", "y": "Count"},
                        }
                    ],
                },
                alt=(
                    f"Sentiment distribution across {total_rows} rows: "
                    f"{pos_count} positive and {neg_count} negative"
                ),
            )

            st.dataframe(
                results_df,
                hide_index=True,
                column_config={
                    "confidence": st.column_config.NumberColumn(
                        "Confidence",
                        format="percent",
                    ),
                    "prob_positive": st.column_config.NumberColumn(
                        "Positive prob.",
                        format="percent",
                    ),
                    "prob_negative": st.column_config.NumberColumn(
                        "Negative prob.",
                        format="percent",
                    ),
                },
                alt=f"Batch sentiment predictions for {total_rows} rows",
            )

            csv_bytes = results_df.to_csv(index=False).encode("utf-8")
            stem = Path(uploaded_file.name).stem
            st.download_button(
                "Download predictions CSV",
                data=csv_bytes,
                file_name=f"{stem}_predictions.csv",
                mime="text/csv",
                icon=":material/download:",
                key="download_batch_csv",
            )
    st.stop()

with st.container(horizontal=True):
    st.button(
        "Positive sample",
        icon=":material/sentiment_satisfied:",
        on_click=set_sample_text,
        args=(SAMPLE_REVIEWS["positive"],),
        key="sample_pos_btn",
    )
    st.button(
        "Negative sample",
        icon=":material/sentiment_dissatisfied:",
        on_click=set_sample_text,
        args=(SAMPLE_REVIEWS["negative"],),
        key="sample_neg_btn",
    )
    st.button(
        "Clear",
        icon=":material/delete:",
        on_click=set_sample_text,
        args=("",),
        key="clear_btn",
    )

with st.form("sentiment_form", border=False):
    review_text = st.text_area(
        "Movie review text",
        key="review_input",
        height=160,
        placeholder=(
            "Paste or type a movie review to analyze its sentiment..."
        ),
    )
    submitted = st.form_submit_button(
        "Analyze sentiment",
        type="primary",
        icon=":material/psychology:",
        width="stretch",
    )

if submitted:
    cleaned = review_text.strip()
    if not cleaned:
        st.warning(
            "Enter a movie review before running sentiment analysis.",
            title="Empty review text",
            icon=":material/info:",
        )
    else:
        result = predictor.predict(cleaned)
        pos_prob = result.probabilities.get("Positive", 0.0)
        neg_prob = result.probabilities.get("Negative", 0.0)
        sentiment_icon = (
            ":material/sentiment_satisfied:"
            if result.label == "Positive"
            else ":material/sentiment_dissatisfied:"
        )

        with st.container(border=True):
            st.subheader(f"{sentiment_icon} {result.label} sentiment")
            col_label, col_conf = st.columns(2)
            col_label.metric(
                "Predicted class",
                result.label,
                border=True,
                height="stretch",
            )
            col_conf.metric(
                "Confidence",
                f"{result.confidence:.1%}",
                border=True,
                height="stretch",
            )
            st.progress(
                pos_prob,
                text=f"Positive probability: {pos_prob:.1%}",
            )
            st.progress(
                neg_prob,
                text=f"Negative probability: {neg_prob:.1%}",
            )
