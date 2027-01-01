---
title: IMDB Sentiment Analyzer
emoji: 🎬
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 8501
pinned: false
short_description: DistilBERT sentiment analysis for movie reviews
models:
  - {{MODEL_ID}}
preload_from_hub:
  - {{MODEL_ID}}
tags:
  - sentiment-analysis
  - distilbert
  - streamlit
---

# IMDB Sentiment Analyzer

Streamlit app that classifies movie reviews as positive or negative using a
fine-tuned `distilbert-base-uncased` model (88.8% validation accuracy and
88.5% F1 on a held-out 1,000-review IMDB split).

## Features

- Single review analysis with positive/negative probabilities
- Batch CSV upload with downloadable predictions and a summary chart
- Validation metrics shown in the sidebar

## Links

- Model weights: [{{MODEL_ID}}](https://huggingface.co/{{MODEL_ID}})
