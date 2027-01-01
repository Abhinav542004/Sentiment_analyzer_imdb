from pathlib import Path

from src.predict import is_hub_model_id, normalize_text, resolve_model_source


def test_normalize_text_strips_html_and_whitespace():
    assert normalize_text("Hello<br />   world  ") == "Hello world"


def test_resolve_model_source_prefers_local_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert resolve_model_source(tmp_path) == tmp_path


def test_resolve_model_source_falls_back_to_default(tmp_path, monkeypatch):
    monkeypatch.delenv("SENTIMENT_MODEL_ID", raising=False)
    assert (
        resolve_model_source(tmp_path)
        == "Abhik542004/imdb-distilbert-sentiment"
    )


def test_is_hub_model_id():
    assert is_hub_model_id("Abhik542004/imdb-distilbert-sentiment")
    assert not is_hub_model_id(Path("models"))
