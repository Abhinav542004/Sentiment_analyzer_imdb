"""Publish the trained model and Streamlit app to Hugging Face.

Workflow:
1. Upload the local ``models/`` checkpoint to a Hugging Face model repo.
2. Create (or update) a Docker Space running the Streamlit app with the
   app code, CPU requirements, and Space metadata, pointing the app at
   that model repo.

Authenticate first (one-time)::

    hf auth login

or set the ``HF_TOKEN`` environment variable, then run::

    python scripts/deploy_hf.py

Options::

    python scripts/deploy_hf.py --space-name my-space --private
    python scripts/deploy_hf.py --skip-model   # only update the Space
"""

import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import HfHubHTTPError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_REPO = "imdb-distilbert-sentiment"
DEFAULT_SPACE_NAME = "imdb-sentiment-analyzer"
MODEL_ID_PLACEHOLDER = "{{MODEL_ID}}"

SPACE_FILES = {
    "README.md": PROJECT_ROOT / "deploy" / "space" / "README.md",
    "Dockerfile": PROJECT_ROOT / "deploy" / "space" / "Dockerfile",
    "requirements.txt": PROJECT_ROOT / "requirements-deploy.txt",
    "app/main.py": PROJECT_ROOT / "app" / "main.py",
    "src/predict.py": PROJECT_ROOT / "src" / "predict.py",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the Hugging Face deployment script."""
    parser = argparse.ArgumentParser(
        description=(
            "Upload the trained sentiment model to a Hugging Face model repo "
            "and publish the Streamlit app as a Hugging Face Space."
        )
    )
    parser.add_argument(
        "--username",
        type=str,
        default=None,
        help="Hugging Face username (defaults to the logged-in account).",
    )
    parser.add_argument(
        "--model-repo",
        type=str,
        default=DEFAULT_MODEL_REPO,
        help=f"Model repo name under your account (default: {DEFAULT_MODEL_REPO}).",
    )
    parser.add_argument(
        "--space-name",
        type=str,
        default=DEFAULT_SPACE_NAME,
        help=f"Space name under your account (default: {DEFAULT_SPACE_NAME}).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "models",
        help="Local directory containing the trained checkpoint (default: models/).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the model repo and Space as private.",
    )
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Skip uploading the model checkpoint.",
    )
    parser.add_argument(
        "--skip-space",
        action="store_true",
        help="Skip creating/updating the Space.",
    )
    return parser.parse_args()


def build_space_readme(model_id: str, private: bool) -> str:
    """Render the Space README with the model id substituted."""
    template = SPACE_FILES["README.md"].read_text(encoding="utf-8")
    readme = template.replace(MODEL_ID_PLACEHOLDER, model_id)
    if private:
        # Hub build-time preloading only works for public model repos.
        readme = readme.replace(
            f"preload_from_hub:\n  - {model_id}\n",
            "",
        )
    return readme


def upload_model(api: HfApi, model_id: str, models_dir: Path, private: bool) -> None:
    """Create the model repo if needed and upload the checkpoint folder."""
    required = ("config.json", "model.safetensors")
    missing = [
        name for name in required if not (models_dir / name).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} in {models_dir}. "
            "Run `python src/train.py` first."
        )

    print(f"Uploading model from {models_dir} to https://huggingface.co/{model_id} ...")
    api.create_repo(
        repo_id=model_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(models_dir),
        repo_id=model_id,
        repo_type="model",
        commit_message="Upload fine-tuned DistilBERT sentiment model",
    )
    print(f"Model ready: https://huggingface.co/{model_id}")


def publish_space(api: HfApi, space_id: str, model_id: str, private: bool) -> None:
    """Create/update the Streamlit Space with the app files."""
    operations: list[CommitOperationAdd] = []
    for path_in_repo, local_path in SPACE_FILES.items():
        if not local_path.exists():
            raise FileNotFoundError(f"Missing deployment file: {local_path}")
        if path_in_repo == "README.md":
            content = build_space_readme(model_id, private).encode("utf-8")
            operations.append(
                CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=content)
            )
        else:
            operations.append(
                CommitOperationAdd(
                    path_in_repo=path_in_repo,
                    path_or_fileobj=str(local_path),
                )
            )

    print(f"Publishing Space https://huggingface.co/spaces/{space_id} ...")
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="docker",
        private=private,
        exist_ok=True,
    )
    api.create_commit(
        repo_id=space_id,
        repo_type="space",
        operations=operations,
        commit_message="Deploy IMDB sentiment analyzer app",
    )
    try:
        api.add_space_variable(
            repo_id=space_id,
            key="SENTIMENT_MODEL_ID",
            value=model_id,
        )
    except HfHubHTTPError as exc:
        print(f"Warning: could not set SENTIMENT_MODEL_ID variable: {exc}")
    print(f"Space ready: https://huggingface.co/spaces/{space_id}")
    print("The Space takes a minute or two to build, then opens at that URL.")


def main() -> int:
    """Run the Hugging Face deployment workflow."""
    args = parse_args()
    api = HfApi()

    try:
        user = api.whoami()
    except Exception as exc:  # noqa: BLE001 - friendly auth error
        print("Not authenticated with Hugging Face Hub.")
        print("Run `hf auth login` (or set HF_TOKEN) and try again.")
        print(f"Details: {exc}")
        return 1

    username = args.username or user.get("name")
    if not username:
        print("Could not read your username; pass --username explicitly.")
        return 1

    model_id = f"{username}/{args.model_repo}"
    space_id = f"{username}/{args.space_name}"

    try:
        if not args.skip_model:
            upload_model(
                api=api,
                model_id=model_id,
                models_dir=args.models_dir.resolve(),
                private=args.private,
            )
        if not args.skip_space:
            publish_space(
                api=api,
                space_id=space_id,
                model_id=model_id,
                private=args.private,
            )
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code == 402:
            print(
                "Error: Hugging Face requires a PRO subscription to host "
                "Docker Spaces. Use Streamlit Community Cloud (see README) "
                "or a HF PRO account."
            )
        else:
            print(f"Error: {exc}")
        return 1

    print("Done.")
    print(f"  Model: https://huggingface.co/{model_id}")
    print(f"  Space: https://huggingface.co/spaces/{space_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
