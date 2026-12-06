"""Upload the existing model artifacts to the Hugging Face Hub.

Run locally ONCE (not on every deployment):

    python deployment/upload_models.py

Requires:
  - pip install huggingface_hub
  - HF_TOKEN environment variable (write access)
  - the model files present in ./models

The files are uploaded unchanged — no retraining, no modification.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

REPO_ID = os.environ.get("HF_REPO_ID", "ArunimaDas/cinematch-models")

FILES = [
    "recommendation_model_dataset.csv",
    "movie_embeddings.npy",
    "tfidf_vectorizer.pkl",
    "tfidf_matrix.npz",
    "genre_sets.pkl",
    "final_hybrid_config.pkl",
    "hybrid_config.pkl",
]


def main():
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set the HF_TOKEN environment variable first.")

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="model",
                    private=False, exist_ok=True)

    for filename in FILES:
        path = os.path.join(MODELS_DIR, filename)
        if not os.path.exists(path):
            sys.exit(f"Missing file: {path}")
        api.upload_file(
            path_or_fileobj=path,
            path_in_repo=filename,
            repo_id=REPO_ID,
            repo_type="model",
        )
        print(f"uploaded: {filename}")

    print(f"\nDone. Repository: https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
