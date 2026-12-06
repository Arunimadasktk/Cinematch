"""
Download CineMatch model artifacts from Hugging Face into the local models/
directory before the Flask application starts.

Run by the Render build/start process — not by users directly.

Required environment variables:
  HF_TOKEN  — Hugging Face read token (set in Render dashboard, never in code)

The download is skipped for any file that already exists and is non-empty,
so a Render redeploy does not re-download everything from scratch.
"""
import os
import sys

HF_REPO_ID = "ArunimaDas/cinematch-models"

MODEL_FILES = [
    "recommendation_model_dataset.csv",
    "movie_embeddings.npy",
    "tfidf_vectorizer.pkl",
    "tfidf_matrix.npz",
    "genre_sets.pkl",
    "final_hybrid_config.pkl",
    "hybrid_config.pkl",
]

# Place files in the same directory as this script (project root/models/)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: HF_TOKEN environment variable is not set.", flush=True)
        print("Set it in the Render dashboard under Environment Variables.", flush=True)
        sys.exit(1)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("ERROR: huggingface_hub is not installed.", flush=True)
        sys.exit(1)

    os.makedirs(MODELS_DIR, exist_ok=True)

    all_ok = True
    for filename in MODEL_FILES:
        dest = os.path.join(MODELS_DIR, filename)

        # Skip if already downloaded (Render persistent disk or cached layer)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"  already present: {filename} ({os.path.getsize(dest):,} bytes)",
                  flush=True)
            continue

        print(f"  downloading: {filename} ...", flush=True)
        try:
            cached = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=filename,
                repo_type="model",
                token=token,
            )
            # Copy from HF cache to models/ so model_loader finds it
            import shutil
            shutil.copy(cached, dest)
            print(f"  saved: {filename} ({os.path.getsize(dest):,} bytes)",
                  flush=True)
        except Exception as exc:
            print(f"  ERROR downloading {filename}: {exc}", flush=True)
            all_ok = False

    if not all_ok:
        print("\nOne or more model files failed to download. Aborting.", flush=True)
        sys.exit(1)

    print(f"\nAll {len(MODEL_FILES)} model files ready in {MODELS_DIR}", flush=True)


if __name__ == "__main__":
    main()
