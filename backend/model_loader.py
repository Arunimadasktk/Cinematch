"""
One-time loader for all saved CineMatch model artifacts.

Everything is loaded exactly once when the Flask application starts and kept
in module-level attributes. No artifact is reloaded or refitted per request.
"""
import os
import pickle

import numpy as np
import pandas as pd
import joblib
from scipy.sparse import load_npz

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.environ.get(
    "CINEMATCH_MODEL_DIR",
    os.path.join(_PROJECT_ROOT, "models"),
)

REQUIRED_FILES = [
    "recommendation_model_dataset.csv",
    "movie_embeddings.npy",
    "tfidf_vectorizer.pkl",
    "tfidf_matrix.npz",
    "genre_sets.pkl",
    "final_hybrid_config.pkl",
    "hybrid_config.pkl",
]

# Loaded artifacts (populated by load_all)
dataset = None            # pd.DataFrame, one row per model movie
embeddings = None         # np.ndarray (N, 384)
tfidf_vectorizer = None   # fitted TfidfVectorizer (NEVER refit)
tfidf_matrix = None       # scipy sparse (N, 30000)
genre_sets = None         # list[set[str]]
final_config = None       # final_hybrid_config.pkl
hybrid_config = None      # hybrid_config.pkl
sentence_model = None     # SentenceTransformer all-MiniLM-L6-v2

movie_ids = None          # np.ndarray of TMDB ids aligned to rows
id_to_index = None        # dict id -> row index
_local_id_set = None


def missing_files():
    return [f for f in REQUIRED_FILES
            if not os.path.exists(os.path.join(MODEL_DIR, f))]


def load_all():
    """Load every artifact once. Raises with a clear message if missing."""
    global dataset, embeddings, tfidf_vectorizer, tfidf_matrix, genre_sets
    global final_config, hybrid_config, sentence_model
    global movie_ids, id_to_index, _local_id_set

    missing = missing_files()
    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts in '{MODEL_DIR}': {missing}. "
            "Download them from the Hugging Face 'cinematch-models' repository."
        )

    dataset = pd.read_csv(os.path.join(MODEL_DIR, "recommendation_model_dataset.csv"))
    embeddings = np.load(os.path.join(MODEL_DIR, "movie_embeddings.npy"))
    tfidf_vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    tfidf_matrix = load_npz(os.path.join(MODEL_DIR, "tfidf_matrix.npz"))

    with open(os.path.join(MODEL_DIR, "genre_sets.pkl"), "rb") as f:
        genre_sets = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "final_hybrid_config.pkl"), "rb") as f:
        final_config = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "hybrid_config.pkl"), "rb") as f:
        hybrid_config = pickle.load(f)

    # ---- compatibility checks (notebook-verified expectations) ----
    n = len(dataset)
    assert embeddings.shape[0] == n, (
        f"Embeddings rows ({embeddings.shape[0]}) != dataset rows ({n})")
    assert tfidf_matrix.shape[0] == n, (
        f"TF-IDF rows ({tfidf_matrix.shape[0]}) != dataset rows ({n})")
    assert len(genre_sets) == n, (
        f"genre_sets length ({len(genre_sets)}) != dataset rows ({n})")
    assert embeddings.shape[1] == 384, "Unexpected embedding dimension"

    # Weights are taken from the saved config and never changed.
    weights = (
        float(final_config["sentence_transformer_weight"]),
        float(final_config["tfidf_weight"]),
        float(final_config["genre_weight"]),
    )
    assert weights == (0.60, 0.20, 0.20), f"Unexpected weights: {weights}"

    # Sentence Transformer (loads 'all-MiniLM-L6-v2' as configured)
    from sentence_transformers import SentenceTransformer
    model_name = final_config.get(
        "sentence_transformer", "sentence-transformers/all-MiniLM-L6-v2")
    sentence_model = SentenceTransformer(model_name)

    # id -> row index mapping for fast local membership checks
    movie_ids = pd.to_numeric(dataset["id"], errors="coerce").to_numpy()
    id_to_index = {}
    for i, mid in enumerate(movie_ids):
        if not np.isnan(mid):
            id_to_index.setdefault(int(mid), i)
    _local_id_set = set(id_to_index.keys())

    # Normalize local genre sets to lowercase once (notebook's final system)
    normalized_genre_sets = [
        {str(g).strip().lower() for g in gs if str(g).strip()}
        for gs in genre_sets
    ]
    genre_sets = normalized_genre_sets

    return {
        "dataset_rows": n,
        "embedding_shape": embeddings.shape,
        "tfidf_shape": tfidf_matrix.shape,
        "genre_sets": len(genre_sets),
        "weights": weights,
    }


def local_movie_ids():
    return _local_id_set


def weights():
    """(semantic, tfidf, genre) weights from the saved final config."""
    return (
        float(final_config["sentence_transformer_weight"]),
        float(final_config["tfidf_weight"]),
        float(final_config["genre_weight"]),
    )
