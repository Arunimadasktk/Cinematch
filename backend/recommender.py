"""
CineMatch hybrid recommender.

Replicates the notebook's final integrated recommendation system:
  Hybrid Score = 0.60 * semantic + 0.20 * tfidf + 0.20 * genre (no min-max)

Local candidates: all movies in the saved dataset, scored with the saved
embeddings / TF-IDF matrix / genre sets.
External candidates: TMDB /similar + /recommendations, deduped by TMDB id,
skipping movies already in the local dataset (those are scored locally).

The selected movie's features are always generated from its TMDB details
(overview, genres, keywords) using the saved Sentence Transformer and the
FITTED TF-IDF vectorizer (transform only — never refit).

Cast and director are display-only and never used in scoring.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity

from . import model_loader, tmdb
from .preprocessing import build_processed_recommendation_text

TOP_N = 7  # website spec; saved config's 8 is left untouched


# --------------------------------------------------------------------------
# Query features (selected movie, from TMDB details)
# --------------------------------------------------------------------------

def generate_movie_features(overview, genres_text, keywords_text):
    """(embedding, tfidf_vector, genre_set) for one movie — notebook logic."""
    overview = overview or ""
    genres_text = genres_text or ""
    keywords_text = keywords_text or ""

    processed_tags = build_processed_recommendation_text(
        overview, genres_text, keywords_text)

    if overview.strip():
        embedding = model_loader.sentence_model.encode(
            [overview],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    else:
        embedding = np.zeros((1, model_loader.embeddings.shape[1]),
                             dtype=np.float32)

    tfidf_vector = model_loader.tfidf_vectorizer.transform([processed_tags])

    genre_set = {
        genre.strip().lower()
        for genre in genres_text.split(",")
        if genre.strip()
    }
    return embedding, tfidf_vector, genre_set


def _genres_text_from_details(details):
    """TMDB details returns genre name list; rebuild 'A, B' text."""
    return ", ".join(details.get("genres") or [])


# --------------------------------------------------------------------------
# Local candidate scoring
# --------------------------------------------------------------------------

def _local_scores(query_embedding, query_tfidf, query_genres,
                   selected_movie_id):
    sem_w, tfidf_w, genre_w = model_loader.weights()

    semantic_scores = cosine_similarity(
        query_embedding, model_loader.embeddings).flatten()

    tfidf_scores = cosine_similarity(
        query_tfidf, model_loader.tfidf_matrix).flatten()

    # Vectorized Jaccard over genre sets
    emb_dim = 0
    genre_scores = _jaccard_array(query_genres)

    hybrid = (
        sem_w * semantic_scores +
        tfidf_w * tfidf_scores +
        genre_w * genre_scores
    )

    # Exclude the selected movie itself if it exists locally
    local_index = model_loader.id_to_index.get(int(selected_movie_id))
    if local_index is not None:
        hybrid[local_index] = -1.0
        semantic_scores[local_index] = -1.0
        tfidf_scores[local_index] = -1.0
        genre_scores[local_index] = -1.0

    return semantic_scores, tfidf_scores, genre_scores, hybrid


def _jaccard_array(query_genres):
    """Jaccard(query_genres, candidate) for every local candidate."""
    scores = np.zeros(len(model_loader.genre_sets), dtype=np.float64)
    if not query_genres:
        return scores
    q = query_genres
    for i, cand in enumerate(model_loader.genre_sets):
        union = len(q | cand)
        if union:
            scores[i] = len(q & cand) / union
    return scores


# --------------------------------------------------------------------------
# External candidate scoring
# --------------------------------------------------------------------------

def _score_external_candidates(query_embedding, query_tfidf, query_genres,
                                selected_movie_id):
    sem_w, tfidf_w, genre_w = model_loader.weights()
    local_ids = model_loader.local_movie_ids()

    candidates = tmdb.get_similar_and_recommended(selected_movie_id)
    if not candidates:
        return []

    genre_mapping = tmdb.get_genre_mapping()
    results = []

    for candidate in candidates:
        cid = candidate.get("id")
        if cid is None or cid == selected_movie_id:
            continue
        if int(cid) in local_ids:
            continue  # already scored as a local candidate

        try:
            keywords_text = tmdb.get_movie_keywords(cid)
            genres_text = ", ".join(
                genre_mapping[gid]
                for gid in candidate.get("genre_ids", [])
                if gid in genre_mapping
            )
            overview = candidate.get("overview") or ""

            cand_embedding, cand_tfidf, cand_genres = generate_movie_features(
                overview, genres_text, keywords_text)

            semantic_score = float(cosine_similarity(
                cand_embedding, query_embedding)[0][0])
            tfidf_score = float(cosine_similarity(
                cand_tfidf, query_tfidf)[0][0])

            union = len(query_genres | cand_genres)
            genre_score = (
                len(query_genres & cand_genres) / union if union else 0.0
            )

            hybrid_score = (
                sem_w * semantic_score +
                tfidf_w * tfidf_score +
                genre_w * genre_score
            )

            results.append({
                "id": int(cid),
                "title": candidate.get("title") or
                        candidate.get("original_title") or "",
                "poster_url": tmdb.poster_url(
                    candidate.get("poster_path"), "w500"),
                "release_date": candidate.get("release_date") or "",
                "genres": [genre_mapping[gid]
                           for gid in candidate.get("genre_ids", [])
                           if gid in genre_mapping],
                "hybrid_score": round(float(hybrid_score), 4),
                "source": "TMDB",
            })
        except tmdb.TMDBError:
            continue  # skip candidate on TMDB failure

    return results


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def recommend(details, top_n=TOP_N):
    """
    details: dict from tmdb.get_movie_details (needs overview, genres,
    keywords_text).
    Returns a list of <= top_n recommendation dicts, sorted by hybrid score.
    """
    overview = details.get("overview") or ""
    genres_text = _genres_text_from_details(details)
    keywords_text = details.get("keywords_text") or ""
    selected_movie_id = int(details["id"])

    query_embedding, query_tfidf, query_genres = generate_movie_features(
        overview, genres_text, keywords_text)

    # ---- local ----
    semantic_scores, tfidf_scores, genre_scores, hybrid = _local_scores(
        query_embedding, query_tfidf, query_genres, selected_movie_id)

    ds = model_loader.dataset
    valid = hybrid >= 0
    local_results = []
    order = np.argsort(hybrid)[::-1]
    # we only need enough candidates to fill top_n after merging with external
    limit = max(top_n * 3, 30)
    count = 0
    for i in order:
        if not valid[i]:
            continue
        local_results.append({
            "id": int(model_loader.movie_ids[i]),
            "title": str(ds.iloc[i]["title"]),
            "hybrid_score": round(float(hybrid[i]), 4),
            "source": "Local",
        })
        count += 1
        if count >= limit:
            break

    # ---- external ----
    external_results = _score_external_candidates(
        query_embedding, query_tfidf, query_genres, selected_movie_id)

    # ---- combine ----
    combined = {}
    for movie in local_results + external_results:
        combined.setdefault(movie["id"], movie)  # local first on tie (dedupe)

    ranked = sorted(combined.values(),
                    key=lambda m: m["hybrid_score"], reverse=True)
    return ranked[:top_n]
