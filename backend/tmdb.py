"""
TMDB API client for CineMatch.

- Bearer read-access token comes from the TMDB_ACCESS_TOKEN environment
  variable (never hardcoded, never exposed to the frontend).
- Simple in-memory TTL cache for movie details / credits / keywords to avoid
  repeated calls.
"""
import os
import time
import threading
import requests

BASE_URL = "https://api.themoviedb.org/3"
IMAGE_BASE = "https://image.tmdb.org/t/p"

_session = requests.Session()
_cache = {}
_cache_lock = threading.Lock()
CACHE_TTL = 60 * 60  # 1 hour


class TMDBError(Exception):
    pass


def _token():
    token = os.environ.get("TMDB_ACCESS_TOKEN", "")
    if not token:
        raise TMDBError(
            "TMDB_ACCESS_TOKEN environment variable is not set. "
            "Set it in your environment or .env file."
        )
    return token


def _headers():
    return {
        "accept": "application/json",
        "Authorization": f"Bearer {_token()}",
    }


def tmdb_get(endpoint, params=None, use_cache=True, timeout=30):
    """GET {BASE_URL}/{endpoint} with caching. Returns parsed JSON."""
    key = (endpoint, tuple(sorted((params or {}).items())))
    now = time.time()

    if use_cache:
        with _cache_lock:
            hit = _cache.get(key)
            if hit and now - hit[0] < CACHE_TTL:
                return hit[1]

    url = f"{BASE_URL}/{endpoint}"
    try:
        response = _session.get(url, headers=_headers(),
                               params=params or {}, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as error:
        raise TMDBError(f"TMDB request failed ({endpoint}): {error}") from error

    if use_cache:
        with _cache_lock:
            _cache[key] = (now, data)
    return data


def poster_url(poster_path, size="w500"):
    """Full TMDB image URL or None when no poster exists."""
    if not poster_path:
        return None
    return f"{IMAGE_BASE}/{size}{poster_path}"


def search_movies(query, limit=8):
    """Movie search for the autocomplete bar."""
    data = tmdb_get("search/movie", {
        "query": query,
        "include_adult": "false",
        "language": "en-US",
        "page": 1,
    })
    results = []
    for movie in data.get("results", [])[:limit]:
        results.append({
            "id": movie.get("id"),
            "title": movie.get("title") or movie.get("original_title") or "",
            "release_date": movie.get("release_date") or "",
            "year": (movie.get("release_date") or "")[:4],
            "poster_url": poster_url(movie.get("poster_path"), "w185"),
        })
    return results


def get_movie_details(movie_id):
    """Complete movie info including director and cast (from credits)."""
    movie_id = int(movie_id)
    details = tmdb_get(f"movie/{movie_id}", {"language": "en-US"})
    credits = tmdb_get(f"movie/{movie_id}/credits", {"language": "en-US"})

    crew = credits.get("crew", [])
    directors = [p["name"] for p in crew if p.get("job") == "Director"]

    cast = [p["name"] for p in credits.get("cast", [])[:10]]

    return {
        "id": details.get("id", movie_id),
        "title": details.get("title") or details.get("original_title") or "",
        "overview": details.get("overview") or "",
        "poster_url": poster_url(details.get("poster_path"), "w500"),
        "release_date": details.get("release_date") or "",
        "genres": [g.get("name", "") for g in details.get("genres", [])],
        "vote_average": details.get("vote_average"),
        "vote_count": details.get("vote_count"),
        "original_language": details.get("original_language") or "",
        "director": ", ".join(directors) if directors else "",
        "cast": cast,
        # Raw fields used by the recommender (never used for scoring):
        "keywords_text": _get_keywords_text(movie_id),
    }


def _get_keywords_text(movie_id):
    data = tmdb_get(f"movie/{movie_id}/keywords")
    keyword_list = data.get("keywords", data.get("results", []))
    return ", ".join(k.get("name", "") for k in keyword_list)


def get_similar_and_recommended(movie_id):
    """Combined candidate list from /similar and /recommendations (page 1)."""
    movie_id = int(movie_id)
    similar = tmdb_get(f"movie/{movie_id}/similar",
                        {"language": "en-US", "page": 1})
    recommended = tmdb_get(f"movie/{movie_id}/recommendations",
                           {"language": "en-US", "page": 1})

    candidates = {}
    for movie in (similar.get("results", []) + recommended.get("results", [])):
        cid = movie.get("id")
        if cid is None or cid == movie_id:
            continue
        candidates[cid] = movie  # dedupe by TMDB id, keep first
    return list(candidates.values())


def get_genre_mapping():
    """TMDB genre_id -> genre name mapping (cached)."""
    data = tmdb_get("genre/movie/list", {"language": "en-US"})
    return {g["id"]: g["name"] for g in data.get("genres", [])}


def get_movie_keywords(movie_id):
    """Keywords text for an external candidate movie."""
    return _get_keywords_text(int(movie_id))
