"""
CineMatch Flask backend.

Endpoints:
  GET /                      -> index page
  GET /api/search?query=     -> TMDB autocomplete suggestions
  GET /api/movie/<id>        -> complete movie details (director, cast...)
  GET /api/recommendations/<id> -> 7 hybrid recommendations

Models are loaded once at startup (model_loader.load_all()).
The TMDB access token is read from the TMDB_ACCESS_TOKEN env var.
"""
import os
import sys

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

# Allow `python backend/app.py` as well as `flask --app backend.app run`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend import model_loader, recommender, tmdb  # noqa: E402

load_dotenv()  # loads .env next to the project root when present

app = Flask(
    __name__,
    template_folder=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "frontend", "templates"),
    static_folder=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "frontend", "static"),
)

_model_info = {}

# Load every model artifact exactly once, at process start.
print("Loading CineMatch model artifacts (one-time)...")
_model_info = model_loader.load_all()
print("Model loaded:", _model_info)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": _model_info})


@app.route("/api/search")
def api_search():
    query = (request.args.get("query") or "").strip()
    if not query:
        return jsonify({"results": []})
    try:
        results = tmdb.search_movies(query, limit=8)
    except tmdb.TMDBError as error:
        return jsonify({"error": str(error)}), 502
    return jsonify({"results": results})


def _details_payload(details):
    """Shape consumed by the frontend."""
    return {
        "id": details["id"],
        "title": details["title"],
        "overview": details["overview"],
        "poster_url": details["poster_url"],
        "release_date": details["release_date"],
        "genres": details["genres"],
        "vote_average": details["vote_average"],
        "vote_count": details["vote_count"],
        "original_language": details["original_language"],
        "director": details["director"],
        "cast": details["cast"],
    }


@app.route("/api/movie/<int:movie_id>")
def api_movie(movie_id):
    try:
        details = tmdb.get_movie_details(movie_id)
    except tmdb.TMDBError as error:
        return jsonify({"error": str(error)}), 502
    return jsonify(_details_payload(details))


@app.route("/api/recommendations/<int:movie_id>")
def api_recommendations(movie_id):
    try:
        details = tmdb.get_movie_details(movie_id)
    except tmdb.TMDBError as error:
        return jsonify({"error": str(error)}), 502

    selected = _details_payload(details)
    recommendations = recommender.recommend(details, top_n=7)

    # Enrich LOCAL recommendations with poster/release/genres via TMDB
    for movie in recommendations:
        if movie["source"] == "Local":
            try:
                extra = tmdb.get_movie_details(movie["id"])
                movie["poster_url"] = extra["poster_url"]
                movie["release_date"] = extra["release_date"]
                movie["genres"] = extra["genres"]
            except tmdb.TMDBError:
                movie.setdefault("poster_url", None)
                movie.setdefault("release_date", "")
                movie.setdefault("genres", [])

    return jsonify({
        "selected": selected,
        "recommendations": recommendations,
    })


def main():
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
