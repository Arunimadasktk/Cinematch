# CineMatch — AI-Powered Hybrid Movie Recommendation Website

A modern, responsive movie recommendation website built on top of an existing
**Hybrid Movie Recommendation System** (Sentence Transformer + TF-IDF + Genre
similarity). The model was developed and evaluated separately (Part 1); this
repository is the website and deployment (Part 2).

**The ML model is NOT retrained, replaced, or refit anywhere in this project.**

---

## How the model is used

Hybrid Score = `0.60 × semantic similarity + 0.20 × TF-IDF similarity + 0.20 × genre similarity`

- **Semantic:** `all-MiniLM-L6-v2` embeddings of the raw overview (cosine similarity)
- **TF-IDF:** saved fitted vectorizer (30k vocab, 1–2 grams) transformed on the
  processed `overview + genres + keywords` text — **transform only, never refit**
- **Genres:** Jaccard similarity on multiword genre sets (`Science Fiction` stays intact)
- No min-max normalization. Cast and director are **display-only**.

Candidates come from two sources, scored with the same formula:
- **Local** — all 19,995 movies of the saved dataset (embeddings, TF-IDF matrix, genre sets)
- **TMDB** — `/similar` + `/recommendations` candidates not present locally

The combined pool is deduplicated by TMDB movie id, sorted by hybrid score,
and the top **7** recommendations are returned.

## Project structure

```
backend/
  app.py            Flask app + API routes
  recommender.py    Hybrid scoring (local + TMDB candidates)
  tmdb.py           TMDB client (cached, token from env)
  model_loader.py   One-time artifact loading + compatibility checks
  preprocessing.py  Exact replication of the notebook preprocessing
frontend/
  templates/index.html
  static/css/style.css
  static/js/script.js
  static/images/fallback-poster.png
deployment/
  colab_deployment.ipynb
models/             (downloaded from Hugging Face at deployment — not in git)
dataset/            local copy of the model dataset (not in git)
requirements.txt
.env.example
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Website |
| `GET /api/search?query=` | TMDB autocomplete (poster, title, year) |
| `GET /api/movie/<id>` | Movie details: title, poster, director, cast, overview, release date, genres, rating, language |
| `GET /api/recommendations/<id>` | 7 hybrid recommendations: id, title, poster, release date, genres, hybrid score, source (Local/TMDB) |

## Local development

```bash
pip install -r requirements.txt
# Copy .env.example to .env and set TMDB_ACCESS_TOKEN
python backend/app.py          # or: python -m backend.app
# open http://127.0.0.1:5000
```

Model artifacts must be present in `models/` (or set `CINEMATCH_MODEL_DIR`).
Download them from the Hugging Face repository `cinematch-models`:

```python
from huggingface_hub import hf_hub_download
import shutil, os
os.makedirs("models", exist_ok=True)
for f in ["recommendation_model_dataset.csv", "movie_embeddings.npy",
          "tfidf_vectorizer.pkl", "tfidf_matrix.npz", "genre_sets.pkl",
          "final_hybrid_config.pkl", "hybrid_config.pkl"]:
    path = hf_hub_download(repo_id="ArunimaDas/cinematch-models",
                           filename=f, repo_type="model")
    shutil.copy(path, os.path.join("models", f))
```

## Deployment (Google Colab + ngrok)

Open `deployment/colab_deployment.ipynb` in Colab and run the cells in order.
Secrets (TMDB token, Hugging Face token) are provided through Colab's
**Secrets** manager — never paste tokens into notebook cells.

### Deployment limitations (read this)

- This is a **demonstration deployment**. The public ngrok URL changes every
  session, and the website stops when the Colab runtime disconnects.
- Flask must be restarted whenever a new runtime is created.
- Suitable for demos, presentations and interviews — not production hosting.

## Secrets policy

- `TMDB_ACCESS_TOKEN` and `HF_TOKEN` live only in environment variables /
  Colab secrets. They are never committed, never rendered into the frontend.

## Credits

This product uses the TMDB API but is not endorsed or certified by TMDB.
