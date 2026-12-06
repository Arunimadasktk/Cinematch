"""
CineMatch preprocessing pipeline.

This is an EXACT replication of the preprocessing used during original model
development (CineMatch_Movie_Recommendation_System notebook). It must not be
changed: the saved TF-IDF vectorizer, TF-IDF matrix and embeddings depend on
this text format.

Pipeline (per notebook):
  lowercase -> contractions.fix -> strip non-alphanumerics -> tokenize
  -> optional stopword removal (negative words preserved) -> POS tag
  -> WordNet lemmatize
"""
import re
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag
import contractions as contractions_lib

_NLTK_READY = False
lemmatizer = None
stop_words = None


def _wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def setup_nltk():
    """Download NLTK resources once and build the stopword set."""
    global _NLTK_READY, lemmatizer, stop_words
    if _NLTK_READY:
        return
    for res in ["punkt", "punkt_tab", "stopwords", "wordnet",
                "omw-1.4", "averaged_perceptron_tagger_eng"]:
        try:
            nltk.download(res, quiet=True)
        except Exception:
            pass
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))
    # Preserve negative words (notebook rule)
    negative_words = {
        "no", "not", "never", "neither", "nor",
        "without", "nobody", "nothing", "nowhere",
    }
    stop_words = stop_words - negative_words
    _NLTK_READY = True


def preprocess_text(text, remove_stopwords=False):
    """Replication of the notebook's preprocess_text function."""
    setup_nltk()
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = contractions_lib.fix(text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    if remove_stopwords:
        tokens = [w for w in tokens if w not in stop_words]

    tagged = pos_tag(tokens)
    return " ".join(
        lemmatizer.lemmatize(w, _wordnet_pos(t)) for w, t in tagged
    )


def build_processed_recommendation_text(overview, genres, keywords):
    """
    Build the combined processed text in the EXACT order used during model
    training: processed_overview + " " + processed_genres + " " +
    processed_keywords.
    """
    processed_overview = preprocess_text(overview, remove_stopwords=True)
    processed_genres = preprocess_text(genres, remove_stopwords=False)
    processed_keywords = preprocess_text(keywords, remove_stopwords=True)
    combined = (
        processed_overview + " " +
        processed_genres + " " +
        processed_keywords
    )
    return " ".join(combined.split())
