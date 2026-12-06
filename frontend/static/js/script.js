/* CineMatch frontend — search, movie details, and 7 hybrid recommendations.
   All updates happen without a full page reload (fetch + DOM updates). */

const FALLBACK_POSTER = "/static/images/fallback-poster.png";

/* ---------- DOM helpers ---------- */
const $ = (id) => document.getElementById(id);

const searchInput = $("search-input");
const searchSpinner = $("search-spinner");
const suggestionsBox = $("suggestions");
const suggestionStatus = $("suggestion-status");

const movieSection = $("movie-section");
const recsSection = $("recommendations-section");
const recsGrid = $("recs-grid");
const recsLoading = $("recs-loading");
const recsEmpty = $("recs-empty");

/* ---------- autocomplete with debouncing ---------- */
let debounceTimer = null;
let activeIndex = -1;
let currentSuggestions = [];

const DEBOUNCE_MS = 300;

searchInput.addEventListener("input", () => {
  const query = searchInput.value.trim();
  clearTimeout(debounceTimer);
  if (query.length < 2) {
    hideSuggestions();
    return;
  }
  debounceTimer = setTimeout(() => runSearch(query), DEBOUNCE_MS);
});

searchInput.addEventListener("keydown", (event) => {
  if (!suggestionsBox.hidden) {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      moveActive(1);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      moveActive(-1);
    } else if (event.key === "Enter" && activeIndex >= 0) {
      event.preventDefault();
      selectSuggestion(currentSuggestions[activeIndex]);
    } else if (event.key === "Escape") {
      hideSuggestions();
    }
  }
});

document.addEventListener("click", (event) => {
  if (!event.target.closest(".search-wrap")) hideSuggestions();
});

function moveActive(step) {
  const items = suggestionsBox.querySelectorAll(".suggestion");
  if (!items.length) return;
  activeIndex = (activeIndex + step + items.length) % items.length;
  items.forEach((el, i) => el.classList.toggle("active", i === activeIndex));
}

async function runSearch(query) {
  searchSpinner.hidden = false;
  try {
    const response = await fetch(`/api/search?query=${encodeURIComponent(query)}`);
    const data = await response.json();
    if (data.error) throw new Error(data.error);
    currentSuggestions = data.results || [];
    renderSuggestions(currentSuggestions);
  } catch (error) {
    showStatus("Search failed. Please try again.");
  } finally {
    searchSpinner.hidden = true;
  }
}

function renderSuggestions(results) {
  suggestionsBox.innerHTML = "";
  activeIndex = -1;
  suggestionStatus.hidden = true;

  if (!results.length) {
    showStatus("No movies found. Try a different title.");
    suggestionsBox.hidden = false;
    return;
  }

  results.forEach((movie) => {
    const item = document.createElement("div");
    item.className = "suggestion";
    item.innerHTML = `
      <img src="${movie.poster_url || FALLBACK_POSTER}"
           onerror="this.src='${FALLBACK_POSTER}'" alt="" />
      <div>
        <div class="s-title"></div>
        <div class="s-year"></div>
      </div>`;
    item.querySelector(".s-title").textContent = movie.title;
    item.querySelector(".s-year").textContent =
      movie.year ? movie.year : "Release year unknown";
    item.addEventListener("click", () => selectSuggestion(movie));
    suggestionsBox.appendChild(item);
  });
  suggestionsBox.hidden = false;
}

function showStatus(message) {
  suggestionsBox.innerHTML = "";
  const status = document.createElement("div");
  status.className = "suggestion-status";
  status.textContent = message;
  suggestionsBox.appendChild(status);
  suggestionStatus.hidden = false;
  suggestionsBox.hidden = false;
}

function hideSuggestions() {
  suggestionsBox.hidden = true;
  activeIndex = -1;
}

/* ---------- movie selection flow (recursive) ---------- */
function selectSuggestion(movie) {
  hideSuggestions();
  searchInput.value = movie.title;
  loadMovie(movie.id);
}

/* Recommendation cards reuse the same flow — continuous exploration. */
function onRecommendationClick(movie) {
  loadMovie(movie.id);
}

async function loadMovie(movieId) {
  recsSection.hidden = false;
  recsGrid.innerHTML = "";
  recsEmpty.hidden = true;
  recsLoading.hidden = false;
  movieSection.hidden = false;

  // Scroll to the selected movie details (details first, recs below).
  movieSection.scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    const response = await fetch(`/api/recommendations/${movieId}`);
    const data = await response.json();
    if (data.error) throw new Error(data.error);

    renderSelectedMovie(data.selected);
    recsLoading.hidden = true;
    renderRecommendations(data.recommendations || []);
  } catch (error) {
    recsLoading.hidden = true;
    recsEmpty.textContent =
      "Could not load recommendations: " + error.message;
    recsEmpty.hidden = false;
    try {
      const detailsResp = await fetch(`/api/movie/${movieId}`);
      const details = await detailsResp.json();
      if (!details.error) renderSelectedMovie(details);
    } catch (_) { /* keep the error message shown */ }
  }
}

function renderSelectedMovie(movie) {
  $("movie-poster").src = movie.poster_url || FALLBACK_POSTER;
  $("movie-poster").onerror = function () { this.src = FALLBACK_POSTER; };
  $("movie-title").textContent = movie.title || "Unknown title";
  $("movie-overview").textContent =
    movie.overview || "No overview available for this movie.";

  const meta = $("movie-meta");
  meta.innerHTML = "";
  const chips = [];
  if (movie.vote_average) {
    const ratingChip = document.createElement("span");
    ratingChip.className = "meta-chip gold";
    ratingChip.textContent = `★ ${Number(movie.vote_average).toFixed(1)}`;
    chips.push(ratingChip);
  }
  (movie.genres || []).forEach((genre) => {
    const chip = document.createElement("span");
    chip.className = "meta-chip";
    chip.textContent = genre;
    chips.push(chip);
  });
  chips.forEach((c) => meta.appendChild(c));

  setDetail("movie-director", movie.director, "Not available");
  setDetail("movie-cast", (movie.cast || []).join(", "), "Not available");
  setDetail("movie-release", movie.release_date || "Not available");
  setDetail("movie-rating",
    movie.vote_average ? `${Number(movie.vote_average).toFixed(1)} / 10 (${movie.vote_count ?? 0} votes)` : "Not available");
  setDetail("movie-genres", (movie.genres || []).join(", ") || "Not available");
  setDetail("movie-language", (movie.original_language || "—").toUpperCase());
}

function setDetail(id, value, fallback) {
  const el = $(id);
  el.textContent = (value && String(value).trim()) ? value : fallback;
}

function renderRecommendations(movies) {
  recsGrid.innerHTML = "";
  if (!movies.length) {
    recsEmpty.hidden = false;
    return;
  }
  movies.forEach((movie) => {
    const card = document.createElement("div");
    card.className = "rec-card";
    card.setAttribute("role", "button");
    card.setAttribute("tabindex", "0");
    card.innerHTML = `
      <span class="rec-badge ${movie.source === "Local" ? "local" : "tmdb"}"></span>
      <img class="rec-poster" alt="" />
      <div class="rec-body">
        <div class="rec-title"></div>
        <div class="rec-year"></div>
      </div>`;
    card.querySelector(".rec-badge").textContent = movie.source || "";
    const poster = card.querySelector(".rec-poster");
    poster.src = movie.poster_url || FALLBACK_POSTER;
    poster.onerror = function () { this.src = FALLBACK_POSTER; };
    card.querySelector(".rec-title").textContent = movie.title || "Untitled";
    card.querySelector(".rec-year").textContent =
      (movie.release_date || "").slice(0, 4) || "—";

    const activate = () => onRecommendationClick(movie);
    card.addEventListener("click", activate);
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") activate();
    });
    recsGrid.appendChild(card);
  });
}
