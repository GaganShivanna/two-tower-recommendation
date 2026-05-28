/**
 * CineMatch — multi-view SPA (landing · discover · results)
 */

const state = {
  watchedRecently: null,
  freshStart: false,
  sessionMovies: [],
  mood: null,
  era: "no_preference",
  historyIds: [],
  userId: 0,
  resultsPicks: new Set(),
  lastResultItems: [],
};

let searchTimeout = null;
let itemCache = new Map();

const ROUTES = {
  home: "view-home",
  discover: "view-discover",
  results: "view-results",
  how: "view-how",
};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(text) {
  const d = document.createElement("div");
  d.textContent = text == null ? "" : String(text);
  return d.innerHTML;
}

function navigate(route, push = true) {
  const hash = route === "home" ? "" : route;
  if (push) {
    window.location.hash = hash ? `#${hash}` : "";
  }

  Object.values(ROUTES).forEach((id) => {
    const el = $(id);
    if (el) el.classList.remove("active");
  });

  const viewId = ROUTES[route] || ROUTES.home;
  const view = $(viewId);
  if (view) view.classList.add("active");

  document.querySelectorAll("[data-route]").forEach((link) => {
    link.classList.toggle("active", link.dataset.route === route);
  });

  window.scrollTo({ top: 0, behavior: "smooth" });
}

function parseRoute() {
  const hash = (window.location.hash || "").replace("#", "").toLowerCase();
  const routePart = hash.split(/[?&]/)[0];
  if (routePart === "discover" || routePart === "recommend") return "discover";
  if (routePart === "results") return "results";
  if (routePart === "how" || routePart === "how-it-works") return "how";
  return "home";
}

function getShareTokenFromHash() {
  const hash = window.location.hash || "";
  const m = hash.match(/[?&]share=([^&]+)/);
  return m ? decodeURIComponent(m[1]) : null;
}

function whyClass(reason) {
  if (reason === "session context") return "session";
  if (reason === "history") return "history";
  return "preference";
}

function whyLabel(reason) {
  const labels = {
    "session context": "Session — like your recent picks",
    "history": "History — matches your past taste",
    "preference matching": "Preferences — mood & era fit",
  };
  return labels[reason] || "Recommended for you";
}

function moodLabel(id) {
  const map = {
    thrilling: "Thrilling",
    emotional: "Emotional",
    funny: "Funny",
    "thought-provoking": "Thought-provoking",
  };
  return map[id] || id;
}

function eraLabel(id) {
  const map = {
    classic: "Classic (pre-2000)",
    modern: "Modern (2000+)",
    no_preference: "Any era",
  };
  return map[id] || id;
}

async function checkHealth() {
  const el = $("health-badge");
  if (!el) return;
  try {
    const res = await fetch("/health");
    const data = await res.json();
    el.textContent = data.models_loaded ? "AI live" : "Demo mode";
    el.classList.toggle("ok", data.models_loaded);
  } catch {
    el.textContent = "Offline";
  }
}

async function loadDatasetStats() {
  const el = $("dataset-stats");
  if (!el) return;
  try {
    const res = await fetch("/catalog/meta");
    if (!res.ok) return;
    const m = await res.json();
    el.innerHTML = `
      <div class="stat-card"><strong>${(m.num_users || 0).toLocaleString()}</strong><span>viewers</span></div>
      <div class="stat-card"><strong>${(m.num_items || 0).toLocaleString()}</strong><span>movies</span></div>
      <div class="stat-card"><strong>${(m.num_interactions || 0).toLocaleString()}</strong><span>ratings</span></div>
      <div class="stat-card"><strong>2-stage</strong><span>AI pipeline</span></div>`;
  } catch (_) {
    el.innerHTML = "";
  }
}

function formatMatchScore(score) {
  const n = Number(score);
  if (Number.isNaN(n)) return "—";
  if (n >= 0 && n <= 1) return `${Math.round(n * 100)}%`;
  return n.toFixed(3);
}

function posterImgHtml(item) {
  const id = item.item_id;
  const src =
    item.poster_url && /^https?:\/\//i.test(item.poster_url)
      ? item.poster_url
      : `/posters/${id}`;
  const alt = escapeHtml(item.title || "Movie");
  return `<img class="result-poster" src="${src}" alt="${alt}" loading="lazy" data-item-id="${id}" referrerpolicy="no-referrer"/>`;
}

function resetResultsPicks() {
  state.resultsPicks = new Set();
  const panel = $("songs-panel");
  if (panel) panel.hidden = true;
  const list = $("songs-list");
  if (list) list.innerHTML = "";
}

function attachResultCardHandlers(items) {
  state.lastResultItems = items;
  document.querySelectorAll(".result-card[data-pick-movie]").forEach((card) => {
    card.addEventListener("click", () => toggleMoviePick(Number(card.dataset.pickMovie), card));
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        toggleMoviePick(Number(card.dataset.pickMovie), card);
      }
    });
  });
}

async function fetchSongsForSelection() {
  const panel = $("songs-panel");
  const list = $("songs-list");
  const subtitle = $("songs-panel-subtitle");
  if (!panel || !list || state.resultsPicks.size === 0) return;

  panel.hidden = false;
  const titles = state.lastResultItems
    .filter((it) => state.resultsPicks.has(it.item_id))
    .map((it) => it.title)
    .join(", ");
  if (subtitle) {
    subtitle.textContent = `Inspired by: ${titles}`;
  }
  list.innerHTML = '<div class="loading-spinner">Finding songs…</div>';

  try {
    const picked = state.lastResultItems.filter((it) => state.resultsPicks.has(it.item_id));
    const res = await fetch("/recommend/songs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        movie_ids: [...state.resultsPicks],
        movies: picked.map((it) => ({
          item_id: it.item_id,
          title: it.title || `Movie ${it.item_id}`,
          genres: it.genres || "",
        })),
        mood: state.mood,
      }),
    });
    if (!res.ok) throw new Error("Could not load songs");
    const data = await res.json();
    if (!data.songs?.length) {
      list.innerHTML = '<div class="empty-state">No songs found for these movies yet.</div>';
      return;
    }
    list.innerHTML = data.songs
      .map(
        (s) => `
      <div class="song-row">
        <span class="song-icon">♪</span>
        <div>
          <h4>${escapeHtml(s.title)}</h4>
          <div class="song-meta">${escapeHtml(s.artist)}${s.album ? ` · ${escapeHtml(s.album)}` : ""}</div>
          <div class="song-reason">${escapeHtml(s.reason)} · from ${escapeHtml(s.source_movie_title)}</div>
        </div>
      </div>`
      )
      .join("");
  } catch (err) {
    list.innerHTML = `<div class="empty-state">${escapeHtml(err.message)}</div>`;
  }
}

function toggleMoviePick(itemId, card) {
  if (state.resultsPicks.has(itemId)) {
    state.resultsPicks.delete(itemId);
    card.classList.remove("selected");
  } else {
    state.resultsPicks.add(itemId);
    card.classList.add("selected");
  }
  if (state.resultsPicks.size === 0) {
    resetResultsPicks();
    return;
  }
  fetchSongsForSelection();
}

function renderResultCards(data) {
  const gridEl = $("results-grid");
  if (!gridEl) return;
  resetResultsPicks();
  const items = data.items && data.items.length ? data.items : null;
  const ids = data.item_ids || [];

  if (!ids.length) {
    gridEl.innerHTML = '<div class="empty-state">No movies matched your criteria. Try different mood or era settings.</div>';
    return;
  }

  if (items) {
    gridEl.innerHTML = items
      .map((item, idx) => {
        const wClass = whyClass(item.reason);
        const poster = posterImgHtml(item);
        const selected = state.resultsPicks.has(item.item_id) ? " selected" : "";
        return `
          <article class="result-card selectable${selected}" data-pick-movie="${item.item_id}" role="button" tabindex="0" aria-pressed="${state.resultsPicks.has(item.item_id)}">
            ${poster}
            <div class="result-body">
              <div class="result-rank">#${idx + 1}</div>
              <span class="why-tag ${wClass}">${escapeHtml(whyLabel(item.reason))}</span>
              <h3>${escapeHtml(item.title)}</h3>
              <div class="meta">${escapeHtml(item.genres || "")}</div>
              <p class="reason-detail">${escapeHtml(item.reason_detail || "")}</p>
              <div class="score">Match ${formatMatchScore(item.score)}</div>
              <span class="pick-badge">Selected · tap to remove</span>
            </div>
          </article>`;
      })
      .join("");
    attachResultCardHandlers(items);
    return;
  }

  const reasons = data.reasons || [];
  const scores = data.scores || [];
  const details = data.reason_details || [];
  const fallbackItems = ids.map((id, idx) => ({
    item_id: id,
    title: `Movie #${id}`,
    genres: "",
    reason: reasons[idx] || "preference matching",
    reason_detail: details[idx] || "",
    score: scores[idx],
  }));
  gridEl.innerHTML = fallbackItems
    .map((item, idx) => {
      const wClass = whyClass(item.reason);
      const selected = state.resultsPicks.has(item.item_id) ? " selected" : "";
      return `
        <article class="result-card selectable${selected}" data-pick-movie="${item.item_id}" role="button" tabindex="0">
          <div class="result-body">
            <div class="result-rank">#${idx + 1}</div>
            <span class="why-tag ${wClass}">${escapeHtml(whyLabel(item.reason))}</span>
            <h3>${escapeHtml(item.title)}</h3>
            <p class="reason-detail">${escapeHtml(item.reason_detail)}</p>
            <div class="score">Match ${formatMatchScore(item.score)}</div>
            <span class="pick-badge">Selected · tap to remove</span>
          </div>
        </article>`;
    })
    .join("");
  attachResultCardHandlers(fallbackItems);
}

function showShareLink(token) {
  const el = $("share-link-box");
  if (!el || !token) return;
  const url = `${window.location.origin}${window.location.pathname}#results&share=${encodeURIComponent(token)}`;
  el.innerHTML = `
    <label style="font-size:0.8rem;color:var(--muted)">Share this list</label>
    <div style="display:flex;gap:0.5rem;margin-top:0.35rem">
      <input type="text" readonly value="${escapeHtml(url)}" id="share-url-input" style="flex:1;font-size:0.8rem"/>
      <button type="button" class="btn btn-secondary" id="copy-share">Copy</button>
    </div>`;
  $("copy-share")?.addEventListener("click", () => {
    navigator.clipboard.writeText(url);
    $("copy-share").textContent = "Copied!";
  });
}

async function loadOnboardingOptions() {
  const moodEl = $("mood-options");
  const eraEl = $("era-options");
  if (!moodEl || !eraEl) return;

  const res = await fetch("/catalog/onboarding");
  const data = await res.json();

  moodEl.innerHTML = data.moods
    .map(
      (m) => `
    <div class="option-card" data-mood="${escapeHtml(m.id)}" role="button" tabindex="0">
      <h3>${escapeHtml(m.label)}</h3>
      <p>${escapeHtml(m.description)}</p>
    </div>`
    )
    .join("");

  eraEl.innerHTML = data.eras
    .map(
      (e) => `
    <div class="option-card" data-era="${escapeHtml(e.id)}" role="button" tabindex="0">
      <h3>${escapeHtml(e.label)}</h3>
      <p>${escapeHtml(e.description)}</p>
    </div>`
    )
    .join("");

  moodEl.querySelectorAll(".option-card").forEach((el) => {
    const pick = () => {
      moodEl.querySelectorAll(".option-card").forEach((c) => c.classList.remove("selected"));
      el.classList.add("selected");
      state.mood = el.dataset.mood;
      const next = $("next-2");
      if (next) next.disabled = false;
    };
    el.addEventListener("click", pick);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        pick();
      }
    });
  });

  eraEl.querySelectorAll(".option-card").forEach((el) => {
    const pick = () => {
      eraEl.querySelectorAll(".option-card").forEach((c) => c.classList.remove("selected"));
      el.classList.add("selected");
      state.era = el.dataset.era;
    };
    el.addEventListener("click", pick);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        pick();
      }
    });
  });

  eraEl.querySelector('[data-era="no_preference"]')?.classList.add("selected");
}

function goStep(n) {
  document.querySelectorAll(".step").forEach((s) => s.classList.remove("active"));
  const step = $(`step-${n}`);
  if (step) step.classList.add("active");
  for (let i = 1; i <= 3; i++) {
    const dot = $(`dot-${i}`);
    if (!dot) continue;
    dot.classList.remove("active", "done");
    if (i < n) dot.classList.add("done");
    if (i === n) dot.classList.add("active");
  }
}

async function loadReturningHistory() {
  const input = $("user-id");
  const raw = input?.value.trim() || "";
  if (!raw) {
    state.userId = 0;
    state.historyIds = [];
    return;
  }
  const uid = Number(raw);
  try {
    const res = await fetch(`/catalog/users/${uid}`);
    if (res.ok) {
      const data = await res.json();
      state.userId = uid;
      state.historyIds = data.history_ids || [];
      localStorage.setItem("recsys_user_id", String(uid));
    }
  } catch (_) {}
}

function validateStep1() {
  const next = $("next-1");
  if (!next) return;
  if (state.watchedRecently === null) {
    next.disabled = true;
    return;
  }
  if (state.watchedRecently && state.sessionMovies.length === 0) {
    next.disabled = true;
    return;
  }
  next.disabled = false;
}

function renderSelectedMovies() {
  const el = $("selected-movies");
  if (!el) return;
  el.innerHTML = state.sessionMovies
    .map(
      (m) => `
    <span class="chip">${escapeHtml(m.title)}
      <button type="button" aria-label="Remove" data-id="${m.item_id}">×</button>
    </span>`
    )
    .join("");

  el.querySelectorAll("button[data-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = Number(btn.dataset.id);
      state.sessionMovies = state.sessionMovies.filter((m) => m.item_id !== id);
      renderSelectedMovies();
    });
  });
  validateStep1();
}

async function searchMovies(q) {
  const resultsEl = $("search-results");
  if (!resultsEl) return;
  if (!q || q.length < 2) {
    resultsEl.innerHTML = "";
    return;
  }
  try {
    const res = await fetch(`/catalog/search?q=${encodeURIComponent(q)}&limit=15`);
    const items = await res.json();
    items.forEach((item) => itemCache.set(item.item_id, item));

    if (items.length === 0) {
      resultsEl.innerHTML = '<div class="search-hit" style="cursor:default">No movies found — try another title</div>';
      return;
    }

    resultsEl.innerHTML = items
      .map((item) => {
        const picked = state.sessionMovies.some((m) => m.item_id === item.item_id);
        return `<div class="search-hit ${picked ? "picked" : ""}" data-pick-id="${item.item_id}">
          <strong>${escapeHtml(item.title)}</strong>
          <div style="color:var(--muted);font-size:0.75rem">${escapeHtml(item.genres || "")}</div>
        </div>`;
      })
      .join("");

    resultsEl.querySelectorAll("[data-pick-id]").forEach((hit) => {
      hit.addEventListener("click", () => {
        const id = Number(hit.dataset.pickId);
        if (state.sessionMovies.some((m) => m.item_id === id)) return;
        if (state.sessionMovies.length >= 3) {
          alert("You can pick at most 3 movies.");
          return;
        }
        const item = itemCache.get(id);
        if (!item) return;
        state.sessionMovies.push({
          item_id: id,
          title: item.title,
          genres: item.genres || "",
        });
        renderSelectedMovies();
        const searchInput = $("movie-search");
        if (searchInput) searchInput.value = "";
        resultsEl.innerHTML = "";
      });
    });
  } catch {
    resultsEl.innerHTML = '<div class="search-hit" style="cursor:default;color:var(--coral)">Search failed — try again</div>';
  }
}

async function fetchRecommendations() {
  await loadReturningHistory();
  const res = await fetch("/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user_id: state.userId,
      history_ids: state.historyIds,
      session_item_ids: state.sessionMovies.map((m) => m.item_id),
      mood: state.mood,
      era: state.era,
      fresh_start: state.freshStart,
      top_k: 12,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Could not get recommendations");
  }
  return res.json();
}

function buildSummary(data) {
  const parts = [];
  if (state.freshStart) {
    parts.push(
      "We used your <strong>mood & era</strong> to explore the catalog — a fresh start with no recent movie picks."
    );
  } else if (state.sessionMovies.length) {
    parts.push(
      `We blended <strong>${state.sessionMovies.length} movie(s) you picked today</strong>` +
        (state.historyIds.length
          ? ` with <strong>${state.historyIds.length} ratings</strong> from your viewer profile.`
          : ".")
    );
  } else {
    parts.push("Recommendations are based on your viewer profile and preferences.");
  }
  const ms = data.latency_ms != null ? Number(data.latency_ms).toFixed(0) : "?";
  parts.push(`The AI returned <strong>${data.item_ids?.length || 0} titles</strong> in <strong>${ms} ms</strong>.`);
  return parts.join(" ");
}

function renderPrefsRecap() {
  const el = $("prefs-recap");
  if (!el) return;
  const pills = [];
  if (state.mood) pills.push(`Mood: ${moodLabel(state.mood)}`);
  if (state.era) pills.push(`Era: ${eraLabel(state.era)}`);
  if (state.sessionMovies.length) {
    pills.push(`Recent: ${state.sessionMovies.map((m) => m.title).join(", ")}`);
  }
  if (state.historyIds.length) pills.push(`Profile: ${state.historyIds.length} past ratings`);
  el.innerHTML = pills.map((p) => `<span class="pref-pill">${escapeHtml(p)}</span>`).join("");
}

async function showResults() {
  navigate("results", true);
  resetResultsPicks();

  const summaryEl = $("results-summary");
  const gridEl = $("results-grid");
  if (!summaryEl || !gridEl) return;

  renderPrefsRecap();
  summaryEl.innerHTML = '<div class="loading-spinner">Curating your watchlist</div>';
  gridEl.innerHTML = "";

  try {
    const data = await fetchRecommendations();
    sessionStorage.setItem("cinematch_last_results", JSON.stringify({ data, state: { ...state } }));

    summaryEl.innerHTML = buildSummary(data);
    renderResultCards(data);
    showShareLink(data.share_token);
    if (data.share_token) {
      history.replaceState(null, "", `#results?share=${encodeURIComponent(data.share_token)}`);
    }
  } catch (err) {
    summaryEl.innerHTML = `<p class="error-msg">${escapeHtml(err.message)}</p>`;
    gridEl.innerHTML = '<div class="empty-state">Something went wrong. Check that the API is running with trained models.</div>';
  }
}

function resetDiscover() {
  state.watchedRecently = null;
  state.freshStart = false;
  state.sessionMovies = [];
  state.mood = null;
  state.era = "no_preference";
  const hint = $("step-1-hint");
  if (hint) {
    hint.textContent = "";
    hint.classList.remove("visible");
  }
  goStep(1);
  const searchPanel = $("search-panel");
  if (searchPanel) searchPanel.style.display = "none";
  $("btn-watched-yes")?.classList.remove("selected");
  $("btn-watched-no")?.classList.remove("selected");
  renderSelectedMovies();
  $("next-2") && ($("next-2").disabled = true);
  document.querySelectorAll("#mood-options .option-card, #era-options .option-card").forEach((c) => {
    c.classList.remove("selected");
  });
  $("era-options")?.querySelector('[data-era="no_preference"]')?.classList.add("selected");
}

function initDiscover() {
  const savedUid = localStorage.getItem("recsys_user_id");
  const userInput = $("user-id");
  if (savedUid && userInput) userInput.value = savedUid;
}

function bindEvents() {
  document.querySelectorAll("[data-route]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.preventDefault();
      const route = el.dataset.route;
      if (route === "discover") {
        resetDiscover();
        initDiscover();
      }
      navigate(route);
    });
  });

  $("btn-watched-yes")?.addEventListener("click", () => {
    state.watchedRecently = true;
    state.freshStart = false;
    const panel = $("search-panel");
    if (panel) panel.style.display = "block";
    $("btn-watched-yes")?.classList.add("selected");
    $("btn-watched-no")?.classList.remove("selected");
    validateStep1();
  });

  $("btn-watched-no")?.addEventListener("click", async () => {
    state.watchedRecently = false;
    state.freshStart = true;
    state.sessionMovies = [];
    const panel = $("search-panel");
    if (panel) panel.style.display = "none";
    $("btn-watched-no")?.classList.add("selected");
    $("btn-watched-yes")?.classList.remove("selected");
    renderSelectedMovies();
    validateStep1();
    const hint = $("step-1-hint");
    if (hint) {
      hint.textContent = "Fresh start — taking you to mood selection…";
      hint.classList.add("visible");
    }
    await loadReturningHistory();
    goStep(2);
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  $("movie-search")?.addEventListener("input", (e) => {
    clearTimeout(searchTimeout);
    searchTimeout = setTimeout(() => searchMovies(e.target.value), 250);
  });

  $("next-1")?.addEventListener("click", async () => {
    await loadReturningHistory();
    goStep(2);
  });
  $("back-2")?.addEventListener("click", () => goStep(1));
  $("next-2")?.addEventListener("click", () => goStep(3));
  $("back-3")?.addEventListener("click", () => goStep(2));

  $("submit-onboarding")?.addEventListener("click", () => {
    if (!state.mood) {
      alert("Pick a mood in Step 2 first.");
      goStep(2);
      return;
    }
    showResults();
  });

  $("start-over")?.addEventListener("click", () => {
    sessionStorage.removeItem("cinematch_last_results");
    resetDiscover();
    navigate("discover");
  });

  $("back-to-discover")?.addEventListener("click", () => navigate("discover"));

  window.addEventListener("hashchange", () => navigate(parseRoute(), false));
}

function boot() {
  bindEvents();
  checkHealth();
  loadDatasetStats();
  loadOnboardingOptions();
  initDiscover();

  const route = parseRoute();
  navigate(route, false);

  const shareToken = getShareTokenFromHash();

  if (route === "results") {
    if (shareToken) {
      fetch(`/recommend/decode?token=${encodeURIComponent(shareToken)}`)
        .then((r) => r.json())
        .then((decoded) => {
          renderPrefsRecap();
          $("results-summary").innerHTML = "<strong>Shared watchlist</strong> — loaded from link.";
          if (decoded.item_ids?.length) {
            fetch(`/catalog/items?ids=${decoded.item_ids.join(",")}`)
              .then((r) => r.json())
              .then((items) => {
                renderResultCards({
                  item_ids: decoded.item_ids,
                  items: items.map((it) => ({
                    ...it,
                    poster_url: `/posters/${it.item_id}`,
                    score: 0,
                    reason: "preference matching",
                    reason_detail: "From a shared recommendation link.",
                  })),
                });
              });
          }
        })
        .catch(() => navigate("discover", true));
      return;
    }
    const saved = sessionStorage.getItem("cinematch_last_results");
    if (saved) {
      try {
        const { data, state: savedState } = JSON.parse(saved);
        Object.assign(state, savedState);
        renderPrefsRecap();
        $("results-summary").innerHTML = buildSummary(data);
        renderResultCards(data);
        showShareLink(data.share_token);
      } catch (_) {
        navigate("discover", true);
      }
    } else {
      navigate("discover", true);
    }
  }
}

document.addEventListener("DOMContentLoaded", boot);
