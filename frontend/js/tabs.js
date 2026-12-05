/**
 * tabs.js — Discover tab switching, Precomputed Newspaper Editorial Preview, and Semantic Search.
 */

const Tabs = (() => {
  let feedArticles = [];
  let feedVersion = 0;
  let feedObserver = null;
  let scrollObserver = null;
  let feedQueue = [];
  let feedRendered = 0;
  let pinnedArticleForFeed = null;
  let feedPage = 0;
  let feedTotal = 0;
  let feedHasMore = true;
  let feedLoading = false;
  let similarControls = null;
  let similarFilters = {section: '', subsection: '', dateFrom: '', dateTo: '', sort: 'confidence'};
  let searchControls = null;
  let searchDataset = '';
  let searchFilters = {section: '', subsection: '', dateFrom: '', dateTo: '', sort: 'relevance'};
  let searchVersion = 0;
  let searchDebounceTimer = null;

  const FEED_CHUNK = 12;
  const FEED_PAGE  = 24;

  const escHtml = (s) => String(s == null ? '' : s).replace(/[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  // ─── TAB NAVIGATION ─────────────────────────────────────────────────────────
  function switchTab(tabName) {
    const nav = document.getElementById('tabs-nav');
    if (nav) {
      nav.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.tab === tabName);
      });
    }

    document.querySelectorAll('.tab-panel').forEach(panel => {
      panel.classList.toggle('active', panel.id === `tab-${tabName}`);
    });

    const live = tabName === 'hybrid-lab';
    const isRecommendMode = tabName === 'similar' || tabName === 'hybrid-lab';
    State.set({activeTab: tabName, activeDataset: live ? State.get().activeLiveDataset : State.get().activePrecompDataset});
    const readerViewEl = document.getElementById('reader-view');
    if (readerViewEl) readerViewEl.dataset.tab = tabName;

    const slotSaved = document.getElementById('wb-browser-slot-saved');
    const slotLive = document.getElementById('wb-browser-slot-live');
    if (slotSaved) slotSaved.hidden = live;
    if (slotLive) slotLive.hidden = !live;

    const fwBtn = document.getElementById('wb-fullwidth-preview-btn');
    if (fwBtn) fwBtn.classList.toggle('hidden', tabName !== 'similar');
    const toggleBrowserBtn = document.getElementById('wb-toggle-browser-btn');
    if (toggleBrowserBtn) toggleBrowserBtn.classList.toggle('hidden', !isRecommendMode);

    window.shuffleRandomizer?.();
    window.syncNewsroomHeader?.();

    if (tabName === 'similar') {
      buildFeed();
    } else if (tabName === 'editor') {
      if (window.Editor) Editor.refreshDbHealth();
    }
  }

  // ─── PRECOMPUTED EDITORIAL PREVIEW ──────────────────────────────────────────

  async function loadNextFeedPage(token = feedVersion) {
    if (feedLoading || !feedHasMore) return;
    const dataset = State.get().activePrecompDataset;
    if (!dataset) { feedHasMore = false; return; }
    feedLoading = true;
    try {
      const page = feedPage + 1;
      const data = await Api.articles({dataset, page, perPage: FEED_PAGE, ...similarFilters});
      if (token !== feedVersion || dataset !== State.get().activePrecompDataset) return;
      const articles = data.articles || [];
      feedPage = page;
      feedTotal = data.total || 0;
      feedArticles.push(...articles);
      feedQueue.push(...articles);
      feedHasMore = feedArticles.length < feedTotal && articles.length > 0;
    } finally {
      if (token === feedVersion) feedLoading = false;
    }
  }

  function deriveTopicHeadline(article) {
    const explicitTopic = article.topic || article.cluster_title || (Array.isArray(article.story_events) && article.story_events[0]);
    if (explicitTopic) return titleCase(String(explicitTopic));
    const sub = article.subsection ? titleCase(article.subsection) : '';
    const sec = article.section ? titleCase(article.section) : '';
    if (sec && sub && sub.toLowerCase() !== sec.toLowerCase()) {
      return `${sec} · ${sub} — Related Coverage`;
    }
    if (sec) return `${sec} — Related Coverage`;
    return 'Editorial Selection — Related Coverage';
  }

  function deriveImageCaption(article) {
    return article.image_caption || article.caption || article.photo_credit || article.image_source || '';
  }

  function buildEditorialLeadLink(article) {
    const title = escHtml(article.title || 'Untitled story');
    if (isSafeHttpUrl(article.url)) {
      return `<a href="${escHtml(article.url)}" target="_blank" rel="noopener">${title}</a>`;
    }
    return title;
  }

  /** Build the newspaper-style Precomputed Editorial Preview block for one source story. */
  function buildFeedWidget(article) {
    const widget = document.createElement('article');
    widget.className = 'feed-widget';
    widget.dataset.id = article.id;
    widget._article = article;
    widget._previewMode = 'desktop';

    const secLabel = [article.section, article.subsection].filter(Boolean).map(titleCase).join(' · ') || 'News';
    const dateLabel = formatEditorialDate(article.date);
    const topicHeadline = deriveTopicHeadline(article);
    const caption = deriveImageCaption(article);

    const mediaHtml = article.image
      ? `<img src="${escHtml(article.image)}" alt="${escHtml(article.title || '')}" loading="lazy" onerror="this.parentElement.innerHTML='<div class=\\'editorial-media-empty\\'>Photograph unavailable</div>'" />`
      : `<div class="editorial-media-empty">Photograph unavailable</div>`;

    widget.innerHTML = `
      <div class="precomp-preview-toolbar">
        <div class="precomp-toolbar-left">
          <span class="precomp-preview-label">Editorial preview · Precomputed</span>
          <span class="precomp-toolbar-sub">Saved rankings</span>
        </div>
        <div class="precomp-toolbar-right">
          <div class="preview-mode-group" role="group" aria-label="Preview layout">
            <button type="button" class="preview-mode-btn active" data-preview-mode="desktop">Desktop</button>
            <button type="button" class="preview-mode-btn" data-preview-mode="mobile">Mobile</button>
          </div>
          <button type="button" class="feed-mmr-btn active" data-action="toggle-mmr" title="Toggle MMR diversity ordering">
            <span class="mmr-label">MMR: ON</span>
          </button>
          <button type="button" class="btn-inspect-precomp" data-action="inspect-evidence">
            Inspect Recommendations
          </button>
        </div>
      </div>

      <section class="editorial-sheet" data-preview-mode="desktop">
        <header class="editorial-masthead">
          <div class="editorial-masthead-wordmark">News Recommender</div>
          <div class="editorial-masthead-sub">Editorial Precomputed Edition</div>
        </header>

        <div class="editorial-infocus-bar">
          <span class="editorial-infocus-label">IN FOCUS</span>
          <span class="editorial-infocus-meta" data-slot="infocus-count">1 Lead · Loading saved matches…</span>
        </div>

        <h2 class="editorial-topic-headline">${escHtml(topicHeadline)}</h2>

        <div class="editorial-columns">
          <div class="editorial-col-lead">
            <div class="editorial-lead-meta">
              <span class="editorial-lead-section">${escHtml(secLabel)}</span>
              ${dateLabel ? `<span class="editorial-lead-date">${escHtml(dateLabel)}</span>` : ''}
            </div>
            <h3 class="editorial-lead-title">${buildEditorialLeadLink(article)}</h3>
          </div>

          <div class="editorial-col-media">
            <div class="editorial-media-frame">${mediaHtml}</div>
            ${caption ? `<figcaption class="editorial-media-caption">${escHtml(caption)}</figcaption>` : ''}
          </div>

          <div class="editorial-col-recs" data-slot="recommendations" aria-label="Precomputed recommended articles">
            <div class="editorial-rec-empty">Loading saved recommendations…</div>
          </div>
        </div>

        <div class="editorial-extra-recs hidden" data-slot="extra-recs"></div>
      </section>`;

    // Desktop / Mobile preview toggle
    widget.querySelectorAll('.preview-mode-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.previewMode === 'mobile' ? 'mobile' : 'desktop';
        widget._previewMode = mode;
        const sheet = widget.querySelector('.editorial-sheet');
        if (sheet) sheet.dataset.previewMode = mode;
        widget.querySelectorAll('.preview-mode-btn').forEach((b) => {
          b.classList.toggle('active', b.dataset.previewMode === mode);
        });
      });
    });

    // MMR toggle
    const mmrBtn = widget.querySelector('[data-action="toggle-mmr"]');
    if (mmrBtn) {
      mmrBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        const currentMmr = widget._useMmr !== false;
        widget._useMmr = !currentMmr;
        if (widget._cachedData) {
          renderWidgetRecs(widget, widget._cachedData, widget._useMmr);
        }
      });
    }

    // Open 3-level Evidence Drawer for all precomputed recs
    const inspectBtn = widget.querySelector('[data-action="inspect-evidence"]');
    if (inspectBtn) {
      inspectBtn.addEventListener('click', () => {
        const recs = widget._sortedRecs || [];
        if (!recs.length) {
          showToast('No precomputed recommendations recorded for this article.', 'info');
          return;
        }
        EvidenceDrawer.open({
          items: recs,
          activeIndex: 0,
          sourceArticle: widget._article,
          mode: 'precomputed',
          dataset: State.get().activePrecompDataset || '',
        });
      });
    }

    return widget;
  }

  /** Build one minimal editorial item for the right column (headline + actual date only). */
  function buildRightColumnRecItem(rec) {
    const art = Object.assign({}, rec.article || rec);
    const item = document.createElement('article');
    item.className = 'editorial-rec-item';

    const titleHtml = isSafeHttpUrl(art.url)
      ? `<a href="${escHtml(art.url)}" target="_blank" rel="noopener">${escHtml(art.title || 'Untitled story')}</a>`
      : escHtml(art.title || 'Untitled story');
    const dateStr = formatEditorialDate(art.date);

    item.innerHTML = `
      <h4 class="editorial-rec-title">${titleHtml}</h4>
      ${dateStr ? `<div class="editorial-rec-date">${escHtml(dateStr)}</div>` : ''}`;
    return item;
  }

  /** Separate "More from <section>" block when backend returns a fallback. */
  function renderFallback(widget, fallback) {
    widget.querySelectorAll('.feed-fallback').forEach((el) => el.remove());
    const sheet = widget.querySelector('.editorial-sheet');
    const items = (fallback && fallback.items) || [];
    if (!sheet || !items.length) return;

    const box = document.createElement('div');
    box.className = 'feed-fallback';
    box.innerHTML = `
      <div class="feed-fallback-head">
        <span class="feed-fallback-title">${escHtml(fallback.heading)}</span>
        <span class="feed-fallback-note">${escHtml(fallback.note)}</span>
      </div>
      <div class="feed-fallback-grid">
        ${items.map((art) => `
          <a class="feed-fallback-item"${isSafeHttpUrl(art.url) ? ` href="${escHtml(art.url)}" target="_blank" rel="noopener"` : ''}>
            <span class="feed-fallback-sec">${escHtml((art.section || 'General').toUpperCase())}</span>
            <span class="feed-fallback-hl">${escHtml(art.title)}</span>
            <span class="feed-fallback-meta">${escHtml(formatEditorialDate(art.date))}${art.pageViews ? ` · ${Number(art.pageViews).toLocaleString()} views` : ''}</span>
          </a>`).join('')}
      </div>`;
    sheet.insertAdjacentElement('afterend', box);
  }

  /** Populate the 3-column IN FOCUS editorial slot + any additional slots (>3). */
  function renderWidgetRecs(widget, data, useMmr) {
    widget._cachedData = data;
    if (data && data.source_article) {
      widget._article = data.source_article;
    }
    if (useMmr === undefined) {
      useMmr = widget._useMmr !== undefined ? widget._useMmr : (State.get().diversify !== false);
    }
    widget._useMmr = useMmr;

    const mmrBtn = widget.querySelector('[data-action="toggle-mmr"]');
    if (mmrBtn) {
      mmrBtn.className = `feed-mmr-btn ${useMmr ? 'active' : 'inactive'}`;
      mmrBtn.innerHTML = `<span class="mmr-label">${useMmr ? 'MMR: ON' : 'RAW RANK'}</span>`;
      mmrBtn.title = useMmr
        ? 'MMR Diversity ON. Click to switch to raw relevance order.'
        : 'Raw relevance order. Click to restore MMR diversity.';
    }

    const list = widget.querySelector('[data-slot="recommendations"]');
    const extraWrap = widget.querySelector('[data-slot="extra-recs"]');
    const countSlot = widget.querySelector('[data-slot="infocus-count"]');
    if (list) list.innerHTML = '';
    if (extraWrap) {
      extraWrap.innerHTML = '';
      extraWrap.classList.add('hidden');
    }

    let recs = (data.recommendations || [])
      .filter(r => String((r.article || r).id) !== String(widget.dataset.id))
      .slice();

    if (useMmr) {
      recs.sort((a, b) => (a.rank || 0) - (b.rank || 0));
    } else {
      recs.sort((a, b) => {
        if (a.rank_raw != null && b.rank_raw != null) return a.rank_raw - b.rank_raw;
        return (b.score || 0) - (a.score || 0);
      });
    }

    const requested = State.get().topK;
    const shownRecs = recs.slice(0, requested);
    widget._sortedRecs = shownRecs;

    if (!shownRecs.length) {
      if (countSlot) countSlot.textContent = '1 Lead · 0 Recommended';
      if (list) list.innerHTML = '<div class="editorial-rec-empty">No precomputed recommendations saved for this story.</div>';
      renderFallback(widget, data.fallback);
      return;
    }

    const primaryThree = shownRecs.slice(0, 3);
    const additionalRecs = shownRecs.slice(3);

    if (countSlot) {
      countSlot.textContent = `1 Lead · ${primaryThree.length} Featured${additionalRecs.length ? ` · ${shownRecs.length} Total` : ''}`;
    }

    primaryThree.forEach((rec) => {
      list?.appendChild(buildRightColumnRecItem(rec));
    });

    if (additionalRecs.length && extraWrap) {
      extraWrap.classList.remove('hidden');
      const head = document.createElement('div');
      head.className = 'editorial-extra-head';
      head.innerHTML = `<span class="editorial-extra-kicker">Additional Precomputed Recommendations (${additionalRecs.length})</span>`;

      const grid = document.createElement('div');
      grid.className = 'editorial-extra-grid';
      additionalRecs.forEach((rec, extraIdx) => {
        const art = Object.assign({}, rec.article || rec);
        const card = document.createElement('div');
        card.className = 'editorial-extra-item';
        const titleHtml = isSafeHttpUrl(art.url)
          ? `<a href="${escHtml(art.url)}" target="_blank" rel="noopener">${escHtml(art.title || 'Untitled story')}</a>`
          : escHtml(art.title || 'Untitled story');
        const dateStr = formatEditorialDate(art.date);
        const secStr = art.section ? titleCase(art.section) : '';
        card.innerHTML = `
          <div class="editorial-extra-title">${titleHtml}</div>
          <div class="editorial-extra-meta">
            <span>${escHtml([secStr, dateStr].filter(Boolean).join(' · '))}</span>
            <button type="button" class="editorial-extra-inspect">Evidence</button>
          </div>`;
        card.querySelector('.editorial-extra-inspect')?.addEventListener('click', () => {
          EvidenceDrawer.open({
            items: shownRecs,
            activeIndex: 3 + extraIdx,
            sourceArticle: widget._article,
            mode: 'precomputed',
            dataset: State.get().activePrecompDataset || '',
          });
        });
        grid.appendChild(card);
      });
      extraWrap.append(head, grid);
    }

    renderFallback(widget, data.fallback);
  }

  /** Fetch + fill a single editorial sheet when it scrolls near viewport. */
  async function loadWidgetRecommendations(widget) {
    if (widget.dataset.loaded === 'true') return;
    widget.dataset.loaded = 'true';

    const articleId = widget.dataset.id;
    const { topK, diversify } = State.get();
    try {
      const precompDs = State.get().activePrecompDataset || State.get().activeDataset;
      const data = await Api.precomputedRecs(articleId, topK, precompDs, diversify);
      renderWidgetRecs(widget, data);
    } catch (err) {
      const list = widget.querySelector('[data-slot="recommendations"]');
      if (list) {
        list.innerHTML = `<div class="editorial-rec-empty">Could not load saved recommendations: ${escHtml(err.message)}</div>`;
      }
    }
  }

  function observeWidgets(widgets) {
    if (!feedObserver) {
      feedObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            feedObserver.unobserve(entry.target);
            loadWidgetRecommendations(entry.target);
          }
        });
      }, { root: null, rootMargin: '400px 0px', threshold: 0.01 });
    }
    const nodes = widgets || document.querySelectorAll('#article-feed .feed-widget');
    nodes.forEach(w => feedObserver.observe(w));
  }

  function skeletonFeed(n = 1) {
    return Array(n).fill(`
      <div class="feed-widget feed-widget-skeleton">
        <div class="skeleton" style="height:24px;width:260px;margin-bottom:10px"></div>
        <div class="skeleton" style="height:380px;width:100%"></div>
      </div>`).join('');
  }

  function setSentinel(state) {
    const sentinel = document.getElementById('article-feed-sentinel');
    if (!sentinel) return;
    if (state === 'more') {
      sentinel.classList.remove('done');
      sentinel.innerHTML = '<span class="feed-sentinel-text">Scroll for more stories…</span>';
    }
  }

  function markFeedEnd() {
    if (scrollObserver) { scrollObserver.disconnect(); scrollObserver = null; }
    const sentinel = document.getElementById('article-feed-sentinel');
    if (!sentinel) return;
    sentinel.classList.add('done');
    sentinel.innerHTML = feedRendered
      ? `<span class="feed-sentinel-text">End of feed — ${feedRendered} source stories shown.</span>`
      : '';
  }

  async function appendFeedChunk() {
    const feed = document.getElementById('article-feed');
    if (!feed) return;
    const token = feedVersion;
    if (!feedQueue.length && feedHasMore) {
      setSentinel('more');
      await loadNextFeedPage(token);
    }
    if (token !== feedVersion) return;
    if (!feedQueue.length) { markFeedEnd(); return; }

    const batch = feedQueue.splice(0, FEED_CHUNK);
    const added = [];
    const frag = document.createDocumentFragment();
    batch.forEach(art => {
      const w = buildFeedWidget(art);
      frag.appendChild(w);
      added.push(w);
    });
    feed.appendChild(frag);
    feedRendered += batch.length;

    observeWidgets(added);
    if (feedQueue.length || feedHasMore) setSentinel('more');
    else markFeedEnd();
  }

  function observeSentinel() {
    const sentinel = document.getElementById('article-feed-sentinel');
    if (!sentinel || (!feedQueue.length && !feedHasMore)) return;
    if (scrollObserver) scrollObserver.disconnect();
    scrollObserver = new IntersectionObserver((entries) => {
      if (entries.some(e => e.isIntersecting)) appendFeedChunk();
    }, { root: null, rootMargin: '600px 0px', threshold: 0 });
    scrollObserver.observe(sentinel);
  }

  async function buildFeed() {
    const token = ++feedVersion;
    const feed = document.getElementById('article-feed');
    if (!feed) return;

    if (feedObserver) { feedObserver.disconnect(); feedObserver = null; }
    if (scrollObserver) { scrollObserver.disconnect(); scrollObserver = null; }
    feedQueue = [];
    feedArticles = [];
    feedPage = 0;
    feedTotal = 0;
    feedHasMore = true;
    feedLoading = false;
    feedRendered = 0;

    feed.innerHTML = skeletonFeed(1);
    setSentinel('more');

    try {
      await loadNextFeedPage(token);
      if (token !== feedVersion) return;
    } catch (err) {
      if (token !== feedVersion) return;
      feed.innerHTML = `
        <div class="empty-state">
          <div class="empty-icon">!</div>
          <h3>Could not load articles</h3>
          <p>${escHtml(err.message)}</p>
        </div>`;
      markFeedEnd();
      return;
    }

    const banner = document.getElementById('reader-empty-banner');
    if (!feedArticles.length) {
      if (banner) banner.classList.remove('hidden');
      feed.innerHTML = '<div class="empty-state"><div class="empty-icon">≡</div><h3>No source articles found</h3><p>Clear or broaden the section and date filters, or select a cached dataset.</p></div>';
      markFeedEnd();
      return;
    } else {
      if (banner) banner.classList.add('hidden');
    }

    let list = feedArticles;
    if (pinnedArticleForFeed) {
      list = [pinnedArticleForFeed, ...list.filter(a => String(a.id) !== String(pinnedArticleForFeed.id))];
    }

    feed.innerHTML = '';
    feedQueue = list.slice();
    await appendFeedChunk();
    observeSentinel();

    if (pinnedArticleForFeed) {
      const pinnedWidget = feed.querySelector(`.feed-widget[data-id="${pinnedArticleForFeed.id}"]`);
      if (pinnedWidget) {
        loadWidgetRecommendations(pinnedWidget);
        pinnedWidget.scrollIntoView({ behavior: 'smooth', block: 'start' });
        pinnedWidget.classList.add('widget-highlighted');
        setTimeout(() => pinnedWidget.classList.remove('widget-highlighted'), 2200);
      }
      pinnedArticleForFeed = null;
    }
  }

  async function populateArticlePicker() {
    feedArticles = [];
    return buildFeed();
  }

  // ─── SEMANTIC SEARCH ────────────────────────────────────────────────────────
  async function performSearch(query) {
    if (!query || !query.trim()) return;
    query = query.trim();

    if (State.get().activeTab !== 'search') {
      switchTab('search');
    }

    const searchInput = document.getElementById('search-query-input');
    if (searchInput) searchInput.value = query;

    const resultsContainer = document.getElementById('search-results-container');
    const resultsGrid = document.getElementById('search-results-grid');
    const resultMeta = document.getElementById('search-result-meta');
    const emptyState = document.getElementById('search-empty');

    if (resultsContainer) resultsContainer.classList.remove('hidden');
    if (emptyState) emptyState.classList.add('hidden');
    if (resultsGrid) showSpinner(resultsGrid, 4);

    if (!searchDataset || (searchControls && !searchControls.isValid())) return;
    const token = ++searchVersion;
    const { topK, useBoosts, diversify } = State.get();
    const method = document.getElementById('search-method-select')?.value || 'hybrid+rerank';

    const startTime = performance.now();
    try {
      const data = await Api.recommend({
        query,
        dataset: searchDataset,
        topK,
        method,
        useBoosts,
        diversify,
        section: searchFilters.section || null,
        subsection: searchFilters.subsection || null,
        dateFrom: searchFilters.dateFrom || null,
        dateTo: searchFilters.dateTo || null,
        resultSort: searchFilters.sort || 'relevance',
      });
      if (token !== searchVersion) return;

      data.latency_ms = Math.round(performance.now() - startTime);
      if (resultMeta) renderResultMeta(resultMeta, data);

      if (resultsGrid) {
        const recs = data.recommendations || [];
        if (recs.length === 0) {
          if (resultsContainer) resultsContainer.classList.add('hidden');
          if (emptyState) emptyState.classList.remove('hidden');
        } else {
          renderCards(resultsGrid, recs, {
            dataset: searchDataset,
            mode: method === 'hybrid+rerank' ? 'precomputed' : 'live',
            timings: data.timings || null,
          });
          renderNotes(resultsGrid, data.notes || [], data.low_confidence || false);
        }
      }
    } catch (err) {
      if (token !== searchVersion) return;
      if (resultsGrid) {
        resultsGrid.innerHTML = `
          <div class="empty-state">
            <div class="empty-icon">!</div>
            <h3>Search request failed</h3>
            <p>${escHtml(err.message)}</p>
          </div>`;
      }
    }
  }

  function debouncedSearch(query) {
    clearTimeout(searchDebounceTimer);
    if (!query || !query.trim()) return;
    searchDebounceTimer = setTimeout(() => performSearch(query), 320);
  }

  function selectArticle(article) {
    if (!article) return;
    const { activeTab } = State.get();
    if (activeTab !== 'similar') {
      pinnedArticleForFeed = article;
      switchTab('similar');
      return;
    }

    const input = document.getElementById('story-finder-input');
    const clearBtn = document.getElementById('story-finder-clear');
    const dropdown = document.getElementById('story-finder-dropdown');
    if (input) input.value = article.title || '';
    if (clearBtn) clearBtn.classList.remove('hidden');
    if (dropdown) dropdown.classList.add('hidden');

    const feed = document.getElementById('article-feed');
    if (!feed) return;

    const existingWidget = feed.querySelector(`.feed-widget[data-id="${article.id}"]`);
    if (existingWidget) {
      feed.prepend(existingWidget);
      loadWidgetRecommendations(existingWidget);
      existingWidget.scrollIntoView({ behavior: 'smooth', block: 'start' });
      existingWidget.classList.add('widget-highlighted');
      setTimeout(() => existingWidget.classList.remove('widget-highlighted'), 2200);
    } else {
      const newWidget = buildFeedWidget(article);
      feed.prepend(newWidget);
      loadWidgetRecommendations(newWidget);
      newWidget.scrollIntoView({ behavior: 'smooth', block: 'start' });
      newWidget.classList.add('widget-highlighted');
      setTimeout(() => newWidget.classList.remove('widget-highlighted'), 2200);
    }
  }

  // ─── STORY FINDER ───────────────────────────────────────────────────────────
  function initStoryFinder() {
    const box = document.getElementById('story-finder-box');
    const input = document.getElementById('story-finder-input');
    const clearBtn = document.getElementById('story-finder-clear');
    const dropdown = document.getElementById('story-finder-dropdown');
    if (!box || !input || !dropdown) return;

    let selectedIndex = -1;
    let currentMatches = [];
    let finderRequest = 0;
    let finderTimer = null;

    function renderMatches(matches) {
      currentMatches = matches;
      selectedIndex = -1;
      if (!matches.length) {
        dropdown.innerHTML = '<div class="story-finder-item-empty">No matching articles found.</div>';
        dropdown.classList.remove('hidden');
        return;
      }
      dropdown.innerHTML = matches.map((art, idx) => {
        const sec = escHtml((art.section || 'General').toUpperCase());
        const safeTitle = escHtml(art.title || 'Untitled article');
        const dateStr = formatEditorialDate(art.date);
        return `
          <div class="story-finder-item" data-idx="${idx}" data-id="${escHtml(art.id)}">
            <div class="story-finder-item-content">
              <div class="story-finder-item-title" title="${safeTitle}">${safeTitle}</div>
              <div class="story-finder-item-meta">
                <span class="story-finder-item-sec">${sec}</span>
                ${dateStr ? `<span>${escHtml(dateStr)}</span>` : ''}
              </div>
            </div>
            <span style="font-size:0.78rem;color:var(--ink-muted);">→</span>
          </div>`;
      }).join('');
      dropdown.classList.remove('hidden');
    }

    async function searchTitles(query) {
      const token = ++finderRequest;
      const q = (query || '').trim();
      dropdown.innerHTML = '<div class="story-finder-item-empty">Searching selected database…</div>';
      dropdown.classList.remove('hidden');
      try {
        const data = await Api.articles({
          dataset: State.get().activePrecompDataset,
          page: 1,
          perPage: q ? 15 : 12,
          search: q,
          ...similarFilters,
        });
        if (token !== finderRequest) return;
        renderMatches(data.articles || []);
      } catch (error) {
        if (token === finderRequest) {
          dropdown.innerHTML = `<div class="story-finder-item-empty">${escHtml(error.message)}</div>`;
        }
      }
    }

    input.addEventListener('focus', () => {
      clearTimeout(finderTimer);
      finderTimer = setTimeout(() => searchTitles(input.value), 160);
    });

    input.addEventListener('input', () => {
      if (clearBtn) clearBtn.classList.toggle('hidden', !input.value);
      clearTimeout(finderTimer);
      finderTimer = setTimeout(() => searchTitles(input.value), 180);
    });

    dropdown.addEventListener('click', (e) => {
      const item = e.target.closest('.story-finder-item');
      if (item) {
        const idx = parseInt(item.dataset.idx, 10);
        if (currentMatches[idx]) selectArticle(currentMatches[idx]);
      }
    });

    input.addEventListener('keydown', (e) => {
      const items = dropdown.querySelectorAll('.story-finder-item');
      if (dropdown.classList.contains('hidden') || !items.length) {
        if (e.key === 'ArrowDown') searchTitles(input.value);
        return;
      }
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        selectedIndex = (selectedIndex + 1) % items.length;
        items.forEach((it, i) => it.classList.toggle('active', i === selectedIndex));
        items[selectedIndex]?.scrollIntoView({ block: 'nearest' });
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        selectedIndex = (selectedIndex - 1 + items.length) % items.length;
        items.forEach((it, i) => it.classList.toggle('active', i === selectedIndex));
        items[selectedIndex]?.scrollIntoView({ block: 'nearest' });
      } else if (e.key === 'Enter') {
        e.preventDefault();
        if (selectedIndex >= 0 && currentMatches[selectedIndex]) selectArticle(currentMatches[selectedIndex]);
        else if (currentMatches.length > 0) selectArticle(currentMatches[0]);
      } else if (e.key === 'Escape') {
        dropdown.classList.add('hidden');
      }
    });

    if (clearBtn) {
      clearBtn.addEventListener('click', () => {
        input.value = '';
        clearBtn.classList.add('hidden');
        dropdown.classList.add('hidden');
        buildFeed();
      });
    }

    document.addEventListener('click', (e) => {
      if (!box.contains(e.target)) dropdown.classList.add('hidden');
    });
  }

  async function applyModelSwitch() {
    State.set({ modelVersion: '384d' });
    if (typeof window.checkReaderDatabaseState === 'function') {
      await window.checkReaderDatabaseState();
    }
    feedArticles = [];
    buildFeed();
  }

  function selectCategory(sec) {
    if (similarControls) similarControls.set({section: sec, subsection: ''});
    else {
      similarFilters = {...similarFilters, section: sec, subsection: ''};
      syncSimilarSection(sec);
      buildFeed();
    }
  }

  function populateCategoryPills(sections) {
    const container = document.getElementById('reader-category-pills');
    if (!container || !sections) return;
    container.innerHTML = '';

    const allBtn = document.createElement('button');
    allBtn.type = 'button';
    allBtn.className = 'cat-pill' + (!State.get().activeSection ? ' active' : '');
    allBtn.dataset.section = '';
    allBtn.textContent = 'All Stories';
    allBtn.addEventListener('click', () => selectCategory(''));
    container.appendChild(allBtn);

    const primary = ['india', 'business', 'entertainment', 'sports', 'technology', 'explained', 'world', 'opinion', 'cities', 'lifestyle'];
    const sorted = [
      ...primary.filter(s => sections.includes(s)),
      ...sections.filter(s => !primary.includes(s))
    ];

    sorted.forEach(sec => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'cat-pill' + (State.get().activeSection === sec ? ' active' : '');
      btn.dataset.section = sec;
      btn.textContent = titleCase(sec);
      btn.addEventListener('click', () => selectCategory(sec));
      container.appendChild(btn);
    });
  }

  function syncSimilarSection(section) {
    State.set({activeSection: section, similarFilters: {...similarFilters}});
    document.querySelectorAll('#reader-category-pills .cat-pill').forEach(button => {
      button.classList.toggle('active', button.dataset.section === section);
    });
    const sidebar = document.getElementById('section-filter');
    if (sidebar && [...sidebar.options].some(option => option.value === section)) sidebar.value = section;
  }

  async function setSimilarDataset(id, force = false) {
    if (!similarControls) return;
    await similarControls.setDataset(id, {preserve: !force && Boolean(id), notify: true});
  }

  async function initSearchDiscovery() {
    const select = document.getElementById('search-dataset-select');
    const container = document.getElementById('search-discovery-filters');
    if (!select || !container) return;
    searchControls = createDiscoveryFilters(container, filters => {
      searchFilters = filters;
      State.set({searchFilters: {...filters}, searchDataset});
      ++searchVersion;
      const q = document.getElementById('search-query-input')?.value?.trim();
      if (q && State.get().activeTab === 'search') debouncedSearch(q);
    }, {sortMode: 'semantic', defaultSort: 'relevance'});
    try {
      const response = await Api.listDatasets();
      const datasets = (response.datasets || []).filter(item => ['cached', 'live'].includes(item.pipeline_type));
      select.replaceChildren(...datasets.map(item => new Option(`${item.name} [${item.pipeline_type}]`, item.id)));
      if (!datasets.length) select.add(new Option('No datasets available', ''));
      select.disabled = !datasets.length;
      const preferred = State.get().searchDataset || State.get().activePrecompDataset;
      searchDataset = datasets.some(item => item.id === preferred) ? preferred : (datasets[0]?.id || '');
      select.value = searchDataset;
      await searchControls.setDataset(searchDataset);
    } catch (error) {
      select.replaceChildren(new Option(`Datasets unavailable: ${error.message}`, ''));
      select.disabled = true;
    }
    select.addEventListener('change', async () => {
      searchDataset = select.value;
      ++searchVersion;
      await searchControls.setDataset(searchDataset);
      document.getElementById('search-results-container')?.classList.add('hidden');
      document.getElementById('search-empty')?.classList.add('hidden');
      window.syncNewsroomHeader?.();
    });
    const searchMethodSel = document.getElementById('search-method-select');
    if (searchMethodSel) {
      searchMethodSel.addEventListener('change', () => {
        searchMethodSel.dataset.userSet = '1';
        const q = document.getElementById('search-query-input')?.value?.trim();
        if (q && State.get().activeTab === 'search') performSearch(q);
      });
    }
  }

  function init() {
    const similarContainer = document.getElementById('similar-discovery-filters');
    if (similarContainer) {
      similarControls = createDiscoveryFilters(similarContainer, filters => {
        similarFilters = filters;
        syncSimilarSection(filters.section);
        if (State.get().activePrecompDataset) buildFeed();
      }, {defaultSort: 'confidence', allowConfidence: true});
      similarControls.setDataset(State.get().activePrecompDataset || '');
    }
    initSearchDiscovery();

    const nav = document.getElementById('tabs-nav');
    if (nav) {
      nav.addEventListener('click', (e) => {
        const btn = e.target.closest('.tab-btn');
        if (btn && btn.dataset.tab) switchTab(btn.dataset.tab);
      });
    }

    const searchBtn = document.getElementById('search-btn');
    const searchInput = document.getElementById('search-query-input');
    if (searchBtn && searchInput) {
      searchBtn.addEventListener('click', () => performSearch(searchInput.value));
      searchInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') performSearch(searchInput.value);
      });
    }

    document.querySelectorAll('#quick-pills .pill').forEach(pill => {
      pill.addEventListener('click', () => {
        const q = pill.dataset.query || pill.dataset.q;
        if (q) performSearch(q);
      });
    });

    initStoryFinder();
    buildFeed();
  }

  function reloadCurrentTab() {
    const { activeTab } = State.get();
    if (activeTab === 'similar') buildFeed();
    else if (activeTab === 'search') {
      const q = document.getElementById('search-query-input')?.value;
      if (q) performSearch(q);
    }
  }

  function clearArticlesCache() {
    feedVersion++;
    pinnedArticleForFeed = null;
    const input = document.getElementById('story-finder-input');
    if (input) input.value = '';
    document.getElementById('story-finder-dropdown')?.classList.add('hidden');
    feedArticles = [];
  }

  return {
    init, switchTab, performSearch, populateArticlePicker, buildFeed, reloadCurrentTab,
    populateCategoryPills, selectCategory, applyModelSwitch, selectArticle, clearArticlesCache,
    setSimilarDataset, buildFeedWidget, renderWidgetRecs,
    get _allArticlesCache() { return feedArticles; },
  };
})();

window.Tabs = Tabs;
