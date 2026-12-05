/**
 * app.js — Main application orchestrator.
 * Coordinates themes, sidebar, controls, initial load, and event listeners.
 */

document.addEventListener('DOMContentLoaded', async () => {
  await ConnectionManager.ready();
  const power = document.getElementById('model-power');
  const powerLabel = document.getElementById('model-power-label');
  const powerStatus = document.getElementById('model-power-status');
  let modelTimer;
  let modelRequest = 0;

  function showModelState({state, backend, device}) {
    const remoteGpu = /cuda|gpu|tesla|nvidia/i.test(device || '');
    ConnectionManager.updateWorkerIndicator(state === 'ready' && backend === 'remote' && remoteGpu, device || '');
    const provider = backend === 'local' ? 'Local CPU' : remoteGpu ? 'Remote GPU' : 'Remote worker';
    const labels = {
      off: ['Model On', 'Enable neural search and ingestion. Live related articles work with models off.'],
      loading: ['Starting model…', 'Connecting to the worker or loading the local CPU model.'],
      ready: [provider, 'Embedding model ready on ' + provider + '.'],
      disabled: ['Light mode', 'Neural models are disabled by NEWSREC_NEURAL=0.'],
      error: ['Retry Model', 'Model loading failed. Check the server log, then retry.'],
      unknown: ['Check status', 'Could not reach the server. Click to check the model status.'],
    };
    const [label, detail] = labels[state];
    power.dataset.state = state;
    power.disabled = ['loading', 'ready', 'disabled'].includes(state);
    powerLabel.textContent = label;
    power.title = detail;
    powerStatus.textContent = detail;
    updateRankingControls();
  }

  async function syncModel(activate = false) {
    clearTimeout(modelTimer);
    const request = ++modelRequest;
    if (activate) showModelState({state: 'loading'});
    try {
      const model = await (activate ? Api.activateModels() : Api.modelStatus());
      if (request !== modelRequest) return;
      const wasLoading = power.dataset.state === 'loading';
      showModelState(model);
      if (model.state === 'loading' || model.backend === 'remote') {
        modelTimer = setTimeout(() => syncModel(), model.state === 'loading' ? 1000 : 30000);
      }
      if (wasLoading && model.state === 'error') UI.showToast(power.title, 'error');
    } catch (err) {
      if (request === modelRequest) showModelState({state: 'unknown'});
    }
  }
  window.refreshModelStatus = () => syncModel();
  power.addEventListener('click', () => syncModel(power.dataset.state !== 'unknown'));
  window.addEventListener('focus', () => syncModel());

  // ─── 0. FAILSAFE DISMISSAL ───────────────────────────────────────────────────
  // Ensure the loading overlay NEVER gets permanently stuck regardless of background delays
  setTimeout(() => {
    const overlay = document.getElementById('loading-overlay');
    const appEl = document.getElementById('app');
    if (overlay && !overlay.classList.contains('fade-out')) {
      overlay.classList.add('fade-out');
      if (appEl) appEl.classList.remove('hidden');
      setTimeout(() => { try { overlay.remove(); } catch (_) {} }, 400);
    }
  }, 1200);

  // ─── 1. THEME TOGGLE ────────────────────────────────────────────────────────
  const themeToggle = document.getElementById('theme-toggle');
  const themeIcon = document.getElementById('theme-icon');

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    if (themeIcon) {
      themeIcon.textContent = theme === 'dark' ? '☀️' : '🌙';
    }
    localStorage.setItem('theme', theme);
  }

  const savedTheme = localStorage.getItem('theme') || 'dark';
  applyTheme(savedTheme);

  if (themeToggle) {
    themeToggle.addEventListener('click', () => {
      const current = document.documentElement.getAttribute('data-theme') || 'dark';
      const next = current === 'dark' ? 'light' : 'dark';
      applyTheme(next);
      State.set({ theme: next });
    });
  }

  // ─── 2. MOBILE SIDEBAR TOGGLE ───────────────────────────────────────────────
  const sidebarToggle = document.getElementById('sidebar-toggle');
  const sidebar = document.getElementById('sidebar');

  if (sidebarToggle && sidebar) {
    sidebarToggle.addEventListener('click', () => {
      sidebar.classList.toggle('open');
    });

    // Close when clicking outside on mobile
    document.addEventListener('click', (e) => {
      if (!sidebar.contains(e.target) && !sidebarToggle.contains(e.target) && sidebar.classList.contains('open')) {
        sidebar.classList.remove('open');
      }
    });
  }

  // ─── 3. RECSYS CONTROLS BINDING: DUAL-PIPELINE DATABASE SELECTORS ─────────
  const precompSelectSidebar = document.getElementById('reader-precomp-dataset-select');
  const precompSelectTab = document.getElementById('similar-precomp-dataset-select');
  const precompBadgeSidebar = document.getElementById('reader-precomp-dataset-badge');
  const precompStatsTab = document.getElementById('similar-precomp-stats-badge');

  const liveSelectTab = document.getElementById('hybrid-lab-dataset-select');
  const liveStatsTab = document.getElementById('hybrid-lab-stats-badge');

  const topKSlider = document.getElementById('top-k-slider');
  const topKValue = document.getElementById('top-k-value');
  const sectionFilter = document.getElementById('section-filter');
  const methodSelect = document.getElementById('method-select');
  const useBoostsToggle = document.getElementById('use-boosts');
  const useDiversityToggle = document.getElementById('use-diversity');

  function updateRankingControls() {
    State.set({savedRanksOnly: true});
    methodSelect.disabled = useBoostsToggle.disabled = true;
    methodSelect.value = 'hybrid+rerank';
    useBoostsToggle.checked = true;
  }
  updateRankingControls();
  syncModel();

  let precompPicker;
  function applyReaderDataset(live, id, force = false) {
    const key = live ? 'activeLiveDataset' : 'activePrecompDataset';
    const activeTab = State.get().activeTab;
    const changed = State.get()[key] !== id;
    const active = live ? activeTab === 'hybrid-lab' : activeTab !== 'hybrid-lab';
    if (!live && changed) State.set({activeSection: ''});
    const selectors = live ? [liveSelectTab] : [precompSelectTab, precompSelectSidebar];
    selectors.forEach(select => { select.value = id; });
    if (!live) updateRankingControls();
    State.set({[key]: id, ...(active ? {activeDataset: id} : {})});
    if (live) {
      HybridLab.setDataset(id, force);
    } else {
      precompPicker.setDataset(id, force);
      Tabs.setSimilarDataset(id, force);
      if (changed || force) {
        Tabs.clearArticlesCache();
        if (activeTab === 'similar') Tabs.reloadCurrentTab();
        window.checkReaderDatabaseState?.().catch(e => console.warn(e.message));
        Hero.init();
      }
    }

    const badge = live ? liveStatsTab : precompStatsTab;
    badge.textContent = id ? 'Loading…' : 'No dataset available';
    if (!live) precompBadgeSidebar.textContent = id;
    if (id) Api.dbHealth(id).then(data => {
      if (State.get()[key] !== id) return;
      const n = (data.total_articles || 0).toLocaleString();
      badge.textContent = live ? n + ' articles' : n + ' articles · ' + (data.total_recommendations || 0).toLocaleString() + ' saved matches';
    }).catch(() => { if (State.get()[key] === id) badge.textContent = 'Statistics unavailable'; });
    if (active) refreshRandomizerContext();
  }

  window.setReaderDatasets = (type, datasets) => {
    const live = type === 'live';
    const saved = State.get()[live ? 'activeLiveDataset' : 'activePrecompDataset'];
    const id = datasets.some(d => d.id === saved) ? saved : datasets[0]?.id || '';
    for (const select of live ? [liveSelectTab] : [precompSelectTab, precompSelectSidebar]) {
      select.replaceChildren(...datasets.map(d => {
        return new Option((live ? '' : 'Cached · ') + d.name, d.id);
      }));
      if (!datasets.length) select.add(new Option('No datasets available', ''));
      select.disabled = !datasets.length;
    }
    applyReaderDataset(live, id);
    if (live && datasets.length && !State.get().activePrecompDataset && State.get().activeTab === 'similar') {
      Tabs.switchTab('hybrid-lab');
    }
  };
  for (const select of [precompSelectSidebar, precompSelectTab, liveSelectTab]) {
    select.addEventListener('change', () => applyReaderDataset(select === liveSelectTab, select.value));
  }

  if (topKSlider && topKValue) {
    topKSlider.addEventListener('input', (e) => {
      const val = parseInt(e.target.value, 10);
      topKValue.textContent = val;
      State.set({ topK: val });
      const liveSlider = document.getElementById('live-top-k');
      const liveValue = document.getElementById('live-top-k-value');
      if (liveSlider) liveSlider.value = String(val);
      if (liveValue) {
        liveValue.value = String(val);
        liveValue.textContent = String(val);
      }
    });
    topKSlider.addEventListener('change', () => {
      triggerActiveTabReload();
    });
  }

  if (sectionFilter) {
    sectionFilter.addEventListener('change', (e) => {
      const sec = e.target.value;
      Tabs.selectCategory(sec);
    });
  }

  if (methodSelect) {
    methodSelect.addEventListener('change', (e) => {
      State.set({ method: e.target.value });
      triggerActiveTabReload();
    });
  }

  if (useBoostsToggle) {
    useBoostsToggle.addEventListener('change', (e) => {
      State.set({ useBoosts: e.target.checked });
      triggerActiveTabReload();
    });
  }

  if (useDiversityToggle) {
    useDiversityToggle.addEventListener('change', (e) => {
      State.set({ diversify: e.target.checked });
      triggerActiveTabReload();
    });
  }

  // ─── 4. GLOBAL SEARCH BAR IN NAVBAR ────────────────────────────────────────
  const globalSearchInput = document.getElementById('global-search-input');
  const searchClearBtn = document.getElementById('search-clear-btn');

  if (globalSearchInput) {
    globalSearchInput.addEventListener('input', (e) => {
      if (searchClearBtn) {
        searchClearBtn.classList.toggle('hidden', !e.target.value);
      }
    });

    globalSearchInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        const query = globalSearchInput.value.trim();
        if (query) {
          Tabs.performSearch(query);
        }
      }
    });
  }

  if (searchClearBtn && globalSearchInput) {
    searchClearBtn.addEventListener('click', () => {
      globalSearchInput.value = '';
      searchClearBtn.classList.add('hidden');
      globalSearchInput.focus();
    });
  }

  // ─── 5. RANDOMIZER BAR (RIGHT PANEL) ─────────────────────────────────────
  const randomizerFeed = document.getElementById('randomizer-feed');
  const randomizerShuffleBtn = document.getElementById('randomizer-shuffle-btn');
  const randomizerCountEl = document.getElementById('randomizer-count');
  const compactRandomizer = document.getElementById('compact-randomizer');
  const randomPanel = document.getElementById('randomizer-panel');
  const readerLayout = randomPanel.parentElement;
  const compactWidth = matchMedia('(max-width: 1200px)');
  function placeRandomizer() {
    (compactWidth.matches ? compactRandomizer : readerLayout).append(randomPanel);
    compactRandomizer.open = false;
  }
  placeRandomizer();
  compactWidth.addEventListener('change', placeRandomizer);
  const randomSearch = document.getElementById('randomizer-search');
  let randomRequest = 0, randomContext = '', randomTimer;

  function refreshRandomizerContext() {
    const {activeTab, activeLiveDataset, activePrecompDataset} = State.get();
    const live = activeTab === 'hybrid-lab';
    const dataset = live ? activeLiveDataset : activePrecompDataset;
    const context = JSON.stringify([activeTab, dataset]);
    if (context !== randomContext) randomSearch.value = '';
    randomContext = context;
    clearTimeout(randomTimer);
    const token = ++randomRequest;
    randomizerFeed.replaceChildren();
    randomizerCountEl.textContent = '';
    if (!live && activeTab !== 'similar') return;
    const name = (live ? liveSelectTab : precompSelectTab).selectedOptions[0]?.textContent;
    document.getElementById('randomizer-context').textContent = dataset ? name : 'Choose a database to find stories.';
    randomizerShuffleBtn.disabled = randomSearch.disabled = !dataset;
    if (!dataset) return;
    randomizerFeed.textContent = 'Loading articles…';
    const title = randomSearch.value.trim();
    randomTimer = setTimeout(async () => {
      try {
        const data = await Api.articles({dataset, title, year: live ? HybridLab.selectedYear() : null, sort: 'random', perPage: 6});
        if (token !== randomRequest) return;
        if (data.error) throw new Error(data.error);
        randomizerCountEl.textContent = data.total.toLocaleString() + (title ? ' matches' : ' articles');
        randomizerFeed.replaceChildren();
        if (!data.articles.length) randomizerFeed.textContent = title ? 'No matching headlines.' : 'This database has no articles.';
        for (const article of data.articles) {
          const widget = document.createElement('button');
          widget.type = 'button';
          widget.className = 'random-story';
          const heading = document.createElement('strong');
          heading.textContent = article.title;
          const meta = document.createElement('small');
          meta.textContent = [article.section, article.date].filter(Boolean).join(' · ');
          widget.append(meta, heading);
          widget.addEventListener('click', () => {
            if (token !== randomRequest) return;
            compactRandomizer.open = false;
            if (live) HybridLab.selectArticle(article);
            else Tabs.selectArticle(article);
          });
          randomizerFeed.append(widget);
        }
      } catch (err) {
        if (token === randomRequest) randomizerFeed.textContent = 'Could not load stories. ' + err.message;
      }
    }, title ? 180 : 0);
  }
  randomizerShuffleBtn.addEventListener('click', refreshRandomizerContext);
  randomSearch.addEventListener('input', refreshRandomizerContext);
  window.shuffleRandomizer = refreshRandomizerContext;

  // ─── 6. HELPER: RELOAD ACTIVE TAB ──────────────────────────────────────────
  function triggerActiveTabReload() {
    Tabs.reloadCurrentTab();
  }

  // ─── 7. SYSTEM INITIALIZATION & API BOOTSTRAP ─────────────────────────────
  const loadingOverlay = document.getElementById('loading-overlay');
  const appContainer = document.getElementById('app');
  const loadingText = document.getElementById('loading-text');

  try {
    if (loadingText) loadingText.textContent = 'Connecting to Recommendation Engine...';

    // 1. Fetch Engine Status & News Categories in parallel for instant (<100ms) startup
    let statusData = null;
    let sectionsData = null;
    try {
      const [statusRes, sectionsRes] = await Promise.all([
        Api.status(),
        Api.sections().catch(() => ({ sections: [] }))
      ]);
      statusData = statusRes;
      sectionsData = sectionsRes;
    } catch (e) {
      // Fallback retry if first attempt hit a transient network glitch
      statusData = await Api.status();
      sectionsData = await Api.sections().catch(() => ({ sections: [] }));
    }

    State.set({ engineInfo: statusData });

    const engineNameEl = document.getElementById('engine-name');
    const totalArticlesEl = document.getElementById('total-articles');
    if (engineNameEl) engineNameEl.textContent = statusData.engine || 'RecSys v1.0';
    if (totalArticlesEl) totalArticlesEl.textContent = `${(statusData.total_articles || 0).toLocaleString()} stories`;

    const sections = (sectionsData && sectionsData.sections) || [];
    State.set({ allSections: sections });

    // Populate Sidebar Category Dropdown
    if (sectionFilter) {
      sections.forEach(sec => {
        const opt = document.createElement('option');
        opt.value = sec;
        opt.textContent = sec.charAt(0).toUpperCase() + sec.slice(1);
        sectionFilter.appendChild(opt);
      });
    }

    // Initialize Tabs & subcomponents
    Tabs.init();
    HybridLab.init();
    HybridLab.setDataset('');
    precompPicker = createArchivePicker(document.getElementById('precomp-picker'), Tabs.selectArticle);
    precompPicker.setDataset(State.get().activePrecompDataset);
    if (typeof Tabs.populateCategoryPills === 'function') {
      Tabs.populateCategoryPills(sections);
    }

    // Role Switcher Controller (Editor vs Reader vs Monitor)
    const roleEditorBtn = document.getElementById('role-btn-editor');
    const roleReaderBtn = document.getElementById('role-btn-reader');
    const roleMonitorBtn = document.getElementById('role-btn-monitor');
    const roleAdminBtn = document.getElementById('role-btn-admin');
    const editorView = document.getElementById('editor-view');
    const readerView = document.getElementById('reader-view');
    const monitorView = document.getElementById('monitoring-view');
    const adminView = document.getElementById('admin-view');
    const readerEmptyBanner = document.getElementById('reader-empty-banner');
    const btnEmptyGotoEditor = document.getElementById('btn-empty-goto-editor');

    // Background asynchronous component initialization (non-blocking)
    setTimeout(() => {
      Hero.init().catch(e => console.warn('Hero init skipped:', e.message));
      Editor.init().catch(e => console.warn('Editor init skipped:', e.message));
      if (typeof Monitoring !== 'undefined' && typeof Monitoring.init === 'function') {
        Monitoring.init().catch(e => console.warn('Monitoring init skipped:', e.message));
      }
      if (typeof Compare !== 'undefined' && typeof Compare.init === 'function') {
        Compare.init();
      }
      if (typeof AdminControl !== 'undefined') AdminControl.init();
    }, 50);


    async function refreshReaderStatus() {
      const id = State.get().activePrecompDataset;
      const data = await Api.status('', id);
      if (State.get().activePrecompDataset !== id) return;
      State.set({engineInfo: data, allSections: data.sections});
      engineNameEl.textContent = data.engine;
      totalArticlesEl.textContent = data.total_articles.toLocaleString() + ' stories';
      readerEmptyBanner.classList.toggle('hidden', !data.database_empty);
      sectionFilter.replaceChildren(new Option('All', ''), ...data.sections.map(sec => new Option(sec, sec)));
      if (!data.sections.includes(State.get().activeSection)) State.set({activeSection: ''});
      sectionFilter.value = State.get().activeSection;
      Tabs.populateCategoryPills(data.sections);
    }
    window.checkReaderDatabaseState = refreshReaderStatus;
    async function setAppRole(role) {
      const isEditor = role === 'editor';
      const isReader = role === 'reader';
      const isMonitor = role === 'monitor';
      const isAdmin = role === 'admin';

      if (roleEditorBtn) roleEditorBtn.classList.toggle('active', isEditor);
      if (roleReaderBtn) roleReaderBtn.classList.toggle('active', isReader);
      if (roleMonitorBtn) roleMonitorBtn.classList.toggle('active', isMonitor);
      if (roleAdminBtn) roleAdminBtn.classList.toggle('active', isAdmin);

      if (editorView) editorView.classList.toggle('hidden', !isEditor);
      if (readerView) readerView.classList.toggle('hidden', !isReader);
      if (monitorView) monitorView.classList.toggle('hidden', !isMonitor);
      if (adminView) adminView.classList.toggle('hidden', !isAdmin);
      localStorage.setItem('app_role', role);

      if (isMonitor) {
        if (typeof Monitoring !== 'undefined') Monitoring.activate();
      } else {
        if (typeof Monitoring !== 'undefined') Monitoring.deactivate();
      }
      if (typeof AdminControl !== 'undefined') {
        if (isAdmin) AdminControl.activate();
        else AdminControl.deactivate();
      }

      if (isEditor) {
        Editor.refreshDbHealth();
      } else if (isReader) {
        refreshReaderStatus().catch(e => console.warn(e.message));
        refreshRandomizerContext();
        if (State.get().activeTab === 'similar') Tabs.populateArticlePicker();
      }
    }

    window.setAppRole = setAppRole;
    window.openReaderRecommendations = id => {
      applyReaderDataset(false, id);
      if (State.get().activeTab !== 'similar') Tabs.switchTab('similar');
      setAppRole('reader');
    };
    window.refreshReaderAfterIngest = (type, id) => {
      const live = type === 'live';
      if (id && id === State.get()[live ? 'activeLiveDataset' : 'activePrecompDataset']) {
        applyReaderDataset(live, id, true);
      }
    };

    if (roleEditorBtn) roleEditorBtn.addEventListener('click', () => setAppRole('editor'));
    if (roleReaderBtn) roleReaderBtn.addEventListener('click', () => setAppRole('reader'));
    if (roleMonitorBtn) roleMonitorBtn.addEventListener('click', () => setAppRole('monitor'));
    if (roleAdminBtn) roleAdminBtn.addEventListener('click', () => setAppRole('admin'));
    if (btnEmptyGotoEditor) btnEmptyGotoEditor.addEventListener('click', () => setAppRole('editor'));

    // Default to editor if database is empty, otherwise restore saved role
    const initialRole = (!statusData || statusData.database_empty || statusData.total_articles === 0)
      ? 'editor'
      : (localStorage.getItem('app_role') || 'editor');
    setAppRole(initialRole);

    // Reveal App
    if (loadingOverlay) loadingOverlay.classList.add('fade-out');
    if (appContainer) appContainer.classList.remove('hidden');

    setTimeout(() => {
      if (loadingOverlay) loadingOverlay.remove();
    }, 400);


  } catch (err) {
    console.error('Failed to initialize app with backend:', err);
    // Only a genuine network failure means the API server is unreachable. Any
    // other exception (e.g. a JavaScript ReferenceError in a frontend module)
    // used to be reported as "Backend offline", which sent debugging in the
    // wrong direction. Distinguish the two so the real cause is visible.
    const msg = String(err && err.message ? err.message : err);
    const isNetworkError = (err instanceof TypeError) &&
      /fetch|network|load failed|failed to fetch/i.test(msg);
    const title = isNetworkError ? 'Could not connect to API backend' : 'Frontend failed to initialize';
    const hint = isNetworkError
      ? 'Ensure the server is running: <code>python api/server.py</code>'
      : 'The API responded, but a frontend script threw an error. Open the browser console for details.';

    if (loadingText) {
      loadingText.innerHTML = `
        <span style="color:#ef4444;font-weight:600">${title}</span><br/>
        <small style="color:var(--text-muted);font-size:0.8rem">${msg || 'Unknown error'}</small><br/>
        <small style="color:var(--text-muted);font-size:0.75rem">${hint}</small><br/>
        <button onclick="location.reload()" style="margin-top:12px;padding:6px 14px;background:#3b82f6;color:white;border:none;border-radius:6px;cursor:pointer;font-size:0.85rem">🔄 Retry Now</button>
      `;
    }

    setTimeout(() => {
      if (loadingOverlay) loadingOverlay.classList.add('fade-out');
      if (appContainer) appContainer.classList.remove('hidden');
      showToast(
        isNetworkError
          ? 'Backend offline. Please start the API server with: python api/server.py'
          : `Frontend initialization error: ${msg}`,
        'warn',
        7000
      );
    }, 2000);
  }
});
