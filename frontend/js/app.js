/**
 * app.js — Main Newsroom Application Orchestrator.
 * Coordinates newsroom startup, the header, role navigation and dataset selection.
 */

document.addEventListener('DOMContentLoaded', async () => {
  await ConnectionManager.ready();

  // Local backend: both stores live in the laptop PostgreSQL, so the Admin
  // labels must not point at AWS RDS / Supabase.  Online keeps the cloud text.
  function applyConnectionModeLabels() {
    if (ConnectionManager.profile() !== 'local') return;
    const set = (id, text) => {
      const el = document.getElementById(id);
      if (el) el.textContent = text;
    };
    set('datasets-storage-note', 'Datasets are stored in your local PostgreSQL.');
    set('admin-storage-note', 'Local mode: this backend uses your laptop PostgreSQL. The AWS RDS and Supabase controls apply only to the cloud deployment.');
    set('admin-create-note', 'Choose a pipeline. Live V2-C uses one shared corpus on the primary database.');
    set('admin-create-cached', 'Precomputed · Local');
    set('admin-create-live', 'Live · Local');
    set('admin-create-cached-title', 'Create precomputed dataset locally');
    set('admin-create-live-title', 'Create live dataset locally');
    set('admin-create-cached-submit', 'Create locally');
    set('admin-create-live-submit', 'Create locally');
    set('admin-cached-storage-label', 'Precomputed · Local');
    set('admin-live-storage-label', 'Live · Local');
  }
  applyConnectionModeLabels();

  const power = document.getElementById('model-power');
  const powerLabel = document.getElementById('model-power-label');
  const powerStatus = document.getElementById('model-power-status');
  let modelTimer;
  let modelRequest = 0;
  let currentRole = 'overview';
  const editionDate = document.getElementById('desk-date');
  const editionFormat = new Intl.DateTimeFormat('en-IN', {
    weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', timeZone: 'Asia/Kolkata',
  });
  const updateEdition = () => { editionDate.textContent = editionFormat.format(new Date()); };
  updateEdition();

  function showModelState({state, backend, device, workers}) {
    const remoteGpu = /cuda|gpu|tesla|nvidia/i.test(device || '');
    ConnectionManager.updateWorkerIndicator(workers, state, backend);
    const provider = backend === 'local' ? 'Local CPU' : remoteGpu ? 'Remote GPU' : 'Remote worker';
    const labels = {
      off: ['Search model off', 'Enable neural search and ingestion. Live article-to-article retrieval works with models off.'],
      loading: ['Starting Model…', 'Connecting to worker or loading local CPU model.'],
      ready: ['Search · ' + provider, 'Embedding model ready on ' + provider + '.'],
      disabled: ['Light Mode', 'Neural models disabled (NEWSREC_NEURAL=0).'],
      error: ['Retry Model', 'Model loading failed. Check server logs and retry.'],
      unknown: ['Check Status', 'Could not reach server. Click to check model status.'],
    };
    const [label, detail] = labels[state] || labels.unknown;
    if (power) {
      power.dataset.state = state;
      power.disabled = ['loading', 'ready', 'disabled'].includes(state);
      power.title = detail;
    }
    if (powerLabel) powerLabel.textContent = label;
    if (powerStatus) powerStatus.textContent = label;
    const ovModel = document.getElementById('ov-model-status');
    if (ovModel) ovModel.textContent = label;
    const searchMethodSel = document.getElementById('search-method-select');
    if (searchMethodSel && !searchMethodSel.dataset.userSet) {
      searchMethodSel.value = state === 'ready' ? 'hybrid+rerank' : 'tfidf';
    }
    updateRankingControls();
  }

  async function syncModel(activate = false) {
    clearTimeout(modelTimer);
    const request = ++modelRequest;
    if (activate) showModelState({state: 'loading'});
    try {
      const model = await (activate ? Api.activateModels() : Api.modelStatus());
      if (request !== modelRequest) return;
      const wasLoading = power?.dataset.state === 'loading';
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
  if (power) power.addEventListener('click', () => syncModel(power.dataset.state !== 'unknown'));
  window.addEventListener('focus', () => syncModel());

  // ─── 0. FAILSAFE LOADING OVERLAY DISMISSAL ──────────────────────────────────
  setTimeout(() => {
    const overlay = document.getElementById('loading-overlay');
    const appEl = document.getElementById('app');
    if (overlay && !overlay.classList.contains('fade-out')) {
      overlay.classList.add('fade-out');
      if (appEl) appEl.classList.remove('hidden');
      setTimeout(() => { try { overlay.remove(); } catch (_) {} }, 350);
    }
  }, 1200);

  // ─── 1. LIGHT WORKBENCH THEME ──────────────────────────────────────────────
  document.documentElement.setAttribute('data-theme', 'light');
  localStorage.setItem('newsrec_theme', 'light');

  // ─── 2. PRECOMPUTE SPLIT-PANE CONTROLS ───────────────────────────────────
  const workstationEl = document.getElementById('recommend-workstation');
  const toggleBrowserBtn = document.getElementById('wb-toggle-browser-btn');
  const closeBrowserBtn = document.getElementById('wb-close-browser-btn');
  const fullWidthBtn = document.getElementById('wb-fullwidth-preview-btn');

  function updateBrowserButtons() {
    if (!workstationEl) return;
    const collapsed = workstationEl.classList.contains('browser-collapsed');
    const fullWidth = workstationEl.classList.contains('wb-fullwidth-active');
    if (toggleBrowserBtn) toggleBrowserBtn.textContent = collapsed ? 'Show Article Browser' : 'Hide Article Browser';
    if (fullWidthBtn) {
      fullWidthBtn.textContent = fullWidth ? 'Exit full-width preview' : 'Full-width preview';
      fullWidthBtn.classList.toggle('btn-primary', fullWidth);
    }
  }

  toggleBrowserBtn?.addEventListener('click', () => {
    workstationEl?.classList.toggle('browser-collapsed');
    updateBrowserButtons();
  });
  closeBrowserBtn?.addEventListener('click', () => {
    workstationEl?.classList.add('browser-collapsed');
    updateBrowserButtons();
  });
  fullWidthBtn?.addEventListener('click', () => {
    if (!workstationEl) return;
    const next = workstationEl.classList.toggle('wb-fullwidth-active');
    if (next) workstationEl.classList.add('browser-collapsed');
    else workstationEl.classList.remove('browser-collapsed');
    updateBrowserButtons();
  });
  function closeMobileSidebar() {}

  // ─── 3. RECSYS CONTROLS & DATASET SYNC ──────────────────────────────────────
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
    if (methodSelect) { methodSelect.disabled = true; methodSelect.value = 'hybrid+rerank'; }
    if (useBoostsToggle) { useBoostsToggle.disabled = true; useBoostsToggle.checked = true; }
  }
  updateRankingControls();
  syncModel();

  // Global Header Page Name & Dataset Selector Synchronization
  const headerTitleEl = document.getElementById('header-page-title');
  const headerDatasetWrap = document.getElementById('header-dataset-wrap');
  const headerDatasetLabel = document.getElementById('header-dataset-label');
  const headerDatasetSelect = document.getElementById('header-dataset-select');
  let headerTargetSelect = null;

  function resolveHeaderContext() {
    if (currentRole === 'overview') {
      const hasCached = Boolean(precompSelectTab?.value);
      return {
        title: 'Overview',
        label: hasCached ? 'Saved DB' : 'Live DB',
        sourceSelect: hasCached ? precompSelectTab : liveSelectTab,
        showDataset: true,
      };
    }
    if (currentRole === 'search') {
      return { title: 'Search', label: 'Search DB', sourceSelect: document.getElementById('search-dataset-select'), showDataset: true };
    }
    if (currentRole === 'reader') {
      return { title: 'Precompute', label: 'Saved DB', sourceSelect: precompSelectTab, showDataset: true };
    }
    if (currentRole === 'live') {
      return { title: 'Live', sourceSelect: null, showDataset: false };
    }
    if (currentRole === 'design') return {title:'Design', sourceSelect:null, showDataset:false};
    if (currentRole === 'v2c') {
      return { title: 'Live V2-C', sourceSelect: null, showDataset: false };
    }
    if (currentRole === 'editor') {
      return {title:'Computation', label:'Dataset', sourceSelect:null, showDataset:false};
    }
    if (currentRole === 'monitor') {
      return { title: 'Monitoring', label: 'Dataset', sourceSelect: null, showDataset: false };
    }
    return { title: 'System settings', label: 'Dataset', sourceSelect: null, showDataset: false };
  }

  function syncNewsroomHeader() {
    const ctx = resolveHeaderContext();
    if (headerTitleEl) headerTitleEl.textContent = ctx.title;
    if (headerDatasetWrap) headerDatasetWrap.style.display = ctx.showDataset ? 'inline-flex' : 'none';
    if (headerDatasetLabel) headerDatasetLabel.textContent = ctx.label;
    headerTargetSelect = ctx.sourceSelect;
    if (headerDatasetSelect && ctx.sourceSelect) {
      const opts = [...ctx.sourceSelect.options].map(o => new Option(o.textContent, o.value, o.defaultSelected, o.selected));
      headerDatasetSelect.replaceChildren(...opts);
      headerDatasetSelect.value = ctx.sourceSelect.value;
      headerDatasetSelect.disabled = ctx.sourceSelect.disabled;
    }
  }
  window.syncNewsroomHeader = syncNewsroomHeader;

  headerDatasetSelect?.addEventListener('change', () => {
    if (!headerTargetSelect) return;
    headerTargetSelect.value = headerDatasetSelect.value;
    headerTargetSelect.dispatchEvent(new Event('change', { bubbles: true }));
  });

  let precompPicker;
  function showLiveStats(data, message) {
    const count = value => Number.isFinite(value) ? value.toLocaleString() : '—';
    document.getElementById('live-article-count').textContent = count(data?.total_articles);
    document.getElementById('live-embedded-count').textContent = count(data?.embedded_articles);
    liveStatsTab.textContent = message || (data.total_articles === 0
      ? 'This dataset has no articles yet.'
      : 'Match stories by meaning, keywords and shared entities.');
  }

  function applyReaderDataset(live, id, force = false) {
    const key = live ? 'activeLiveDataset' : 'activePrecompDataset';
    const activeTab = State.get().activeTab;
    const changed = State.get()[key] !== id;
    const active = live ? activeTab === 'live' : activeTab === 'similar';
    if (!live && changed) State.set({activeSection: ''});
    const selectors = live ? [liveSelectTab] : [precompSelectTab, precompSelectSidebar];
    selectors.forEach(select => { if (select) select.value = id; });
    if (!live) updateRankingControls();
    State.set({[key]: id, ...(active ? {activeDataset: id} : {})});
    if (live) {
      HybridLab.setDataset(id, force);
      if ((changed || force) && !State.get().activePrecompDataset) {
        Hero.init();
      }
    } else {
      precompPicker?.setDataset(id, force);
      Tabs.setSimilarDataset(id, force);
      if (changed || force) {
        Tabs.clearArticlesCache();
        if (activeTab === 'similar') Tabs.reloadCurrentTab();
        window.checkReaderDatabaseState?.().catch(e => console.warn(e.message));
        Hero.init();
      }
    }

    const badge = live ? liveStatsTab : precompStatsTab;
    if (live) showLiveStats(null, id ? 'Checking dataset…' : 'No Live dataset available.');
    else if (badge) badge.textContent = id ? 'Loading…' : 'No dataset available';
    if (!live && precompBadgeSidebar) precompBadgeSidebar.textContent = id;
    if (id) {
      Api.dbHealth(id).then(data => {
        if (State.get()[key] !== id) return;
        const n = (data.total_articles || 0).toLocaleString();
        if (live) showLiveStats(data);
        else if (badge) {
          badge.textContent = `${n} articles · ${(data.total_recommendations || 0).toLocaleString()} saved matches`;
        }
      }).catch(() => { if (State.get()[key] === id && badge) badge.textContent = 'Statistics unavailable'; });
    }
    syncNewsroomHeader();
  }

  window.setReaderDatasets = (type, datasets, unavailable = false) => {
    const live = type === 'live';
    const saved = State.get()[live ? 'activeLiveDataset' : 'activePrecompDataset'];
    const id = datasets.some(d => d.id === saved) ? saved : datasets[0]?.id || '';
    for (const select of live ? [liveSelectTab] : [precompSelectTab, precompSelectSidebar]) {
      if (!select) continue;
      select.replaceChildren(...datasets.map(d => new Option((live ? '' : 'Cached · ') + d.name, d.id)));
      if (!datasets.length) select.add(new Option(unavailable ? 'Datasets unavailable' : 'No datasets available', ''));
      select.disabled = !datasets.length;
    }
    applyReaderDataset(live, id);
    if (live && currentRole === 'v2c') V2C.refreshComparison();
    if (live && unavailable) showLiveStats(null, 'Could not load Live datasets. Check the connection and reload.');
    if (currentRole === 'overview') Overview.refresh();
  };

  for (const select of [precompSelectSidebar, precompSelectTab, liveSelectTab]) {
    select?.addEventListener('change', () => applyReaderDataset(select === liveSelectTab, select.value));
  }

  if (topKSlider && topKValue) {
    topKSlider.addEventListener('input', (e) => {
      const val = parseInt(e.target.value, 10);
      topKValue.textContent = val;
      State.set({ topK: val });
    });
    topKSlider.addEventListener('change', () => triggerActiveTabReload());
  }

  if (sectionFilter) {
    sectionFilter.addEventListener('change', (e) => Tabs.selectCategory(e.target.value));
  }
  if (methodSelect) {
    methodSelect.addEventListener('change', (e) => { State.set({ method: e.target.value }); triggerActiveTabReload(); });
  }
  if (useBoostsToggle) {
    useBoostsToggle.addEventListener('change', (e) => { State.set({ useBoosts: e.target.checked }); triggerActiveTabReload(); });
  }
  if (useDiversityToggle) {
    useDiversityToggle.addEventListener('change', (e) => { State.set({ diversify: e.target.checked }); triggerActiveTabReload(); });
  }

  // ─── 4. EXPLORE RANDOM ARTICLES (IN SEARCH) ─────────────────────────────────
  const randomizerFeed = document.getElementById('randomizer-feed');
  const randomizerShuffleBtn = document.getElementById('randomizer-shuffle-btn');
  const randomizerCountEl = document.getElementById('randomizer-count');
  const randomSearch = document.getElementById('randomizer-search');
  let randomRequest = 0, randomContext = '', randomTimer;

  function refreshRandomizerContext() {
    if (!randomizerFeed || !randomizerShuffleBtn || !randomSearch) return;
    if (currentRole !== 'search') return;
    const choice = document.getElementById('search-dataset-select')?.selectedOptions[0];
    const dataset = choice?.value;
    const live = choice?.dataset.pipeline === 'live';
    const context = JSON.stringify([dataset, live]);
    if (context !== randomContext) randomSearch.value = '';
    randomContext = context;
    clearTimeout(randomTimer);
    const token = ++randomRequest;
    randomizerFeed.replaceChildren();
    if (randomizerCountEl) randomizerCountEl.textContent = '';
    const ctxEl = document.getElementById('randomizer-context');
    if (ctxEl) ctxEl.textContent = dataset ? `Sampling stories from dataset: ${dataset}` : 'Choose a dataset to explore random stories.';
    randomizerShuffleBtn.disabled = randomSearch.disabled = !dataset;
    if (!dataset) return;
    randomizerFeed.textContent = 'Loading articles…';
    const title = randomSearch.value.trim();
    randomTimer = setTimeout(async () => {
      try {
        const data = await Api.articles({dataset, title, sort: 'random', perPage: 6});
        if (token !== randomRequest) return;
        if (data.error) throw new Error(data.error);
        if (randomizerCountEl) randomizerCountEl.textContent = `${data.total.toLocaleString()}${title ? ' matches' : ' articles'}`;
        randomizerFeed.replaceChildren();
        if (!data.articles.length) randomizerFeed.textContent = title ? 'No matching headlines.' : 'This database has no articles.';
        for (const article of data.articles) {
          const widget = document.createElement('button');
          widget.type = 'button';
          widget.className = 'random-story';
          const heading = document.createElement('strong');
          heading.textContent = article.title;
          const meta = document.createElement('small');
          meta.textContent = [article.section, formatEditorialDate(article.date)].filter(Boolean).join(' · ');
          widget.append(meta, heading);
          widget.addEventListener('click', () => {
            if (token !== randomRequest) return;
            window.openArticleRecommendations(dataset, live, article);
          });
          randomizerFeed.append(widget);
        }
      } catch (err) {
        if (token === randomRequest) randomizerFeed.textContent = `Could not load stories. ${err.message}`;
      }
    }, title ? 180 : 0);
  }
  randomizerShuffleBtn?.addEventListener('click', refreshRandomizerContext);
  randomSearch?.addEventListener('input', refreshRandomizerContext);
  window.shuffleRandomizer = refreshRandomizerContext;

  function triggerActiveTabReload() {
    Tabs.reloadCurrentTab();
  }

  // ─── 5. SYSTEM INITIALIZATION ───────────────────────────────────────────────
  const loadingOverlay = document.getElementById('loading-overlay');
  const appContainer = document.getElementById('app');
  const loadingText = document.getElementById('loading-text');

  try {
    if (loadingText) loadingText.textContent = 'Connecting to Recommendation Engine…';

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
      statusData = {engine: "PostgreSQL", total_articles: 0};
      sectionsData = {sections: []};
    }

    State.set({ engineInfo: statusData });

    const engineNameEl = document.getElementById('engine-name');
    const totalArticlesEl = document.getElementById('total-articles');
    if (engineNameEl) engineNameEl.textContent = statusData.engine || 'PostgreSQL';
    if (totalArticlesEl) totalArticlesEl.textContent = (statusData.total_articles || 0).toLocaleString();

    const sections = (sectionsData && sectionsData.sections) || [];
    State.set({ allSections: sections });

    if (sectionFilter) {
      sections.forEach(sec => {
        const opt = document.createElement('option');
        opt.value = sec;
        opt.textContent = titleCase(sec);
        sectionFilter.appendChild(opt);
      });
    }

    // These desks load separate catalogs, feeds and the editor's article inspector.
    // A direct visit to V2-C only needs its own publication and article picker.
    let otherDesksReady = false;
    async function loadComparisonTargets() {
      // The comparison button needs the names of registered Live datasets only.
      const {datasets} = await Api.listDatasets('live', false);
      if (otherDesksReady || currentRole !== 'v2c') return;
      liveSelectTab.replaceChildren(...datasets.map(d => new Option(d.name, d.id)));
      liveSelectTab.value = '';
      V2C.refreshComparison();
    }

    function initOtherDesks() {
      if (otherDesksReady) return;
      otherDesksReady = true;
      Tabs.init();
      HybridLab.init();
      HybridLab.setDataset('');
      precompPicker = createArchivePicker(document.getElementById('precomp-picker'), Tabs.selectArticle);
      precompPicker.setDataset(State.get().activePrecompDataset);
      Tabs.populateCategoryPills?.(sections);
      Hero.init().catch(e => console.warn('Hero init skipped:', e.message));
      Editor.init().catch(e => console.warn('Editor init skipped:', e.message));
    }

    const overviewView = document.getElementById('overview-view');
    const editorView = document.getElementById('editor-view');
    const readerView = document.getElementById('reader-view');
    const searchView = document.getElementById('search-view');
    const monitorView = document.getElementById('monitoring-view');
    const adminView = document.getElementById('admin-view');
    const readerEmptyBanner = document.getElementById('reader-empty-banner');
    const btnEmptyGotoEditor = document.getElementById('btn-empty-goto-editor');

    Monitoring.init();
    if (typeof AdminControl !== 'undefined') AdminControl.init();

    async function refreshReaderStatus() {
      const id = State.get().activePrecompDataset;
      if (!id) return;
      const data = await Api.status('', id);
      if (State.get().activePrecompDataset !== id) return;
      State.set({engineInfo: data, allSections: data.sections});
      if (engineNameEl) engineNameEl.textContent = data.engine;
      if (totalArticlesEl) totalArticlesEl.textContent = data.total_articles.toLocaleString();
      readerEmptyBanner?.classList.toggle('hidden', !data.database_empty);
      if (sectionFilter) {
        sectionFilter.replaceChildren(new Option('All', ''), ...data.sections.map(sec => new Option(titleCase(sec), sec)));
        if (!data.sections.includes(State.get().activeSection)) State.set({activeSection: ''});
        sectionFilter.value = State.get().activeSection;
      }
      Tabs.populateCategoryPills(data.sections);
    }
    window.checkReaderDatabaseState = refreshReaderStatus;

    async function setAppRole(role, article = null) {
      const normalized = ['overview', 'reader', 'live', 'search', 'editor', 'monitor', 'admin', 'design', 'v2c'].includes(role)
        ? role
        : 'overview';
      currentRole = normalized;
      const app = document.getElementById('app');
      app.dataset.desk = normalized;
      if (normalized !== 'v2c' && location.hash === '#v2c') {
        history.replaceState(history.state, '', location.pathname + location.search);
      }
      if (normalized !== 'v2c' && normalized !== 'overview' && normalized !== 'design') initOtherDesks();
      window.GpuDesk?.header();

      const isOverview = normalized === 'overview';
      const isReader = normalized === 'reader';
      const isLive = normalized === 'live';
      const isSearch = normalized === 'search';
      const isEditor = normalized === 'editor';
      const isMonitor = normalized === 'monitor';
      const isAdmin = normalized === 'admin';

      document.querySelectorAll('.wb-nav-tab').forEach(btn => {
        const active = btn.dataset.wbSection === normalized;
        btn.classList.toggle('active', active);
        if (active) btn.setAttribute('aria-current', 'page');
        else btn.removeAttribute('aria-current');
      });
      const settingsButton = document.getElementById('role-btn-admin');
      settingsButton.classList.toggle('active', isAdmin);
      if (isAdmin) settingsButton.setAttribute('aria-current', 'page');
      else settingsButton.removeAttribute('aria-current');

      overviewView?.classList.toggle('hidden', !isOverview);
      document.getElementById('live-view').classList.toggle('hidden', !isLive);
      document.getElementById('v2c-view')?.classList.toggle('hidden', normalized !== 'v2c');
      const design = document.getElementById('design-view');
      design.classList.toggle('hidden', normalized !== 'design');
      if (normalized === 'design' && !design.childElementCount) PipelineGuide.mount(design, 'design');
      if (normalized === 'v2c') {
        V2C.activate();
        if (!otherDesksReady) loadComparisonTargets().catch(e => console.warn('Live comparison unavailable:', e.message));
      } else window.V2C?.deactivate();
      editorView?.classList.toggle('hidden', !isEditor);
      readerView.classList.toggle('hidden', !isReader);
      searchView.classList.toggle('hidden', !isSearch);
      monitorView?.classList.toggle('hidden', !isMonitor);
      adminView?.classList.toggle('hidden', !isAdmin);

      localStorage.setItem('app_role', normalized);
      closeMobileSidebar();

      if (isMonitor) Monitoring?.activate();
      else Monitoring?.deactivate();

      if (typeof AdminControl !== 'undefined') {
        if (isAdmin) AdminControl.activate();
        else AdminControl.deactivate();
        if (isEditor) window.GpuDesk?.access(true);
      }

      if (isOverview) {
        updateEdition();
        Overview.refresh().then(() => {
          if (currentRole === 'overview') initOtherDesks();
        });
      } else if (isEditor) {
        Editor.route();
        Editor.refreshDbHealth();
      } else if (isLive) {
        State.set({activeTab: 'live', activeDataset: State.get().activeLiveDataset});
      } else if (isSearch) {
        State.set({activeTab: 'search', activeDataset: document.getElementById('search-dataset-select').value});
        refreshRandomizerContext();
      } else if (isReader) {
        State.set({activeTab: 'similar', activeDataset: State.get().activePrecompDataset});
        refreshReaderStatus().catch(e => console.warn(e.message));
        Tabs.populateArticlePicker(article);
      }
      syncNewsroomHeader();
      if (isReader || isLive || isSearch || normalized === 'design' || normalized === 'v2c') {
        const tab = document.querySelector('.wb-nav-tab.active');
        const group = tab.parentElement;
        const link = tab.getBoundingClientRect();
        const bounds = group.getBoundingClientRect();
        if (link.right > bounds.right) group.scrollLeft += Math.ceil(link.right - bounds.right);
        else if (link.left < bounds.left) group.scrollLeft -= Math.ceil(bounds.left - link.left);
      }
    }

    window.setAppRole = setAppRole;
    window.addEventListener('hashchange', () => {
      if (location.hash === '#v2c' && currentRole !== 'v2c') setAppRole('v2c');
    });
    document.getElementById('ov-btn-v2c').onclick = () => setAppRole('v2c');
    document.querySelectorAll('[data-open-v2c]').forEach(button => {
      button.addEventListener('click', () => {
        window.GpuDesk.openData('backend', 'v2c');
      });
    });
    window.openReaderRecommendations = id => {
      applyReaderDataset(false, id);
      setAppRole('reader');
    };
    window.openArticleRecommendations = (id, live, article) => {
      initOtherDesks();
      const select = live ? liveSelectTab : precompSelectTab;
      if (![...select.options].some(option => option.value === id)) {
        showToast('This dataset is unavailable. Refresh the page to reload datasets.', 'warn');
        return;
      }
      if (select.value !== id) applyReaderDataset(live, id);
      setAppRole(live ? 'live' : 'reader', article);
      if (live) HybridLab.selectArticle(article);
    };
    window.refreshReaderAfterIngest = (type, id) => {
      const live = type === 'live';
      if (id && id === State.get()[live ? 'activeLiveDataset' : 'activePrecompDataset']) {
        applyReaderDataset(live, id, true);
      }
    };

    // Horizontal Chrome Navigation Clicks
    document.querySelectorAll('.wb-nav-tab[data-wb-section]').forEach(btn => {
      btn.addEventListener('click', () => setAppRole(btn.dataset.wbSection));
    });
    document.getElementById('role-btn-admin')?.addEventListener('click', () => setAppRole('admin'));
    document.getElementById('wb-brand-link')?.addEventListener('click', (e) => {
      e.preventDefault();
      setAppRole('overview');
    });

    Overview.bindNavigation(setAppRole);
    btnEmptyGotoEditor?.addEventListener('click', () => setAppRole('editor'));

    // These workspaces can use named datasets even when the default store is empty.
    const savedRole = location.hash === '#v2c' ? 'v2c' : localStorage.getItem('app_role');
    const independentRole = ['reader', 'search', 'live', 'v2c', 'monitor', 'admin', 'design'].includes(savedRole);
    const empty = !statusData || statusData.database_empty || statusData.total_articles === 0;
    const initialRole = empty && !independentRole ? 'overview' : (savedRole || 'overview');
    const localCompute = new URLSearchParams(location.search).get('compute');
    if (['precompute', 'live', 'v2c'].includes(localCompute) && ConnectionManager.usesLaptop()) {
      window.GpuDesk.settings(localCompute);
    } else {
      setAppRole(location.hash === '#pipeline-walkthrough' ? 'overview' : initialRole);
    }

    if (loadingOverlay) loadingOverlay.classList.add('fade-out');
    if (appContainer) appContainer.classList.remove('hidden');
    setTimeout(() => { try { loadingOverlay?.remove(); } catch (_) {} }, 350);

  } catch (err) {
    console.error('Failed to initialize app with backend:', err);
    const msg = String(err && err.message ? err.message : err);
    const isNetworkError = (err instanceof TypeError) && /fetch|network|load failed|failed to fetch/i.test(msg);
    const title = isNetworkError ? 'Could not connect to API backend' : 'Frontend failed to initialize';
    const hint = isNetworkError
      ? 'Ensure the server is running: <code>python api/server.py</code>'
      : 'The API responded, but a frontend script threw an error.';

    if (loadingText) {
      loadingText.innerHTML = `
        <span style="color:var(--status-error);font-weight:600">${escHtml(title)}</span><br/>
        <small style="color:var(--ink-secondary);font-size:0.8rem">${escHtml(msg || 'Unknown error')}</small><br/>
        <small style="color:var(--ink-muted);font-size:0.75rem">${hint}</small><br/>
        <button onclick="location.reload()" class="btn btn-primary btn-sm" style="margin-top:12px;">Retry Now</button>
      `;
    }

    setTimeout(() => {
      if (loadingOverlay) loadingOverlay.classList.add('fade-out');
      if (appContainer) appContainer.classList.remove('hidden');
      showToast(
        isNetworkError ? 'Backend offline. Start API server: python api/server.py' : `Initialization error: ${msg}`,
        'warn',
        7000
      );
    }, 1800);
  }
});
