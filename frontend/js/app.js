/**
 * app.js — Main Newsroom Application Orchestrator.
 * Coordinates global header, collapsible sidebar, Overview dashboard, theme, and role routing.
 */

document.addEventListener('DOMContentLoaded', async () => {
  await ConnectionManager.ready();

  const power = document.getElementById('model-power');
  const powerLabel = document.getElementById('model-power-label');
  const powerStatus = document.getElementById('model-power-status');
  let modelTimer;
  let modelRequest = 0;
  let currentRole = 'overview';

  function closeAllHeaderPopovers(exceptId = '') {
    ['hdr-db-popover', 'hdr-model-popover', 'hdr-jobs-popover', 'hdr-activity-popover'].forEach(id => {
      if (id === exceptId) return;
      document.getElementById(id)?.classList.add('hidden');
    });
    document.querySelectorAll('.hdr-control-wrap button[aria-expanded]').forEach(btn => {
      const ctrl = btn.getAttribute('aria-controls');
      btn.setAttribute('aria-expanded', ctrl === exceptId ? 'true' : 'false');
    });
  }

  function wirePopoverToggle(btnId, popId, onOpen) {
    const btn = document.getElementById(btnId);
    const pop = document.getElementById(popId);
    if (!btn || !pop) return;
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = pop.classList.contains('hidden');
      closeAllHeaderPopovers(willOpen ? popId : '');
      pop.classList.toggle('hidden', !willOpen);
      btn.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
      if (willOpen && typeof onOpen === 'function') onOpen();
    });
  }

  document.addEventListener('click', (e) => {
    if (!e.target.closest('.hdr-control-wrap')) closeAllHeaderPopovers();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeAllHeaderPopovers();
  });

  function showModelState(payload = {}) {
    const state = payload.state || 'unknown';
    const backend = payload.backend || 'local';
    const device = payload.device || '';
    const remoteGpu = /cuda|gpu|tesla|nvidia/i.test(device || '');
    ConnectionManager.updateWorkerIndicator(state === 'ready' && backend === 'remote' && remoteGpu, device || '');
    const provider = backend === 'local' ? 'Local CPU' : remoteGpu ? 'Remote GPU' : 'Remote worker';
    const emb = payload.embedder;
    const rerank = payload.reranker;
    const shortLabel = emb && rerank
      ? (emb.state === 'ready' && rerank.state === 'ready'
          ? 'Both models ready'
          : emb.state === 'ready'
            ? 'Embedder ready'
            : rerank.state === 'ready'
              ? 'Reranker ready'
              : state === 'disabled' ? 'Light mode' : state === 'loading' ? 'Loading model…' : 'Models idle')
      : ({
          off: 'Models idle',
          loading: 'Loading model…',
          ready: provider,
          disabled: 'Light mode',
          error: 'Model error',
          unknown: 'Models?',
        }[state] || 'Models');

    const detail = state === 'disabled'
      ? 'Neural models disabled (NEWSREC_NEURAL=0).'
      : state === 'ready'
        ? `${shortLabel} on ${provider}`
        : shortLabel;

    if (power) {
      power.dataset.state = state;
      power.title = detail;
    }
    if (powerLabel) powerLabel.textContent = shortLabel;
    if (powerStatus) powerStatus.textContent = shortLabel;

    const targetBadge = document.getElementById('hdr-model-target-badge');
    if (targetBadge) targetBadge.textContent = state === 'disabled' ? 'Light Mode' : (backend === 'remote' ? 'Remote' : 'Local');

    const embMeta = document.getElementById('hdr-emb-meta');
    if (embMeta && emb) {
      embMeta.textContent = emb.error ? `Error: ${emb.error}` : `${emb.state || 'off'} · ${emb.device || 'cpu'}`;
    }
    const rrMeta = document.getElementById('hdr-rerank-meta');
    if (rrMeta && rerank) {
      rrMeta.textContent = rerank.error ? `Error: ${rerank.error}` : `${rerank.state || 'off'} · ${rerank.device || 'cpu'}`;
    }
    const remMeta = document.getElementById('hdr-remote-meta');
    if (remMeta && payload.remote_configured !== undefined) {
      remMeta.textContent = payload.remote_configured
        ? (payload.remote_reachable ? `Online · ${payload.remote_device || 'GPU'}` : 'Configured · Unreachable')
        : 'Not configured';
    }

    const disableNeural = state === 'disabled';
    ['hdr-emb-load', 'hdr-rerank-load'].forEach(id => {
      const b = document.getElementById(id);
      if (b) b.disabled = disableNeural;
    });
    const embUnload = document.getElementById('hdr-emb-unload');
    if (embUnload) embUnload.disabled = !emb || emb.state !== 'ready';
    const rrUnload = document.getElementById('hdr-rerank-unload');
    if (rrUnload) rrUnload.disabled = !rerank || rerank.state !== 'ready';

    const ovModel = document.getElementById('ov-model-status');
    const ovWorker = document.getElementById('ov-status-worker');
    if (ovModel) ovModel.textContent = shortLabel;
    if (ovWorker) ovWorker.textContent = state === 'ready' ? provider : shortLabel;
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
      const model = await (activate ? Api.activateModels() : Api.modelDetails().catch(() => Api.modelStatus()));
      if (request !== modelRequest) return;
      const wasLoading = power?.dataset.state === 'loading';
      showModelState(model);
      if (model.state === 'loading' || model.backend === 'remote') {
        modelTimer = setTimeout(() => syncModel(), model.state === 'loading' ? 1000 : 30000);
      }
      if (wasLoading && model.state === 'error') UI.showToast(power?.title || 'Model loading failed', 'error');
    } catch (err) {
      if (request === modelRequest) showModelState({state: 'unknown'});
    }
  }
  window.refreshModelStatus = () => syncModel();

  async function runHeaderModelAction(fn, actionLabel) {
    try {
      const res = await fn();
      UI.showToast(actionLabel, res?.status === 'unloaded' ? 'info' : 'success');
      await syncModel(false);
    } catch (err) {
      UI.showToast(err.message || `${actionLabel} failed`, 'warn');
      await syncModel(false);
    }
  }

  wirePopoverToggle('connection-status-badge', 'hdr-db-popover', () => refreshHeaderHealthAndDb());
  wirePopoverToggle('model-power', 'hdr-model-popover', () => syncModel(false));
  wirePopoverToggle('hdr-jobs-btn', 'hdr-jobs-popover', () => refreshHeaderHealthAndDb());
  wirePopoverToggle('hdr-activity-btn', 'hdr-activity-popover', () => refreshHeaderEvents());

  document.getElementById('hdr-emb-load')?.addEventListener('click', () => runHeaderModelAction(Api.loadEmbedder, 'Embedder loaded'));
  document.getElementById('hdr-emb-unload')?.addEventListener('click', () => runHeaderModelAction(Api.unloadEmbedder, 'Embedder unloaded'));
  document.getElementById('hdr-rerank-load')?.addEventListener('click', () => runHeaderModelAction(Api.loadReranker, 'Cross-Encoder loaded'));
  document.getElementById('hdr-rerank-unload')?.addEventListener('click', () => runHeaderModelAction(Api.unloadReranker, 'Cross-Encoder unloaded'));
  document.getElementById('hdr-remote-settings')?.addEventListener('click', () => {
    closeAllHeaderPopovers();
    window.setAppRole?.('admin');
  });
  document.getElementById('hdr-db-settings-btn')?.addEventListener('click', () => {
    closeAllHeaderPopovers();
    window.setAppRole?.('admin');
  });
  document.getElementById('hdr-jobs-goto-studio')?.addEventListener('click', () => {
    closeAllHeaderPopovers();
    window.setAppRole?.('editor');
  });
  document.getElementById('hdr-activity-monitor')?.addEventListener('click', () => {
    closeAllHeaderPopovers();
    window.setAppRole?.('monitor');
  });

  async function refreshHeaderEvents() {
    const list = document.getElementById('hdr-activity-list');
    if (!list) return;
    try {
      const res = await Api.monitoringEvents(15);
      const events = res.events || [];
      const dot = document.getElementById('hdr-activity-dot');
      if (dot) dot.classList.toggle('hidden', events.length === 0);
      if (!events.length) {
        list.innerHTML = '<div class="hdr-event-empty">No recent backend events recorded yet.</div>';
        return;
      }
      list.innerHTML = events.map(ev => {
        const dt = ev.created_at ? new Date(ev.created_at).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', second: '2-digit'}) : '—';
        return `<button type="button" class="hdr-event-row" data-record-id="${escHtml(ev.record_id || '')}">
          <div class="hdr-event-msg">${escHtml(ev.message || ev.event_type || 'Event')}</div>
          <div class="hdr-event-meta">${escHtml(ev.event_type || 'info')}${ev.stage_name ? ` · ${escHtml(ev.stage_name)}` : ''} · ${escHtml(dt)}</div>
        </button>`;
      }).join('');
      list.querySelectorAll('.hdr-event-row[data-record-id]').forEach(btn => {
        btn.addEventListener('click', () => {
          const rid = btn.dataset.recordId;
          closeAllHeaderPopovers();
          if (rid && window.Monitoring?.inspectExecution) {
            window.setAppRole?.('monitor');
            Monitoring.inspectExecution(rid);
          }
        });
      });
    } catch (_) {
      list.innerHTML = '<div class="hdr-event-empty">Activity events unavailable.</div>';
    }
  }

  let healthPollTimer = null;
  async function refreshHeaderHealthAndDb() {
    try {
      const health = await Api.monitoringHealth();
      const svcs = health.services || {};
      const activeJobs = health.active_jobs || [];
      const localProfile = ConnectionManager.profile() === 'local';

      const pgHealthy = svcs.postgresql?.status === 'healthy';
      const setTxt = (id, v) => { const n = document.getElementById(id); if (n) n.textContent = v; };
      setTxt('hdr-db-env-badge', health.environment || (localProfile ? 'Local' : 'Cloud'));
      setTxt('hdr-db-target', localProfile ? 'Local PostgreSQL' : 'AWS RDS PostgreSQL');
      setTxt('hdr-db-pg', pgHealthy ? 'Connected' : (svcs.postgresql?.status || 'Offline'));
      setTxt('hdr-db-schema', State.get().activeDataset || State.get().activePrecompDataset || State.get().activeLiveDataset || 'default');
      ConnectionManager.updateBadge(pgHealthy ? 'online' : 'offline');

      const jobsBtn = document.getElementById('hdr-jobs-btn');
      const livePill = document.getElementById('worker-live-indicator');
      const jobsList = document.getElementById('hdr-jobs-list');
      const ovActiveKpi = document.getElementById('ov-active-jobs-kpi');
      if (ovActiveKpi) ovActiveKpi.textContent = String(activeJobs.length);

      const jobPct = j => j.total_articles > 0 ? Math.min(100, Math.round(((j.processed_articles || 0) / j.total_articles) * 100)) : null;

      if (jobsBtn && livePill) {
        jobsBtn.classList.toggle('hidden', activeJobs.length === 0);
        if (activeJobs.length > 0) {
          const top = activeJobs[0];
          const pct = jobPct(top);
          livePill.textContent = pct !== null ? `${activeJobs.length} running · ${pct}%` : `${activeJobs.length} running`;
        }
      }
      if (jobsList) {
        if (!activeJobs.length) {
          jobsList.innerHTML = '<div class="hdr-event-empty">No active background jobs.</div>';
        } else {
          jobsList.innerHTML = activeJobs.map(j => {
            const pct = jobPct(j);
            return `<div class="hdr-job-row">
              <div><strong>${escHtml(j.pipeline_type || 'job')}</strong> · ${escHtml(j.schema || '—')}</div>
              <div style="font-family:var(--font-mono);font-size:0.74rem;color:var(--accent-primary);">${pct !== null ? `${pct}% · ` : ''}${escHtml(j.status)}</div>
            </div>`;
          }).join('');
        }
      }

      clearTimeout(healthPollTimer);
      if (!document.hidden) {
        healthPollTimer = setTimeout(refreshHeaderHealthAndDb, activeJobs.length > 0 ? 5000 : 20000);
      }
    } catch (_) {
      clearTimeout(healthPollTimer);
      if (!document.hidden) healthPollTimer = setTimeout(refreshHeaderHealthAndDb, 20000);
    }
  }
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) refreshHeaderHealthAndDb();
  });
  window.addEventListener('focus', () => { syncModel(); refreshHeaderHealthAndDb(); });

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

  // ─── 2. RECOMMEND WORKSTATION SPLIT-PANE CONTROLS ─────────────────────────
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
    const tab = State.get().activeTab;
    if (currentRole === 'overview') {
      const hasCached = Boolean(precompSelectTab?.value);
      return {
        title: 'Overview',
        label: hasCached ? 'Saved DB' : 'Live DB',
        sourceSelect: hasCached ? precompSelectTab : liveSelectTab,
        showDataset: true,
      };
    }
    if (currentRole === 'search' || (currentRole === 'reader' && tab === 'search')) {
      return { title: 'Search', label: 'Search DB', sourceSelect: document.getElementById('search-dataset-select'), showDataset: true };
    }
    if (currentRole === 'compare' || (currentRole === 'reader' && tab === 'compare')) {
      return { title: 'Compare', label: 'System A', sourceSelect: document.getElementById('compare-dataset-a'), showDataset: true };
    }
    if (currentRole === 'reader') {
      if (tab === 'hybrid-lab') {
        return { title: 'Recommendations · Live', label: 'Live DB', sourceSelect: liveSelectTab, showDataset: true };
      }
      return { title: 'Recommendations · Saved', label: 'Saved DB', sourceSelect: precompSelectTab, showDataset: true };
    }
    if (currentRole === 'editor') {
      const liveStudio = !document.getElementById('editor-panel-live')?.classList.contains('hidden');
      return {
        title: liveStudio ? 'Data Studio · Live Corpora' : 'Data Studio · Saved Archives',
        label: liveStudio ? 'Live DB' : 'Saved DB',
        sourceSelect: document.getElementById(liveStudio ? 'live-active-dataset-select' : 'editor-active-dataset-select'),
        showDataset: true,
      };
    }
    if (currentRole === 'monitor') {
      return { title: 'Monitor', label: 'Archive', sourceSelect: null, showDataset: false };
    }
    return { title: 'Settings', label: 'Archive', sourceSelect: null, showDataset: false };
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
  function applyReaderDataset(live, id, force = false) {
    const key = live ? 'activeLiveDataset' : 'activePrecompDataset';
    const activeTab = State.get().activeTab;
    const changed = State.get()[key] !== id;
    const active = live ? activeTab === 'hybrid-lab' : activeTab !== 'hybrid-lab';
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
    if (badge) badge.textContent = id ? 'Loading…' : 'No dataset available';
    if (!live && precompBadgeSidebar) precompBadgeSidebar.textContent = id;
    if (id) {
      Api.dbHealth(id).then(data => {
        if (State.get()[key] !== id) return;
        const n = (data.total_articles || 0).toLocaleString();
        if (badge) {
          badge.textContent = live ? `${n} articles` : `${n} articles · ${(data.total_recommendations || 0).toLocaleString()} saved matches`;
        }
      }).catch(() => { if (State.get()[key] === id && badge) badge.textContent = 'Statistics unavailable'; });
    }
    if (active) refreshRandomizerContext();
    syncNewsroomHeader();
  }

  window.setReaderDatasets = (type, datasets) => {
    const live = type === 'live';
    const saved = State.get()[live ? 'activeLiveDataset' : 'activePrecompDataset'];
    const id = datasets.some(d => d.id === saved) ? saved : datasets[0]?.id || '';
    for (const select of live ? [liveSelectTab] : [precompSelectTab, precompSelectSidebar]) {
      if (!select) continue;
      select.replaceChildren(...datasets.map(d => new Option((live ? '' : 'Cached · ') + d.name, d.id)));
      if (!datasets.length) select.add(new Option('No datasets available', ''));
      select.disabled = !datasets.length;
    }
    applyReaderDataset(live, id);
    if (live && datasets.length && !State.get().activePrecompDataset && State.get().activeTab === 'similar') {
      Tabs.switchTab('hybrid-lab');
    }
    if (currentRole === 'overview') refreshOverview();
  };

  for (const select of [precompSelectSidebar, precompSelectTab, liveSelectTab]) {
    select?.addEventListener('change', () => applyReaderDataset(select === liveSelectTab, select.value));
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
    const {activeTab, activeLiveDataset, activePrecompDataset} = State.get();
    const searchDs = document.getElementById('search-dataset-select')?.value;
    const live = activeTab === 'hybrid-lab' || (activeTab === 'search' && searchDs && searchDs === activeLiveDataset && !activePrecompDataset);
    const dataset = activeTab === 'search'
      ? (searchDs || activePrecompDataset || activeLiveDataset)
      : (live ? activeLiveDataset : activePrecompDataset);
    const context = JSON.stringify([activeTab, dataset]);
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
        const data = await Api.articles({dataset, title, year: live ? HybridLab.selectedYear() : null, sort: 'random', perPage: 6});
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
            const isLiveDs = dataset === activeLiveDataset && dataset !== activePrecompDataset;
            window.setAppRole?.('reader');
            if (isLiveDs) {
              Tabs.switchTab('hybrid-lab');
              HybridLab.selectArticle(article);
            } else {
              Tabs.selectArticle(article);
            }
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

  // ─── 5. RESTORED OVERVIEW DASHBOARD (KPIs, 4-UP PHOTOS, ENGINES, ACTIVITY) ──
  async function refreshOverview() {
    try {
      const activeDs = State.get().activePrecompDataset || State.get().activeLiveDataset || '';
      const envFilter = ConnectionManager.profile() === 'local' ? 'local' : '';
      const [dsRes, recRes, recentArtsRes, liveStats, health] = await Promise.all([
        Api.listDatasets().catch(() => ({ datasets: [] })),
        Api.monitoringRecords({ page: 1, perPage: 6, environment: envFilter }).catch(() => ({ records: [] })),
        activeDs ? Api.articles({ dataset: activeDs, sort: 'newest', perPage: 4 }).catch(() => ({ articles: [] })) : Promise.resolve({ articles: [] }),
        Api.monitoringLiveStats().catch(() => null),
        Api.monitoringHealth().catch(() => null),
      ]);
      const datasets = dsRes.datasets || [];
      const cached = datasets.filter(d => d.pipeline_type === 'cached');
      const live = datasets.filter(d => d.pipeline_type === 'live');
      const totalArticles = datasets.reduce((sum, d) => sum + (Number(d.article_count) || 0), 0);
      const totalEmbedded = datasets.reduce((sum, d) => sum + (Number(d.embedded_count) || 0), 0);
      const covPct = totalArticles > 0 ? Math.round((totalEmbedded / totalArticles) * 100) : 0;
      const resolvedActive = activeDs || datasets[0]?.id || 'None';

      const setEl = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
      setEl('ov-cached-count', String(cached.length));
      setEl('ov-live-count', String(live.length));
      setEl('ov-total-articles', totalArticles.toLocaleString());
      setEl('ov-active-dataset-name', `Active: ${resolvedActive}`);
      setEl('ov-vector-coverage', totalArticles > 0 ? `${covPct}%` : '—');
      setEl('ov-vector-detail', `${totalEmbedded.toLocaleString()} / ${totalArticles.toLocaleString()} embedded`);
      const pgHealthy = health?.services?.postgresql?.status === 'healthy';
      setEl('ov-db-status', health ? (pgHealthy ? 'Online' : 'Offline') : 'Checking');
      setEl('ov-status-pg', health ? (pgHealthy ? 'DB: Connected' : 'DB: Degraded') : 'DB: —');
      setEl('ov-env-label', health?.environment ? `Env: ${health.environment}` : 'Environment ready');
      if (health) {
        setEl('ov-active-jobs-kpi', String(health.active_job_count || 0));
      }

      // Coordinated Engine Cards
      const cachedArts = cached.reduce((s, d) => s + (Number(d.article_count) || 0), 0);
      const cachedRecs = cached.reduce((s, d) => s + (Number(d.recommendation_count) || 0), 0);
      const liveArts = live.reduce((s, d) => s + (Number(d.article_count) || 0), 0);
      const liveEmb = live.reduce((s, d) => s + (Number(d.embedded_count) || 0), 0);
      const byEp = liveStats?.by_endpoint || {};
      const preBucket = byEp.precomputed_serve || {};
      const liveBucket = byEp.live_recommend || {};
      const preLat = (preBucket.window_size || 0) > 0 ? `${preBucket.percentiles?.p50_ms} ms (${preBucket.total_requests})` : 'No queries in window';
      const liveLat = (liveBucket.window_size || 0) > 0 ? `${liveBucket.percentiles?.p50_ms} ms (${liveBucket.total_requests})` : 'No queries in window';
      setEl('ov-precomp-coverage', `${cached.length} archives · ${cachedArts.toLocaleString()} arts · ${cachedRecs.toLocaleString()} recs`);
      setEl('ov-precomp-latency', preLat);
      setEl('ov-live-coverage', `${live.length} corpora · ${liveEmb.toLocaleString()} / ${liveArts.toLocaleString()} vectors`);
      setEl('ov-live-latency', liveLat);

      // 4-Up Recent Articles Photo Cards
      const recentBox = document.getElementById('home-recent-articles-list');
      const arts = recentArtsRes.articles || [];
      const activeIsLive = Boolean(resolvedActive && live.some(d => d.id === resolvedActive) && !cached.some(d => d.id === resolvedActive));
      if (recentBox) {
        if (!arts.length) {
          recentBox.innerHTML = '<div class="home-recent-empty">No recent articles loaded in the active archive yet.</div>';
        } else {
          recentBox.replaceChildren();
          arts.slice(0, 4).forEach(art => {
            const card = document.createElement('article');
            card.className = 'overview-article-card';

            const media = document.createElement('div');
            media.className = 'overview-article-media';
            if (isSafeHttpUrl(art.image)) {
              const img = document.createElement('img');
              img.src = art.image;
              img.alt = art.title || '';
              img.loading = 'lazy';
              img.onerror = () => {
                media.innerHTML = `<div class="overview-article-placeholder">${escHtml(art.section || 'News')}</div>`;
              };
              media.appendChild(img);
            } else {
              media.innerHTML = `<div class="overview-article-placeholder">${escHtml(art.section || 'Editorial Archive')}</div>`;
            }

            const body = document.createElement('div');
            body.className = 'overview-article-body';
            const meta = document.createElement('div');
            meta.className = 'overview-article-meta';
            meta.textContent = [titleCase(art.section || 'General'), formatEditorialDate(art.date)].filter(Boolean).join(' · ');

            const h4 = document.createElement('h4');
            h4.className = 'overview-article-title';
            h4.textContent = art.title || 'Untitled article';

            const actions = document.createElement('div');
            actions.className = 'overview-article-actions';

            const browseBtn = document.createElement('button');
            browseBtn.type = 'button';
            browseBtn.className = 'btn btn-sm';
            browseBtn.textContent = 'Browse archive';
            browseBtn.addEventListener('click', () => {
              window.setAppRole?.('reader');
              if (activeIsLive) Tabs.switchTab('hybrid-lab');
              else Tabs.switchTab('similar');
            });

            actions.appendChild(browseBtn);

            if (isSafeHttpUrl(art.url)) {
              const openLink = document.createElement('a');
              openLink.href = art.url;
              openLink.target = '_blank';
              openLink.rel = 'noopener noreferrer';
              openLink.className = 'btn btn-sm';
              openLink.textContent = 'Open article';
              actions.appendChild(openLink);
            }

            if (cached.length) {
              const savedBtn = document.createElement('button');
              savedBtn.type = 'button';
              savedBtn.className = 'btn btn-sm';
              savedBtn.textContent = 'Saved recs';
              savedBtn.addEventListener('click', () => {
                window.setAppRole?.('reader');
                Tabs.switchTab('similar');
                if (!activeIsLive) Tabs.selectArticle(art);
              });
              actions.appendChild(savedBtn);
            }

            const liveBtn = document.createElement('button');
            liveBtn.type = 'button';
            liveBtn.className = 'btn btn-sm btn-primary';
            liveBtn.textContent = 'Live recs';
            liveBtn.addEventListener('click', () => {
              window.setAppRole?.('reader');
              Tabs.switchTab('hybrid-lab');
              HybridLab.selectArticle(art);
            });
            actions.appendChild(liveBtn);

            body.append(meta, h4, actions);
            card.append(media, body);
            recentBox.append(card);
          });
        }
      }

      // Recent Processing Activity with Inspection Link
      const tbody = document.getElementById('ov-recent-activity-body');
      const records = recRes.records || [];
      if (tbody) {
        if (!records.length) {
          tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--ink-muted);padding:14px;">No recent processing jobs recorded in this environment.</td></tr>';
        } else {
          tbody.innerHTML = records.map(r => {
            const st = String(r.status || 'unknown');
            const stClass = st === 'completed' ? 'status-completed' : ((st === 'failed' || st === 'interrupted') ? 'status-failed' : 'status-running');
            const durText = r.duration_ms != null ? `${(r.duration_ms / 1000).toFixed(1)}s` : '—';
            return `<tr data-inspect-id="${escHtml(r.id)}" style="cursor:pointer;">
              <td><strong style="font-family:var(--font-mono);font-size:0.78rem;">${escHtml(r.job_type || r.id)}</strong></td>
              <td>${escHtml(r.dataset_id || '—')}</td>
              <td><span class="status-badge ${stClass}">${escHtml(st)}</span></td>
              <td style="font-family:var(--font-mono);">${escHtml(r.articles_total != null ? String(r.articles_total) : '—')} · ${escHtml(durText)}</td>
              <td><button type="button" class="btn btn-sm ov-inspect-btn" data-id="${escHtml(r.id)}">Report</button></td>
            </tr>`;
          }).join('');
          tbody.querySelectorAll('.ov-inspect-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
              e.stopPropagation();
              if (window.Monitoring?.inspectExecution) {
                window.setAppRole?.('monitor');
                Monitoring.inspectExecution(btn.dataset.id);
              }
            });
          });
        }
      }
    } catch (_) {}
  }

  // ─── 6. SYSTEM INITIALIZATION ───────────────────────────────────────────────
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
      statusData = await Api.status();
      sectionsData = await Api.sections().catch(() => ({ sections: [] }));
    }

    State.set({ engineInfo: statusData });

    const engineNameEl = document.getElementById('engine-name');
    const totalArticlesEl = document.getElementById('total-articles');
    if (engineNameEl) engineNameEl.textContent = statusData.engine || 'PostgreSQL';
    if (totalArticlesEl) totalArticlesEl.textContent = `${(statusData.total_articles || 0).toLocaleString()} stories`;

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

    Tabs.init();
    HybridLab.init();
    HybridLab.setDataset('');
    precompPicker = createArchivePicker(document.getElementById('precomp-picker'), Tabs.selectArticle);
    precompPicker.setDataset(State.get().activePrecompDataset);
    if (typeof Tabs.populateCategoryPills === 'function') {
      Tabs.populateCategoryPills(sections);
    }

    const overviewView = document.getElementById('overview-view');
    const editorView = document.getElementById('editor-view');
    const readerView = document.getElementById('reader-view');
    const monitorView = document.getElementById('monitoring-view');
    const adminView = document.getElementById('admin-view');
    const readerEmptyBanner = document.getElementById('reader-empty-banner');
    const btnEmptyGotoEditor = document.getElementById('btn-empty-goto-editor');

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
      refreshOverview();
      refreshHeaderHealthAndDb();
      refreshHeaderEvents();
    }, 50);

    async function refreshReaderStatus() {
      const id = State.get().activePrecompDataset;
      if (!id) return;
      const data = await Api.status('', id);
      if (State.get().activePrecompDataset !== id) return;
      State.set({engineInfo: data, allSections: data.sections});
      if (engineNameEl) engineNameEl.textContent = data.engine;
      if (totalArticlesEl) totalArticlesEl.textContent = `${data.total_articles.toLocaleString()} stories`;
      readerEmptyBanner?.classList.toggle('hidden', !data.database_empty);
      if (sectionFilter) {
        sectionFilter.replaceChildren(new Option('All', ''), ...data.sections.map(sec => new Option(titleCase(sec), sec)));
        if (!data.sections.includes(State.get().activeSection)) State.set({activeSection: ''});
        sectionFilter.value = State.get().activeSection;
      }
      Tabs.populateCategoryPills(data.sections);
    }
    window.checkReaderDatabaseState = refreshReaderStatus;

    async function setAppRole(role) {
      const normalized = ['overview', 'reader', 'search', 'compare', 'editor', 'monitor', 'admin'].includes(role)
        ? role
        : 'overview';
      currentRole = normalized;

      const isOverview = normalized === 'overview';
      const isReader = normalized === 'reader';
      const isSearch = normalized === 'search';
      const isCompare = normalized === 'compare';
      const isEditor = normalized === 'editor';
      const isMonitor = normalized === 'monitor';
      const isAdmin = normalized === 'admin';

      document.querySelectorAll('.wb-nav-tab').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.wbSection === normalized);
      });
      document.getElementById('role-btn-admin')?.classList.toggle('active', isAdmin);

      overviewView?.classList.toggle('hidden', !isOverview);
      editorView?.classList.toggle('hidden', !isEditor);
      readerView?.classList.toggle('hidden', !(isReader || isSearch || isCompare));
      monitorView?.classList.toggle('hidden', !isMonitor);
      adminView?.classList.toggle('hidden', !isAdmin);

      localStorage.setItem('app_role', normalized);
      closeMobileSidebar();

      if (isMonitor) Monitoring?.activate();
      else Monitoring?.deactivate();

      if (typeof AdminControl !== 'undefined') {
        if (isAdmin) AdminControl.activate();
        else AdminControl.deactivate();
      }

      if (isOverview) {
        refreshOverview();
      } else if (isEditor) {
        Editor.refreshDbHealth();
      } else if (isCompare) {
        Tabs.switchTab('compare');
      } else if (isSearch) {
        Tabs.switchTab('search');
      } else if (isReader) {
        if (State.get().activeTab === 'compare' || State.get().activeTab === 'search') {
          Tabs.switchTab('similar');
        }
        refreshReaderStatus().catch(e => console.warn(e.message));
        refreshRandomizerContext();
        if (State.get().activeTab === 'similar') Tabs.populateArticlePicker();
      }
      syncNewsroomHeader();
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

    // Horizontal Chrome Navigation Clicks
    document.querySelectorAll('.wb-nav-tab[data-wb-section]').forEach(btn => {
      btn.addEventListener('click', () => setAppRole(btn.dataset.wbSection));
    });
    document.getElementById('role-btn-admin')?.addEventListener('click', () => setAppRole('admin'));
    document.getElementById('wb-brand-link')?.addEventListener('click', (e) => {
      e.preventDefault();
      setAppRole('overview');
    });

    // Home Search Bar & Task Launcher Shortcuts
    document.getElementById('home-search-form')?.addEventListener('submit', (e) => {
      e.preventDefault();
      const input = document.getElementById('home-search-input');
      const q = (input?.value || '').trim();
      const searchInput = document.getElementById('search-query-input');
      if (searchInput && q) searchInput.value = q;
      setAppRole('search');
      if (q) Tabs.performSearch(q);
    });

    document.getElementById('ov-btn-precomp')?.addEventListener('click', () => {
      Tabs.switchTab('similar');
      setAppRole('reader');
    });
    document.getElementById('ov-btn-live')?.addEventListener('click', () => {
      setAppRole('reader');
      Tabs.switchTab('hybrid-lab');
    });
    document.getElementById('ov-btn-compare')?.addEventListener('click', () => setAppRole('compare'));
    document.getElementById('ov-btn-data')?.addEventListener('click', () => setAppRole('editor'));
    document.getElementById('ov-goto-discover')?.addEventListener('click', () => setAppRole('reader'));
    document.getElementById('ov-goto-perf')?.addEventListener('click', () => setAppRole('monitor'));

    btnEmptyGotoEditor?.addEventListener('click', () => setAppRole('editor'));

    // Also sync header when Data Studio switches between Cached & Live
    document.getElementById('tab-btn-cached')?.addEventListener('click', () => setTimeout(syncNewsroomHeader, 20));
    document.getElementById('tab-btn-live')?.addEventListener('click', () => setTimeout(syncNewsroomHeader, 20));

    const savedRole = localStorage.getItem('app_role');
    const initialRole = (!statusData || statusData.database_empty || statusData.total_articles === 0)
      ? 'overview'
      : (savedRole || 'overview');
    setAppRole(initialRole);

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
