/**
 * api.js — All HTTP calls to the FastAPI backend.
 * Centralised so the URL is changed in exactly one place.
 */
const ConnectionManager = (() => {
  const PROFILE_KEY = 'newsrec_backend_profile';
  const LOCAL_URL_KEY = 'newsrec_local_backend_url';
  let resolver;
  let readyPromise = new Promise(resolve => { resolver = resolve; });

  const normalize = value => String(value || '').trim().replace(/\/+$/, '').replace(/\/api$/, '');
  const sameOrigin = () => window.location.protocol.startsWith('http')
    ? window.location.origin
    : 'http://localhost:5000';
  const localOrigin = () => /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$/i.test(sameOrigin());

  function profile() {
    return localStorage.getItem(PROFILE_KEY) || '';
  }

  function baseUrl() {
    if (localOrigin()) return sameOrigin();
    if (profile() === 'local') return normalize(localStorage.getItem(LOCAL_URL_KEY));
    return sameOrigin();
  }

  function apiBase() {
    return `${baseUrl()}/api`;
  }

  const storageLabels = {online: 'Online', offline: 'Offline', unreachable: 'Unreachable', unconfigured: 'Not set', checking: 'Checking'};
  const storageLabel = state => storageLabels[state] || 'Unknown';
  const usesLaptop = () => localOrigin() || profile() === 'local';

  function updateBadge(state = 'checking') {
    const badge = document.getElementById('connection-status-badge');
    if (!badge) return;
    badge.dataset.state = state;
    const local = usesLaptop();
    badge.dataset.host = local ? 'laptop' : 'cloud';
    const label = document.getElementById('connection-status-text');
    if (label) label.textContent = `${local ? 'Local' : 'RDS'} · ${storageLabel(state)}`;
    badge.title = `${local ? 'Local PostgreSQL' : 'AWS RDS'} status. Click to select cloud or local backend.`;
  }

  async function refreshConnections() {
    if (!profile() || document.hidden) return;
    const other = document.getElementById('alternate-backend');
    const supabase = document.getElementById('supabase-status-badge');
    const supabaseText = document.getElementById('supabase-status-text');
    await Promise.all([
      probe(baseUrl(), '/api/admin/control/storage').then(data => {
        updateBadge(data.stores?.primary?.state || 'unknown');
        const state = data.stores?.supabase?.state || 'unknown';
        if (supabase) supabase.dataset.state = state;
        if (supabaseText) supabaseText.textContent = `Supabase · ${storageLabel(state)}`;
      }).catch(() => {
        updateBadge('unknown');
        if (supabase) supabase.dataset.state = 'unknown';
        if (supabaseText) supabaseText.textContent = 'Supabase · Unknown';
      }),
      (async () => {
        const localUrl = localStorage.getItem(LOCAL_URL_KEY);
        if (!localUrl) return 'Unset';
        try { return (await probe(localUrl, '/api/connection-health')).connected ? 'Online' : 'Unknown'; }
        catch { return 'Unreachable'; }
      })().then(status => {
        if (!other) return;
        other.dataset.state = status.toLowerCase();
        other.textContent = `Local · ${status}`;
        other.title = `Local backend: ${status.toLowerCase()}`;
      }),
    ]);
  }

  function show(force = false) {
    const modal = document.getElementById('connection-chooser');
    if (!modal || (!force && profile())) return;
    modal.hidden = false;
    const input = document.getElementById('local-backend-url');
    if (input) input.value = localStorage.getItem(LOCAL_URL_KEY) || input.defaultValue;
  }

  function hide() {
    const modal = document.getElementById('connection-chooser');
    if (modal) modal.hidden = true;
  }

  async function probe(url, path = '/api/status') {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 6000);
    try {
      const res = await fetch(`${normalize(url)}${path}`, {cache: 'no-store', signal: controller.signal});
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } finally {
      clearTimeout(timer);
    }
  }

  async function select(nextProfile, localUrl = '') {
    const previousProfile = profile();
    const previousUrl = baseUrl();
    const error = document.getElementById('connection-chooser-error');
    if (error) error.textContent = '';
    const target = nextProfile === 'local' ? normalize(localUrl) : sameOrigin();
    if (nextProfile === 'local') {
      const loopback = /^http:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/i.test(target);
      if (!loopback && !/^https:\/\//i.test(target)) {
        throw new Error('Choose localhost or enter the HTTPS address of your laptop backend.');
      }
      await probe(target, '/api/connection-health');
      localStorage.setItem(LOCAL_URL_KEY, target);
    }
    if (previousUrl !== target) sessionStorage.removeItem('newsrec_admin_token');
    localStorage.setItem(PROFILE_KEY, nextProfile);
    updateBadge('checking');
    await refreshConnections();
    hide();
    resolver(nextProfile);
    if (previousProfile && (previousProfile !== nextProfile || previousUrl !== target)) {
      window.location.reload();
    }
  }

  function bind() {
    setInterval(refreshConnections, 30000);
    document.addEventListener('visibilitychange', refreshConnections);
    if (localOrigin()) {
      localStorage.setItem(PROFILE_KEY, 'local');
      localStorage.setItem(LOCAL_URL_KEY, sameOrigin());
    }
    const hadProfile = Boolean(profile());
    document.getElementById('connection-status-badge')?.addEventListener('click', () => show(true));
    document.getElementById('choose-rds')?.addEventListener('click', async () => {
      try { await select('rds'); } catch (err) { document.getElementById('connection-chooser-error').textContent = err.message; }
    });
    document.getElementById('choose-local')?.addEventListener('click', async () => {
      const button = document.getElementById('choose-local');
      button.disabled = true;
      try {
        await select('local', document.getElementById('local-backend-url')?.value);
      } catch (err) {
        document.getElementById('connection-chooser-error').textContent = `Local service offline: ${err.message}`;
      } finally { button.disabled = false; }
    });
    document.getElementById('connection-chooser-close')?.addEventListener('click', () => {
      if (profile()) hide();
      else select('rds').catch(() => {});
    });

    if (hadProfile) {
      updateBadge('checking');
      refreshConnections();
      resolver(profile());
      return;
    }
    show();
    let remaining = 6;
    const countdown = document.getElementById('connection-countdown');
    const tick = setInterval(() => {
      remaining -= 1;
      if (countdown) countdown.textContent = String(Math.max(remaining, 0));
      if (remaining <= 0) {
        clearInterval(tick);
        if (!profile()) select('rds').catch(() => {});
      }
    }, 1000);
  }

  queueMicrotask(bind);
  function updateWorkerIndicator(workers, modelState, backend) {
    if (window.GpuDesk) return window.GpuDesk.header(workers);
    const indicator = document.getElementById('worker-live-indicator');
    if (!indicator) return;
    let status = 'Unknown';
    let detail = 'Worker health has not been reported.';
    if (workers?.precompute && workers?.live) {
      const roles = [['Precompute', workers.precompute], ['Live', workers.live]];
      const configured = roles.filter(([, worker]) => worker.configured);
      const online = configured.filter(([, worker]) => worker.online);
      status = !configured.length ? 'Not set' : !online.length ? 'Offline'
        : online.length === configured.length ? 'Online' : 'Partial';
      detail = roles.map(([name, worker]) =>
        name + ' · ' + (!worker.configured ? 'Not configured' : worker.online ? 'Online' : 'Offline')).join(' / ');
    } else if (backend === 'remote' && modelState === 'ready') {
      status = 'Active';
      detail = 'Precompute is ready on the remote worker.';
    } else if (modelState === 'loading') {
      status = 'Checking';
    }
    const label = 'GPU · ' + status;
    indicator.dataset.state = ({'Not set': 'unconfigured', Active: 'online'})[status] || status.toLowerCase();
    if (indicator.textContent !== label) indicator.textContent = label;
    indicator.title = detail;
    indicator.setAttribute('aria-label', label + '. ' + detail);
  }

  async function useLocalLive(cachedStoreId) {
    const localUrl = localStorage.getItem(LOCAL_URL_KEY);
    if (!localUrl || !cachedStoreId || profile() === 'local') return false;
    const status = await probe(localUrl, '/api/connection-health');
    if (!status.connected || status.cached_store_id !== cachedStoreId) return false;
    await select('local', localUrl);
    return true;
  }
  return {ready: () => readyPromise, apiBase, profile, usesLaptop, show, select, updateBadge, updateWorkerIndicator, useLocalLive};
})();

const Api = (() => {

  const adminToken = () => sessionStorage.getItem('newsrec_admin_token') || '';
  const mutationHeaders = (headers = {}) => {
    const token = adminToken();
    return token ? {...headers, 'X-Admin-Token': token} : headers;
  };

  async function _fetch(path, opts = {}) {
    return RequestActivity.track(() => requestJson(path, opts));
  }

  async function requestJson(path, opts) {
    if (/^\/monitoring\/(records|database|cleanup|summary)/.test(path) && document.getElementById('mon-store')?.value === 'cached') {
      path += (path.includes('?') ? '&' : '?') + 'store=cached';
    }
    const method = String(opts.method || 'GET').toUpperCase();
    const defaults = opts.body instanceof FormData ? {} : {'Content-Type': 'application/json'};
    const headers = {...defaults, ...opts.headers};
    const res = await fetch(`${ConnectionManager.apiBase()}${path}`, {
      ...opts, headers: method === 'GET' || method === 'HEAD' ? headers : mutationHeaders(headers),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      let msg = err.error || err.message || `HTTP ${res.status}`;
      if (typeof err.detail === 'string') {
        msg = err.detail;
      } else if (Array.isArray(err.detail)) {
        msg = err.detail.map(d => d.msg || JSON.stringify(d)).join('; ');
      }
      throw new Error(msg);
    }
    return res.json();
  }

  /** Engine status + config */
  async function status(pipeline = '', dataset = null) {
    const pl = pipeline || (typeof State !== 'undefined' ? State.get().modelVersion : '384d') || '384d';
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/status?pipeline=${encodeURIComponent(pl)}&dataset=${encodeURIComponent(ds)}`);
  }

  /** Trending / hero articles */
  async function trending(n = 6, pipeline = '', dataset = null) {
    const pl = pipeline || (typeof State !== 'undefined' ? State.get().modelVersion : '384d') || '384d';
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/articles/trending?n=${n}&pipeline=${encodeURIComponent(pl)}&dataset=${encodeURIComponent(ds)}`);
  }

  /** Paginated article list */
  async function articles({
    page = 1, perPage = 20, section = '', subsection = '', sort = 'date', pipeline = '',
    search = '', title = '', year = '', dateFrom = '', dateTo = '', dataset = null,
  } = {}) {
    const pl = pipeline || (typeof State !== 'undefined' ? State.get().modelVersion : '384d') || '384d';
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    const params = new URLSearchParams({ page, per_page: perPage, section, subsection, sort, pipeline: pl, dataset: ds });
    if (search) params.append('search', search);
    if (title) params.append('title', title);
    if (year) params.append('year', year);
    if (dateFrom) params.append('date_from', dateFrom);
    if (dateTo) params.append('date_to', dateTo);
    return _fetch(`/articles?${params}`);
  }

  async function articleYears(pipeline = '', dataset = null) {
    const pl = pipeline || (typeof State !== 'undefined' ? State.get().modelVersion : '384d') || '384d';
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/articles/years?pipeline=${encodeURIComponent(pl)}&dataset=${encodeURIComponent(ds)}`);
  }

  /** All sections */
  async function sections(pipeline = '', dataset = null) {
    const pl = pipeline || (typeof State !== 'undefined' ? State.get().modelVersion : '384d') || '384d';
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/sections?pipeline=${encodeURIComponent(pl)}&dataset=${encodeURIComponent(ds)}`);
  }

  /**
   * Recommend endpoint: supports query or articleId across datasets.
   */
  async function recommend({
    query      = null,
    articleId  = null,
    dataset    = null,
    topK       = 10,
    method     = 'hybrid+rerank',
    useBoosts  = true,
    diversify    = true,
    calibrate    = true,
    section      = null,
    subsection   = null,
    dateFrom     = null,
    dateTo       = null,
    resultSort   = 'relevance',
    modelVersion = '384d',
    candidateStrategy = 'quota',
    freshLiveRun = false,
    year = null,
    retrievalMode = null,
    useEntityRanking = null,
    entityStrength = 1.0,
    useExperimentalRanker = null,
    experimentalInfluence = null,
    experimentalShadow = null,
  } = {}) {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch('/recommend', {
      method: 'POST',
      body: JSON.stringify({
        query,
        article_id:         articleId,
        dataset:            ds,
        top_k:              topK,
        method,
        use_boosts:         useBoosts,
        diversify,
        calibrate,
        section,
        subsection,
        date_from:          dateFrom || null,
        date_to:            dateTo || null,
        result_sort:        resultSort,
        model_version:      modelVersion,
        candidate_strategy: candidateStrategy,
        year: year || null,
        fresh_live_run: freshLiveRun,
        retrieval_mode: retrievalMode || null,
        use_entity_ranking: useEntityRanking,
        entity_strength: entityStrength,
        use_experimental_ranker: useExperimentalRanker,
        experimental_influence: experimentalInfluence,
        experimental_shadow: experimentalShadow,
      }),
    });
  }

  /** PostgreSQL & Editor Endpoints */
  async function dbHealth(dataset = 'default') {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/db/health?dataset=${encodeURIComponent(ds)}`);
  }

  async function dbInit(store = 'live') {
    return _fetch(`/db/init?store=${encodeURIComponent(store)}`, { method: 'POST' });
  }

  async function dbClear(dataset = 'default') {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/db/clear?dataset=${encodeURIComponent(ds)}`, { method: 'POST' });
  }

  async function uploadCsv(file, dataset = 'default') {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    const formData = new FormData();
    formData.append('file', file);
    return _fetch(`/db/upload-csv?dataset=${encodeURIComponent(ds)}`, {method: 'POST', body: formData});
  }

  async function jobStatus(jobId, dataset = null) {
    const params = dataset ? `?dataset=${encodeURIComponent(dataset)}` : '';
    return _fetch(`/db/jobs/${encodeURIComponent(jobId)}${params}`);
  }

  async function cancelJob(jobId, dataset = null) {
    const params = dataset ? `?dataset=${encodeURIComponent(dataset)}` : '';
    return _fetch(`/db/jobs/${encodeURIComponent(jobId)}/cancel${params}`, {method: 'POST'});
  }

  async function resetStuckJobs() {
    return _fetch(`/db/jobs/reset-stuck`, {method: 'POST'});
  }

  async function recentJobs(dataset = 'default', pipelineType = null) {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    const params = new URLSearchParams({ dataset: ds });
    if (pipelineType) params.append('pipeline_type', pipelineType);
    return _fetch(`/db/jobs?${params}`);
  }

  async function ingestDefault(limit = null, dataset = 'default') {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    const query = `?dataset=${encodeURIComponent(ds)}${limit ? `&limit=${limit}` : ''}`;
    return _fetch(`/db/ingest-default${query}`, {method: 'POST'});
  }

  /** Precomputed recommendations lookup — sub-5ms from PostgreSQL */
  async function precomputedRecs(articleId, limit = 10, dataset = null, diversify = true) {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/db/recommendations/${encodeURIComponent(articleId)}?limit=${limit}&dataset=${encodeURIComponent(ds)}&diversify=${diversify}`);
  }

  /** Manual article addition directly into PostgreSQL with instant precomputation */
  async function addManualArticle(data) {
    return _fetch('/db/articles/manual', {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  /** Single article live addition directly into PostgreSQL (embed only, no reranker) */
  async function addManualLiveArticle(data) {
    return _fetch('/db/articles/manual-live', {
      method: 'POST',
      body: JSON.stringify(data),
    });
  }

  /** Live CSV batch ingestion (embed only, no Cross-Encoder reranker) */
  async function uploadLiveCsv(file, dataset = 'default', batchSize = 64) {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    const formData = new FormData();
    formData.append('file', file);
    return _fetch(`/db/upload-live-csv?dataset=${encodeURIComponent(ds)}&batch_size=${batchSize}`, {method: 'POST', body: formData});
  }

  /** Live Preprocessing (Pipeline B) — embedding generation without CE reranker */
  async function preprocessLive({ dataset = 'default', batchSize = 64, recomputeAll = false } = {}) {
    return _fetch('/db/preprocess-live', {
      method: 'POST',
      body: JSON.stringify({ dataset, batch_size: batchSize, recompute_all: recomputeAll }),
    });
  }

  /** Live feature capabilities: entity switches, experimental ranker readiness, extraction stats */
  async function liveFeatures(dataset = 'default') {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/live/features?dataset=${encodeURIComponent(ds)}`);
  }

  /** Resumable entity-only backfill (reuses embeddings; no index rebuild) */
  async function startEntityBackfill({ dataset = 'default', batchSize = 64, limit = null, force = false, retryFailed = true } = {}) {
    return _fetch('/db/entities/backfill', {
      method: 'POST',
      body: JSON.stringify({
        dataset,
        batch_size: batchSize,
        limit: limit || null,
        force,
        retry_failed: retryFailed,
      }),
    });
  }

  async function entityStats(dataset = 'default') {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/db/entities/stats?dataset=${encodeURIComponent(ds)}`);
  }

  async function pauseEntityBackfill(jobId, dataset = 'default') {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/db/entities/backfill/${encodeURIComponent(jobId)}/pause?dataset=${encodeURIComponent(ds)}`, { method: 'POST' });
  }

  /** Dataset Management Endpoints */
  async function listDatasets(pipelineType = null) {
    const params = pipelineType ? `?pipeline_type=${encodeURIComponent(pipelineType)}` : '';
    return _fetch(`/datasets${params}`);
  }

  async function getDataset(id) {
    return _fetch(`/datasets/${encodeURIComponent(id)}`);
  }

  async function createDataset({ name, description = '', datasetId = null, pipelineType = 'cached', remoteModelUrl = null }) {
    return _fetch('/datasets', {
      method: 'POST',
      body: JSON.stringify({
        name,
        description,
        dataset_id: datasetId,
        pipeline_type: pipelineType,
        remote_model_url: remoteModelUrl || null,
      }),
    });
  }

  async function configureRemoteWorker(url) {
    return _fetch('/models/remote', {
      method: 'POST',
      body: JSON.stringify({url}),
    });
  }

  async function deleteDataset(id) {
    return _fetch(`/datasets/${encodeURIComponent(id)}`, { method: 'DELETE' });
  }

  async function cloneDataset(targetId, sourceId = 'default', withEmbeddings = true) {
    return _fetch(`/datasets/${encodeURIComponent(targetId)}/clone`, {
      method: 'POST',
      body: JSON.stringify({ source_dataset_id: sourceId, with_embeddings: withEmbeddings }),
    });
  }

  /** Performance Monitoring & Execution History Endpoints */
  async function monitoringResources() {
    return _fetch('/monitoring/resources/current', {signal: AbortSignal.timeout(8000)});
  }

  async function monitoringSummary() {
    return _fetch('/monitoring/summary');
  }

  async function monitoringLiveStats() {
    return _fetch('/monitoring/live/stats', {signal: AbortSignal.timeout(8000)});
  }

  async function monitoringRecords({ jobType = '', status = '', pipelineVersion = '', startDate = '', endDate = '', page = 1, perPage = 20 } = {}) {
    const params = new URLSearchParams({ page, per_page: perPage });
    if (jobType) params.append('job_type', jobType);
    if (status) params.append('status', status);
    if (pipelineVersion) params.append('pipeline_version', pipelineVersion);
    if (startDate) params.append('start_date', startDate);
    if (endDate) params.append('end_date', endDate);
    return _fetch(`/monitoring/records?${params}`, {signal: AbortSignal.timeout(10000)});
  }

  async function monitoringRecord(recordId) {
    return _fetch(`/monitoring/records/${encodeURIComponent(recordId)}`);
  }

  async function monitoringStorage() {
    return _fetch('/monitoring/database/storage', {signal: AbortSignal.timeout(30000)});
  }

  async function monitoringCleanup(days = 90, keepTypes = ['ingestion']) {
    return _fetch('/monitoring/cleanup', {
      method: 'POST',
      body: JSON.stringify({ days, keep_job_types: keepTypes }),
    });
  }

  function adminOptions(token, method = 'GET', body = null) {
    const opts = {method, cache: 'no-store', headers: {'Content-Type': 'application/json', 'X-Admin-Token': token}};
    if (body !== null) opts.body = JSON.stringify(body);
    return opts;
  }

  async function adminStatus(token, refreshBilling = false) {
    return _fetch(`/admin/control/status?refresh_billing=${refreshBilling ? 'true' : 'false'}`, adminOptions(token));
  }

  async function adminRdsAction(token, action) {
    return _fetch(`/admin/control/rds/${encodeURIComponent(action)}`, adminOptions(token, 'POST'));
  }

  async function adminAuthorize(token) {
    return _fetch('/admin/control/authorize', adminOptions(token, 'POST'));
  }

  async function adminConnectWorker(token, url, role = 'precompute') {
    return _fetch('/admin/control/worker', adminOptions(token, 'POST', {url, role}));
  }

  return {
    status,
    modelStatus: () => _fetch('/models/status', {cache: 'no-store'}),
    activateModels: () => _fetch('/models/activate', {method: 'POST'}),
    trending,
    articles,
    articleYears,
    sections,
    recommend,
    dbHealth,
    dbInit,
    dbClear,
    uploadCsv,
    ingestDefault,
    jobStatus,
    cancelJob,
    resetStuckJobs,
    recentJobs,
    precomputedRecs,
    addManualArticle,
    addManualLiveArticle,
    uploadLiveCsv,
    preprocessLive,
    liveFeatures,
    startEntityBackfill,
    entityStats,
    pauseEntityBackfill,
    listDatasets,
    getDataset,
    createDataset,
    configureRemoteWorker,
    deleteDataset,
    cloneDataset,
    monitoringResources,
    monitoringSummary,
    monitoringLiveStats,
    monitoringRecords,
    monitoringRecord,
    monitoringStorage,
    monitoringCleanup,
    adminStatus,
    adminRdsAction,
    adminAuthorize,
    adminConnectWorker,
    databaseConfig: () => _fetch('/database-config', {signal: AbortSignal.timeout(8000)}),
    monitoringActivity: () => _fetch('/monitoring/activity', {
      ...(adminToken() ? adminOptions(adminToken()) : {cache: 'no-store'}), signal: AbortSignal.timeout(8000),
    }),
    v2cDatasets: (counts = false) => _fetch('/v2c/datasets' + (counts ? '?counts=true' : ''), {signal: AbortSignal.timeout(8000), cache: 'no-store'}),
    createV2c: data => _fetch('/v2c/datasets', {method:'POST', body:JSON.stringify(data)}),
    v2cStatus: (dataset = 'v2c') => _fetch('/v2c/status?dataset=' + encodeURIComponent(dataset), {signal: AbortSignal.timeout(8000), cache: 'no-store'}),
    initializeV2c: (dataset = 'v2c') => _fetch('/v2c/initialize?dataset=' + encodeURIComponent(dataset), {method: 'POST'}),
    storageStatus: () => _fetch('/admin/control/storage', {cache: 'no-store'}),
  };
})();


