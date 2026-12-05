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

  function profile() {
    return localStorage.getItem(PROFILE_KEY) || '';
  }

  function baseUrl() {
    if (profile() === 'local') return normalize(localStorage.getItem(LOCAL_URL_KEY));
    return sameOrigin();
  }

  function apiBase() {
    return `${baseUrl()}/api`;
  }

  function updateBadge(state = 'checking') {
    const badge = document.getElementById('connection-status-badge');
    if (!badge) return;
    const selected = profile() === 'local' ? 'Local' : 'AWS RDS';
    badge.dataset.state = state;
    const label = document.getElementById('connection-status-text');
    if (label) label.textContent = `${selected} · ${state === 'online' ? 'Online' : state === 'offline' ? 'Offline' : 'Checking'}`;
    badge.title = profile() === 'local' ? baseUrl() : 'Render FastAPI connected to AWS RDS';
  }

  function show(force = false) {
    const modal = document.getElementById('connection-chooser');
    if (!modal || (!force && profile())) return;
    modal.hidden = false;
    const input = document.getElementById('local-backend-url');
    if (input) input.value = localStorage.getItem(LOCAL_URL_KEY) || '';
  }

  function hide() {
    const modal = document.getElementById('connection-chooser');
    if (modal) modal.hidden = true;
  }

  async function probe(url) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 6000);
    try {
      const res = await fetch(`${normalize(url)}/api/status`, {cache: 'no-store', signal: controller.signal});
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
      if (!target || !/^https:\/\//i.test(target)) {
        throw new Error('Enter the HTTPS tunnel URL for the FastAPI server on your laptop.');
      }
      await probe(target);
      localStorage.setItem(LOCAL_URL_KEY, target);
    }
    localStorage.setItem(PROFILE_KEY, nextProfile);
    updateBadge('online');
    hide();
    resolver(nextProfile);
    if (previousProfile && (previousProfile !== nextProfile || previousUrl !== target)) {
      window.location.reload();
    }
  }

  function bind() {
    const hadProfile = Boolean(profile());
    if (!document.getElementById('hdr-db-popover')) {
      document.getElementById('connection-status-badge')?.addEventListener('click', () => show(true));
    }
    document.getElementById('hdr-db-switch-btn')?.addEventListener('click', () => {
      document.getElementById('hdr-db-popover')?.classList.add('hidden');
      show(true);
    });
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
  function updateWorkerIndicator(online, detail = '') {
    const indicator = document.getElementById('hdr-remote-meta') || document.getElementById('worker-live-indicator');
    if (!indicator) return;
    if (indicator.id === 'hdr-remote-meta') {
      indicator.textContent = online ? `Online · ${detail || 'Remote GPU'}` : 'Offline';
    }
    indicator.dataset.state = online ? 'online' : 'offline';
    const label = online ? `Remote worker active${detail ? ` (${detail})` : ''}` : 'Remote worker offline';
    indicator.title = label;
  }

  return {ready: () => readyPromise, apiBase, profile, show, updateBadge, updateWorkerIndicator};
})();

const Api = (() => {

  const adminToken = () => sessionStorage.getItem('newsrec_admin_token') || '';
  const mutationHeaders = (headers = {}) => {
    const token = adminToken();
    return token ? {...headers, 'X-Admin-Token': token} : headers;
  };

  async function _fetch(path, opts = {}) {
    let res;
    try {
      const method = String(opts.method || 'GET').toUpperCase();
      const headers = method === 'GET' || method === 'HEAD'
        ? {'Content-Type': 'application/json', ...(opts.headers || {})}
        : mutationHeaders({'Content-Type': 'application/json', ...(opts.headers || {})});
      res = await fetch(`${ConnectionManager.apiBase()}${path}`, {credentials: 'same-origin', ...opts, headers});
    } catch (err) {
      ConnectionManager.updateBadge('offline');
      throw err;
    }
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      let msg = err.error || err.message || `HTTP ${res.status}`;
      if (typeof err.detail === 'string') {
        msg = err.detail;
      } else if (Array.isArray(err.detail)) {
        msg = err.detail.map(d => d.msg || JSON.stringify(d)).join('; ');
      }
      ConnectionManager.updateBadge(res.status >= 500 ? 'offline' : 'online');
      throw new Error(msg);
    }
    ConnectionManager.updateBadge('online');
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
      }),
    });
  }

  /** PostgreSQL & Editor Endpoints */
  async function dbHealth(dataset = 'default') {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/db/health?dataset=${encodeURIComponent(ds)}`);
  }

  async function dbInit() {
    return _fetch('/db/init', { method: 'POST' });
  }

  async function dbClear(dataset = 'default') {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    return _fetch(`/db/clear?dataset=${encodeURIComponent(ds)}`, { method: 'POST' });
  }

  async function uploadCsv(file, dataset = 'default') {
    const ds = dataset || (typeof State !== 'undefined' ? State.get().activeDataset : 'default') || 'default';
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch(`${ConnectionManager.apiBase()}/db/upload-csv?dataset=${encodeURIComponent(ds)}`, {
      method: 'POST',
      headers: mutationHeaders(),
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'CSV upload failed');
    }
    return res.json();
  }

  async function jobStatus(jobId, dataset = null) {
    const params = dataset ? `?dataset=${encodeURIComponent(dataset)}` : '';
    return _fetch(`/db/jobs/${encodeURIComponent(jobId)}${params}`);
  }

  async function cancelJob(jobId, dataset = null) {
    const params = dataset ? `?dataset=${encodeURIComponent(dataset)}` : '';
    const res = await fetch(`${ConnectionManager.apiBase()}/db/jobs/${encodeURIComponent(jobId)}/cancel${params}`, { method: 'POST', headers: mutationHeaders() });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Cancel failed with status ${res.status}`);
    }
    return res.json();
  }

  async function resetStuckJobs() {
    const res = await fetch(`${ConnectionManager.apiBase()}/db/jobs/reset-stuck`, { method: 'POST', headers: mutationHeaders() });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Reset failed with status ${res.status}`);
    }
    return res.json();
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
    const res = await fetch(`${ConnectionManager.apiBase()}/db/ingest-default${query}`, { method: 'POST', headers: mutationHeaders() });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'Default dataset ingest failed');
    }
    return res.json();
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
    const res = await fetch(`${ConnectionManager.apiBase()}/db/upload-live-csv?dataset=${encodeURIComponent(ds)}&batch_size=${batchSize}`, {
      method: 'POST',
      headers: mutationHeaders(),
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'Live CSV upload failed');
    }
    return res.json();
  }

  /** Live Preprocessing (Pipeline B) — embedding generation without CE reranker */
  async function preprocessLive({ dataset = 'default', batchSize = 64, recomputeAll = false } = {}) {
    return _fetch('/db/preprocess-live', {
      method: 'POST',
      body: JSON.stringify({ dataset, batch_size: batchSize, recompute_all: recomputeAll }),
    });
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
    return _fetch('/monitoring/resources/current');
  }

  async function monitoringSummary() {
    return _fetch('/monitoring/summary');
  }

  async function monitoringLiveStats() {
    return _fetch('/monitoring/live/stats');
  }

  async function monitoringRecords({ jobType = '', status = '', pipelineVersion = '', datasetId = '', environment = '', pipelineType = '', startDate = '', endDate = '', page = 1, perPage = 20 } = {}) {
    const params = new URLSearchParams({ page, per_page: perPage });
    if (jobType) params.append('job_type', jobType);
    if (status) params.append('status', status);
    if (pipelineVersion) params.append('pipeline_version', pipelineVersion);
    if (datasetId) params.append('dataset_id', datasetId);
    if (environment) params.append('environment', environment);
    if (pipelineType) params.append('pipeline_type', pipelineType);
    if (startDate) params.append('start_date', startDate);
    if (endDate) params.append('end_date', endDate);
    return _fetch(`/monitoring/records?${params}`);
  }

  async function monitoringRecord(recordId) {
    return _fetch(`/monitoring/records/${encodeURIComponent(recordId)}`);
  }

  function monitoringRecordExportUrl(recordId, format = 'json') {
    return `${ConnectionManager.apiBase()}/monitoring/records/${encodeURIComponent(recordId)}/export?format=${encodeURIComponent(format)}`;
  }

  async function monitoringHealth() {
    return _fetch('/monitoring/health', {cache: 'no-store'});
  }

  async function monitoringEvents(limit = 20) {
    return _fetch(`/monitoring/events?limit=${encodeURIComponent(limit)}`, {cache: 'no-store'});
  }

  async function monitoringCompare(recordIds) {
    const ids = Array.isArray(recordIds) ? recordIds.join(',') : recordIds;
    return _fetch(`/monitoring/comparison?record_ids=${encodeURIComponent(ids)}`);
  }

  async function monitoringStorage(dataset = '') {
    const qs = dataset ? `?dataset=${encodeURIComponent(dataset)}` : '';
    return _fetch(`/monitoring/database/storage${qs}`, {cache: 'no-store'});
  }

  async function monitoringCleanup(days = 90, keepTypes = ['ingestion', 'live_ingestion', 'embedding_backfill', 'manual_ingestion', 'recompute']) {
    return _fetch('/monitoring/cleanup', {
      method: 'POST',
      body: JSON.stringify({ days, keep_job_types: keepTypes }),
    });
  }

  function adminOptions(token, method = 'GET', body = null) {
    const headers = {'Content-Type': 'application/json'};
    if (token) headers['X-Admin-Token'] = token;
    const opts = {method, cache: 'no-store', credentials: 'same-origin', headers};
    if (body !== null) opts.body = JSON.stringify(body);
    return opts;
  }

  async function adminSessionStatus() {
    return _fetch('/admin/control/session', {cache: 'no-store', credentials: 'same-origin'});
  }

  async function adminLoginSession(token) {
    return _fetch('/admin/control/session', {
      method: 'POST',
      cache: 'no-store',
      credentials: 'same-origin',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({token}),
    });
  }

  async function adminLogoutSession() {
    return _fetch('/admin/control/session', {method: 'DELETE', cache: 'no-store', credentials: 'same-origin'});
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

  async function adminConnectWorker(token, url) {
    return _fetch('/admin/control/worker', adminOptions(token, 'POST', {url}));
  }

  return {
    status,
    modelStatus: () => _fetch('/models/status', {cache: 'no-store'}),
    modelDetails: () => _fetch('/models/details', {cache: 'no-store'}),
    activateModels: () => _fetch('/models/activate', {method: 'POST'}),
    loadEmbedder: () => _fetch('/models/embedder/load', {method: 'POST'}),
    unloadEmbedder: () => _fetch('/models/embedder/unload', {method: 'POST'}),
    loadReranker: () => _fetch('/models/reranker/load', {method: 'POST'}),
    unloadReranker: () => _fetch('/models/reranker/unload', {method: 'POST'}),
    disconnectRemote: () => _fetch('/models/remote/disconnect', {method: 'POST'}),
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
    monitoringRecordExportUrl,
    monitoringHealth,
    monitoringEvents,
    monitoringCompare,
    monitoringStorage,
    monitoringCleanup,
    adminSessionStatus,
    adminLoginSession,
    adminLogoutSession,
    adminStatus,
    adminRdsAction,
    adminAuthorize,
    adminConnectWorker,
  };
})();


