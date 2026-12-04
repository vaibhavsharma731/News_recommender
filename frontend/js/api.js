/**
 * api.js — All HTTP calls to the FastAPI backend.
 * Centralised so the URL is changed in exactly one place.
 */
const API_BASE = (window.location.protocol.startsWith('http'))
  ? `${window.location.origin}/api`
  : 'http://localhost:5000/api';

const Api = (() => {

  async function _fetch(path, opts = {}) {
    const res = await fetch(`${API_BASE}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...opts,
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
    const res = await fetch(`${API_BASE}/db/upload-csv?dataset=${encodeURIComponent(ds)}`, {
      method: 'POST',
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
    const res = await fetch(`${API_BASE}/db/jobs/${encodeURIComponent(jobId)}/cancel${params}`, { method: 'POST' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Cancel failed with status ${res.status}`);
    }
    return res.json();
  }

  async function resetStuckJobs() {
    const res = await fetch(`${API_BASE}/db/jobs/reset-stuck`, { method: 'POST' });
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
    const res = await fetch(`${API_BASE}/db/ingest-default${query}`, { method: 'POST' });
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
    const res = await fetch(`${API_BASE}/db/upload-live-csv?dataset=${encodeURIComponent(ds)}&batch_size=${batchSize}`, {
      method: 'POST',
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

  async function monitoringRecords({ jobType = '', status = '', pipelineVersion = '', startDate = '', endDate = '', page = 1, perPage = 20 } = {}) {
    const params = new URLSearchParams({ page, per_page: perPage });
    if (jobType) params.append('job_type', jobType);
    if (status) params.append('status', status);
    if (pipelineVersion) params.append('pipeline_version', pipelineVersion);
    if (startDate) params.append('start_date', startDate);
    if (endDate) params.append('end_date', endDate);
    return _fetch(`/monitoring/records?${params}`);
  }

  async function monitoringRecord(recordId) {
    return _fetch(`/monitoring/records/${encodeURIComponent(recordId)}`);
  }

  async function monitoringCompare(recordIds) {
    const ids = Array.isArray(recordIds) ? recordIds.join(',') : recordIds;
    return _fetch(`/monitoring/comparison?record_ids=${encodeURIComponent(ids)}`);
  }

  async function monitoringStorage() {
    return _fetch('/monitoring/database/storage');
  }

  async function monitoringCleanup(days = 90, keepTypes = ['ingestion']) {
    return _fetch('/monitoring/cleanup', {
      method: 'POST',
      body: JSON.stringify({ days, keep_job_types: keepTypes }),
    });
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
    monitoringCompare,
    monitoringStorage,
    monitoringCleanup,
  };
})();


