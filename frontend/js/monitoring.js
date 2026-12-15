/**
 * monitoring.js — Centralised Performance Monitoring, Execution History & Resource Telemetry
 */
const Monitoring = (() => {
  let active = false;
  let v2cEnabled;
  let pending;
  let pollTimer = null;
  let currentPage = 1;
  let storageRequest = 0;
  let historyRequest = 0;
  let refreshRequest = 0;
  let resourceRequest = 0;
  let latencyRequest = 0;
  const perPage = 15;

  const dom = {};

  function cacheDom() {
    // Header & Controls
    dom.refreshBtn = document.getElementById('mon-refresh-btn');
    dom.autoPollToggle = document.getElementById('mon-auto-refresh-toggle');

    dom.sample = document.getElementById('mon-sampled');
    dom.resourceAnnouncement = document.getElementById('mon-resource-announcement');
    dom.storageTablesBody = document.getElementById('storage-tables-body');
    dom.liveMeta = document.getElementById('live-recs-meta');
    dom.liveStageTags = document.getElementById('live-stage-breakdown-tags');

    // History & Filter Elements
    dom.filterJobType = document.getElementById('filter-job-type');
    dom.filterStatus = document.getElementById('filter-status');
    dom.filterVersion = document.getElementById('filter-version');
    dom.filterDate = document.getElementById('filter-date');
    dom.filterResetBtn = document.getElementById('filter-reset-btn');

    dom.historyBody = document.getElementById('execution-history-body');
    dom.paginationInfo = document.getElementById('exec-pagination-info');
    dom.prevBtn = document.getElementById('exec-prev-btn');
    dom.nextBtn = document.getElementById('exec-next-btn');
    dom.cleanupBtn = document.getElementById('btn-cleanup-modal-trigger');

    // Modal
    dom.modal = document.getElementById('exec-details-modal');
    dom.modalCloseBtn = document.getElementById('modal-close-btn');
    dom.modalContent = document.getElementById('modal-content');
  }

  function bindEvents() {
    if (dom.refreshBtn) {
      dom.refreshBtn.addEventListener('click', () => {
        refreshAll();
      });
    }

    if (dom.autoPollToggle) {
      dom.autoPollToggle.addEventListener('change', (e) => {
        if (e.target.checked) {
          startPolling();
        } else {
          stopPolling();
        }
        PipelineActivity.feed();
      });
    }

    // Filter change listeners
    [dom.filterJobType, dom.filterStatus, dom.filterVersion, dom.filterDate].forEach(el => {
      if (el) {
        el.addEventListener('change', () => {
          currentPage = 1;
          loadHistory();
        });
      }
    });

    if (dom.filterResetBtn) {
      dom.filterResetBtn.addEventListener('click', () => {
        if (dom.filterJobType) dom.filterJobType.value = '';
        if (dom.filterStatus) dom.filterStatus.value = '';
        if (dom.filterVersion) dom.filterVersion.value = '';
        if (dom.filterDate) dom.filterDate.value = '';
        currentPage = 1;
        loadHistory();
      });
    }

    // Pagination
    if (dom.prevBtn) {
      dom.prevBtn.addEventListener('click', () => {
        if (currentPage > 1) {
          currentPage--;
          loadHistory();
        }
      });
    }

    if (dom.nextBtn) {
      dom.nextBtn.addEventListener('click', () => {
        currentPage++;
        loadHistory();
      });
    }

    // Modal close
    if (dom.modalCloseBtn && dom.modal) {
      dom.modalCloseBtn.addEventListener('click', () => {
        dom.modal.classList.add('hidden');
      });
      dom.modal.addEventListener('click', (e) => {
        if (e.target === dom.modal) dom.modal.classList.add('hidden');
      });
    }

    // Cleanup button
    if (dom.cleanupBtn) {
      dom.cleanupBtn.addEventListener('click', handleRetentionCleanup);
    }
  }

  // ─── Telemetry Polling ──────────────────────────────────────────────────────

  const el = id => document.getElementById(id);
  const number = n => Number(n).toLocaleString('en-IN');
  const value = (n, unit = '') => Number.isFinite(n) ? number(n) + unit : null;
  const clock = date => date.toLocaleTimeString([], {hour12: false});

  async function fetchResources() {
    const request = ++resourceRequest;
    try {
      const snap = await Api.monitoringResources();
      if (request !== resourceRequest) return;
      if (snap.error) throw new Error(snap.error);
      const mb = n => Number.isFinite(n) && value(Math.round(n), ' MB');
      fillMonitoringMetrics(el('mon-host-metrics'), [
        ['CPU', value(snap.cpu_percent, '%')], ['Memory', mb(snap.ram_mb)],
        ['Threads', value(snap.active_threads)], ['Host GPU', snap.gpu_available && value(snap.gpu_util_pct, '%')],
      ]);
      fillMonitoringMetrics(el('mon-process-metrics'), [
        ['Process ID', snap.pid], ['Virtual memory', mb(snap.ram_vms_mb)],
        ['CPU time · user', value(snap.cpu_time_user, ' s')], ['CPU time · system', value(snap.cpu_time_sys, ' s')],
        ['Disk reads', value(snap.disk_read_mb, ' MB')], ['Disk writes', value(snap.disk_write_mb, ' MB')],
        ['GPU memory used', snap.gpu_available && mb(snap.gpu_mem_used_mb)],
        ['GPU memory total', snap.gpu_available && mb(snap.gpu_mem_total_mb)],
      ]);
      el('mon-process').hidden = el('mon-process-metrics').hidden;
      if (el('mon-host-metrics').hidden && el('mon-process').hidden) throw new Error('No resource readings');
      const sampled = snap.timestamp_iso ? new Date(snap.timestamp_iso) : new Date();
      if (dom.sample.dataset.state === 'stale') dom.resourceAnnouncement.textContent = 'Resource sampling resumed.';
      dom.sample.dataset.state = 'current';
      dom.sample.textContent = 'Sampled ' + clock(sampled);
    } catch {
      if (request !== resourceRequest) return;
      if (dom.sample.dataset.state === 'current') dom.sample.dataset.lastSample = dom.sample.textContent;
      if (dom.sample.dataset.state !== 'stale') dom.resourceAnnouncement.textContent = 'Resource refresh failed.';
      dom.sample.dataset.state = 'stale';
      dom.sample.textContent = dom.sample.dataset.lastSample ? dom.sample.dataset.lastSample + ' · Refresh failed' : 'Resource sample unavailable';
    }
  }

  async function fetchStorage() {
    const request = ++storageRequest;
    try {
      const storage = await Api.monitoringStorage();
      if (request !== storageRequest) return;
      if (storage.error) throw new Error(storage.error);
      const coverage = (n, pct) => Number.isFinite(n) && number(n) + (Number.isFinite(pct) ? ' (' + pct + '%)' : '');
      const empty = storage.total_articles === 0 && !storage.embedded_articles && !storage.total_precomputed_recs;
      fillMonitoringMetrics(el('mon-storage-metrics'), [
        ['Database size', storage.database_size_pretty],
        ['Articles', !empty && value(storage.total_articles)],
        ['Embedded', !empty && coverage(storage.embedded_articles, storage.embedding_coverage_pct)],
        ['Saved recommendations', !empty && coverage(storage.total_precomputed_recs, storage.recommendation_coverage_pct)],
      ]);
      const tables = storage.tables || [];
      el('mon-coverage').textContent = empty ? 'No articles in the default Precompute and Live tables. V2-C is tracked separately.'
        : 'Article counts cover the default Precompute and Live tables only.';
      el('mon-coverage').hidden = ![storage.total_articles, storage.embedded_articles, storage.total_precomputed_recs].some(Number.isFinite);
      el('mon-tables').hidden = !tables.length;
      el('mon-tables-label').textContent = 'Table sizes (' + number(tables.length) + ')';
      dom.storageTablesBody.replaceChildren();
      for (const t of tables) {
        const tr = document.createElement('tr');
        for (const reading of [t.table_name, value(t.approx_rows), t.table_size, t.index_size, t.total_size]) {
          tr.insertCell().textContent = reading ?? '—';
        }
        dom.storageTablesBody.appendChild(tr);
      }
      el('mon-storage-time').textContent = el('mon-storage-metrics').hidden && !tables.length && !empty
        ? 'No storage data available' : 'Checked ' + clock(new Date()) + ' · Manual refresh';
    } catch {
      if (request !== storageRequest) return;
      el('mon-storage-time').textContent = 'Storage check failed. Refresh to retry.';
      el('mon-storage-metrics').hidden = el('mon-coverage').hidden = el('mon-tables').hidden = true;
      dom.storageTablesBody.replaceChildren();
    }
  }

  async function fetchLiveStats() {
    const request = ++latencyRequest;
    try {
      const stats = await Api.monitoringLiveStats();
      if (request !== latencyRequest) return;
      const p = stats.percentiles || {};
      fillMonitoringMetrics(el('mon-times'), stats.window_size ? [
        ['Median', value(p.p50_ms, ' ms')], ['P90', value(p.p90_ms, ' ms')],
        ['P95', value(p.p95_ms, ' ms')], ['P99', value(p.p99_ms, ' ms')], ['Average', value(p.avg_ms, ' ms')],
      ] : []);
      dom.liveMeta.textContent = stats.window_size
        ? number(stats.window_size) + ' recent Live queries' + (Number.isFinite(stats.total_requests) ? ' · ' + number(stats.total_requests) + ' total' : '')
        : 'No Live response times recorded on this server yet.';
      dom.liveStageTags.replaceChildren();
      if (stats.window_size && stats.stage_breakdown_avg_ms) {
        const labels = {
          prep_ms: 'Query Prep',
          bm25_ms: 'BM25 Retrieval',
          dense_ms: 'Dense Vector Scan',
          rerank_ms: 'Cross-Encoder Rerank',
          blend_ms: 'Hybrid Blend',
          boosts_ms: 'News Boosts',
          mmr_ms: 'MMR Diversity',
          calibration_ms: 'Platt Calibration',
          entity_ms: 'Entity Adjustment',
        };
        for (const [k, v] of Object.entries(stats.stage_breakdown_avg_ms)) {
          if (v > 0) {
            const chip = document.createElement('span');
            chip.className = 'status-badge';
            chip.textContent = `${labels[k] || k} · ${v} ms`;
            dom.liveStageTags.appendChild(chip);
          }
        }
        const entCounts = stats.entity_mode_counts || {};
        if (Object.keys(entCounts).length) {
          const chip = document.createElement('span');
          chip.className = 'status-badge';
          chip.textContent = `Entity modes · ${Object.entries(entCounts).map(([k, c]) => `${k}×${c}`).join(', ')}`;
          dom.liveStageTags.appendChild(chip);
        }
      }
      el('mon-latency-details').hidden = el('mon-times').hidden && !dom.liveStageTags.childElementCount;
    } catch {
      if (request !== latencyRequest) return;
      dom.liveMeta.textContent = 'Live response times unavailable. Refresh to retry.';
      el('mon-latency-details').hidden = true;
    }
  }

  // ─── Restrained SVG Execution Trend Chart ─────────────────────────────────

  function renderExecutionTrendChart(records) {
    const svg = document.getElementById('mon-exec-chart');
    const caption = document.getElementById('mon-chart-caption');
    if (!svg) return;
    const pts = (records || [])
      .slice(0, 20)
      .reverse()
      .map(r => r.duration_ms ?? (r.duration_s == null ? null : r.duration_s * 1000))
      .filter(Number.isFinite);

    el('mon-chart-wrap').hidden = pts.length < 2;
    if (pts.length < 2) {
      svg.replaceChildren();
      return;
    }

    const W = 640, H = 120, padX = 16, padY = 14;
    const longest = Math.max(...pts);
    const scale = Math.max(longest, 1);

    const coords = pts.map((val, idx) => {
      const x = padX + (idx / (pts.length - 1)) * (W - padX * 2);
      const y = H - padY - (val / scale) * (H - padY * 2);
      return { x: x.toFixed(1), y: y.toFixed(1), val };
    });

    const polyline = coords.map((c) => `${c.x},${c.y}`).join(' ');
    const dots = coords.map((c) => `<circle cx="${c.x}" cy="${c.y}" r="3" fill="#A52228"><title>${Math.round(c.val)} ms</title></circle>`).join('');
    svg.innerHTML = `
      <line x1="${padX}" y1="${H - padY}" x2="${W - padX}" y2="${H - padY}" stroke="#DFDED7" stroke-width="1" />
      <line x1="${padX}" y1="${padY}" x2="${W - padX}" y2="${padY}" stroke="#DFDED7" stroke-dasharray="3,3" stroke-width="1" />
      <polygon fill="#e3c3af" fill-opacity=".45" points="${padX},${H-padY} ${polyline} ${W-padX},${H-padY}" />
      <polyline fill="none" stroke="#A52228" stroke-width="2" points="${polyline}" />
      ${dots}
    `;
    if (caption) {
      caption.textContent = `Last ${pts.length} runs · range ${Math.round(Math.min(...pts))}–${Math.round(longest)} ms`;
    }
  }

  // ─── Execution History & Filters ───────────────────────────────────────────

  function durationLabel(r) {
    const ms = r.duration_ms ?? (Number.isFinite(r.duration_s) ? r.duration_s * 1000 : null);
    if (!Number.isFinite(ms)) return null;
    if (ms < 1000) return value(ms, ' ms');
    if (ms < 60000) return value(+(ms / 1000).toFixed(2), ' s');
    return Math.floor(ms / 60000) + 'm ' + Math.floor(ms % 60000 / 1000) + 's';
  }

  function articleCount(r) {
    if (r.articles_total > 0) {
      return Number.isFinite(r.articles_success) ? number(r.articles_success) + ' / ' + number(r.articles_total)
        : number(r.articles_total) + ' total';
    }
    return value(r.articles_success);
  }

  // Columns without a single recorded value add no information, especially for short jobs.
  function recordColumns(records, columns) {
    const visible = columns.filter(([, read]) => records.some(r => read(r) != null));
    return {
      headers: visible.map(([label]) => '<th scope="col">' + label + '</th>').join(''),
      cells: r => visible.map(([, read]) => '<td>' + escHtml(read(r) ?? '—') + '</td>').join(''),
    };
  }

  function historyState(summary, message, paging = false) {
    el('mon-history-summary').textContent = summary;
    el('mon-history-message').textContent = message;
    el('mon-history-message').hidden = !message;
    el('mon-history-list').hidden = !!message;
    el('mon-paging').hidden = !paging;
    if (message) {
      dom.historyBody.replaceChildren();
      renderExecutionTrendChart([]);
    }
  }

  async function loadHistory() {
    if (!dom.historyBody) return;
    const request = ++historyRequest;
    try {
      const filters = {
        page: currentPage,
        perPage: perPage,
        jobType: dom.filterJobType ? dom.filterJobType.value : '',
        status: dom.filterStatus ? dom.filterStatus.value : '',
        pipelineVersion: dom.filterVersion ? dom.filterVersion.value.trim() : '',
        startDate: dom.filterDate ? dom.filterDate.value : '',
      };

      const res = await Api.monitoringRecords(filters);
      if (request !== historyRequest) return;
      const records = res.records || [];
      const total = res.total || 0;
      const pages = res.pages || 1;

      const filtered = !!(filters.jobType || filters.status || filters.pipelineVersion || filters.startDate);
      if (currentPage > pages) {
        currentPage = pages;
        return loadHistory();
      }
      if (!records.length) {
        historyState(filtered ? 'No matches' : 'No recorded runs', filtered
          ? 'No runs match these filters. Reset to see all runs.'
          : 'This database has no execution records yet. Current jobs appear in Pipeline activity.');
        return;
      }
      historyState(number(total) + (filtered ? ' matching' : '') + (total === 1 ? ' run' : ' runs'), '', pages > 1);
      const start = (currentPage - 1) * perPage + 1;
      dom.paginationInfo.textContent = number(start) + '–' + number(start + records.length - 1) + ' of ' + number(total) + ' runs';
      dom.prevBtn.disabled = currentPage <= 1;
      dom.nextBtn.disabled = currentPage >= pages;

      renderExecutionTrendChart(records);
      const columns = recordColumns(records, [
        ['Version', r => r.pipeline_version || null], ['Articles', articleCount], ['Duration', durationLabel],
        ['Throughput', r => value(r.throughput_rps, ' rps')],
      ]);
      el('mon-columns').innerHTML = '<th>Operation</th><th>Status</th>' + columns.headers + '<th>Details</th>';
      dom.historyBody.replaceChildren();
      for (const r of records) {
        const tr = document.createElement('tr');
        const details = [r.dataset_id || 'default', r.started_at && new Date(r.started_at).toLocaleString()];
        tr.innerHTML = '<td><strong>' + escHtml(titleCase(r.job_type)) + '</strong><small class="desk-record-id">' +
          escHtml(details.filter(Boolean).join(' · ')) + '</small></td>' +
          '<td><span class="status-badge" data-state="' + escHtml(r.status || 'unknown') + '">' +
          escHtml(r.status || 'unknown') + '</span></td>' + columns.cells(r) +
          '<td><button type="button" class="btn btn-sm btn-inspect-record" data-id="' + escHtml(r.id) + '">Inspect</button></td>';
        dom.historyBody.appendChild(tr);
      }

      dom.historyBody.querySelectorAll('.btn-inspect-record').forEach(btn => {
        btn.addEventListener('click', () => {
          openDetailsModal(btn.dataset.id);
        });
      });

    } catch (e) {
      if (request !== historyRequest) return;
      historyState('History unavailable', 'Could not load the execution records. Refresh to retry.');
    }
  }

  // ─── Execution Details Modal ────────────────────────────────────────────────

  async function openDetailsModal(recordId) {
    if (!dom.modal || !dom.modalContent) return;
    dom.modalContent.innerHTML = '<div style="text-align:center;padding:30px;color:var(--text-secondary);">Loading execution telemetry...</div>';
    dom.modal.classList.remove('hidden');

    try {
      const data = await Api.monitoringRecord(recordId);
      const r = data.record;
      const timings = Object.entries(r.stage_timings || {}).filter(([, ms]) => Number.isFinite(ms));
      const stages = data.stages?.length ? data.stages : timings.map(([stage_name, duration_ms]) => ({stage_name, duration_ms}));
      const total = r.duration_ms || timings.reduce((sum, [, ms]) => sum + ms, 0);
      const palette = ['#20211F', '#A52228', '#41654D', '#62655F', '#946B24', '#3B5B6D', '#7A7D76'];
      const heading = [r.dataset_id, titleCase(r.status), r.started_at && 'Started ' + new Date(r.started_at).toLocaleString(),
        r.completed_at && 'Completed ' + new Date(r.completed_at).toLocaleString()].filter(Boolean).join(' · ');
      dom.modalContent.innerHTML = '<h2>' + escHtml(titleCase(r.job_type)) + '</h2><p class="mon-hint">' +
        escHtml(heading) + '</p><small class="desk-record-id">Run ' + escHtml(r.id) + '</small>' +
        (r.error_message ? '<p class="mon-alert">' + escHtml(r.error_message) + '</p>' : '');
      const metrics = document.createElement('dl');
      metrics.className = 'mon-metrics';
      fillMonitoringMetrics(metrics, [
        ['Duration', durationLabel(r)], ['Articles', articleCount(r)], ['Throughput', value(r.throughput_rps, ' rps')],
        ['Peak RAM', value(r.ram_peak_mb, ' MB')], ['Peak CPU', value(r.cpu_peak_pct, '%')],
      ]);
      dom.modalContent.appendChild(metrics);
      if (timings.length && total > 0) {
        const bar = document.createElement('div');
        bar.className = 'waterfall-bar-wrap';
        timings.forEach(([name, ms], i) => {
          const segment = document.createElement('div');
          segment.className = 'waterfall-seg';
          segment.style.width = Math.max(ms / total * 100, 2) + '%';
          segment.style.background = palette[i % palette.length];
          segment.textContent = name + ' (' + value(ms, ' ms') + ')';
          segment.title = segment.textContent + ' · ' + Math.round(ms / total * 100) + '%';
          bar.appendChild(segment);
        });
        dom.modalContent.appendChild(bar);
      }
      if (stages.length) {
        const columns = recordColumns(stages, [
          ['Stage', s => s.stage_name], ['Duration', durationLabel], ['Articles', s => value(s.articles_processed)],
          ['CPU', s => value(s.cpu_pct, '%')], ['RAM', s => value(s.ram_mb, ' MB')],
        ]);
        if (columns.headers) {
          const wrap = document.createElement('div');
          wrap.className = 'rec-table-wrap';
          wrap.innerHTML = '<table class="monitoring-table"><thead><tr>' + columns.headers + '</tr></thead><tbody>' +
            stages.map(s => '<tr>' + columns.cells(s) + '</tr>').join('') + '</tbody></table>';
          dom.modalContent.appendChild(wrap);
        }
      }
    } catch {
      dom.modalContent.textContent = 'Run details unavailable. Close this window and try again.';
    }
  }

  // ─── Retention Cleanup ──────────────────────────────────────────────────────

  async function handleRetentionCleanup() {
    if (!confirm('Run retention cleanup to prune benchmark execution records older than 90 days? (All ingestion upload history will be permanently preserved).')) {
      return;
    }
    try {
      const res = await Api.monitoringCleanup(90, ['ingestion']);
      if (window.Ui && typeof window.Ui.toast === 'function') {
        window.Ui.toast(`Cleaned up ${res.deleted_records} old execution records.`);
      } else {
        alert(`Cleaned up ${res.deleted_records} old execution records.`);
      }
      loadHistory();
    } catch (e) {
      alert(`Cleanup failed: ${e.message}`);
    }
  }

  // ─── Lifecycle & Auto-Refresh ───────────────────────────────────────────────

  function refreshActivity() {
    if (!pending) {
      const task = Promise.allSettled([PipelineActivity.refresh(v2cEnabled), fetchResources(), fetchLiveStats()]);
      pending = task;
      task.finally(() => { if (pending === task) pending = null; });
    }
    return pending;
  }

  async function refreshAll() {
    if (!active || document.hidden) return;
    const request = ++refreshRequest;
    dom.refreshBtn.disabled = true;
    dom.refreshBtn.setAttribute('aria-busy', 'true');
    try {
      await Promise.all([refreshActivity(), fetchStorage(), loadHistory()]);
    } finally {
      if (request === refreshRequest) {
        dom.refreshBtn.disabled = false;
        dom.refreshBtn.removeAttribute('aria-busy');
      }
    }
  }

  function startPolling() {
    if (!active || document.hidden || pollTimer || !dom.autoPollToggle.checked) return;
    refreshActivity();
    let tick = 0;
    pollTimer = setInterval(() => {
      if (document.hidden || !active) return;
      refreshActivity();
      if (++tick % 3 === 0) loadHistory();
    }, 5000);
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function activate() {
    active = true;
    refreshAll();
    startPolling();
  }

  function deactivate() {
    active = false;
    stopPolling();
    PipelineActivity.reset();
    pending = null;
  }

  async function init() {
    document.querySelectorAll('.mon-notes [data-wb-section]').forEach(button => {
      button.addEventListener('click', async () => {
        await window.setAppRole(button.dataset.wbSection);
        if (button.dataset.wbSection === 'admin') {
          const locked = document.getElementById('admin-dashboard').classList.contains('hidden');
          document.getElementById(locked ? 'admin-login' : 'gpu-desk').scrollIntoView({block: 'start'});
        }
      });
    });
    document.addEventListener('visibilitychange', () => {
      if (!active) return;
      if (document.hidden) stopPolling();
      else if (dom.autoPollToggle.checked) {
        startPolling();
        loadHistory();
      }
      PipelineActivity.feed();
    });
    document.getElementById('mon-store')?.addEventListener('change', () => {
      currentPage = 1;
      refreshAll();
    });
    Api.databaseConfig().then(data => {
      v2cEnabled = data.v2c;
      document.getElementById('mon-store-field').hidden = !data.split;
    }).catch(() => {});
    cacheDom();
    bindEvents();
  }

  return {
    init,
    activate,
    deactivate,
    refreshAll,
  };
})();

window.Monitoring = Monitoring;
