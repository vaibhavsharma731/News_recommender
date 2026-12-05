/**
 * monitoring.js — Centralised Performance Monitoring, Execution History & Resource Telemetry
 */
const Monitoring = (() => {
  let isPolling = false;
  let pollTimer = null;
  let currentPage = 1;
  const perPage = 15;
  const selectedRecordIds = new Set();

  const dom = {};

  function cacheDom() {
    // Header & Controls
    dom.refreshBtn = document.getElementById('mon-refresh-btn');
    dom.autoPollToggle = document.getElementById('mon-auto-refresh-toggle');

    // Telemetry Elements
    dom.servicesGrid = document.getElementById('mon-services-grid');
    dom.resourceSourceNote = document.getElementById('mon-resource-source-note');
    dom.cpuVal = document.getElementById('tele-cpu-val');
    dom.cpuBar = document.getElementById('tele-cpu-bar');
    dom.cpuUser = document.getElementById('tele-cpu-user');
    dom.cpuSys = document.getElementById('tele-cpu-sys');

    dom.ramVal = document.getElementById('tele-ram-val');
    dom.ramBar = document.getElementById('tele-ram-bar');
    dom.ramVms = document.getElementById('tele-ram-vms');
    dom.ramLimit = document.getElementById('tele-ram-limit');
    dom.pid = document.getElementById('tele-pid');

    dom.gpuVal = document.getElementById('tele-gpu-val');
    dom.gpuUnit = document.getElementById('tele-gpu-unit');
    dom.gpuBar = document.getElementById('tele-gpu-bar');
    dom.gpuBadge = document.getElementById('tele-gpu-badge');
    dom.gpuSub1 = document.getElementById('tele-gpu-sub1');
    dom.gpuSub2 = document.getElementById('tele-gpu-sub2');

    dom.diskRead = document.getElementById('tele-disk-read');
    dom.diskWrite = document.getElementById('tele-disk-write');
    dom.threads = document.getElementById('tele-threads');

    // Storage Elements
    dom.storageDatasetSelect = document.getElementById('mon-storage-dataset-select');
    dom.storageScopeLabel = document.getElementById('mon-storage-scope-label');
    dom.storageDbSize = document.getElementById('storage-db-size');
    dom.storageArticles = document.getElementById('storage-articles-count');
    dom.storageEmb = document.getElementById('storage-emb-count');
    dom.storageRecs = document.getElementById('storage-recs-count');
    dom.storageTablesBody = document.getElementById('storage-tables-body');

    // Live Latency Elements
    dom.endpointCards = document.getElementById('mon-endpoint-cards');
    dom.liveP50 = document.getElementById('live-p50');
    dom.liveP90 = document.getElementById('live-p90');
    dom.liveP95 = document.getElementById('live-p95');
    dom.liveP99 = document.getElementById('live-p99');
    dom.liveAvg = document.getElementById('live-avg');
    dom.liveMeta = document.getElementById('live-recs-meta');
    dom.liveStageTags = document.getElementById('live-stage-breakdown-tags');

    // History & Filter Elements
    dom.filterJobType = document.getElementById('filter-job-type');
    dom.filterStatus = document.getElementById('filter-status');
    dom.filterVersion = document.getElementById('filter-version');
    dom.filterDate = document.getElementById('filter-date');
    dom.filterResetBtn = document.getElementById('filter-reset-btn');

    dom.historyBody = document.getElementById('execution-history-body');
    dom.selectAllExecs = document.getElementById('select-all-execs');
    dom.paginationInfo = document.getElementById('exec-pagination-info');
    dom.prevBtn = document.getElementById('exec-prev-btn');
    dom.nextBtn = document.getElementById('exec-next-btn');
    dom.compareBtn = document.getElementById('btn-compare-selected');
    dom.cleanupBtn = document.getElementById('btn-cleanup-modal-trigger');

    // Comparison View
    dom.comparisonCard = document.getElementById('comparison-card');
    dom.comparisonGrid = document.getElementById('comparison-grid');
    dom.closeComparisonBtn = document.getElementById('btn-close-comparison');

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

    // Compare button
    if (dom.compareBtn) {
      dom.compareBtn.addEventListener('click', () => {
        if (selectedRecordIds.size >= 2) {
          runComparison(Array.from(selectedRecordIds));
        }
      });
    }

    if (dom.closeComparisonBtn) {
      dom.closeComparisonBtn.addEventListener('click', () => {
        if (dom.comparisonCard) dom.comparisonCard.classList.add('hidden');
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

  function bindStorageSelect() {
    if (!dom.storageDatasetSelect) return;
    dom.storageDatasetSelect.addEventListener('change', () => fetchStorage());
  }

  async function populateStorageDatasets() {
    if (!dom.storageDatasetSelect) return;
    try {
      const res = await Api.listDatasets();
      const list = res.datasets || [];
      const current = dom.storageDatasetSelect.value || State.get().activeDataset || State.get().activePrecompDataset || State.get().activeLiveDataset || '';
      const opts = [new Option('Active archive', '')];
      list.forEach(d => opts.push(new Option(`${d.name} (${d.pipeline_type})`, d.id)));
      dom.storageDatasetSelect.replaceChildren(...opts);
      if (current && list.some(d => d.id === current)) {
        dom.storageDatasetSelect.value = current;
      }
    } catch (_) {}
  }

  async function fetchHealth() {
    if (!dom.servicesGrid) return;
    try {
      const health = await Api.monitoringHealth();
      const svcs = health.services || {};
      const order = [
        ['backend', 'Backend API'],
        ['postgresql', 'PostgreSQL + pgvector'],
        ['worker', 'Remote Worker'],
        ['embedding_model', 'Embedding Model'],
        ['cross_encoder', 'Cross-Encoder Reranker'],
      ];
      dom.servicesGrid.innerHTML = order.map(([key, label]) => {
        const item = svcs[key] || {};
        const st = String(item.status || item.state || 'unknown');
        const healthy = st === 'healthy' || st === 'ready';
        const badgeCls = healthy ? 'ready' : (['disabled', 'not_configured', 'unloaded', 'off', 'standby'].includes(st) ? 'info' : 'error');
        const detail = item.error
          || (item.database ? `${item.database}${item.pgvector_ready ? ' · pgvector ready' : ''}` : '')
          || (item.device ? `${item.backend || 'active'} · ${item.device}` : '')
          || st;
        return `<div class="health-service-card">
          <div class="health-service-top">
            <strong>${escHtml(label)}</strong>
            <span class="stat-badge ${badgeCls}">${escHtml(st)}</span>
          </div>
          <div class="health-service-detail">${escHtml(detail)}</div>
        </div>`;
      }).join('');
    } catch (_) {}
  }

  async function fetchResources() {
    try {
      const snap = await Api.monitoringResources();
      if (dom.resourceSourceNote) {
        const src = snap.measurement_source === 'backend_process' ? 'Backend process' : 'System';
        dom.resourceSourceNote.textContent = `${src} · Env: ${snap.environment || 'unknown'} · PID ${snap.pid || '—'}`;
      }
      // CPU
      const hasCpu = snap.cpu_percent !== null && snap.cpu_percent !== undefined;
      const cpu = hasCpu ? Number(snap.cpu_percent) : null;
      if (dom.cpuVal) dom.cpuVal.textContent = cpu !== null ? cpu.toFixed(1) : '—';
      if (dom.cpuBar) dom.cpuBar.style.width = cpu !== null ? `${Math.min(cpu, 100)}%` : '0%';
      if (dom.cpuUser) dom.cpuUser.textContent = snap.cpu_time_user !== null ? `${snap.cpu_time_user}s` : '—';
      if (dom.cpuSys) dom.cpuSys.textContent = snap.cpu_time_sys !== null ? `${snap.cpu_time_sys}s` : '—';

      // RAM
      if (dom.ramVal) dom.ramVal.textContent = snap.ram_mb !== null ? Math.round(snap.ram_mb) : '—';
      if (dom.ramVms) dom.ramVms.textContent = snap.ram_vms_mb !== null ? `${Math.round(snap.ram_vms_mb)} MB` : '—';
      if (dom.ramLimit) {
        const capMb = snap.container_mem_limit_mb || snap.host_ram_total_mb;
        dom.ramLimit.innerHTML = capMb
          ? `Cap: <strong>${Math.round(capMb).toLocaleString()} MB</strong>`
          : `VMS: <strong id="tele-ram-vms">${snap.ram_vms_mb !== null ? `${Math.round(snap.ram_vms_mb)} MB` : '—'}</strong>`;
      }
      if (dom.pid) dom.pid.textContent = snap.pid || '—';
      if (dom.ramBar && snap.ram_mb) {
        const capMb = snap.container_mem_limit_mb || snap.host_ram_total_mb || 16384;
        const pct = Math.min((snap.ram_mb / capMb) * 100, 100);
        dom.ramBar.style.width = `${Math.max(pct, 3)}%`;
      }

      // GPU (Distinguish unavailable metrics from genuine zero)
      if (snap.gpu_available) {
        if (dom.gpuBadge) {
          dom.gpuBadge.textContent = 'ONLINE (CUDA)';
          dom.gpuBadge.className = 'stat-badge ready';
        }
        if (dom.gpuVal) dom.gpuVal.textContent = snap.gpu_util_pct !== null ? snap.gpu_util_pct.toFixed(0) : '0';
        if (dom.gpuUnit) dom.gpuUnit.textContent = '% Util';
        if (dom.gpuBar) dom.gpuBar.style.width = `${Math.min(snap.gpu_util_pct || 0, 100)}%`;
        if (dom.gpuSub1) {
          const used = snap.gpu_mem_used_mb !== null ? `${Math.round(snap.gpu_mem_used_mb)} MB` : '0 MB';
          const total = snap.gpu_mem_total_mb !== null ? `${Math.round(snap.gpu_mem_total_mb)} MB` : '—';
          dom.gpuSub1.textContent = `Memory: ${used} / ${total}`;
        }
      } else {
        if (dom.gpuBadge) {
          dom.gpuBadge.textContent = 'CPU Host';
          dom.gpuBadge.className = 'stat-badge info';
        }
        if (dom.gpuVal) dom.gpuVal.textContent = 'N/A';
        if (dom.gpuUnit) dom.gpuUnit.textContent = '';
        if (dom.gpuBar) dom.gpuBar.style.width = '0%';
        if (dom.gpuSub1) dom.gpuSub1.textContent = `No CUDA GPU (${snap.cpu_count || 1} vCPU cores)`;
        if (dom.gpuSub2) dom.gpuSub2.textContent = 'Remote GPU optional';
      }

      // Disk & Threads
      if (dom.diskRead) dom.diskRead.textContent = snap.disk_read_mb !== null ? `${snap.disk_read_mb.toFixed(1)} MB` : '—';
      if (dom.diskWrite) dom.diskWrite.textContent = snap.disk_write_mb !== null ? `${snap.disk_write_mb.toFixed(1)} MB` : '—';
      if (dom.threads) dom.threads.textContent = snap.active_threads || 1;

    } catch (e) {
      console.warn('Telemetry fetch error:', e);
    }
  }

  // ─── Database Storage Analytics ─────────────────────────────────────────────

  async function fetchStorage() {
    try {
      const ds = (dom.storageDatasetSelect && dom.storageDatasetSelect.value)
        || State.get().activeDataset
        || State.get().activePrecompDataset
        || State.get().activeLiveDataset
        || '';
      const storage = await Api.monitoringStorage(ds);
      if (storage.error) return;

      if (dom.storageScopeLabel && storage.scope_schema) {
        dom.storageScopeLabel.textContent = `schema: ${storage.scope_schema}`;
      }
      if (dom.storageDbSize) dom.storageDbSize.textContent = storage.database_size_pretty || '—';
      if (dom.storageArticles) dom.storageArticles.textContent = (storage.total_articles || 0).toLocaleString();
      if (dom.storageEmb) {
        dom.storageEmb.textContent = `${(storage.embedded_articles || 0).toLocaleString()} (${storage.embedding_coverage_pct || 0}%)`;
      }
      if (dom.storageRecs) {
        dom.storageRecs.textContent = storage.total_precomputed_recs != null
          ? `${(storage.total_precomputed_recs || 0).toLocaleString()} (${storage.recommendation_coverage_pct || 0}%)`
          : 'Live schema';
      }

      if (dom.storageTablesBody && Array.isArray(storage.tables)) {
        dom.storageTablesBody.innerHTML = '';
        if (!storage.tables.length) {
          dom.storageTablesBody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--ink-muted);padding:12px;">No tables found in scope.</td></tr>';
          return;
        }
        storage.tables.forEach(t => {
          const tr = document.createElement('tr');
          const rowDisplay = t.exact_rows !== undefined && t.exact_rows !== null
            ? Number(t.exact_rows).toLocaleString()
            : Number(t.approx_rows || 0).toLocaleString();
          tr.innerHTML = `
            <td><strong style="color:var(--ink-primary);">${escHtml(t.table_name)}</strong></td>
            <td style="font-family:var(--font-mono);">${escHtml(rowDisplay)}</td>
            <td style="font-family:var(--font-mono);">${escHtml(t.table_size)}</td>
            <td style="font-family:var(--font-mono);">${escHtml(t.index_size)}</td>
            <td style="font-family:var(--font-mono);color:var(--accent-primary);font-weight:700;">${escHtml(t.total_size)}</td>
          `;
          dom.storageTablesBody.appendChild(tr);
        });
      }
    } catch (e) {
      console.warn('Storage fetch warning:', e);
    }
  }

  // ─── Live Recommendation Latency ───────────────────────────────────────────

  async function fetchLiveStats() {
    try {
      const stats = await Api.monitoringLiveStats();
      const p = stats.percentiles || {};
      if (dom.liveP50) dom.liveP50.textContent = p.p50_ms !== undefined ? `${p.p50_ms} ms` : '—';
      if (dom.liveP90) dom.liveP90.textContent = p.p90_ms !== undefined ? `${p.p90_ms} ms` : '—';
      if (dom.liveP95) dom.liveP95.textContent = p.p95_ms !== undefined ? `${p.p95_ms} ms` : '—';
      if (dom.liveP99) dom.liveP99.textContent = p.p99_ms !== undefined ? `${p.p99_ms} ms` : '—';
      if (dom.liveAvg) dom.liveAvg.textContent = p.avg_ms !== undefined ? `${p.avg_ms} ms` : '—';
      if (dom.liveMeta) {
        dom.liveMeta.textContent = `Window: ${stats.window_size || 0} queries (${stats.total_requests || 0} total)`;
      }

      if (dom.endpointCards) {
        const byEp = stats.by_endpoint || {};
        const defs = [
          ['precomputed_serve', 'Precomputed Serve', 'Direct indexed PostgreSQL top-10 read'],
          ['live_recommend', 'Live Article Recommend', 'Zero-model pgvector HNSW + GIN + story signals'],
          ['semantic_search', 'Keyword Semantic Search', 'Hybrid query retrieval + optional rerank'],
        ];
        dom.endpointCards.innerHTML = defs.map(([key, title, desc]) => {
          const b = byEp[key] || { total_requests: 0, window_size: 0, percentiles: {} };
          const bp = b.percentiles || {};
          const hasData = (b.window_size || 0) > 0;
          return `<div class="perf-endpoint-card">
            <div class="perf-endpoint-head">
              <strong>${escHtml(title)}</strong>
              <span class="mon-ep-count">${b.total_requests || 0} queries</span>
            </div>
            <div class="perf-endpoint-sub">${escHtml(desc)}</div>
            <div class="perf-endpoint-metrics">
              <div><span>p50</span><strong>${hasData ? `${bp.p50_ms} ms` : '—'}</strong></div>
              <div><span>p95</span><strong>${hasData ? `${bp.p95_ms} ms` : '—'}</strong></div>
              <div><span>Mean</span><strong>${hasData ? `${bp.avg_ms} ms` : '—'}</strong></div>
            </div>
          </div>`;
        }).join('');
      }

      if (dom.liveStageTags && stats.stage_breakdown_avg_ms) {
        dom.liveStageTags.innerHTML = '';
        const labels = {
          prep_ms: 'Query Prep',
          bm25_ms: 'BM25 Retrieval',
          dense_ms: 'Dense Vector Scan',
          rerank_ms: 'Cross-Encoder Rerank',
          blend_ms: 'Hybrid Blend',
          boosts_ms: 'News Boosts',
          mmr_ms: 'MMR Diversity',
          calibration_ms: 'Platt Calibration',
        };
        for (const [k, v] of Object.entries(stats.stage_breakdown_avg_ms)) {
          if (v > 0) {
            const chip = document.createElement('span');
            chip.className = 'status-badge';
            chip.innerHTML = `${escHtml(labels[k] || k)}: <strong style="color:var(--ink-primary);margin-left:4px;">${v} ms</strong>`;
            dom.liveStageTags.appendChild(chip);
          }
        }
      }
    } catch (e) {
      console.warn('Live stats fetch warning:', e);
    }
  }

  // ─── Restrained SVG Execution Trend Chart ─────────────────────────────────

  function renderExecutionTrendChart(records) {
    const wrap = document.getElementById('mon-chart-wrap');
    const svg = document.getElementById('mon-exec-chart');
    const caption = document.getElementById('mon-chart-caption');
    if (!svg) return;
    if (wrap) wrap.classList.remove('hidden');
    const pts = (records || [])
      .slice(0, 20)
      .reverse()
      .map((r) => ({
        val: r.duration_s != null ? Number(r.duration_s) * 1000 : (r.duration_ms != null ? Number(r.duration_ms) : null),
        rps: r.throughput_rps != null ? Number(r.throughput_rps) : null,
      }))
      .filter((p) => Number.isFinite(p.val));

    if (pts.length < 2) {
      svg.innerHTML = '<text x="320" y="64" text-anchor="middle" fill="#536670" font-size="12" font-family="Lato, sans-serif">At least two recorded execution runs are needed to plot a duration trend.</text>';
      if (caption) caption.textContent = `${pts.length} recorded run${pts.length === 1 ? '' : 's'} with duration`;
      return;
    }

    const W = 640, H = 120, padX = 16, padY = 14;
    const maxV = Math.max(...pts.map((p) => p.val), 1);
    const minV = Math.min(...pts.map((p) => p.val), 0);
    const span = Math.max(maxV - minV, 1);

    const coords = pts.map((p, idx) => {
      const x = padX + (idx / (pts.length - 1)) * (W - padX * 2);
      const y = H - padY - ((p.val - minV) / span) * (H - padY * 2);
      return { x: x.toFixed(1), y: y.toFixed(1), val: p.val };
    });

    const polyline = coords.map((c) => `${c.x},${c.y}`).join(' ');
    const dots = coords.map((c) => `<circle cx="${c.x}" cy="${c.y}" r="3.2" fill="#5279A5"><title>${Math.round(c.val)} ms</title></circle>`).join('');
    svg.innerHTML = `
      <line x1="${padX}" y1="${H - padY}" x2="${W - padX}" y2="${H - padY}" stroke="#DDE5E4" stroke-width="1" />
      <line x1="${padX}" y1="${padY}" x2="${W - padX}" y2="${padY}" stroke="#DDE5E4" stroke-dasharray="3,3" stroke-width="1" />
      <polyline fill="none" stroke="#5279A5" stroke-width="2" points="${polyline}" />
      ${dots}
    `;
    if (caption) {
      caption.textContent = `Last ${pts.length} runs · range ${Math.round(minV)}–${Math.round(maxV)} ms`;
    }
  }

  // ─── Execution History & Filters ───────────────────────────────────────────

  async function loadHistory() {
    if (!dom.historyBody) return;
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
      const records = res.records || [];
      const total = res.total || 0;
      const pages = res.pages || 1;

      // Update pagination controls
      if (dom.paginationInfo) {
        const start = total === 0 ? 0 : (currentPage - 1) * perPage + 1;
        const end = Math.min(currentPage * perPage, total);
        dom.paginationInfo.textContent = `Showing ${start}–${end} of ${total} runs (Page ${currentPage} of ${pages})`;
      }
      if (dom.prevBtn) dom.prevBtn.disabled = currentPage <= 1;
      if (dom.nextBtn) dom.nextBtn.disabled = currentPage >= pages;

      if (records.length === 0) {
        renderExecutionTrendChart([]);
        dom.historyBody.innerHTML = '<tr><td colspan="8" style="text-align:center;padding:20px;color:var(--ink-muted);">No execution records found matching filters.</td></tr>';
        return;
      }

      renderExecutionTrendChart(records);
      dom.historyBody.innerHTML = '';
      records.forEach(r => {
        const tr = document.createElement('tr');
        const isChecked = selectedRecordIds.has(r.id);
        const st = String(r.status || 'unknown');
        const statusClass = st === 'completed' ? 'status-completed' : ((st === 'failed' || st === 'interrupted') ? 'status-failed' : 'status-running');

        const durationStr = r.duration_s !== null && r.duration_s !== undefined ? `${Number(r.duration_s).toFixed(2)}s` : (r.duration_ms ? `${Math.round(r.duration_ms)}ms` : '—');
        const throughputStr = r.throughput_rps ? `${r.throughput_rps} rps` : '';
        const verStr = r.pipeline_version ? r.pipeline_version.substring(0, 8) : '';
        const startedStr = r.started_at ? new Date(r.started_at).toLocaleString() : '—';

        tr.innerHTML = `
          <td><input type="checkbox" class="record-select-checkbox" data-id="${escHtml(r.id)}" ${isChecked ? 'checked' : ''} /></td>
          <td>
            <div style="font-weight:600;color:var(--ink-primary);">${escHtml(r.job_type || 'job')}</div>
            <div style="font-family:var(--font-mono);font-size:0.72rem;color:var(--ink-muted);">${escHtml(r.id)}${verStr ? ` · ${escHtml(verStr)}` : ''}</div>
          </td>
          <td>
            <div>${escHtml(r.dataset_id || '—')}</div>
            <div style="font-size:0.72rem;color:var(--ink-muted);">${escHtml(r.environment || '—')}${r.pipeline_type ? ` · ${escHtml(r.pipeline_type)}` : ''}</div>
          </td>
          <td><span class="status-badge ${statusClass}">${escHtml(st)}</span></td>
          <td style="font-family:var(--font-mono);">${r.articles_success || 0}/${r.articles_total || 0}${throughputStr ? ` <span style="color:var(--ink-muted);">(${escHtml(throughputStr)})</span>` : ''}</td>
          <td style="font-family:var(--font-mono);">${escHtml(durationStr)}</td>
          <td style="font-size:0.76rem;color:var(--ink-secondary);">${escHtml(startedStr)}</td>
          <td>
            <button type="button" class="btn btn-sm btn-inspect-record" data-id="${escHtml(r.id)}">
              Report
            </button>
          </td>
        `;
        dom.historyBody.appendChild(tr);
      });

      // Bind row events
      dom.historyBody.querySelectorAll('.record-select-checkbox').forEach(cb => {
        cb.addEventListener('change', (e) => {
          const id = e.target.dataset.id;
          if (e.target.checked) selectedRecordIds.add(id);
          else selectedRecordIds.delete(id);
          updateCompareButtonState();
        });
      });

      dom.historyBody.querySelectorAll('.btn-inspect-record').forEach(btn => {
        btn.addEventListener('click', () => {
          openDetailsModal(btn.dataset.id);
        });
      });

    } catch (e) {
      console.warn('Execution history load warning:', e);
    }
  }

  function updateCompareButtonState() {
    const count = selectedRecordIds.size;
    if (dom.compareBtn) {
      dom.compareBtn.disabled = count < 2;
      dom.compareBtn.textContent = `Compare selected (${count})`;
    }
  }

  // ─── Full Execution Report Modal ────────────────────────────────────────────

  async function openDetailsModal(recordId) {
    if (!dom.modal || !dom.modalContent) return;
    dom.modalContent.innerHTML = '<div style="text-align:center;padding:30px;color:var(--ink-secondary);">Loading execution report…</div>';
    dom.modal.classList.remove('hidden');

    try {
      const data = await Api.monitoringRecord(recordId);
      const r = data.record || {};
      const stages = data.stages || [];
      const events = data.events || [];
      const samples = data.resource_samples || [];
      const telemetryAvailable = data.stage_telemetry_available !== false && (stages.length > 0 || (r.stage_timings && Object.keys(r.stage_timings).length > 0));

      const bottleneckStage = stages.reduce((best, s) => {
        const d = Number(s.duration_ms || 0);
        if (d > (best?.dur || 0)) return { name: s.stage_name, dur: d };
        return best;
      }, null);

      let waterfallHtml = '';
      if (!telemetryAvailable) {
        waterfallHtml = `<div class="note-banner warn" style="margin:12px 0;">
          ${escHtml(data.telemetry_note || 'Detailed stage measurements were not recorded for this run.')}
        </div>`;
      } else if (stages.length > 0) {
        const maxStageDur = Math.max(...stages.map(s => Number(s.duration_ms || 0)), 1);
        waterfallHtml = `
          <div style="font-size:0.75rem;font-weight:700;color:var(--ink-secondary);text-transform:uppercase;margin:16px 0 8px;">
            Stage Timeline Waterfall ${bottleneckStage ? `· Bottleneck: ${escHtml(bottleneckStage.name)} (${Math.round(bottleneckStage.dur)} ms)` : ''}
          </div>
          <div style="margin-bottom:14px;">
            ${stages.map(s => {
              const dur = Number(s.duration_ms || 0);
              const pct = dur > 0 ? Math.max((dur / maxStageDur) * 100, 3) : 0;
              const isBottleneck = bottleneckStage && bottleneckStage.name === s.stage_name && dur > 0;
              return `<div class="wf-row">
                <div class="wf-label">${escHtml(s.stage_name)}${isBottleneck ? ' <span class="stat-badge warn">Slowest</span>' : ''}</div>
                <div class="wf-bar-wrap"><div class="wf-bar ${isBottleneck ? 'is-bottleneck' : ''}" style="width:${pct}%;"></div></div>
                <div class="wf-time">${s.duration_ms != null ? `${Math.round(dur)} ms` : escHtml(s.status || '—')}</div>
              </div>`;
            }).join('')}
          </div>
        `;
      }

      let stagesRows = '';
      if (stages.length > 0) {
        stagesRows = stages.map(s => `
          <tr>
            <td><strong>${escHtml(s.stage_name)}</strong>${s.status ? ` <span class="status-badge" style="font-size:0.68rem;">${escHtml(s.status)}</span>` : ''}</td>
            <td style="font-family:var(--font-mono);">${s.duration_ms !== null && s.duration_ms !== undefined ? `${Math.round(s.duration_ms)} ms` : '—'}</td>
            <td style="font-family:var(--font-mono);">${s.articles_processed || 0}</td>
            <td style="font-family:var(--font-mono);">${s.throughput_rps != null ? `${s.throughput_rps} rps` : '—'}</td>
            <td style="font-family:var(--font-mono);">${s.cpu_pct !== null && s.cpu_pct !== undefined ? `${s.cpu_pct}%` : '—'}</td>
            <td style="font-family:var(--font-mono);">${s.ram_mb !== null && s.ram_mb !== undefined ? `${Math.round(s.ram_mb)} MB` : '—'}</td>
          </tr>
        `).join('');
      } else if (r.stage_timings && Object.keys(r.stage_timings).length) {
        stagesRows = Object.entries(r.stage_timings).map(([k, v]) => `
          <tr>
            <td><strong>${escHtml(k)}</strong></td>
            <td style="font-family:var(--font-mono);">${Math.round(v)} ms</td>
            <td>—</td><td>—</td><td>—</td><td>—</td>
          </tr>
        `).join('');
      } else {
        stagesRows = '<tr><td colspan="6" style="text-align:center;color:var(--ink-muted);padding:12px;">No stage breakdown recorded for this run.</td></tr>';
      }

      const eventsHtml = events.length
        ? `<details style="margin-top:14px;">
            <summary style="cursor:pointer;font-size:0.82rem;font-weight:600;color:var(--ink-primary);">Execution events (${events.length})</summary>
            <div class="pipeline-log-window" style="margin-top:8px;max-height:180px;">
              ${events.map(ev => `[${escHtml(ev.event_type || 'info')}] ${ev.stage_name ? `${escHtml(ev.stage_name)}: ` : ''}${escHtml(ev.message || '')}`).join('\n')}
            </div>
          </details>`
        : '';

      const errorBanner = r.error_message
        ? `<div class="note-banner warn" style="border-color:rgba(180,35,24,0.35);color:var(--status-error);margin-bottom:14px;">
            <strong>Error / Interruption:</strong> ${escHtml(r.error_message)}
           </div>`
        : '';

      const jsonUrl = Api.monitoringRecordExportUrl(recordId, 'json');
      const csvUrl = Api.monitoringRecordExportUrl(recordId, 'csv');

      dom.modalContent.innerHTML = `
        <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:10px;">
          <div>
            <h2 style="font-size:1.15rem;font-weight:700;color:var(--ink-primary);margin-bottom:4px;">
              Execution Report: <code>${escHtml(r.id)}</code>
            </h2>
            <div style="font-size:0.78rem;color:var(--ink-secondary);">
              Pipeline: <strong>${escHtml(r.job_type)}</strong> · Dataset: <strong>${escHtml(r.dataset_id || '—')}</strong> · Env: <strong>${escHtml(r.environment || '—')}</strong> · Target: <strong>${escHtml(r.execution_target || '—')}</strong>
            </div>
          </div>
          <div style="display:flex;gap:8px;">
            <a class="btn btn-sm" href="${escHtml(jsonUrl)}" download>Export JSON</a>
            <a class="btn btn-sm" href="${escHtml(csvUrl)}" download>Export CSV</a>
          </div>
        </div>

        ${errorBanner}

        <div class="storage-stats-row">
          <div class="storage-stat-pill">
            <div class="storage-pill-label">Total Duration</div>
            <div class="storage-pill-val">${r.duration_s ? `${r.duration_s}s` : `${Math.round(r.duration_ms || 0)}ms`}</div>
          </div>
          <div class="storage-stat-pill">
            <div class="storage-pill-label">Throughput</div>
            <div class="storage-pill-val">${r.throughput_rps ? `${r.throughput_rps} rps` : '—'}</div>
          </div>
          <div class="storage-stat-pill">
            <div class="storage-pill-label">Peak RAM</div>
            <div class="storage-pill-val">${r.ram_peak_mb ? `${Math.round(r.ram_peak_mb)} MB` : '—'}</div>
          </div>
          <div class="storage-stat-pill">
            <div class="storage-pill-label">Peak CPU</div>
            <div class="storage-pill-val">${r.cpu_peak_pct !== null && r.cpu_peak_pct !== undefined ? `${r.cpu_peak_pct}%` : '—'}</div>
          </div>
          <div class="storage-stat-pill">
            <div class="storage-pill-label">Samples</div>
            <div class="storage-pill-val">${samples.length}</div>
          </div>
        </div>

        ${waterfallHtml}

        <div style="font-size:0.75rem;font-weight:700;color:var(--ink-secondary);text-transform:uppercase;margin:14px 0 8px;">
          Stage Measurements
        </div>
        <div class="rec-table-wrap">
          <table class="rec-table">
            <thead>
              <tr>
                <th>Stage</th>
                <th>Duration</th>
                <th>Items</th>
                <th>Throughput</th>
                <th>CPU %</th>
                <th>RAM</th>
              </tr>
            </thead>
            <tbody>${stagesRows}</tbody>
          </table>
        </div>
        ${eventsHtml}
      `;
    } catch (err) {
      dom.modalContent.innerHTML = `<div style="color:var(--status-error);padding:20px;">Failed to load details: ${escHtml(err.message)}</div>`;
    }
  }

  // ─── Side-by-Side Execution Comparison ──────────────────────────────────────

  async function runComparison(recordIds) {
    if (!dom.comparisonCard || !dom.comparisonGrid) return;
    dom.comparisonCard.classList.remove('hidden');
    dom.comparisonGrid.innerHTML = '<div style="padding:20px;color:var(--text-secondary);">Loading side-by-side comparison...</div>';

    try {
      const data = await Api.monitoringCompare(recordIds);
      const records = data.records || [];

      dom.comparisonGrid.innerHTML = '';
      records.forEach(item => {
        const r = item.record;
        const col = document.createElement('div');
        col.className = 'comparison-column';

        let stageList = '';
        if (r.stage_timings) {
          stageList = Object.entries(r.stage_timings).map(([k, v]) => `
            <div class="compare-metric-row">
              <span style="color:var(--text-muted);">${k}:</span>
              <strong>${v} ms</strong>
            </div>
          `).join('');
        }

        col.innerHTML = `
          <div class="comparison-column-hdr">
            <div>${r.id}</div>
            <small style="color:var(--text-muted);font-weight:normal;">${r.job_type} (${r.status})</small>
          </div>
          <div class="compare-metric-row">
            <span>Pipeline Version:</span>
            <code>${r.pipeline_version ? r.pipeline_version.substring(0, 10) : '—'}</code>
          </div>
          <div class="compare-metric-row">
            <span>Duration:</span>
            <strong>${r.duration_s ? `${r.duration_s}s` : `${Math.round(r.duration_ms || 0)}ms`}</strong>
          </div>
          <div class="compare-metric-row">
            <span>Throughput:</span>
            <strong style="color:var(--color-success);">${r.throughput_rps ? `${r.throughput_rps} rps` : '—'}</strong>
          </div>
          <div class="compare-metric-row">
            <span>Peak RAM:</span>
            <strong>${r.ram_peak_mb ? `${Math.round(r.ram_peak_mb)} MB` : '—'}</strong>
          </div>
          <div class="compare-metric-row">
            <span>Peak CPU:</span>
            <strong>${r.cpu_peak_pct !== null && r.cpu_peak_pct !== undefined ? `${r.cpu_peak_pct}%` : '—'}</strong>
          </div>
          <div class="compare-metric-row">
            <span>Articles Success:</span>
            <strong>${r.articles_success || 0}/${r.articles_total || 0}</strong>
          </div>

          <div style="font-size:0.72rem;font-weight:700;color:var(--text-muted);text-transform:uppercase;margin:12px 0 6px;">
            Stage Breakdown
          </div>
          ${stageList || '<div style="color:var(--text-muted);font-size:0.75rem;">No stage timings</div>'}
        `;
        dom.comparisonGrid.appendChild(col);
      });
      dom.comparisonCard.scrollIntoView({ behavior: 'smooth' });
    } catch (e) {
      dom.comparisonGrid.innerHTML = `<div style="color:#ef4444;padding:20px;">Comparison failed: ${e.message}</div>`;
    }
  }

  // ─── Retention Cleanup ──────────────────────────────────────────────────────

  async function handleRetentionCleanup() {
    if (!confirm('Run retention cleanup to prune benchmark execution records older than 90 days? (All ingestion upload history will be permanently preserved).')) {
      return;
    }
    try {
      const res = await Api.monitoringCleanup(90);
      UI.showToast(`Cleaned up ${res.deleted_records} old execution records.`, 'success');
      loadHistory();
    } catch (e) {
      UI.showToast(`Cleanup failed: ${e.message}`, 'error');
    }
  }

  // ─── Lifecycle & Auto-Refresh ───────────────────────────────────────────────

  function refreshAll() {
    fetchHealth();
    fetchResources();
    fetchStorage();
    fetchLiveStats();
    loadHistory();
  }

  function startPolling() {
    if (isPolling) return;
    isPolling = true;
    pollTimer = setInterval(() => {
      if (document.hidden) return;
      fetchHealth();
      fetchResources();
      fetchLiveStats();
    }, 5000);
  }

  function stopPolling() {
    isPolling = false;
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function activate() {
    populateStorageDatasets().then(() => refreshAll());
    if (dom.autoPollToggle && dom.autoPollToggle.checked) {
      startPolling();
    }
  }

  function deactivate() {
    stopPolling();
  }

  async function init() {
    cacheDom();
    bindEvents();
    bindStorageSelect();
  }

  return {
    init,
    activate,
    deactivate,
    refreshAll,
    inspectExecution: openDetailsModal,
  };
})();

window.Monitoring = Monitoring;
