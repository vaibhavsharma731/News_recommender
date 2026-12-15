/**
 * editor.js — Cached and Live Pipeline Studio Controller.
 * Sub-Tab 1: Cached Precomputation Pipeline (Cross-Encoder reranking & saved top-10)
 * Sub-Tab 2: Live Computation Pipeline Studio (Table-separated, BGE-dense embedding only, zero Cross-Encoder)
 */
const Editor = (() => {
  let selectedPrecompFile = null;
  let selectedLiveFile = null;
  let activePrecompJobId = null;
  let activeLiveJobId = null;
  let activeLiveDataset = null;
  let precompPollInterval = null;
  let livePollInterval = null;
  let liveTicker = null;
  const liveRuns = {};                 // jobId -> activity/stuck tracking
  const precompLogged = new Set();
  let currentStudio = 'cached';
  let cachedDatasets = [];

  const escHtml = (s) => String(s == null ? '' : s).replace(/[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const storeLabel = d => ConnectionManager.profile() === 'local'
    ? 'Local PostgreSQL'
    : d.database_store === 'supabase' ? 'Supabase' : d.pipeline_type === 'cached' ? 'AWS RDS · legacy' : 'AWS RDS';

  function syncCloneSources(targetId) {
    if (!dom.cloneSourceSelect) return;
    const target = cachedDatasets.find(d => d.id === targetId);
    const sources = cachedDatasets.filter(d => d.id !== targetId && d.database_store === target?.database_store);
    dom.cloneSourceSelect.innerHTML = sources.map(d =>
      `<option value="${escHtml(d.id)}">${escHtml(d.name)} · ${escHtml(storeLabel(d))}</option>`
    ).join('') || '<option value="">No other dataset in this database</option>';
    if (dom.btnExecuteClone) dom.btnExecuteClone.disabled = !sources.length;
  }

  function syncCachedActions(targetId) {
    const selected = cachedDatasets.find(d => d.id === targetId);
    if (dom.btnCloneCorpus) dom.btnCloneCorpus.disabled = !selected;
    if (dom.btnDeletePrecompRun) dom.btnDeletePrecompRun.disabled = !selected || Boolean(selected.is_protected);
  }

  // DOM elements cache
  const dom = {};

  function cacheDom() {
    // Top Tabs
    dom.panelPrecomp = document.getElementById('editor-panel-precomputed');
    dom.panelLive = document.getElementById('editor-panel-live');

    // ── Precomputed Studio DOM ──
    dom.precompDsSelect = document.getElementById('editor-active-dataset-select');
    dom.precompSchemaBadge = document.getElementById('active-dataset-schema-badge');
    dom.precompStatsInline = document.getElementById('active-dataset-stats-inline');
    dom.btnNewPrecompRun = document.getElementById('btn-show-create-dataset');
    dom.btnCloneCorpus = document.getElementById('btn-show-clone-dataset');
    dom.btnDeletePrecompRun = document.getElementById('btn-delete-precomp-dataset');
    dom.btnRefreshPrecomp = document.getElementById('btn-refresh-datasets');

    dom.createPrecompCard = document.getElementById('create-dataset-form-card');
    dom.createPrecompForm = document.getElementById('create-dataset-form');
    dom.btnCancelCreatePrecomp = document.getElementById('btn-cancel-create-ds');

    dom.cloneCorpusCard = document.getElementById('clone-dataset-form-card');
    dom.cloneSourceSelect = document.getElementById('clone-source-dataset-select');
    dom.cloneWithEmbeddings = document.getElementById('clone-with-embeddings');
    dom.btnExecuteClone = document.getElementById('btn-execute-clone');
    dom.btnCancelClone = document.getElementById('btn-cancel-clone');

    dom.precompFileInput = document.getElementById('csv-file-input');
    dom.precompDropzone = document.getElementById('upload-dropzone');
    dom.precompUploadBtn = document.getElementById('start-ingest-btn');
    dom.precompDemoBtn = document.getElementById('ingest-demo-btn');
    dom.precompPreview = document.getElementById('file-preview');
    dom.precompPreviewName = document.getElementById('file-preview-name');

    dom.toggleManualBtn = document.getElementById('toggle-manual-form-btn');
    dom.manualForm = document.getElementById('manual-article-form');
    dom.manualAlert = document.getElementById('manual-alert-box');
    dom.manualSubmitBtn = document.getElementById('manual-submit-btn');

    dom.visualizer = document.getElementById('pipeline-visualizer-card');
    dom.completion = document.getElementById('pipeline-completion-banner');
    dom.progressPct = document.getElementById('visualizer-progress-pct');
    dom.progressFill = document.getElementById('visualizer-progress-fill');
    dom.statusMsg = document.getElementById('visualizer-status-msg');
    dom.logWindow = document.getElementById('pipeline-log-window');
    dom.switchBtn = document.getElementById('btn-switch-to-reader');

    dom.recentJobsBody = document.getElementById('recent-jobs-body');
    dom.inspectorSelect = document.getElementById('inspector-article-select');
    dom.inspectorCandidatesList = document.getElementById('inspector-candidates-list');
    dom.inspectorSourceBox = document.getElementById('inspector-source-box');
    dom.inspectorActions = document.getElementById('inspector-actions');
    dom.inspectorEmpty = document.getElementById('inspector-empty');
    dom.btnToggleAll = document.getElementById('btn-toggle-all-candidates');

    // ── Live Studio DOM ──
    dom.liveDsSelect = document.getElementById('live-active-dataset-select');
    dom.liveSchemaBadge = document.getElementById('live-dataset-schema-badge');
    dom.liveStatsInline = document.getElementById('live-dataset-stats-inline');
    dom.btnNewLiveDs = document.getElementById('btn-show-create-live-dataset');
    dom.btnDeleteLiveDs = document.getElementById('btn-delete-live-dataset');
    dom.btnRefreshLive = document.getElementById('btn-refresh-live-datasets');

    dom.createLiveCard = document.getElementById('create-live-dataset-form-card');
    dom.createLiveForm = document.getElementById('create-live-dataset-form');
    dom.btnCancelCreateLive = document.getElementById('btn-cancel-create-live-ds');

    dom.liveFileInput = document.getElementById('live-csv-file-input');
    dom.liveDropzone = document.getElementById('live-upload-dropzone');
    dom.liveUploadBtn = document.getElementById('live-start-csv-btn');
    dom.livePreview = document.getElementById('live-file-preview');
    dom.livePreviewName = document.getElementById('live-file-preview-name');
    dom.liveBatchSelect = document.getElementById('live-csv-batch-size');
    dom.liveCsvProgress = document.getElementById('live-csv-progress-card');
    dom.liveCsvStatusText = document.getElementById('live-csv-status-text');
    dom.liveCsvProgressPct = document.getElementById('live-csv-progress-pct');
    dom.liveCsvProgressFill = document.getElementById('live-csv-progress-fill');
    dom.liveCsvTimeStart = document.getElementById('live-csv-time-start');
    dom.liveCsvTimeElapsed = document.getElementById('live-csv-time-elapsed');
    dom.liveCsvTimeFinishWrap = document.getElementById('live-csv-time-finish-wrap');
    dom.liveCsvTimeFinish = document.getElementById('live-csv-time-finish');
    dom.liveCsvStuckBadge = document.getElementById('live-csv-stuck-badge');
    dom.liveCsvLog = document.getElementById('live-csv-log-window');
    dom.btnCancelLiveCsv = document.getElementById('btn-cancel-live-csv');
    dom.btnResetLiveJobs = document.getElementById('btn-reset-live-jobs');

    dom.toggleManualLiveBtn = document.getElementById('toggle-manual-live-form-btn');
    dom.manualLiveForm = document.getElementById('manual-live-form');
    dom.manualLiveAlert = document.getElementById('manual-live-alert-box');
    dom.manualLiveSubmitBtn = document.getElementById('manual-live-submit-btn');

    dom.startLivePrepBtn = document.getElementById('start-live-prep-btn');
    dom.livePrepProgress = document.getElementById('live-prep-progress-card');
    dom.livePrepStatusText = document.getElementById('live-prep-status-text');
    dom.livePrepProgressPct = document.getElementById('live-prep-progress-pct');
    dom.livePrepProgressFill = document.getElementById('live-prep-progress-fill');
    dom.livePrepTimeStart = document.getElementById('live-prep-time-start');
    dom.livePrepTimeElapsed = document.getElementById('live-prep-time-elapsed');
    dom.livePrepTimeFinishWrap = document.getElementById('live-prep-time-finish-wrap');
    dom.livePrepTimeFinish = document.getElementById('live-prep-time-finish');
    dom.livePrepStuckBadge = document.getElementById('live-prep-stuck-badge');
    dom.livePrepLog = document.getElementById('live-prep-log-window');
    dom.livePrepRecompute = document.getElementById('live-prep-recompute-checkbox');
    dom.livePrepBatch = document.getElementById('live-prep-batch-select');

    dom.liveJobsBody = document.getElementById('live-jobs-body');
  }

  async function init() {
    cacheDom();
    bindEvents();
    await loadPrecomputedDatasets();
    await loadLiveDatasets();
    await refreshPrecompDbHealth();
    loadInspectorArticles();
    loadRecentPrecompJobs();
    loadRecentLiveJobs();
    await resumeActiveLiveJob();
  }

  // A page reload used to leave the progress card frozen at "Parse CSV" even
  // though the background worker was still running. Pick up any active job.
  async function resumeActiveLiveJob() {
    const ds = dom.liveDsSelect?.value;
    if (!ds) return;
    try {
      const data = await Api.recentJobs(ds, 'live');
      const active = (data.jobs || []).find(j => j.id.startsWith('job_live_') &&
        (j.status === 'pending' || j.status === 'processing'));
      if (!active) return;
      activeLiveJobId = active.id;
      const kind = active.id.startsWith('job_live_csv_') ? 'csv' : 'prep';
      const startedAt = active.created_at ? new Date(active.created_at).getTime() : Date.now();
      startLiveJobMonitor(active.id, ds, kind, startedAt);
      appendLiveLog(liveUi(kind), `▶ Resumed monitoring of running job ${active.id} after page reload`);
    } catch (e) {
      console.warn('Could not resume live job:', e);
    }
  }

  function bindEvents() {
    document.getElementById('data-backend-tab').onclick = () => route('backend');
    document.getElementById('data-colab-tab').onclick = () => route('colab');
    document.getElementById('data-kaggle-tab').onclick = () => route('kaggle');
    document.getElementById('data-monitor').onclick = () => window.setAppRole('monitor');
    document.getElementById('backend-role').onchange = event => route('backend', event.target.value);
    for (const key of ['precomp', 'live']) {
      dom[key + 'DsSelect'].addEventListener('change', () => {
        clearCsv(key);
        window.GpuDesk?.backend();
      });
    }

    // 2. Precomputed Dataset Selector Switch
    if (dom.precompDsSelect) {
      dom.precompDsSelect.addEventListener('change', async (e) => {
        const dsId = e.target.value;
        document.querySelectorAll('.wb-select-cached-ds').forEach(b => {
          const active = b.dataset.dsId === dsId;
          b.disabled = active;
          b.textContent = active ? 'Active' : 'Select';
        });
        showToast(`Switched active precompute run to: ${dsId}`, 'info');
        syncCloneSources(dsId);
        syncCachedActions(dsId);
        await refreshPrecompDbHealth();
        loadInspectorArticles();
        loadRecentPrecompJobs();
      });
    }

    // 3. Live Dataset Selector Switch
    if (dom.liveDsSelect) {
      dom.liveDsSelect.addEventListener('change', async (e) => {
        const dsId = e.target.value;
        document.querySelectorAll('.wb-select-live-ds').forEach(b => {
          const active = b.dataset.dsId === dsId;
          b.disabled = active;
          b.textContent = active ? 'Active' : 'Select';
        });
        showToast(`Switched active live dataset to: ${dsId}`, 'info');
        await refreshLiveDbHealth();
        loadRecentLiveJobs();
      });
    }

    // 0. Computation Sub-Nav Tabs (Datasets | Import | Publish | Embeddings)
    const dataSectionNav = document.getElementById('data-section-nav');
    const editorViewEl = document.getElementById('editor-view');
    if (dataSectionNav && editorViewEl) {
      dataSectionNav.addEventListener('click', (e) => {
        const tab = e.target.closest('.data-section-tab');
        if (!tab) return;
        const sec = tab.dataset.dataTab || 'datasets';
        editorViewEl.dataset.dataSection = sec;
        dataSectionNav.querySelectorAll('.data-section-tab').forEach(b => {
          b.classList.toggle('active', b === tab);
          b.setAttribute('aria-pressed', String(b === tab));
        });
      });
    }

    // 4. Create Precompute Run Toggle & Submit
    const toggleCard = (card, show) => {
      if (!card) return;
      card.classList.toggle('hidden', !show);
      card.style.display = show ? 'block' : 'none';
    };
    const isCardHidden = (card) => !card || card.classList.contains('hidden') || card.style.display === 'none';

    if (dom.btnNewPrecompRun && dom.createPrecompCard) {
      dom.btnNewPrecompRun.addEventListener('click', () => {
        toggleCard(dom.createPrecompCard, isCardHidden(dom.createPrecompCard));
        toggleCard(dom.cloneCorpusCard, false);
      });
    }
    if (dom.btnCancelCreatePrecomp && dom.createPrecompCard) {
      dom.btnCancelCreatePrecomp.addEventListener('click', () => toggleCard(dom.createPrecompCard, false));
    }
    if (dom.createPrecompForm) {
      dom.createPrecompForm.addEventListener('submit', handleCreatePrecompDataset);
    }

    // 5. Clone Corpus Toggle & Execute
    if (dom.btnCloneCorpus && dom.cloneCorpusCard) {
      dom.btnCloneCorpus.addEventListener('click', () => {
        toggleCard(dom.cloneCorpusCard, isCardHidden(dom.cloneCorpusCard));
        toggleCard(dom.createPrecompCard, false);
      });
    }
    if (dom.btnCancelClone && dom.cloneCorpusCard) {
      dom.btnCancelClone.addEventListener('click', () => toggleCard(dom.cloneCorpusCard, false));
    }
    if (dom.btnExecuteClone) {
      dom.btnExecuteClone.addEventListener('click', handleCloneCorpus);
    }

    // 6. Delete Precompute Run
    if (dom.btnDeletePrecompRun) {
      dom.btnDeletePrecompRun.addEventListener('click', handleDeletePrecompDataset);
    }
    if (dom.btnRefreshPrecomp) {
      dom.btnRefreshPrecomp.addEventListener('click', async () => {
        await loadPrecomputedDatasets();
        await refreshPrecompDbHealth();
        loadInspectorArticles();
        loadRecentPrecompJobs();
        showToast('Precomputed runs refreshed.', 'info');
      });
    }

    // 7. Create Live Dataset Toggle & Submit
    if (dom.btnNewLiveDs && dom.createLiveCard) {
      dom.btnNewLiveDs.addEventListener('click', () => {
        toggleCard(dom.createLiveCard, isCardHidden(dom.createLiveCard));
      });
    }
    if (dom.btnCancelCreateLive && dom.createLiveCard) {
      dom.btnCancelCreateLive.addEventListener('click', () => toggleCard(dom.createLiveCard, false));
    }
    if (dom.createLiveForm) {
      dom.createLiveForm.addEventListener('submit', handleCreateLiveDataset);
    }
    if (dom.btnDeleteLiveDs) {
      dom.btnDeleteLiveDs.addEventListener('click', handleDeleteLiveDataset);
    }
    if (dom.btnRefreshLive) {
      dom.btnRefreshLive.addEventListener('click', async () => {
        await loadLiveDatasets();
        await refreshLiveDbHealth();
        loadRecentLiveJobs();
        showToast('Live datasets refreshed.', 'info');
      });
    }

    // 8. Manual Precomputed Article Form Toggle & Submit
    if (dom.toggleManualBtn && dom.manualForm) {
      dom.toggleManualBtn.addEventListener('click', () => {
        const isHidden = dom.manualForm.style.display === 'none';
        dom.manualForm.style.display = isHidden ? 'block' : 'none';
        dom.toggleManualBtn.innerHTML = isHidden
          ? '<span>✕</span> Close Manual Editor'
          : '<span id="manual-form-toggle-icon">✏️</span> Write / Publish Single Article';
      });
      dom.manualForm.addEventListener('submit', handleManualPrecompSubmit);
    }

    // 9. Manual Live Article Form Toggle & Submit
    if (dom.toggleManualLiveBtn && dom.manualLiveForm) {
      dom.toggleManualLiveBtn.addEventListener('click', () => {
        const isHidden = dom.manualLiveForm.style.display === 'none';
        dom.manualLiveForm.style.display = isHidden ? 'block' : 'none';
        dom.toggleManualLiveBtn.innerHTML = isHidden
          ? '<span>✕</span> Close Form'
          : '<span id="manual-live-toggle-icon">✏️</span> Write Single Article';
      });
      dom.manualLiveForm.addEventListener('submit', handleManualLiveSubmit);
    }

    // 10. Precomputed CSV File Dropzone & Upload
    if (dom.precompDropzone && dom.precompFileInput) {
      dom.precompDropzone.addEventListener('click', (e) => {
        if (e.target !== dom.precompFileInput) dom.precompFileInput.click();
      });
      dom.precompFileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) onPrecompFileChosen(e.target.files[0]);
      });
      ['dragenter', 'dragover'].forEach(ev => {
        dom.precompDropzone.addEventListener(ev, (e) => {
          e.preventDefault();
          dom.precompDropzone.classList.add('dragover');
        });
      });
      ['dragleave', 'drop'].forEach(ev => {
        dom.precompDropzone.addEventListener(ev, (e) => {
          e.preventDefault();
          dom.precompDropzone.classList.remove('dragover');
        });
      });
      dom.precompDropzone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files && e.dataTransfer.files[0]) onPrecompFileChosen(e.dataTransfer.files[0]);
      });
    }
    if (dom.precompUploadBtn) dom.precompUploadBtn.addEventListener('click', handlePrecompUpload);
    if (dom.precompDemoBtn) dom.precompDemoBtn.addEventListener('click', handleDemoIngest);

    // 11. Live CSV File Dropzone & Upload
    if (dom.liveDropzone && dom.liveFileInput) {
      dom.liveDropzone.addEventListener('click', (e) => {
        if (e.target !== dom.liveFileInput) dom.liveFileInput.click();
      });
      dom.liveFileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) onLiveFileChosen(e.target.files[0]);
      });
      ['dragenter', 'dragover'].forEach(ev => {
        dom.liveDropzone.addEventListener(ev, (e) => {
          e.preventDefault();
          dom.liveDropzone.classList.add('dragover');
        });
      });
      ['dragleave', 'drop'].forEach(ev => {
        dom.liveDropzone.addEventListener(ev, (e) => {
          e.preventDefault();
          dom.liveDropzone.classList.remove('dragover');
        });
      });
      dom.liveDropzone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files && e.dataTransfer.files[0]) onLiveFileChosen(e.dataTransfer.files[0]);
      });
    }
    if (dom.liveUploadBtn) dom.liveUploadBtn.addEventListener('click', handleLiveCsvUpload);

    if (dom.btnCancelLiveCsv) {
      dom.btnCancelLiveCsv.addEventListener('click', async () => {
        if (!activeLiveJobId) return;
        try {
          await Api.cancelJob(activeLiveJobId, activeLiveDataset);
          showToast('Job cancellation requested.', 'info');
        } catch (err) {
          showToast(`Cancel failed: ${err.message}`, 'error');
        }
      });
    }

    if (dom.btnResetLiveJobs) {
      dom.btnResetLiveJobs.addEventListener('click', async () => {
        if (!confirm('Clear any stuck, pending, or interrupted jobs across all datasets?')) return;
        await resetStuckLiveJobs();
      });
    }

    // The blinking badge is also a one-click escape hatch when a job vanished
    // (server restarted mid-upload) and polling can never recover.
    if (dom.liveCsvStuckBadge) dom.liveCsvStuckBadge.addEventListener('click', async () => {
      await resetStuckLiveJobs();
    });
    if (dom.livePrepStuckBadge) dom.livePrepStuckBadge.addEventListener('click', async () => {
      await resetStuckLiveJobs();
    });

    // 12. Live Preprocessing Trigger
    if (dom.startLivePrepBtn) {
      dom.startLivePrepBtn.addEventListener('click', handleLivePreprocessing);
    }

    // 13. Inspector & Navigation
    if (dom.inspectorSelect) {
      dom.inspectorSelect.addEventListener('change', (e) => {
        if (e.target.value) inspectArticle(e.target.value);
      });
    }
    if (dom.switchBtn) {
      dom.switchBtn.addEventListener('click', () => {
        window.openReaderRecommendations(dom.switchBtn.dataset.completedDataset);
      });
    }
  }

  function clearCsv(key) {
    if (key === 'precomp') selectedPrecompFile = null;
    else selectedLiveFile = null;
    dom[key + 'FileInput'].value = '';
    dom[key + 'Preview'].classList.add('hidden');
    dom[key + 'UploadBtn'].disabled = true;
  }

  function route(mode, id, importCsv = false) {
    const view = document.getElementById('editor-view');
    mode ||= view.dataset.compute || 'backend';
    const external = mode !== 'backend';
    document.getElementById('colab-data').hidden = mode !== 'colab';
    view.dataset.compute = mode;
    document.getElementById('gpu-data').hidden = mode !== 'kaggle';
    document.getElementById('backend-data').hidden = external;
    for (const name of ['backend','kaggle','colab']) {
      document.getElementById('data-' + name + '-tab').setAttribute('aria-pressed', String(mode === name));
    }
    if (!external && id) switchStudio(id === 'precompute' ? 'cached' : id);
    const vc = currentStudio === 'v2c';
    document.getElementById('backend-compute').hidden = external || !vc;
    window.V2C?.embed(!external && vc);
    if (!external && !vc && importCsv) document.querySelector('[data-data-tab="import"]').click();
    if (!external) window.GpuDesk?.select(document.getElementById('backend-role').value);
    window.GpuDesk?.backend();
    window.syncNewsroomHeader?.();
  }

  function switchStudio(type) {
    const selector = document.getElementById('backend-role');
    currentStudio = type;
    selector.value = type === 'cached' ? 'precompute' : type;
    document.getElementById('backend-error').textContent = '';
    for (const key of ['cached','live','v2c']) document.getElementById('backend-' + key + '-target').hidden = type !== key;
    document.getElementById('data-section-nav').hidden = type === 'v2c';
    dom.panelPrecomp.classList.toggle('hidden', type !== 'cached');
    dom.panelLive.classList.toggle('hidden', type !== 'live');
    if (type === 'cached') {
      refreshPrecompDbHealth();
      loadRecentPrecompJobs();
      loadInspectorArticles();
    } else if (type === 'live') {
      refreshLiveDbHealth();
      loadRecentLiveJobs();
    }
  }

  // ─── Dataset Loading & Switching ──────────────────────────────────────────
  async function loadPrecomputedDatasets() {
    try {
      const response = await Api.listDatasets('cached');
      const datasets = response.datasets || [];
      cachedDatasets = datasets;
      const selectedId = dom.precompDsSelect?.value;
      const currentVal = datasets.some(d => d.id === selectedId) ? selectedId : datasets[0]?.id || '';

      if (dom.precompDsSelect) {
        dom.precompDsSelect.innerHTML = datasets.map(d => `
          <option value="${escHtml(d.id)}" ${d.id === currentVal ? 'selected' : ''}>
            ${escHtml(d.name)} · ${escHtml(storeLabel(d))}${d.is_protected ? ' [Protected]' : ''}
          </option>
        `).join('') || '<option value="">Create a dataset for this pipeline</option>';
      }
      if (selectedId && selectedId !== currentVal) clearCsv('precomp');
      window.GpuDesk?.backend();
      const hasDataset = datasets.length > 0;
      if (!hasDataset) {
        if (dom.precompSchemaBadge) dom.precompSchemaBadge.textContent = 'No dataset selected';
        if (dom.precompStatsInline) dom.precompStatsInline.textContent = '';
        if (dom.recentJobsBody) dom.recentJobsBody.innerHTML = '<tr><td colspan="7">Create a dataset in System settings to begin.</td></tr>';
        for (const id of ['db-total-articles', 'db-total-vectors', 'db-total-recs', 'summary-uploads', 'summary-articles', 'summary-refreshed', 'summary-failed']) {
          const el = document.getElementById(id); if (el) el.textContent = '0';
        }
      }
      if (dom.precompDemoBtn) dom.precompDemoBtn.disabled = !hasDataset;
      if (dom.manualSubmitBtn) dom.manualSubmitBtn.disabled = !hasDataset;
      if (dom.precompUploadBtn) dom.precompUploadBtn.disabled = !hasDataset || !selectedPrecompFile;
      const storageStatus = document.getElementById('db-storage-status');
      if (storageStatus) storageStatus.textContent = hasDataset ? 'Active' : 'No dataset';

      syncCloneSources(currentVal);
      syncCachedActions(currentVal);

      const cachedTable = document.getElementById('cached-datasets-table-body');
      if (cachedTable) {
        cachedTable.innerHTML = datasets.length ? datasets.map(d => {
          const active = d.id === currentVal;
          return `<tr>
            <td><strong>${escHtml(d.name || d.id)}</strong><div class="job-id">${escHtml(d.id)}${d.is_protected ? ' · Protected' : ''}</div></td>
            <td><span class="dataset-badge ${d.database_store === 'supabase' ? 'dataset-badge-supabase' : 'dataset-badge-legacy'}">${escHtml(storeLabel(d))}</span></td>
            <td style="font-family:var(--font-mono);font-size:0.76rem;">${escHtml(d.schema_name)}</td>
            <td style="font-family:var(--font-mono);">${Number(d.article_count || 0).toLocaleString()}</td>
            <td style="font-family:var(--font-mono);">${Number(d.embedded_count ?? d.article_count ?? 0).toLocaleString()}</td>
              <td style="font-family:var(--font-mono);">${Number(d.recommendation_count || 0).toLocaleString()}</td>
            <td><button type="button" class="btn btn-sm wb-select-cached-ds" data-ds-id="${escHtml(d.id)}" ${active ? 'disabled' : ''}>${active ? 'Active' : 'Select'}</button></td>
          </tr>`;
        }).join('') : '<tr><td colspan="7" style="text-align:center;color:var(--ink-muted);padding:14px;">No saved datasets yet. Create one in System settings.</td></tr>';
        cachedTable.querySelectorAll('.wb-select-cached-ds').forEach(btn => {
          btn.addEventListener('click', () => {
            if (!dom.precompDsSelect) return;
            dom.precompDsSelect.value = btn.dataset.dsId;
            dom.precompDsSelect.dispatchEvent(new Event('change'));
          });
        });
      }

      window.setReaderDatasets('cached', datasets);
    } catch (err) {
      console.warn('Load precomputed datasets warning:', err);
    }
  }

  async function loadLiveDatasets() {
    try {
      const res = await Api.listDatasets('live');
      const datasets = res.datasets || [];
      const selectedId = dom.liveDsSelect?.value;
      const currentVal = datasets.some(d => d.id === selectedId) ? selectedId : datasets[0]?.id || '';

      if (selectedId && selectedId !== currentVal) clearCsv('live');
      if (dom.liveDsSelect) {
        if (!datasets.length) {
          dom.liveDsSelect.innerHTML = '<option value="">No live datasets created yet</option>';
        } else {
          dom.liveDsSelect.innerHTML = datasets.map(d => `
            <option value="${escHtml(d.id)}" ${d.id === currentVal ? 'selected' : ''}>
              ${escHtml(d.name)} · ${escHtml(storeLabel(d))}
            </option>
          `).join('');
        }
      }

      window.GpuDesk?.backend();
      const liveTable = document.getElementById('live-datasets-table-body');
      if (liveTable) {
        liveTable.innerHTML = datasets.length ? datasets.map(d => {
          const active = d.id === currentVal;
          return `<tr>
            <td><strong>${escHtml(d.name || d.id)}</strong><div class="job-id">${escHtml(d.id)}</div></td>
            <td><span class="dataset-badge">${escHtml(storeLabel(d))}</span></td>
            <td style="font-family:var(--font-mono);font-size:0.76rem;">${escHtml(d.schema_name)}</td>
            <td style="font-family:var(--font-mono);">${Number(d.article_count || 0).toLocaleString()}</td>
            <td style="font-family:var(--font-mono);">${Number(d.embedded_count ?? d.article_count ?? 0).toLocaleString()}</td>
            <td style="font-family:var(--font-mono);">Runtime</td>
            <td><button type="button" class="btn btn-sm wb-select-live-ds" data-ds-id="${escHtml(d.id)}" ${active ? 'disabled' : ''}>${active ? 'Active' : 'Select'}</button></td>
          </tr>`;
        }).join('') : '<tr><td colspan="7" style="text-align:center;color:var(--ink-muted);padding:14px;">No live corpora created yet.</td></tr>';
        liveTable.querySelectorAll('.wb-select-live-ds').forEach(btn => {
          btn.addEventListener('click', () => {
            if (!dom.liveDsSelect) return;
            dom.liveDsSelect.value = btn.dataset.dsId;
            dom.liveDsSelect.dispatchEvent(new Event('change'));
          });
        });
      }

      window.setReaderDatasets('live', datasets);
    } catch (err) {
      console.warn('Load live datasets warning:', err);
      if (!State.get().activeLiveDataset) window.setReaderDatasets('live', [], true);
    }
  }

  async function refreshPrecompDbHealth() {
    try {
      const targetDs = dom.precompDsSelect?.value;
      if (!targetDs) return;
      const data = await Api.dbHealth(targetDs);

      const pgBadge = document.getElementById('pg-status-badge');
      const vecBadge = document.getElementById('vector-status-badge');
      const totalArts = document.getElementById('db-total-articles');
      const totalVecs = document.getElementById('db-total-vectors');
      const totalRecs = document.getElementById('db-total-recs');

      if (pgBadge) {
        pgBadge.className = data.connected ? 'stat-badge ready' : 'stat-badge error';
        pgBadge.textContent = data.connected
          ? data.store === 'supabase' ? 'Supabase connected' : 'PostgreSQL connected'
          : 'Disconnected';
        pgBadge.title = data.schema || 'public';
      }
      if (vecBadge) {
        vecBadge.className = data.pgvector_ready ? 'stat-badge ready' : 'stat-badge warning';
        vecBadge.innerHTML = data.pgvector_ready ? '⚡ pgvector Ready (384d)' : '⚠️ Extension Missing';
      }
      if (totalArts) totalArts.textContent = (data.total_articles || 0).toLocaleString();
      if (totalVecs) totalVecs.textContent = (data.embedded_articles || 0).toLocaleString();
      if (totalRecs) totalRecs.textContent = (data.total_recommendations || 0).toLocaleString();

      if (dom.precompSchemaBadge) {
        dom.precompSchemaBadge.textContent = `${data.schema || 'public'}${targetDs === 'default' ? ' (Protected)' : ''}`;
      }
      if (dom.precompStatsInline) {
        dom.precompStatsInline.textContent = `${(data.total_articles || 0).toLocaleString()} arts | ${(data.total_recommendations || 0).toLocaleString()} recs`;
      }
    } catch (e) {
      console.warn('Precomputed DB health warning:', e);
    }
  }

  async function refreshLiveDbHealth() {
    try {
      const targetDs = dom.liveDsSelect?.value;
      if (!targetDs) return;
      const data = await Api.dbHealth(targetDs);

      const pgBadge = document.getElementById('live-pg-status-badge');
      const totalArts = document.getElementById('live-db-total-articles');
      const totalVecs = document.getElementById('live-db-total-vectors');

      if (pgBadge) {
        pgBadge.className = data.connected ? 'stat-badge ready' : 'stat-badge error';
        pgBadge.textContent = data.connected
          ? `${ConnectionManager.profile() === 'local' ? 'Local PostgreSQL' : 'AWS RDS'} connected`
          : 'Disconnected';
      }
      if (totalArts) totalArts.textContent = (data.total_articles || 0).toLocaleString();
      if (totalVecs) totalVecs.textContent = (data.embedded_articles || 0).toLocaleString();

      if (dom.liveSchemaBadge) {
        dom.liveSchemaBadge.textContent = data.schema || targetDs;
      }
      if (dom.liveStatsInline) {
        dom.liveStatsInline.textContent = `${(data.total_articles || 0).toLocaleString()} arts | ${(data.embedded_articles || 0).toLocaleString()} embedded`;
      }
    } catch (e) {
      console.warn('Live DB health warning:', e);
    }
  }

  // ─── Dataset Actions (Create / Clone / Delete) ─────────────────────────────
  async function handleCreatePrecompDataset(e) {
    e.preventDefault();
    const name = document.getElementById('new-ds-name')?.value.trim();
    const customId = document.getElementById('new-ds-id')?.value.trim();
    const desc = document.getElementById('new-ds-desc')?.value.trim();
    if (!name) return;

    try {
      showToast(`Creating isolated precompute run "${name}"...`, 'info');
      const res = await Api.createDataset({
        name,
        description: desc,
        datasetId: customId || undefined,
        pipelineType: 'cached',
      });
      showToast(`Precomputed run "${res.dataset.name}" created!`, 'success');
      if (dom.createPrecompCard) dom.createPrecompCard.style.display = 'none';
      if (dom.createPrecompForm) dom.createPrecompForm.reset();
      await loadPrecomputedDatasets();
      if (dom.precompDsSelect) dom.precompDsSelect.value = res.dataset.id;
      await refreshPrecompDbHealth();
      loadInspectorArticles();
      loadRecentPrecompJobs();
    } catch (err) {
      showToast(`Failed to create precompute run: ${err.message}`, 'error');
    }
  }

  async function handleCloneCorpus() {
    const targetId = dom.precompDsSelect?.value;
    const sourceId = dom.cloneSourceSelect?.value;
    const withEmbeddings = dom.cloneWithEmbeddings?.checked ?? true;
    if (!targetId || !sourceId) {
      showToast('Select both a source and target cached dataset.', 'warn');
      return;
    }

    try {
      showToast(`Cloning articles from "${sourceId}" to "${targetId}"...`, 'info');
      const res = await Api.cloneDataset(targetId, sourceId, withEmbeddings);
      showToast(`Cloned ${res.articles_copied} articles into "${targetId}"!`, 'success');
      if (dom.cloneCorpusCard) dom.cloneCorpusCard.style.display = 'none';
      await refreshPrecompDbHealth();
      loadInspectorArticles();
    } catch (err) {
      showToast(`Clone failed: ${err.message}`, 'error');
    }
  }

  async function handleDeletePrecompDataset() {
    const dsId = dom.precompDsSelect?.value;
    if (!dsId) return;
    if (!confirm(`Are you sure you want to permanently delete precomputed run "${dsId}" and drop all its tables?`)) {
      return;
    }

    try {
      showToast(`Deleting run "${dsId}"...`, 'info');
      await Api.deleteDataset(dsId);
      showToast(`Run "${dsId}" deleted.`, 'success');
      await loadPrecomputedDatasets();
      await refreshPrecompDbHealth();
      loadInspectorArticles();
      loadRecentPrecompJobs();
    } catch (err) {
      showToast(`Delete failed: ${err.message}`, 'error');
    }
  }

  async function handleCreateLiveDataset(e) {
    e.preventDefault();
    const name = document.getElementById('new-live-ds-name')?.value.trim();
    const customId = document.getElementById('new-live-ds-id')?.value.trim();
    const desc = document.getElementById('new-live-ds-desc')?.value.trim();
    if (!name) return;

    try {
      showToast(`Creating isolated live dataset "${name}"...`, 'info');
      const res = await Api.createDataset({ name, description: desc, datasetId: customId || undefined, pipelineType: 'live' });
      showToast(`Live dataset "${res.dataset.name}" created (Recs table omitted)!`, 'success');
      if (dom.createLiveCard) dom.createLiveCard.style.display = 'none';
      if (dom.createLiveForm) dom.createLiveForm.reset();
      await loadLiveDatasets();
      if (dom.liveDsSelect) dom.liveDsSelect.value = res.dataset.id;
      await refreshLiveDbHealth();
      loadRecentLiveJobs();
    } catch (err) {
      showToast(`Failed to create live dataset: ${err.message}`, 'error');
    }
  }

  async function handleDeleteLiveDataset() {
    const dsId = dom.liveDsSelect?.value;
    if (!dsId) return;
    if (!confirm(`Are you sure you want to permanently delete live dataset "${dsId}"?`)) return;

    try {
      showToast(`Deleting live dataset "${dsId}"...`, 'info');
      await Api.deleteDataset(dsId);
      showToast(`Live dataset "${dsId}" deleted.`, 'success');
      await loadLiveDatasets();
      await refreshLiveDbHealth();
      loadRecentLiveJobs();
    } catch (err) {
      showToast(`Delete failed: ${err.message}`, 'error');
    }
  }

  // ─── Precomputed Pipeline Ingestion Handlers ──────────────────────────────
  function onPrecompFileChosen(file) {
    if (!file.name.toLowerCase().endsWith('.csv')) {
      showToast('Please select a valid CSV file (.csv)', 'warn');
      return;
    }
    selectedPrecompFile = file;
    if (dom.precompPreview && dom.precompPreviewName) {
      dom.precompPreviewName.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
      dom.precompPreview.classList.remove('hidden');
    }
    if (dom.precompUploadBtn) {
      dom.precompUploadBtn.disabled = !dom.precompDsSelect?.value;
      dom.precompUploadBtn.textContent = `Run Ingestion on ${file.name.slice(0, 18)}...`;
    }
  }

  async function handlePrecompUpload() {
    if (!selectedPrecompFile) return;
    const targetDs = dom.precompDsSelect?.value;
    if (!targetDs) return;
    dom.precompUploadBtn.disabled = dom.precompDemoBtn.disabled = true;
    showToast(`Uploading CSV to cached run "${targetDs}" with shortlist reverse updates...`, 'info');

    try {
      const res = await Api.uploadCsv(selectedPrecompFile, targetDs);
      activePrecompJobId = res.job_id;
      showToast(`Pipeline started: ${res.job_id} in ${targetDs}`, 'success');
      startPrecompPipelineMonitor(res.job_id, targetDs);
    } catch (err) {
      showToast(`Upload failed: ${err.message}`, 'error');
      if (dom.precompUploadBtn) dom.precompUploadBtn.disabled = false;
      if (dom.precompDemoBtn) dom.precompDemoBtn.disabled = false;
    }
  }

  async function handleDemoIngest() {
    if (dom.precompDemoBtn) {
      dom.precompDemoBtn.disabled = true;
      dom.precompDemoBtn.textContent = 'Starting Demo Pipeline...';
    }
    if (dom.precompUploadBtn) dom.precompUploadBtn.disabled = true;
    const targetDs = dom.precompDsSelect?.value;
      if (!targetDs) return;
    showToast(`Starting sample dataset ingestion (100 demo) into "${targetDs}"...`, 'info');

    try {
      const res = await Api.ingestDefault(100, targetDs);
      activePrecompJobId = res.job_id;
      showToast(`Demo pipeline active: ${res.job_id}`, 'success');
      startPrecompPipelineMonitor(res.job_id, targetDs);
    } catch (err) {
      showToast(`Error: ${err.message}`, 'error');
      if (dom.precompDemoBtn) {
        dom.precompDemoBtn.disabled = false;
        dom.precompDemoBtn.textContent = '⚡ Ingest Sample (100 Demo)';
      }
      if (dom.precompUploadBtn && selectedPrecompFile) dom.precompUploadBtn.disabled = false;
    }
  }

  async function handleManualPrecompSubmit(e) {
    e.preventDefault();
    if (!dom.manualAlert) return;
    dom.manualAlert.style.display = 'block';
    dom.manualAlert.className = 'alert alert-info';
    dom.manualAlert.innerHTML = '⏳ <strong>Publishing &amp; Precomputing...</strong> Generating 384d vectors and reranking top-10 candidates...';
    if (dom.manualSubmitBtn) dom.manualSubmitBtn.disabled = true;

    try {
      const targetDs = dom.precompDsSelect?.value;
      if (!targetDs) return;
      const payload = {
        title: document.getElementById('manual-title').value.trim(),
        section: document.getElementById('manual-section').value,
        subsection: document.getElementById('manual-subsection').value.trim(),
        date: document.getElementById('manual-date').value ? new Date(document.getElementById('manual-date').value).toISOString() : new Date().toISOString(),
        page_views: parseInt(document.getElementById('manual-views').value, 10) || 0,
        description: document.getElementById('manual-description').value.trim(),
        body: document.getElementById('manual-body').value.trim(),
        url: document.getElementById('manual-url').value.trim(),
        image: document.getElementById('manual-image').value.trim(),
        precompute_recommendations: document.getElementById('manual-precompute').checked,
        reverse_push: document.getElementById('manual-reverse-push').checked,
        dataset: targetDs,
      };

      const res = await Api.addManualArticle(payload);
      window.refreshReaderAfterIngest?.("cached", targetDs);
      dom.manualAlert.className = 'alert alert-success';
      dom.manualAlert.innerHTML = `
        <div style="font-weight:700;margin-bottom:4px;">🎉 Article Ingested &amp; Precomputed Successfully!</div>
        <div style="font-size:0.83rem;">
          <strong>ID:</strong> ${res.article_id} | <strong>Run:</strong> ${targetDs} | <strong>Section:</strong> ${res.article.section}<br/>
          <strong>Precomputed Recs:</strong> ${res.recommendations_count} saved | 
          <strong>Matching Archive Stories Refreshed:</strong> ${res.refreshed_old_articles}
        </div>
        <div style="margin-top:8px;">
          <button type="button" class="btn btn-secondary" style="font-size:0.75rem;padding:4px 10px;" onclick="Editor.inspectArticle('${res.article_id}')">
            🔍 Inspect Stored Evidence &amp; Recommendations
          </button>
        </div>
      `;

      await refreshPrecompDbHealth();
      loadInspectorArticles();
      loadRecentPrecompJobs();
    } catch (err) {
      dom.manualAlert.className = 'alert alert-danger';
      dom.manualAlert.innerHTML = `<strong>Error Publishing Article:</strong> ${err.message}`;
    } finally {
      if (dom.manualSubmitBtn) dom.manualSubmitBtn.disabled = false;
    }
  }

  // ─── Live Pipeline Ingestion Handlers ─────────────────────────────────────
  function onLiveFileChosen(file) {
    if (!file.name.toLowerCase().endsWith('.csv')) {
      showToast('Please select a valid CSV file (.csv)', 'warn');
      return;
    }
    selectedLiveFile = file;
    if (dom.livePreview && dom.livePreviewName) {
      dom.livePreviewName.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
      dom.livePreview.classList.remove('hidden');
    }
    if (dom.liveUploadBtn) {
      dom.liveUploadBtn.disabled = !dom.liveDsSelect.value;
      dom.liveUploadBtn.textContent = 'Import ' + file.name.slice(0, 32);
    }
  }

  function showProgress(fill, label, percent) {
    const track = fill.parentElement;
    const known = Number.isFinite(percent);
    const value = known ? Math.max(0, Math.min(100, percent)) : 0;
    fill.style.width = `${value}%`;
    label.textContent = known ? `${value}%` : 'Awaiting update';
    if (known) track.setAttribute('aria-valuenow', String(value));
    else track.removeAttribute('aria-valuenow');
  }

  function showStage(node, state) {
    node.dataset.state = state;
    node.classList.toggle('active', state === 'Running');
    node.classList.toggle('done', state === 'Done');
    node.querySelector('.node-status').textContent = state;
  }

  function renderLiveStages(card, stage, status = 'pending', empty = false, entityStatus = '') {
    card.dataset.state = status;
    const nodes = [...card.querySelectorAll('[data-live-stage]')];
    const matches = node => node.dataset.liveStage.split(' ').includes(stage);
    const current = nodes.findIndex(matches);
    nodes.forEach((node, index) => {
      let state = 'Waiting';
      if (entityStatus && node.dataset.liveStage.split(' ').includes('ENTITY')) state = entityStatus;
      else if (empty && index > 0) state = 'Skipped';
      else if (status === 'completed' || index < current) state = 'Done';
      else if (matches(node)) {
        state = {processing: 'Running', running: 'Running', failed: 'Failed', cancelled: 'Cancelled', pending: 'Queued'}[status] || 'Waiting';
      }
      showStage(node, state);
    });
  }

  async function handleLiveCsvUpload() {
    if (!selectedLiveFile) return;
    const jobStartedAt = Date.now();
    const targetDs = dom.liveDsSelect?.value;
    if (!targetDs) {
      showToast('Please select or create a live dataset first.', 'warn');
      return;
    }
    const requestedBatch = Number.parseInt(dom.liveBatchSelect?.value || '64', 10);
    const batchSize = Number.isFinite(requestedBatch) ? Math.max(16, Math.min(256, requestedBatch)) : 64;
    if (dom.liveBatchSelect) dom.liveBatchSelect.value = String(batchSize);
    if (dom.liveUploadBtn) dom.liveUploadBtn.disabled = true;

    if (dom.liveCsvProgress) dom.liveCsvProgress.classList.remove('hidden');
    if (dom.liveCsvStatusText) {
      dom.liveCsvStatusText.innerHTML = `
        <span class="spinner" style="width:14px;height:14px;border:2px solid var(--border-color);border-top-color:var(--accent-primary);border-radius:50%;animation:spin 0.8s linear infinite;display:inline-block;"></span>
        Uploading &amp; validating <strong>${escHtml(selectedLiveFile.name)}</strong>...
      `;
    }
    showProgress(dom.liveCsvProgressFill, dom.liveCsvProgressPct, null);
    renderLiveStages(dom.liveCsvProgress, 'PARSE');

    showToast(`Uploading CSV to live dataset "${targetDs}"...`, 'info');
    try {
      const res = await Api.uploadLiveCsv(selectedLiveFile, targetDs, batchSize);
      activeLiveJobId = res.job_id;
      showToast(`Fast live ingestion started: ${res.job_id}`, 'success');
      startLiveJobMonitor(res.job_id, targetDs, 'csv', jobStartedAt);
    } catch (err) {
      renderLiveStages(dom.liveCsvProgress, 'PARSE', 'failed');
      showToast(`Live upload failed: ${err.message}`, 'error');
      if (dom.liveCsvStatusText) {
        dom.liveCsvStatusText.innerHTML = `<span style="color:#ef4444;">❌ Ingestion failed: ${escHtml(err.message)}</span>`;
      }
      if (dom.liveUploadBtn) dom.liveUploadBtn.disabled = false;
    }
  }

  async function handleManualLiveSubmit(e) {
    e.preventDefault();
    if (!dom.manualLiveAlert) return;
    const targetDs = dom.liveDsSelect?.value;
    if (!targetDs) {
      showToast('Please select or create a live dataset first.', 'warn');
      return;
    }

    dom.manualLiveAlert.style.display = 'block';
    dom.manualLiveAlert.className = 'alert alert-info';
    dom.manualLiveAlert.innerHTML = '⏳ <strong>Ingesting Article...</strong> Generating 384d embedding vector...';
    if (dom.manualLiveSubmitBtn) dom.manualLiveSubmitBtn.disabled = true;

    try {
      const payload = {
        title: document.getElementById('manual-live-title').value.trim(),
        section: document.getElementById('manual-live-section').value,
        subsection: document.getElementById('manual-live-subsection').value.trim(),
        date: document.getElementById('manual-live-date').value ? new Date(document.getElementById('manual-live-date').value).toISOString() : new Date().toISOString(),
        page_views: parseInt(document.getElementById('manual-live-views').value, 10) || 0,
        description: document.getElementById('manual-live-description').value.trim(),
        body: document.getElementById('manual-live-body').value.trim(),
        url: document.getElementById('manual-live-url').value.trim(),
        image: document.getElementById('manual-live-image').value.trim(),
        dataset: targetDs,
      };

      const res = await Api.addManualLiveArticle(payload);
      window.refreshReaderAfterIngest?.("live", targetDs);
      const entityNote = {
        ok: 'Related stories can use the saved entities.',
        reused: 'Existing entities are up to date.',
        no_entities: 'GLiNER found no entities. Story and text matching remain available.',
        disabled: 'Entity extraction is off.',
        failed: 'Entity extraction failed. Run Backfill entities in Live recommendations to retry.',
      }[res.entity_status] || '';
      dom.manualLiveAlert.className = 'alert alert-success';
      dom.manualLiveAlert.innerHTML = `
        <div style="font-weight:700;margin-bottom:4px;">Article published to Live</div>
        <div style="font-size:0.83rem;">
          <strong>ID</strong> ${escHtml(res.article_id)} · <strong>Dataset</strong> ${escHtml(targetDs)} · ${escHtml(res.duration_ms)} ms<br/>
          The article is searchable. ${escHtml(entityNote)}
        </div>
      `;

      await refreshLiveDbHealth();
      loadRecentLiveJobs();
    } catch (err) {
      dom.manualLiveAlert.className = 'alert alert-danger';
      dom.manualLiveAlert.textContent = `Could not publish the article. ${err.message}`;
    } finally {
      if (dom.manualLiveSubmitBtn) dom.manualLiveSubmitBtn.disabled = false;
    }
  }

  async function handleLivePreprocessing() {
    const jobStartedAt = Date.now();
    const targetDs = dom.liveDsSelect?.value;
    if (!targetDs) {
      showToast('Please select or create a live dataset first.', 'warn');
      return;
    }

    const batchSize = parseInt(dom.livePrepBatch?.value || '64', 10);
    const recomputeAll = !!dom.livePrepRecompute?.checked;
    renderLiveStages(dom.livePrepProgress, 'SCAN');

    if (dom.startLivePrepBtn) {
      dom.startLivePrepBtn.disabled = true;
      dom.startLivePrepBtn.textContent = '⚡ Running Live Preprocessing...';
    }
    if (dom.livePrepProgress) dom.livePrepProgress.classList.remove('hidden');
    if (dom.livePrepStatusText) dom.livePrepStatusText.textContent = `Generating embeddings for dataset "${targetDs}"...`;
    showProgress(dom.livePrepProgressFill, dom.livePrepProgressPct, null);

    try {
      const res = await Api.preprocessLive({ dataset: targetDs, batchSize, recomputeAll });
      showToast(`Started live preprocessing job: ${res.job_id}`, 'info');
      startLiveJobMonitor(res.job_id, targetDs, 'prep', jobStartedAt);
    } catch (err) {
      renderLiveStages(dom.livePrepProgress, 'SCAN', 'failed');
      showToast(`Preprocessing error: ${err.message}`, 'error');
      if (dom.livePrepStatusText) dom.livePrepStatusText.textContent = `Error: ${err.message}`;
      if (dom.startLivePrepBtn) {
        dom.startLivePrepBtn.disabled = false;
        dom.startLivePrepBtn.textContent = '⚡ Run Live Preprocessing';
      }
    }
  }

  // ─── Pipeline Monitors ────────────────────────────────────────────────────
  function startPrecompPipelineMonitor(jobId, dataset) {
    window.GpuDesk?.refresh();
    if (dom.visualizer) dom.visualizer.classList.remove('hidden');
    if (dom.completion) dom.completion.classList.add('hidden');
    if (dom.logWindow) dom.logWindow.innerHTML = '';
    precompLogged.clear();

    dom.visualizer.dataset.state = 'pending';
    showProgress(dom.progressFill, dom.progressPct, null);
    resetPipelineNodes();
    appendPrecompLog(`[Pipeline Started] Task ${jobId} initiated in PostgreSQL.`);

    if (precompPollInterval) clearInterval(precompPollInterval);
    const controls = document.getElementById('cached-job-controls');
    const cancel = document.getElementById('cancel-cached-upload');
    const deviceDetail = document.getElementById('cached-device-detail');
    controls.hidden = currentStudio !== 'cached';
    deviceDetail.textContent = 'Awaiting device status';
    controls.querySelectorAll('[data-device]').forEach(el => el.classList.remove('active'));
    cancel.disabled = false;
    cancel.onclick = async () => {
      cancel.disabled = true;
      try {
        await Api.cancelJob(jobId, dataset);
      } catch (err) {
        cancel.disabled = false;
        showToast(err.message, 'error');
      }
    };
    const started = performance.now();
    let lastStage = 'PARSE';
    let polling = false;
    precompPollInterval = setInterval(async () => {
      if (polling) return;
      polling = true;
      try {
        const job = await Api.jobStatus(jobId, dataset);
        if (jobId !== activePrecompJobId) return;
        dom.visualizer.dataset.state = job.status;
        showProgress(dom.progressFill, dom.progressPct, job.status === 'completed' ? 100 : job.progress_percent);

        const rawMsg = job.message || '';
        if (rawMsg.startsWith('STAGE:')) lastStage = rawMsg.slice(6).split('|')[0];
        const cleanMsg = rawMsg.includes('|') ? rawMsg.split('|')[1] : rawMsg;

        const finished = ['completed', 'failed', 'cancelled'].includes(job.status);
        controls.hidden = job.reverse_strategy !== 'cached' || finished;
        controls.querySelectorAll('[data-device]').forEach(el =>
          el.classList.toggle('active', el.dataset.device === job.inference_device));
        deviceDetail.textContent = ({cpu: 'CPU inference', gpu: 'GPU inference',
          remote_unknown: 'Remote inference · device unreported', unknown: 'Device unreported',
          idle: 'Between model calls'})[job.inference_device] || 'Awaiting device status';
        if (job.error === 'Cancellation requested') {
          cancel.disabled = true;
          deviceDetail.textContent = 'Stopping after the current operation…';
        }
        const elapsed = finished ? job.duration_seconds : (performance.now() - started) / 1000;
        if (dom.statusMsg) dom.statusMsg.textContent = `${cleanMsg} · Elapsed ${formatDuration(elapsed)}`;
        if (!precompLogged.has(cleanMsg)) {
          precompLogged.add(cleanMsg);
          appendPrecompLog(cleanMsg);
        }

        updatePipelineNodes(lastStage, job.status);

        if (job.status === 'completed') {
          clearInterval(precompPollInterval);
          precompPollInterval = null;
          dom.visualizer.querySelectorAll('.pipeline-node').forEach(node => showStage(node, 'Done'));
          if (dom.switchBtn) dom.switchBtn.dataset.completedDataset = dataset;
          const refreshed = job.refreshed_articles || 0;
          appendPrecompLog(`Completed in ${formatDuration(job.duration_seconds)}. ${cleanMsg}`);
          if (refreshed > 0) {
            appendPrecompLog(`🔄 [Reverse Update] Refreshed recommendations for ${refreshed} existing article(s).`);
          }

          if (dom.completion) {
            dom.completion.classList.remove('hidden');
            const summary = document.getElementById('completion-summary-text');
            if (summary) {
              const durStr = formatDuration(job.duration_seconds);
              const whenStr = formatWhen(job.created_at);
              const fileName = job.filename || selectedPrecompFile?.name || 'CSV Batch Upload';
              summary.innerHTML = `
                <div style="margin-bottom:6px;display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
                  <span><strong>📄 File:</strong> ${escHtml(fileName)}</span>
                  <span>&middot;</span>
                  <span><strong>📅 Uploaded:</strong> ${whenStr}</span>
                  <span><strong>Finished:</strong> ${formatWhen(job.updated_at)}</span>
                  <span>&middot;</span>
                  <span class="badge">
                    Time Taken: ${durStr}
                  </span>
                </div>
                <div style="font-size:0.83rem;color:var(--text-secondary);">
                  ${escHtml(cleanMsg)}
                </div>
              `;
            }
          }

          window.refreshReaderAfterIngest?.('cached', dataset);
          showToast('Precomputed Run Finished! Recommendations are ready.', 'success');
          await refreshPrecompDbHealth();
          loadInspectorArticles();
          loadRecentPrecompJobs();
        } else if (job.status === 'cancelled') {
          clearInterval(precompPollInterval);
          precompPollInterval = null;
          showToast('Upload cancelled and rolled back.', 'info');
          loadRecentPrecompJobs();
        } else if (job.status === 'failed') {
          clearInterval(precompPollInterval);
          precompPollInterval = null;
          appendPrecompLog(`❌ [Failed] ${job.error || 'Pipeline encountered an error.'}`);
          showToast(`Pipeline failed: ${job.error}`, 'error');
          loadRecentPrecompJobs();
        }
        if (finished) {
          window.GpuDesk?.refresh();
          if (dom.precompUploadBtn && selectedPrecompFile) dom.precompUploadBtn.disabled = false;
          if (dom.precompDemoBtn) {
            dom.precompDemoBtn.disabled = false;
            dom.precompDemoBtn.textContent = '⚡ Ingest Sample (100 Demo)';
          }
        }
      } catch (e) {
        controls.querySelectorAll('[data-device]').forEach(el => el.classList.remove('active'));
        if (jobId !== activePrecompJobId) return;
        dom.visualizer.dataset.state = 'unavailable';
        deviceDetail.textContent = 'Device status unavailable';
        if (dom.statusMsg) dom.statusMsg.textContent = `Waiting for job status. ${e.message}`;
        console.warn('Precomp poll error:', e);
      } finally {
        polling = false;
      }
    }, 1200);
  }

  function startLiveJobMonitor(jobId, dataset = null, kind = 'csv', startedAt = null) {
    activeLiveJobId = jobId;
    activeLiveDataset = dataset;
    window.GpuDesk?.refresh();
    if (livePollInterval) clearInterval(livePollInterval);
    if (liveTicker) clearInterval(liveTicker);

    const ui = liveUi(kind);
    ui.card.classList.remove('hidden');
    const initialStage = kind === 'prep' ? 'SCAN' : 'PARSE';
    renderLiveStages(ui.card, initialStage);
    const run = {
      startedAt: startedAt || Date.now(),
      lastChangeAt: Date.now(),
      lastBeatAt: Date.now(),
      lastPct: -1,
      lastMsg: '',
      lastStatus: '',
      stage: initialStage,
      misses: 0,
      stuckReason: null,
    };
    liveRuns[jobId] = run;

    const startTime = new Date(run.startedAt).toLocaleTimeString();
    if (ui.start) ui.start.textContent = startTime;
    if (ui.elapsed) ui.elapsed.textContent = '0s';
    if (ui.finishWrap) ui.finishWrap.classList.add('hidden');
    if (ui.stuck) ui.stuck.style.display = 'none';
    if (ui.log) ui.log.innerHTML = '';
    setLiveStuck(run, ui, false);
    appendLiveLog(ui, `▶ Job ${jobId} started in "${dataset || dom.liveDsSelect?.value || 'default'}"`);
    startLiveTicker(jobId, kind);

    let polling = false;
    livePollInterval = setInterval(async () => {
      if (polling) return;
      polling = true;
      let job;
      try {
        job = await Api.jobStatus(jobId, dataset);
        if (liveRuns[jobId] !== run) return;
        run.misses = 0;
      } catch (err) {
        if (liveRuns[jobId] !== run) return;
        // 404 means the job row is gone (server restart / cleared jobs).
        // Report it loudly instead of silently spinning forever.
        ui.card.dataset.state = 'unavailable';
        run.misses += 1;
        if (run.misses >= 3) {
          setLiveStuck(run, ui, true, `job status unavailable (${err.message}) — server may have restarted; click to reset`);
        }
        return;
      } finally {
        polling = false;
      }

      const pct = job.status === 'completed' ? 100 : Math.min(99, liveProgress(job));
      const count = job.total_articles > 0
        ? ` | ${Number(job.processed_articles || 0).toLocaleString()} / ${Number(job.total_articles).toLocaleString()} ${kind === 'prep' ? 'articles processed' : 'vectors ready'}`
        : '';
      const rawMsg = job.message || '';
      let stage = run.stage;
      let detail = rawMsg;
      if (rawMsg.startsWith('STAGE:')) {
        const parts = rawMsg.slice(6).split('|');
        stage = parts[0] || 'PARSE';
        detail = parts[1] || rawMsg;
      }
      run.stage = stage;

      renderLiveStages(ui.card, stage, job.status === 'pending' && rawMsg.startsWith('STAGE:') ? 'processing' : job.status,
        kind === 'prep' && job.status === 'completed' && job.total_articles === 0,
        kind === 'csv' && job.status === 'completed' ? (detail.includes('GLiNER skipped') ? 'Skipped' : detail.includes('GLiNER reused') ? 'Reused' : '') : '');

      const spinnerHtml = `<span class="spinner" style="width:14px;height:14px;border:2px solid var(--border-color);border-top-color:var(--accent-primary);border-radius:50%;animation:spin 0.8s linear infinite;display:inline-block;vertical-align:middle;margin-right:6px;"></span>`;

      showProgress(ui.fill, ui.pct, pct);
      const terminal = ['completed', 'failed', 'cancelled'].includes(job.status);
      if (ui.status && !terminal) {
        ui.status.innerHTML = `${spinnerHtml} <span>${escHtml(detail)}${count}</span>`;
      }

      const statusChanged = job.status !== run.lastStatus;
      if (statusChanged) {
        run.lastStatus = job.status;
        run.lastChangeAt = Date.now();          // pending -> processing is fresh activity
        if (!terminal) setLiveStuck(run, ui, false);
      }
      // ANY non-terminal status counts as activity — a job may stay "pending"
      // in the DB while its worker is actively embedding.
      if (!terminal && (pct !== run.lastPct || detail !== run.lastMsg)) {
        run.lastChangeAt = Date.now();
        run.lastPct = pct;
        run.lastMsg = detail;
        setLiveStuck(run, ui, false);
        appendLiveLog(ui, `[${stage}] ${detail} — ${pct}%`);
      }

      if (terminal) {
        if (livePollInterval) clearInterval(livePollInterval);
        if (liveTicker) clearInterval(liveTicker);
        livePollInterval = null;
        liveTicker = null;
        delete liveRuns[jobId];
        activeLiveJobId = activeLiveDataset = null;
        window.GpuDesk?.refresh();

        const finishedAt = new Date();
        if (ui.finishWrap) ui.finishWrap.classList.remove('hidden');
        if (ui.finish) ui.finish.textContent = finishedAt.toLocaleTimeString();
        if (ui.elapsed) ui.elapsed.textContent = formatDuration((finishedAt - run.startedAt) / 1000);
        if (ui.stuck) ui.stuck.style.display = 'none';

        if (job.status === 'completed') {

          const durStr = formatDuration(job.duration_seconds);
          const whenStr = formatWhen(job.created_at);
          const fileName = job.filename || selectedLiveFile?.name || 'Live Batch Upload';

          const successHtml = `
            <strong>Completed</strong> · ${escHtml(fileName)} · ${whenStr} ·
            <span class="badge">
              Time Taken: ${durStr}
            </span>
            <div style="font-size:0.78rem;color:var(--ink-secondary);margin-top:4px;">
              ${escHtml(detail)}
            </div>
          `;

          if (ui.status) ui.status.innerHTML = successHtml;
          appendLiveLog(ui, `🎉 Completed in ${formatDuration((finishedAt - run.startedAt) / 1000)} — ${detail}`);

          showToast(`Live upload & embedding completed in ${durStr}!`, 'success');

          if (dom.startLivePrepBtn) {
            dom.startLivePrepBtn.disabled = false;
            dom.startLivePrepBtn.textContent = '⚡ Run Live Preprocessing';
          }
          if (dom.liveUploadBtn && selectedLiveFile) dom.liveUploadBtn.disabled = false;

          await refreshLiveDbHealth();
          loadRecentLiveJobs();
          window.refreshReaderAfterIngest?.('live', dataset);

        } else {
          const cancelled = job.status === 'cancelled';
          const message = cancelled ? 'Job cancelled' : `Failed: ${job.error || 'Job failed'}`;
          ui.status.textContent = message;
          appendLiveLog(ui, message);
          showToast(message, cancelled ? 'info' : 'error');
          if (dom.startLivePrepBtn) {
            dom.startLivePrepBtn.disabled = false;
            dom.startLivePrepBtn.textContent = '⚡ Run Live Preprocessing';
          }
          if (dom.liveUploadBtn && selectedLiveFile) dom.liveUploadBtn.disabled = false;
          loadRecentLiveJobs();
        }
      }
    }, 1000);
  }

  function resetPipelineNodes() {
    dom.visualizer.querySelectorAll('.pipeline-node').forEach(node => showStage(node, 'Waiting'));
  }

  function updatePipelineNodes(stage, status) {
    const stageMap = {
      'PARSE':     { curr: 'node-parse',   done: [] },
      'CLEAN':     { curr: 'node-clean',   done: ['node-parse'] },
      'STORAGE':   { curr: 'node-storage', done: ['node-parse', 'node-clean'] },
      'EMBEDDING': { curr: 'node-embed',   done: ['node-parse', 'node-clean', 'node-storage'] },
      'INDEX':     { curr: 'node-rerank',  done: ['node-parse', 'node-clean', 'node-storage', 'node-embed'] },
      'PGVECTOR':  { curr: 'node-rerank',  done: ['node-parse', 'node-clean', 'node-storage', 'node-embed'] },
      'RERANK':    { curr: 'node-rerank',  done: ['node-parse', 'node-clean', 'node-storage', 'node-embed'] },
      'REVERSE':   { curr: 'node-reverse', done: ['node-parse', 'node-clean', 'node-storage', 'node-embed', 'node-rerank'] },
      'COMPLETE':  { curr: null,           done: ['node-parse', 'node-clean', 'node-storage', 'node-embed', 'node-rerank', 'node-reverse'] },
    };

    const conf = stageMap[stage];
    if (!conf) return;
    const current = {pending: 'Queued', failed: 'Failed', cancelled: 'Cancelled', processing: 'Running', running: 'Running'};
    dom.visualizer.querySelectorAll('.pipeline-node').forEach(node => {
      if (conf.done.includes(node.id)) showStage(node, 'Done');
      else if (node.id === conf.curr) showStage(node, current[status] || 'Waiting');
      else showStage(node, 'Waiting');
    });
  }

  // ─── Live progress: activity log, elapsed clock, stuck detection ──────────
  function liveUi(kind) {
    if (kind === 'prep') {
      return {
        card: dom.livePrepProgress, status: dom.livePrepStatusText,
        pct: dom.livePrepProgressPct, fill: dom.livePrepProgressFill,
        start: dom.livePrepTimeStart, elapsed: dom.livePrepTimeElapsed,
        finishWrap: dom.livePrepTimeFinishWrap, finish: dom.livePrepTimeFinish,
        stuck: dom.livePrepStuckBadge, log: dom.livePrepLog,
      };
    }
    return {
      card: dom.liveCsvProgress, status: dom.liveCsvStatusText,
      pct: dom.liveCsvProgressPct, fill: dom.liveCsvProgressFill,
      start: dom.liveCsvTimeStart, elapsed: dom.liveCsvTimeElapsed,
      finishWrap: dom.liveCsvTimeFinishWrap, finish: dom.liveCsvTimeFinish,
      stuck: dom.liveCsvStuckBadge, log: dom.liveCsvLog,
    };
  }

  // A job row can legitimately carry total_articles=0 while the worker is
  // embedding (the message still says "Embedded N / M"). Derive the real
  // percentage so the bar and the stuck detector both see genuine activity.
  function liveProgress(job) {
    if (job.total_articles > 0) return job.progress_percent || 0;
    const m = /Embedded\s+(\d+)\s*\/\s*(\d+)/i.exec(job.message || '');
    if (m && Number(m[2]) > 0) return Math.round((Number(m[1]) / Number(m[2])) * 1000) / 10;
    if (job.status === 'completed') return 100;
    return job.progress_percent || 0;
  }

  function appendLiveLog(ui, msg) {
    if (!ui || !ui.log) return;
    const line = document.createElement('div');
    line.className = 'log-entry';
    line.innerHTML = `<span class="log-time">[${new Date().toLocaleTimeString()}]</span> <span>${escHtml(msg)}</span>`;
    ui.log.appendChild(line);
    while (ui.log.childElementCount > 200) ui.log.removeChild(ui.log.firstChild);
    ui.log.scrollTop = ui.log.scrollHeight;
  }

  function setLiveStuck(run, ui, stuck, reason) {
    if (!ui || !ui.stuck) return;
    ui.stuck.classList.toggle('hidden', !stuck);
    ui.stuck.style.display = stuck ? 'inline-flex' : 'none';
    if (stuck && reason && run.stuckReason !== reason) {
      run.stuckReason = reason;
      appendLiveLog(ui, `⚠ STUCK — ${reason}`);
    }
    if (!stuck) run.stuckReason = null;
  }

  // CLEAN legitimately takes minutes for a 100k-row file and does not report
  // sub-progress, so each stage gets its own patience limit.
  function stuckLimitMs(stage) {
    if (stage === 'EMBED') return 2 * 60 * 1000;    // model load + first batch
    if (stage === 'STORAGE') return 15 * 60 * 1000; // 100k rows in 500-row chunks
    if (stage === 'CLEAN') return 30 * 60 * 1000;   // token budgeting, no sub-progress
    if (stage === 'PARSE') return 5 * 60 * 1000;    // 300+ MB CSV read
    return 5 * 60 * 1000;
  }

  function startLiveTicker(jobId, kind) {
    if (liveTicker) clearInterval(liveTicker);
    liveTicker = setInterval(() => {
      const run = liveRuns[jobId];
      if (!run) return;
      const ui = liveUi(kind);
      if (ui.elapsed) ui.elapsed.textContent = formatDuration((Date.now() - run.startedAt) / 1000);

      const quietMs = Date.now() - run.lastChangeAt;
      if (quietMs >= 20000 && Date.now() - run.lastBeatAt >= 20000) {
        run.lastBeatAt = Date.now();
        appendLiveLog(ui, `⏳ Still running — ${run.stage} stage, no new update for ${formatDuration(quietMs / 1000)}.`);
      }
      if (quietMs > stuckLimitMs(run.stage)) {
        setLiveStuck(run, ui, true, `no update for ${formatDuration(quietMs / 1000)} during ${run.stage}`);
      }
    }, 1000);
  }

  function stopLiveMonitors() {
    if (livePollInterval) clearInterval(livePollInterval);
    if (liveTicker) clearInterval(liveTicker);
    livePollInterval = null;
    liveTicker = null;
    Object.keys(liveRuns).forEach(k => delete liveRuns[k]);
    activeLiveJobId = activeLiveDataset = null;
    ['csv', 'prep'].forEach(k => {
      const ui = liveUi(k);
      if (ui.stuck) ui.stuck.style.display = 'none';
      if (ui.finishWrap) ui.finishWrap.classList.add('hidden');
    });
  }

  async function resetStuckLiveJobs() {
    try {
      const res = await Api.resetStuckJobs();
      stopLiveMonitors();
      showToast(`Cleared ${res.reset_count || 0} stuck jobs. You can retry the upload.`, 'success');
      if (dom.liveCsvProgress) dom.liveCsvProgress.classList.add('hidden');
      if (dom.livePrepProgress) dom.livePrepProgress.classList.add('hidden');
      if (dom.liveUploadBtn && selectedLiveFile) dom.liveUploadBtn.disabled = false;
      if (dom.startLivePrepBtn) {
        dom.startLivePrepBtn.disabled = false;
        dom.startLivePrepBtn.textContent = '⚡ Run Live Preprocessing';
      }
      await refreshLiveDbHealth();
      loadRecentLiveJobs();
    } catch (err) {
      showToast(`Reset failed: ${err.message}`, 'error');
    }
  }

  function appendPrecompLog(msg) {
    if (!dom.logWindow) return;
    const time = new Date().toLocaleTimeString();
    const line = document.createElement('div');
    line.className = 'log-entry';
    line.innerHTML = `<span class="log-time">[${time}]</span> <span>${escHtml(msg)}</span>`;
    dom.logWindow.appendChild(line);
    dom.logWindow.scrollTop = dom.logWindow.scrollHeight;
  }

  function formatWhen(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    if (isNaN(d.getTime())) return '—';
    return d.toLocaleString('en-IN', {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: true,
    });
  }

  function formatDuration(sec) {
    if (sec == null || isNaN(sec)) return '—';
    sec = Math.round(Number(sec) * 10) / 10;
    if (sec < 60) return `${sec}s`;
    const m = Math.floor(sec / 60);
    const remS = Math.round(sec % 60);
    if (m < 60) return `${m}m ${remS.toString().padStart(2, '0')}s`;
    const h = Math.floor(m / 60);
    const remM = m % 60;
    return `${h}h ${remM}m ${remS.toString().padStart(2, '0')}s`;
  }

  // ─── Recent Jobs Loaders ──────────────────────────────────────────────────
  function archiveRefreshDisplay(job) {
    const refreshed = job.refreshed_articles ?? 0;
    const corpus = job.stage_timings?.corpus_size;
    const batch = job.total_articles;
    if (job.reverse_strategy === 'cached' && job.status === 'completed' &&
        Number.isInteger(corpus) && Number.isInteger(batch) && corpus >= batch) {
      // The reverse pass excludes every ID in the cleaned batch, including re-uploads.
      const archive = corpus - batch;
      if (archive === 0) return { percent: '', label: 'No older articles outside this batch' };
      const percent = (100 * refreshed / archive).toFixed(1);
      return { percent: `${percent}%`, label: `${refreshed.toLocaleString()} of ${archive.toLocaleString()} older articles refreshed` };
    }
    return { percent: '', label: `${refreshed} articles refreshed` };
  }

  async function loadRecentPrecompJobs() {
    if (!dom.recentJobsBody) return;
    try {
      const targetDs = dom.precompDsSelect?.value;
      if (!targetDs) return;
      const data = await Api.recentJobs(targetDs, 'cached');
      if (targetDs !== dom.precompDsSelect?.value) return;
      const jobs = data.jobs || [];
      const active = jobs.find(j => j.reverse_strategy === 'cached' && ['pending', 'processing'].includes(j.status));
      if (active && !precompPollInterval) {
        activePrecompJobId = active.id;
        startPrecompPipelineMonitor(active.id, targetDs);
      }
      const summary = data.summary || {};

      const summaryEls = {
        uploads:   document.getElementById('summary-uploads'),
        articles:  document.getElementById('summary-articles'),
        refreshed: document.getElementById('summary-refreshed'),
        failed:    document.getElementById('summary-failed'),
      };
      if (summaryEls.uploads)   summaryEls.uploads.textContent   = summary.total_jobs ?? jobs.length;
      if (summaryEls.articles)  summaryEls.articles.textContent  = (summary.articles_ingested || 0).toLocaleString();
      if (summaryEls.refreshed) summaryEls.refreshed.textContent = (summary.refreshed_articles || 0).toLocaleString();
      if (summaryEls.failed)    summaryEls.failed.textContent    = summary.failed_jobs || 0;

      if (!jobs.length) {
        dom.recentJobsBody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:14px;">No precomputed runs recorded yet.</td></tr>';
        return;
      }

      dom.recentJobsBody.innerHTML = jobs.map(job => {
        const badgeClass = job.status === 'completed' ? 'ready' : (job.status === 'failed' ? 'error' : 'warning');
        const refreshed = job.refreshed_articles || 0;
        const articlesCell = job.status === 'completed' ? `${job.total_articles}` : `${job.processed_articles}/${job.total_articles || '?'}`;
        const durationStr = formatDuration(job.duration_seconds);
        const reverseMs = job.stage_timings?.reverse_ms;
        const reverseTime = reverseMs == null ? 'Not recorded' : formatDuration(reverseMs / 1000);
        const archiveRefresh = archiveRefreshDisplay(job);
        const uploadDate = formatWhen(job.created_at);
        const fileName = job.filename || 'Direct Batch Upload';

        return `
          <tr>
            <td>
              <div style="font-weight:600;font-size:0.79rem;color:var(--text-primary);white-space:nowrap;">${uploadDate}</div>
              ${job.status === 'completed' ? `<div>Finished ${formatWhen(job.updated_at)}</div>` : ''}
            </td>
            <td>
              <div class="job-file" style="font-weight:700;color:var(--text-primary);display:flex;align-items:center;gap:6px;">
                <span>📄</span> ${escHtml(fileName)}
              </div>
              <div class="job-id" style="font-size:0.7rem;color:var(--text-muted);font-family:var(--font-mono);">${escHtml(job.id)}</div>
              <div style="font-size:0.7rem;color:var(--text-secondary);margin-top:2px;">Cached shortlist reverse</div>
            </td>
            <td><strong>${articlesCell}</strong></td>
            <td>
              <span class="badge">
                ${durationStr}
              </span>
              <div style="font-size:0.7rem;color:var(--text-secondary);margin-top:4px;">
                Forward: ${job.stage_timings?.rerank_ms == null ? 'not recorded' : formatDuration(job.stage_timings.rerank_ms / 1000)}<br>
                ${job.stage_timings?.reverse_scored_pairs == null ? '' : `Pairs: ${job.stage_timings.reverse_scored_pairs} scored / ${job.stage_timings.reverse_reused_pairs || 0} reused`}
              </div>
            </td>
            <td>
              <strong style="white-space:nowrap">${reverseTime}${archiveRefresh.percent ? ` · ${archiveRefresh.percent}` : ''}</strong>
              ${job.reverse_estimate_seconds == null ? '' : `<div>Estimate: ${formatDuration(job.reverse_estimate_seconds)}</div>`}
              <div class="job-refresh-count ${refreshed > 0 ? '' : 'zero'}">${archiveRefresh.label}</div>
            </td>
            <td><span class="stat-badge ${badgeClass}">${job.status}</span></td>
            <td>
              <button type="button" class="btn btn-secondary btn-inspect-job-mon" data-id="${job.id}" style="font-size:0.72rem;padding:3px 8px;">
                📊 Telemetry
              </button>
            </td>
          </tr>
        `;
      }).join('');

      dom.recentJobsBody.querySelectorAll('.btn-inspect-job-mon').forEach(btn => {
        btn.addEventListener('click', () => {
          if (window.setAppRole) {
            window.setAppRole('monitor');
            setTimeout(() => {
              if (window.Monitoring && typeof window.Monitoring.refreshAll === 'function') {
                window.Monitoring.refreshAll();
              }
            }, 100);
          }
        });
      });
    } catch (e) {
      console.warn('Recent precomp jobs warning:', e);
    }
  }

  async function loadRecentLiveJobs() {
    if (!dom.liveJobsBody) return;
    try {
      const targetDs = dom.liveDsSelect?.value;
      if (!targetDs) {
        dom.liveJobsBody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:14px;">Select or create a live dataset above.</td></tr>';
        return;
      }
      const data = await Api.recentJobs(targetDs, 'live');
      const jobs = data.jobs || [];

      if (!jobs.length) {
        dom.liveJobsBody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:14px;">No live ingestion jobs in this dataset yet.</td></tr>';
        return;
      }

      dom.liveJobsBody.innerHTML = jobs.map(job => {
        const badgeClass = job.status === 'completed' ? 'ready' : (job.status === 'failed' ? 'error' : 'warning');
        const durationStr = formatDuration(job.duration_seconds);
        const uploadDate = formatWhen(job.created_at);
        const fileName = job.filename || 'Live Fast Batch Upload';
        const throughput = (job.total_articles && job.duration_seconds)
          ? `${(job.total_articles / Math.max(job.duration_seconds, 0.01)).toFixed(1)} art/s`
          : '—';

        return `
          <tr>
            <td>
              <div style="font-weight:600;font-size:0.79rem;color:var(--text-primary);white-space:nowrap;">${uploadDate}</div>
            </td>
            <td>
              <div class="job-file" style="font-weight:600;color:var(--ink-primary);">
                ${escHtml(fileName)}
              </div>
              <div class="job-id" style="font-size:0.7rem;color:var(--ink-muted);font-family:var(--font-mono);">${escHtml(job.id)}</div>
            </td>
            <td><strong>${job.processed_articles || job.total_articles || 0}</strong></td>
            <td>
              <span class="badge">${durationStr}</span>
            </td>
            <td><span style="color:var(--status-success);font-weight:600;font-size:0.78rem;">${throughput}</span></td>
            <td><span class="stat-badge ${badgeClass}">${job.status}</span></td>
            <td>
              <button type="button" class="btn btn-secondary btn-inspect-live-mon" data-id="${job.id}" style="font-size:0.72rem;padding:3px 8px;">
                📊 Telemetry
              </button>
            </td>
          </tr>
        `;
      }).join('');

      dom.liveJobsBody.querySelectorAll('.btn-inspect-live-mon').forEach(btn => {
        btn.addEventListener('click', () => {
          if (window.setAppRole) {
            window.setAppRole('monitor');
            setTimeout(() => {
              if (window.Monitoring && typeof window.Monitoring.refreshAll === 'function') {
                window.Monitoring.refreshAll();
              }
            }, 100);
          }
        });
      });
    } catch (e) {
      console.warn('Recent live jobs warning:', e);
    }
  }

  // ─── Inspector Logic ──────────────────────────────────────────────────────
  async function loadInspectorArticles() {
    if (!dom.inspectorSelect) return;
    try {
      const targetDs = dom.precompDsSelect?.value;
      if (!targetDs) return;
      const placeholder = document.createElement('option');
      placeholder.value = '';
      placeholder.textContent = `-- Choose an article to inspect precomputed recs --`;
      dom.inspectorSelect.innerHTML = '';
      dom.inspectorSelect.appendChild(placeholder);

      const perPage = 100;
      let page = 1;
      let count = 0;
      while (page <= 5) {
        const data = await Api.articles({ page, perPage, sort: 'date', dataset: targetDs });
        const arts = data.articles || [];
        arts.forEach(art => {
          const opt = document.createElement('option');
          opt.value = art.id;
          opt.textContent = `[${art.section || 'General'}] ${art.title.slice(0, 80)}`;
          dom.inspectorSelect.appendChild(opt);
        });
        count += arts.length;
        if (arts.length < perPage) break;
        page += 1;
      }
      placeholder.textContent = `-- Choose an article to inspect precomputed recs (${count}) --`;
    } catch (e) {
      console.warn('Inspector list warning:', e);
    }
  }

  async function inspectArticle(articleId) {
    if (!dom.inspectorCandidatesList) return;
    dom.inspectorCandidatesList.innerHTML = '<div style="text-align:center;padding:24px;color:var(--text-secondary);">Fetching precomputed recommendations from PostgreSQL…</div>';
    if (dom.inspectorSourceBox) dom.inspectorSourceBox.style.display = 'none';
    if (dom.inspectorActions) dom.inspectorActions.style.display = 'none';

    try {
      const targetDs = dom.precompDsSelect?.value;
      if (!targetDs) return;
      const res = await Api.precomputedRecs(articleId, 10, targetDs);
      const recs = res.recommendations || [];
      const sourceArt = res.source_article || null;

      if (!recs.length) {
        dom.inspectorCandidatesList.innerHTML = '';
        if (dom.inspectorEmpty) dom.inspectorEmpty.classList.remove('hidden');
        return;
      }

      if (dom.inspectorEmpty) dom.inspectorEmpty.classList.add('hidden');
      if (dom.inspectorActions) dom.inspectorActions.style.display = 'block';

      if (window.Evaluator && window.Evaluator.renderReviewGroup) {
        dom.inspectorCandidatesList.innerHTML = '';
        const group = window.Evaluator.renderReviewGroup(sourceArt, recs, {
          pipeline: res.model_version || '384d',
          metadata: res.scoring_metadata || null,
          openFirst: 2,
        });
        dom.inspectorCandidatesList.appendChild(group);
      }
    } catch (err) {
      dom.inspectorCandidatesList.innerHTML = `<div style="color:var(--color-danger);text-align:center;padding:24px;">Failed to fetch recommendations: ${err.message}</div>`;
    }
  }

  return {
    init,
    refreshDbHealth: refreshPrecompDbHealth,
    refreshPrecompDbHealth,
    refreshLiveDbHealth,
    inspectArticle,
    loadPrecomputedDatasets,
    loadLiveDatasets,
    route,
  };
})();

window.Editor = Editor;
