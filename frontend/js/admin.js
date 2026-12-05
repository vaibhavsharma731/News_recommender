const AdminControl = (() => {
  const TOKEN_KEY = 'newsrec_admin_token';
  let timer = null;
  let sessionAuthenticated = false;

  const el = id => document.getElementById(id);
  const token = () => sessionStorage.getItem(TOKEN_KEY) || '';
  const money = value => Number.isFinite(Number(value)) ? `$${Number(value).toFixed(2)}` : 'Unavailable';
  const state = (node, text, online = null) => {
    if (!node) return;
    node.textContent = text;
    if (online !== null) node.dataset.online = String(online);
  };
  const rdsLabel = status => ({
    available: ['Online', true],
    stopped: ['Offline · Stopped', false],
    starting: ['Starting…', false],
    stopping: ['Stopping…', false],
    rebooting: ['Restarting…', false],
    backing_up: ['Online · Backing up', true],
  })[String(status || '').replace('-', '_')] || [status || 'Unknown', false];

  function setUnlockedUi(unlocked) {
    sessionAuthenticated = Boolean(unlocked);
    el('admin-login')?.classList.toggle('hidden', sessionAuthenticated);
    el('admin-dashboard')?.classList.toggle('hidden', !sessionAuthenticated);
  }

  function applySettingsSection(section = 'all') {
    document.querySelectorAll('.settings-nav-btn[data-settings-sec]').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.settingsSec === section);
    });
    document.querySelectorAll('[data-settings-panel]').forEach(panel => {
      const show = section === 'all' || panel.dataset.settingsPanel === section;
      panel.classList.toggle('hidden', !show);
    });
  }

  async function refreshModelsAndDiagnostics() {
    try {
      const [details, health] = await Promise.all([
        Api.modelDetails().catch(() => null),
        Api.monitoringHealth().catch(() => null),
      ]);
      if (details) {
        const emb = details.embedder || {};
        const rr = details.reranker || {};
        state(el('settings-emb-state'), `${emb.state || 'off'} · ${emb.device || 'cpu'}`);
        state(el('settings-rerank-state'), `${rr.state || 'off'} · ${rr.device || 'cpu'}`);
        const disabled = details.neural_enabled === false;
        if (el('settings-emb-load')) el('settings-emb-load').disabled = disabled;
        if (el('settings-rerank-load')) el('settings-rerank-load').disabled = disabled;
        if (el('settings-emb-unload')) el('settings-emb-unload').disabled = emb.state !== 'ready';
        if (el('settings-rerank-unload')) el('settings-rerank-unload').disabled = rr.state !== 'ready';
      }
      if (health) {
        const activeCount = Number(health.active_job_count || 0);
        el('admin-rds-active-jobs-warn')?.classList.toggle('hidden', activeCount === 0);
        const diag = el('settings-diagnostics-body');
        if (diag) {
          diag.innerHTML = `
            <div><dt>Environment</dt><dd>${escHtml(health.environment || '—')}</dd></div>
            <div><dt>PostgreSQL Service</dt><dd>${escHtml(health.services?.postgresql?.status || 'Unknown')}</dd></div>
            <div><dt>Active Processing Jobs</dt><dd>${activeCount}</dd></div>
            <div><dt>Last Checked</dt><dd>${health.checked_at ? new Date(health.checked_at).toLocaleTimeString() : '—'}</dd></div>
          `;
        }
      }
    } catch (_) {}
  }

  async function refresh(refreshBilling = false) {
    try {
      const data = await Api.adminStatus(token(), refreshBilling);
      setUnlockedUi(true);
      el('admin-auth-error').textContent = '';

      const local = ConnectionManager.profile() === 'local';
      state(el('admin-backend-state'), local ? 'Local · Online' : 'AWS · Online', true);
      el('admin-active-connection').textContent = local ? 'Local backend → Local PostgreSQL' : 'Render backend → AWS RDS';

      const rds = data.rds || {};
      const [label, labelOnline] = rdsLabel(rds.status);
      state(el('admin-rds-state'), label, labelOnline);
      el('admin-rds-detail').textContent = rds.error
        ? `Status unavailable: ${rds.error}`
        : `${rds.instance_id || 'RDS'} · ${rds.class || 'unknown class'} · ${rds.storage_gb || '?'} GB · ${label}`;
      const startButton = el('admin-rds-start');
      const stopButton = el('admin-rds-stop');
      startButton.disabled = ['available', 'starting', 'backing-up'].includes(rds.status);
      stopButton.disabled = ['stopped', 'stopping'].includes(rds.status);
      startButton.textContent = rds.status === 'available' ? 'Already running' : rds.status === 'starting' ? 'Starting…' : 'Start AWS RDS';
      stopButton.textContent = rds.status === 'stopped' ? 'Already stopped' : rds.status === 'stopping' ? 'Stopping…' : 'Stop AWS RDS';
      el('admin-rds-restart-note').textContent = rds.automatic_restart_at
        ? ` AWS currently plans to restart it on ${new Date(rds.automatic_restart_at).toLocaleString()}.`
        : '';

      const worker = data.worker || {};
      state(el('admin-worker-state'), worker.online ? `Online · ${worker.device || 'GPU'}` : 'Offline', Boolean(worker.online));
      el('admin-worker-detail').textContent = worker.online
        ? `Worker online on ${worker.device || 'remote device'}.`
        : `Worker offline${worker.error ? `: ${worker.error}` : '.'}`;

      const credits = data.credits || {};
      state(el('admin-credit-state'), credits.available ? money(credits.remaining) : 'Unavailable', credits.available);
      el('admin-credit-remaining').textContent = credits.available ? money(credits.remaining) : 'Unavailable';
      el('admin-credit-expiry').textContent = credits.expires_at ? new Date(credits.expires_at).toLocaleDateString() : 'Unavailable';
      const costs = data.costs || {};
      el('admin-rds-cost').textContent = costs.available ? money(costs.rds_total_to_date) : 'Unavailable';
      el('admin-cost-kind-badge')?.classList.toggle('hidden', !costs.estimated);
      const checkedAt = costs.checked_at || credits.checked_at || data.checked_at;
      el('admin-billing-freshness').textContent = checkedAt
        ? `Checked ${new Date(checkedAt).toLocaleString()}${data.from_cache ? ' · cached up to 15 min' : ' · refreshed from AWS'}${costs.estimated ? ' · includes AWS estimated charges' : ' · billed charges only'}. Cost Explorer may lag several hours.`
        : 'Billing freshness unavailable.';
      const billingErrors = [credits.error && `Credits: ${credits.error}`, costs.error && `Costs: ${costs.error}`].filter(Boolean);
      el('admin-billing-error').textContent = billingErrors.join(' ');
      await refreshModelsAndDiagnostics();
      return true;
    } catch (err) {
      if (String(err.message || '').includes('401') || String(err.message || '').toLowerCase().includes('token')) {
        setUnlockedUi(false);
      }
      el('admin-auth-error').textContent = `Status unavailable: ${err.message}`;
      return false;
    }
  }

  async function rdsAction(action) {
    if (action === 'stop' && !window.confirm('Stop AWS RDS now? Reader features using RDS will be offline until it starts again.')) return;
    const message = el('admin-action-message');
    message.textContent = `${action === 'start' ? 'Starting' : 'Stopping'} RDS…`;
    try {
      const result = await Api.adminRdsAction(token(), action);
      message.textContent = `RDS is ${result.status}. Status will refresh automatically.`;
      await refresh(false);
    } catch (err) { message.textContent = err.message; }
  }

  async function connectWorker() {
    const message = el('admin-action-message');
    const url = el('admin-worker-url').value.trim();
    message.textContent = 'Testing remote worker health and embedding endpoint…';
    try {
      await Api.adminConnectWorker(token(), url);
      message.textContent = 'Remote GPU model worker connected.';
      await refresh(false);
      window.refreshModelStatus?.();
    } catch (err) { message.textContent = err.message; }
  }

  async function runSettingsModelAction(fn, label) {
    const message = el('admin-action-message');
    if (message) message.textContent = `${label}…`;
    try {
      await fn();
      if (message) message.textContent = `${label} completed.`;
      UI.showToast(label, 'success');
      await refreshModelsAndDiagnostics();
      window.refreshModelStatus?.();
    } catch (err) {
      if (message) message.textContent = err.message;
      UI.showToast(err.message, 'warn');
    }
  }

  function init() {
    document.querySelectorAll('.settings-nav-btn[data-settings-sec]').forEach(btn => {
      btn.addEventListener('click', () => applySettingsSection(btn.dataset.settingsSec));
    });
    el('admin-unlock')?.addEventListener('click', async () => {
      const entered = (el('admin-token')?.value || '').trim();
      try {
        await Api.adminLoginSession(entered);
        sessionStorage.removeItem(TOKEN_KEY);
        if (el('admin-token')) el('admin-token').value = '';
        el('admin-auth-error').textContent = '';
        setUnlockedUi(true);
        await refresh(true);
        UI.showToast('Owner session unlocked via secure cookie.', 'success');
      } catch (err) {
        sessionStorage.removeItem(TOKEN_KEY);
        el('admin-auth-error').textContent = err.message;
      }
    });
    el('admin-lock-btn')?.addEventListener('click', async () => {
      try { await Api.adminLogoutSession(); } catch (_) {}
      sessionStorage.removeItem(TOKEN_KEY);
      setUnlockedUi(false);
      UI.showToast('Owner session locked.', 'info');
    });
    el('admin-token')?.addEventListener('keydown', event => { if (event.key === 'Enter') el('admin-unlock').click(); });
    el('admin-refresh')?.addEventListener('click', () => refresh(true));
    el('admin-change-connection')?.addEventListener('click', () => ConnectionManager.show(true));
    el('admin-rds-start')?.addEventListener('click', () => rdsAction('start'));
    el('admin-rds-stop')?.addEventListener('click', () => rdsAction('stop'));
    el('admin-worker-connect')?.addEventListener('click', connectWorker);
    el('settings-emb-load')?.addEventListener('click', () => runSettingsModelAction(Api.loadEmbedder, 'Load Embedder'));
    el('settings-emb-unload')?.addEventListener('click', () => runSettingsModelAction(Api.unloadEmbedder, 'Unload Embedder'));
    el('settings-rerank-load')?.addEventListener('click', () => runSettingsModelAction(Api.loadReranker, 'Load Cross-Encoder'));
    el('settings-rerank-unload')?.addEventListener('click', () => runSettingsModelAction(Api.unloadReranker, 'Unload Cross-Encoder'));
    el('init-db-btn')?.addEventListener('click', async () => {
      const msg = el('admin-action-message');
      if (msg) msg.textContent = 'Verifying PostgreSQL schema…';
      try {
        await Api.dbInit();
        if (msg) msg.textContent = 'PostgreSQL schema verified and ready.';
        showToast('PostgreSQL schema verified.', 'success');
      } catch (err) {
        if (msg) msg.textContent = err.message;
        showToast(err.message, 'error');
      }
    });
    el('clear-db-btn')?.addEventListener('click', async () => {
      const ds = (typeof State !== 'undefined' && State.get().activeDataset) || 'default';
      if (!window.confirm(`Clear all stored articles and recommendations in active dataset "${ds}"?`)) return;
      const msg = el('admin-action-message');
      if (msg) msg.textContent = `Clearing dataset ${ds}…`;
      try {
        await Api.dbClear(ds);
        if (msg) msg.textContent = `Cleared active dataset: ${ds}`;
        showToast(`Cleared dataset: ${ds}`, 'success');
        window.Editor?.refreshDbHealth?.();
      } catch (err) {
        if (msg) msg.textContent = err.message;
        showToast(err.message, 'error');
      }
    });
  }

  async function activate() {
    try {
      const sess = await Api.adminSessionStatus();
      if (sess?.authenticated || token()) {
        setUnlockedUi(true);
        await refresh(false);
      } else {
        setUnlockedUi(false);
      }
    } catch (_) {
      if (token()) {
        setUnlockedUi(true);
        await refresh(false);
      }
    }
    clearInterval(timer);
    timer = setInterval(() => {
      if (sessionAuthenticated && !document.hidden) refresh(false);
    }, 30000);
  }

  function deactivate() { clearInterval(timer); timer = null; }
  return {init, activate, deactivate};
})();
