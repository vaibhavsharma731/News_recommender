const AdminControl = (() => {
  const TOKEN_KEY = 'newsrec_admin_token';
  let timer = null;
  let cachedStoreId = null;
  const unlocked = () => Boolean(token());
  function access() {
    window.GpuDesk?.access(unlocked());
    el('admin-dashboard').classList.toggle('hidden', !unlocked());
    el('admin-login').open = !unlocked();
    el('admin-refresh').hidden = !unlocked();
    el('desk-access-scope').hidden = unlocked();
    if (unlocked()) window.GpuDesk?.focusSettings();
  }

  const el = id => document.getElementById(id);
  const token = () => sessionStorage.getItem(TOKEN_KEY) || '';
  const money = value => Number.isFinite(Number(value)) ? `$${Number(value).toFixed(2)}` : 'Unavailable';
  const state = (node, text, online = null) => {
    if (!node) return;
    node.textContent = text;
    node.dataset.online = online == null ? 'unknown' : String(online);
  };
  const rdsLabel = status => ({
    available: ['Online', true],
    stopped: ['Offline · Stopped', false],
    starting: ['Starting…', 'pending'],
    stopping: ['Stopping…', 'pending'],
    rebooting: ['Restarting…', 'pending'],
    backing_up: ['Online · Backing up', true],
  })[String(status || '').replace('-', '_')] || [status || 'Unknown', null];

  async function refreshStorage() {
    el('admin-live-storage-label').textContent = 'Primary PostgreSQL';
    const meter = el('admin-storage-meter');
    const mb = bytes => (bytes / 1e6).toLocaleString(undefined, {maximumFractionDigits: 1});
    try {
      const {stores, cached_store_id, free_plan_limit_bytes: limit} = await Api.storageStatus();
      cachedStoreId = cached_store_id;
      el('admin-verify-cached').hidden = !cachedStoreId;
      el('admin-split-note').hidden = !cachedStoreId;
      el('admin-cached-link').hidden = !cachedStoreId;
      const cached = stores.supabase;
      el('admin-cached-storage-label').textContent = 'Separate Precompute store';
      el('admin-create-cached').textContent = cachedStoreId ? 'Precompute · Separate' : 'Precompute · Primary';
      el('admin-create-live').textContent = 'Live · Primary';
      el('admin-create-cached-title').textContent = 'Create a precomputed dataset';
      el('admin-create-live-title').textContent = 'Create a live dataset';
      el('admin-create-cached-submit').textContent = el('admin-create-live-submit').textContent = 'Create dataset';
      meter.hidden = cached.state !== 'online';
      if (!meter.hidden) meter.value = 100 * cached.used_bytes / limit;
      el('admin-cached-storage').textContent = cached.state === 'online'
        ? `${mb(cached.used_bytes)} MB used · ${mb(limit)} MB Free allowance`
        : cached.state === 'unconfigured' ? 'Not configured' : 'Unreachable';
      el('admin-live-storage').textContent = stores.primary.state === 'online' ? `${mb(stores.primary.used_bytes)} MB used` : 'Unreachable';
      el('admin-storage-routing').textContent = cachedStoreId
        ? 'Precompute uses a separate store. Live and Live V2-C use the primary database.'
        : 'All three pipelines use the primary database.';
    } catch {
      cachedStoreId = null;
      el('admin-verify-cached').hidden = true;
      meter.hidden = true;
      el('admin-cached-storage').textContent = el('admin-live-storage').textContent = 'Unavailable';
      el('admin-storage-routing').textContent = 'Unable to check database configuration.';
    }
  }

  let setupVersion = 0;
  let creating = false;
  let localBuild = false;

  function articleCount(value) {
    return Number.isInteger(value) ? value.toLocaleString('en-IN') : 'Unavailable';
  }
  async function refreshCorpus(created = false, preferred, catalog) {
    if (creating) return;
    const version = ++setupVersion;
    const start = el('admin-init-v2c'), next = el('admin-v2c-next');
    const note = el('admin-v2c-note'), storage = el('admin-v2c-storage');
    const picker = el('admin-v2c-dataset');
    start.disabled = el('admin-create-v2c-submit').disabled = true;
    next.hidden = true;
    try {
      const config = await Api.databaseConfig();
      const databases = config.v2c && await (catalog || Api.v2cDatasets(true));
      if (config.v2c && !databases) throw new Error('Database list unavailable. Refresh to retry.');
      const choices = databases?.datasets || [];
      if (version !== setupVersion) return;
      const wanted = preferred || picker.value || window.V2C?.dataset();
      picker.replaceChildren(...choices.map(d => new Option(d.name + ' · ' + d.id, d.id)));
      if (choices.some(d => d.id === wanted)) picker.value = wanted;
      picker.disabled = !choices.length;
      if (!choices.length) picker.add(new Option('No databases yet', ''));
      const info = config.v2c ? await Api.v2cStatus(picker.value || 'v2c') : null;
      if (version !== setupVersion) return;
      el('admin-create-v2c-submit').disabled = !info?.can_initialize;
      const count = choices.find(d => d.id === picker.value)?.article_count;
      const stored = count == null ? 'Count unavailable' : articleCount(count) + (count === 1 ? ' article' : ' articles');
      el('admin-v2c-schema').textContent = info?.initialized ? info.schema + ' · ' + stored : '';
      localBuild = Boolean(info?.can_build);
      const prepared = info?.initialized && !info.needs_index;
      start.textContent = info?.needs_index ? 'Prepare V2-C index' : 'Prepare default database';
      start.hidden = Boolean(prepared);
      start.disabled = !info?.can_initialize || prepared;
      next.hidden = !info || info.compatible === false || (!info.ready && (!info.can_initialize || !prepared));
      next.textContent = info?.ready ? 'Open V2-C' : 'Open Computation';
      next.dataset.ready = String(!!info?.ready);
      if (!info) {
        storage.textContent = 'Disabled';
        note.textContent = 'Enable NEWSREC_V2C_ENABLED=1 on this backend to use V2-C.';
      } else if (info.compatible === false) {
        storage.textContent = stored + ' · incompatible';
        note.textContent = info.reason;
      } else if (info.ready) {
        storage.textContent = picker.value + ' · ' + stored;
        note.textContent = 'The index is published. You can run recommendations now.';
      } else {
        storage.textContent = info.initialized ? picker.value + ' · ' + stored + ' · unpublished' : 'Not created';
        const state = created ? 'Corpus created. ' : info.initialized ? 'Corpus exists. ' : '';
        note.textContent = state + (!info.can_initialize
          ? 'Read-only backend. Use a writable local backend or enable full Kaggle jobs and V2-C writes on this server.'
          : !prepared ? 'Prepare the empty corpus and its search index before importing articles.'
          : localBuild ? 'Use Computation → Backend processing to import a CSV or refresh event groups.'
            : 'In Computation → Full Kaggle job, check database access before running the V2-C CSV.');
      }
    } catch (err) {
      if (version !== setupVersion) return;
      next.hidden = true;
      storage.textContent = 'Unavailable';
      note.textContent = 'Cannot check V2-C. ' + err.message;
    }
  }

  async function createCorpus() {
    if (creating || el('admin-init-v2c').disabled) return;
    creating = true;
    ++setupVersion;
    el('admin-init-v2c').disabled = true;
    el('admin-v2c-note').textContent = 'Preparing V2-C on the primary database…';
    try {
      await Api.initializeV2c(el('admin-v2c-dataset').value || 'v2c');
    } catch (err) {
      el('admin-v2c-note').textContent = err.message;
      el('admin-init-v2c').disabled = false;
      return;
    } finally {
      creating = false;
    }
    await Promise.all([refreshCorpus(true), refreshStorage(), refreshDatasets()]);
  }

  function bindCreation() {
    const cards = {cached: 'create-dataset-form-card', live: 'create-live-dataset-form-card', v2c: 'create-v2c-form-card'};
    function show(which) {
      for (const [key, id] of Object.entries(cards)) {
        el(id).classList.toggle('hidden', key !== which);
        el(id).style.display = key === which ? 'block' : 'none';
        el('admin-create-' + key).setAttribute('aria-expanded', String(key === which));
      }
      if (which === 'v2c') refreshCorpus();
    }
    Object.keys(cards).forEach(key => el('admin-create-' + key).addEventListener('click', () => show(key)));
    for (const id of ['admin-v2c-close', 'btn-cancel-create-ds', 'btn-cancel-create-live-ds']) {
      el(id).addEventListener('click', () => show(null));
    }
    el('admin-init-v2c').addEventListener('click', createCorpus);
    el('admin-v2c-dataset').onchange = () => refreshCorpus();
    el('create-v2c-dataset-form').onsubmit = async event => {
      event.preventDefault();
      if (creating || el('admin-create-v2c-submit').disabled) return;
      const result = el('admin-v2c-result');
      const id = el('new-v2c-id').value.trim();
      creating = true;
      ++setupVersion;
      el('admin-create-v2c-submit').disabled = el('admin-v2c-dataset').disabled = true;
      el('admin-v2c-next').hidden = true;
      result.textContent = 'Creating database…';
      try {
        await Api.createV2c({id, name:el('new-v2c-name').value.trim(), description:el('new-v2c-desc').value.trim()});
        result.textContent = 'Created ' + id + '. Select Open Computation below to import a CSV.';
        el('create-v2c-dataset-form').reset();
        window.V2C.select(id);
        creating = false;
        await Promise.all([refreshCorpus(true, id), refreshStorage(), refreshDatasets(), window.GpuDesk.refresh()]);
      } catch (err) {
        result.textContent = err.message;
        creating = false;
        await refreshCorpus();
      }
    };
    el('admin-v2c-next').addEventListener('click', async event => {
      const id = el('admin-v2c-dataset').value;
      window.V2C.select(id);
      if (event.currentTarget.dataset.ready === 'true') await window.setAppRole('v2c');
      else await window.GpuDesk.openData(localBuild ? 'backend' : 'kaggle', 'v2c', id);
    });
  }

  async function refreshDatasets(catalog) {
    const body = el('admin-datasets-body');
    if (!body) return;
    try {
      const response = await Api.listDatasets();
      body.replaceChildren();
      const v2c = await (catalog || Api.v2cDatasets(true)).catch(() => null);
      const datasets = [...(response.datasets || []), ...(v2c?.datasets || []).map(d => ({...d, pipeline_type:'v2c'}))];
      if (!datasets.length) {
        const row = body.insertRow();
        const cell = row.insertCell();
        cell.colSpan = 4;
        cell.textContent = 'No datasets created yet.';
      }
      for (const dataset of datasets) {
        const row = body.insertRow();
        const name = row.insertCell();
        const title = document.createElement('strong');
        title.textContent = dataset.name || dataset.id;
        const id = document.createElement('div');
        id.className = 'job-id';
        id.textContent = dataset.id;
        name.append(title, id);
        if (dataset.pipeline_type === 'v2c') {
          row.insertCell().textContent = 'Primary · Live V2-C';
          row.insertCell().textContent = articleCount(dataset.article_count);
          const use = document.createElement('button');
          use.className = 'btn btn-sm';
          use.textContent = 'Open';
          use.onclick = () => {
            window.V2C.select(dataset.id);
            window.setAppRole('v2c');
          };
          row.insertCell().append(use);
          continue;
        }
        const store = (dataset.database_store === 'supabase' ? 'Supabase' : 'Primary') +
          (dataset.pipeline_type === 'live' ? ' · Live' : ' · Precompute');
        row.insertCell().textContent = store;
        row.insertCell().textContent = Number(dataset.article_count || 0).toLocaleString();
        const action = row.insertCell();
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'btn btn-sm admin-danger';
        button.textContent = dataset.is_protected ? 'Protected' : 'Delete';
        button.disabled = Boolean(dataset.is_protected);
        if (!button.disabled) button.addEventListener('click', async () => {
          if (!window.confirm(`Permanently delete "${dataset.name || dataset.id}" from ${store}? This removes all of its articles and recommendations.`)) return;
          button.disabled = true;
          try {
            await Api.deleteDataset(dataset.id);
            el('admin-action-message').textContent = `Deleted ${dataset.name || dataset.id} from ${store}.`;
            await refreshDatasets();
            await Promise.all([window.Editor?.loadPrecomputedDatasets?.(), window.Editor?.loadLiveDatasets?.()]);
          } catch (err) {
            button.disabled = false;
            el('admin-action-message').textContent = err.message;
          }
        });
        action.append(button);
      }
      if (response.unavailable_stores?.length) {
        const row = body.insertRow();
        const cell = row.insertCell();
        cell.colSpan = 4;
        cell.textContent = `Unavailable database: ${response.unavailable_stores.join(', ')}.`;
      }
    } catch (err) {
      body.replaceChildren();
      const row = body.insertRow();
      const cell = row.insertCell();
      cell.colSpan = 4;
      cell.textContent = `Could not load datasets: ${err.message}`;
    }
  }

  async function refresh(refreshBilling = false) {
    if (!unlocked()) return false;
    const refreshButton = el('admin-refresh');
    refreshButton.setAttribute('aria-busy', 'true');
    try {
      const catalog = Api.v2cDatasets(true).catch(() => null);
      const [control] = await Promise.allSettled([Api.adminStatus(token(), refreshBilling),
        refreshStorage(), refreshDatasets(catalog), refreshCorpus(false, undefined, catalog)]);
      if (control.status === 'rejected') throw control.reason;
      const data = control.value;
      el('admin-dashboard').removeAttribute('data-stale');
      el('admin-auth-error').textContent = '';

      const local = ConnectionManager.profile() === 'local';
      state(el('admin-backend-state'), local ? 'Laptop · Online' : 'Render · Online', true);
      el('admin-active-connection').textContent = local ? 'Local PostgreSQL' : cachedStoreId ? 'Live: RDS · Saved: Supabase' : 'AWS RDS';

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
      startButton.textContent = rds.status === 'available' ? 'Already running' : rds.status === 'starting' ? 'Starting…' : 'Start RDS';
      stopButton.textContent = rds.status === 'stopped' ? 'Already stopped' : rds.status === 'stopping' ? 'Stopping…' : 'Stop RDS';
      el('admin-rds-restart-note').textContent = rds.automatic_restart_at
        ? ` AWS currently plans to restart it on ${new Date(rds.automatic_restart_at).toLocaleString()}.`
        : '';

      const workers = data.workers || {};
      const worker = workers.precompute || {};
      el('admin-worker-reconnect').disabled = !worker.configured;
      state(el('admin-worker-state'), worker.online ? `Online · ${worker.device || 'remote worker'}` : worker.configured ? 'Offline' : 'Not configured', worker.configured || worker.online ? Boolean(worker.online) : null);
      el('admin-worker-detail').textContent = worker.online
        ? `Worker online on ${worker.device || 'remote device'}.`
        : worker.configured ? `Worker offline${worker.error ? `: ${worker.error}` : '.'}` : 'Configure the Precompute worker to check its status.';
      const liveWorker = workers.live || {};
      const liveState = el('admin-live-worker-state');
      if (liveState) {
        state(liveState, liveWorker.online ? `Online · ${liveWorker.device || 'remote worker'}` : liveWorker.configured ? 'Offline' : 'Not configured',
          liveWorker.configured || liveWorker.online ? Boolean(liveWorker.online) : null);
      }
      const liveDetail = el('admin-live-worker-detail');
      if (liveDetail) liveDetail.textContent = liveWorker.online
        ? `Live embedding worker online on ${liveWorker.device || 'remote device'}.`
        : liveWorker.configured ? 'Live embedding worker offline.' : 'Configure the Live worker to check its status.';
      if (worker.online && worker.state === 'off') {
        el('admin-worker-detail').textContent += ' Click Model On before uploading CSV.';
      }

      const credits = data.credits || {};
      state(el('admin-credit-state'), credits.available ? money(credits.remaining) : 'Unavailable', credits.available);
      el('admin-credit-remaining').textContent = credits.available ? money(credits.remaining) : 'Unavailable';
      el('admin-credit-expiry').textContent = credits.expires_at ? new Date(credits.expires_at).toLocaleDateString() : 'Unavailable';
      const costs = data.costs || {};
      el('admin-rds-credit-used').textContent = costs.available ? money(costs.rds_credit_used) : 'Unavailable';
      el('admin-rds-cost').textContent = costs.available ? money(costs.rds_total_to_date) : 'Unavailable';
      const checkedAt = costs.checked_at || credits.checked_at || data.checked_at;
      el('admin-billing-freshness').textContent = checkedAt
        ? `Checked ${new Date(checkedAt).toLocaleString()}${data.from_cache ? ' · cached for up to 15 minutes' : ' · refreshed from AWS'}${costs.estimated ? ' · current period estimated by AWS' : ''}. Cost Explorer may lag by several hours.`
        : 'Billing freshness unavailable.';
      const billingErrors = [credits.error && `Credits: ${credits.error}`, costs.error && `Costs: ${costs.error}`].filter(Boolean);
      el('admin-billing-error').textContent = billingErrors.join(' ');
      return true;
    } catch (err) {
      el('admin-dashboard').setAttribute('data-stale', '');
      for (const key of ['backend', 'rds', 'worker', 'live-worker', 'credit']) state(el(`admin-${key}-state`), 'Unknown');
      el('admin-auth-error').textContent = `Status refresh failed. Previous details may be out of date. ${err.message}`;
      return false;
    } finally {
      refreshButton.removeAttribute('aria-busy');
    }
  }

  async function rdsAction(action) {
    if (!token()) {
      el('admin-action-message').textContent = 'Enter the admin token above to control RDS.';
      return;
    }
    if (action === 'stop') {
      const detail = cachedStoreId
        ? 'Supabase stays available. This browser will switch to local live datasets if your saved laptop backend uses the same Supabase project.'
        : 'Datasets on RDS will be offline until it starts again.';
      if (!window.confirm(`Stop AWS RDS now? ${detail}`)) return;
    }
    const message = el('admin-action-message');
    message.textContent = `${action === 'start' ? 'Starting' : 'Stopping'} RDS…`;
    try {
      const result = await Api.adminRdsAction(token(), action);
      message.textContent = `RDS is ${result.status}. Status will refresh automatically.`;
      if (action === 'stop' && cachedStoreId) {
        const switched = await ConnectionManager.useLocalLive(cachedStoreId).catch(() => false);
        if (!switched) message.textContent += ' Supabase remains available. To use local live datasets, connect a laptop backend configured with the same Supabase project.';
      }
      await refresh(false);
    } catch (err) { message.textContent = err.message; }
  }

  async function connectWorker(useConfigured = false, role = 'precompute') {
    if (!token()) {
      el('admin-action-message').textContent = 'Enter the admin token above to change the GPU worker.';
      return;
    }
    const message = el('admin-action-message');
    const inputId = role === 'live' ? 'admin-live-worker-url' : 'admin-worker-url';
    const url = useConfigured ? undefined : el(inputId).value.trim();
    const detail = el(role === 'live' ? 'admin-live-worker-detail' : 'admin-worker-detail');
    if (!useConfigured && !url) {
      detail.textContent = 'Paste the HTTPS tunnel URL from the running notebook.';
      return;
    }
    message.textContent = 'Testing GPU worker health and embedding endpoint…';
    try {
      await Api.adminConnectWorker(token(), url, role);
      message.textContent = `${role === 'live' ? 'Live' : 'Precompute'} GPU model worker connected.`;
      detail.textContent = message.textContent;
      await refresh(false);
    } catch (err) { detail.textContent = message.textContent = err.message; }
  }

  function init() {
    access();
    el('admin-mode-cloud')?.addEventListener('click', () => ConnectionManager.select('rds'));
    el('admin-mode-local')?.addEventListener('click', () => ConnectionManager.select('local', localStorage.getItem('newsrec_local_backend_url') || 'http://localhost:5000').catch(err => { el('admin-mode-status').textContent = err.message; }));
    bindCreation();
    el('admin-verify-cached')?.addEventListener('click', async () => {
      try {
        await Api.dbInit('cached');
        el('admin-action-message').textContent = 'Supabase schema verified.';
        await refreshStorage();
      } catch (err) { el('admin-action-message').textContent = err.message; }
    });
    el('admin-unlock')?.addEventListener('click', async () => {
      const supplied = el('admin-token').value;
      const unlock = el('admin-unlock');
      unlock.disabled = true;
      unlock.setAttribute('aria-busy', 'true');
      try {
        await Api.adminAuthorize(supplied);
        sessionStorage.setItem(TOKEN_KEY, supplied);
        el('admin-token').value = '';
        access();
      } catch (err) {
        sessionStorage.removeItem(TOKEN_KEY);
        access();
        el('admin-auth-error').textContent = err.message;
        return;
      } finally {
        unlock.disabled = false;
        unlock.removeAttribute('aria-busy');
      }
      el('admin-auth-error').textContent = 'Protected actions unlocked for this browser tab.';
      await refresh(true);
    });
    el('admin-token')?.addEventListener('keydown', event => { if (event.key === 'Enter') el('admin-unlock').click(); });
    el('admin-refresh')?.addEventListener('click', () => refresh(true));
    el('admin-change-connection')?.addEventListener('click', () => ConnectionManager.show(true));
    el('admin-rds-start')?.addEventListener('click', () => rdsAction('start'));
    el('admin-rds-stop')?.addEventListener('click', () => rdsAction('stop'));
    el('admin-worker-reconnect')?.addEventListener('click', () => connectWorker(true));
    el('admin-worker-connect')?.addEventListener('click', () => connectWorker());
    el('admin-live-worker-connect')?.addEventListener('click', () => connectWorker(false, 'live'));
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

  function activate() {
    window.GpuDesk?.access(unlocked());
    refresh(false);
    clearInterval(timer);
    timer = setInterval(() => refresh(false), 30000);
  }

  function deactivate() { window.GpuDesk?.access(false); clearInterval(timer); timer = null; }
  return {init, activate, deactivate};
})();
