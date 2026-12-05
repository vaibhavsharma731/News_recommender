const AdminControl = (() => {
  const TOKEN_KEY = 'newsrec_admin_token';
  let timer = null;

  const el = id => document.getElementById(id);
  const token = () => sessionStorage.getItem(TOKEN_KEY) || '';
  const money = value => Number.isFinite(Number(value)) ? `$${Number(value).toFixed(2)}` : 'Unavailable';
  const state = (node, text, online = null) => {
    if (!node) return;
    node.textContent = text;
    if (online !== null) node.dataset.online = String(online);
  };

  async function refresh() {
    if (!token()) return false;
    try {
      const data = await Api.adminStatus(token());
      el('admin-login').classList.add('hidden');
      el('admin-dashboard').classList.remove('hidden');
      el('admin-auth-error').textContent = '';

      const local = ConnectionManager.profile() === 'local';
      state(el('admin-backend-state'), local ? 'Local · Online' : 'AWS · Online', true);
      el('admin-active-connection').textContent = local ? 'Laptop backend → Local PostgreSQL' : 'Render backend → AWS RDS';

      const rds = data.rds || {};
      const rdsOnline = rds.status === 'available';
      state(el('admin-rds-state'), rds.status || 'Unknown', rdsOnline);
      el('admin-rds-detail').textContent = `${rds.instance_id || 'RDS'} · ${rds.class || 'unknown class'} · ${rds.storage_gb || '?'} GB`;
      el('admin-rds-start').disabled = ['available', 'starting', 'backing-up'].includes(rds.status);
      el('admin-rds-stop').disabled = ['stopped', 'stopping'].includes(rds.status);

      const worker = data.worker || {};
      state(el('admin-worker-state'), worker.online ? `Online · ${worker.device || 'GPU'}` : 'Offline', Boolean(worker.online));
      el('admin-worker-detail').textContent = worker.online
        ? `Worker online on ${worker.device || 'remote device'}.`
        : `Worker offline${worker.error ? `: ${worker.error}` : '.'}`;
      if (worker.configured_url) el('admin-worker-url').value = worker.configured_url;

      const credits = data.credits || {};
      state(el('admin-credit-state'), credits.available ? money(credits.remaining) : 'Unavailable', credits.available);
      el('admin-credit-remaining').textContent = credits.available ? money(credits.remaining) : 'Unavailable';
      el('admin-credit-expiry').textContent = credits.expires_at ? new Date(credits.expires_at).toLocaleDateString() : 'Unavailable';
      const costs = data.costs || {};
      el('admin-rds-cost').textContent = costs.available ? money(costs.rds_total_to_date) : 'Unavailable';
      return true;
    } catch (err) {
      el('admin-auth-error').textContent = err.message;
      el('admin-login').classList.remove('hidden');
      el('admin-dashboard').classList.add('hidden');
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
      await refresh();
    } catch (err) { message.textContent = err.message; }
  }

  async function connectWorker() {
    const message = el('admin-action-message');
    const url = el('admin-worker-url').value.trim();
    message.textContent = 'Testing Kaggle worker health and embedding endpoint…';
    try {
      await Api.adminConnectWorker(token(), url);
      message.textContent = 'Kaggle model worker connected.';
      await refresh();
    } catch (err) { message.textContent = err.message; }
  }

  function init() {
    el('admin-unlock')?.addEventListener('click', async () => {
      sessionStorage.setItem(TOKEN_KEY, el('admin-token').value);
      if (!(await refresh())) sessionStorage.removeItem(TOKEN_KEY);
    });
    el('admin-token')?.addEventListener('keydown', event => { if (event.key === 'Enter') el('admin-unlock').click(); });
    el('admin-refresh')?.addEventListener('click', refresh);
    el('admin-change-connection')?.addEventListener('click', () => ConnectionManager.show(true));
    el('admin-rds-start')?.addEventListener('click', () => rdsAction('start'));
    el('admin-rds-stop')?.addEventListener('click', () => rdsAction('stop'));
    el('admin-worker-connect')?.addEventListener('click', connectWorker);
  }

  function activate() {
    refresh();
    clearInterval(timer);
    timer = setInterval(refresh, 15000);
  }

  function deactivate() { clearInterval(timer); timer = null; }
  return {init, activate, deactivate};
})();
