/* Notebook control. Credentials remain on the selected API server. */
window.GpuDesk = (() => {
  const el = id => document.getElementById('gpu-' + id);
  const roles = {precompute: 'Precompute', live: 'Live', v2c: 'V2-C'};
  const providers = {kaggle: 'Kaggle', colab: 'Colab'};
  const terminal = ['failed', 'ended', 'prepared', 'expired'];
  const running = r => r?.state && !terminal.includes(r.state);
  const role = () => el('role').value;
  const token = () => sessionStorage.getItem('newsrec_admin_token');
  const url = () => ConnectionManager.apiBase() + '/admin/control/gpu';
  const text = (id, value) => { el(id).textContent = value; };
  const seconds = n => Number.isFinite(n) ? Math.floor(n / 60) + 'm ' + Math.floor(n % 60) + 's' : '—';
  const hours = n => Number.isFinite(n) ? (n / 3600).toFixed(1) + ' h' : '—';
  const date = d => new Date(d).toLocaleString([], {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'});
  let report, timer, open = false, busy = false, workerHealth = {}, live = {}, lastHeader = 0;
  let lastQuota = 0, generation = 0, quotaBusy = false, disconnected = false;

  function drawHeader() {
    const pill = document.getElementById('worker-live-indicator');
    if (!pill) return;
    const desk = document.getElementById('app')?.dataset.desk;
    const selected = desk === 'admin' || (desk === 'editor' && report?.power?.full) ? role() : desk === 'v2c' ? 'v2c'
      : desk === 'editor' ? (document.getElementById('tab-btn-live')?.classList.contains('active') ? 'live' : 'precompute')
      : Object.keys(live).find(k => live[k].state === 'ready') || Object.keys(live)[0]
        || (workerHealth.live?.online ? 'live' : 'precompute');
    const r = live[selected];
    const health = workerHealth[selected];
    const provider = providers[r?.provider || health?.health?.provider] || 'GPU';
    const state = r?.state || (health?.online ? 'ready' : health?.configured ? 'offline' : 'idle');
    const label = roles[selected] + ' · ' + provider + ' ' + state;
    pill.textContent = label;
    pill.dataset.state = state === 'ready' ? 'online' : state === 'idle' ? 'unconfigured' :
      ['offline', 'unreachable'].includes(state) ? 'offline' : 'checking';
    pill.title = Object.entries(live).map(([k, v]) => roles[k] + ' · ' + providers[v.provider] + ' ' + v.state).join('\n') || label;
    pill.setAttribute('aria-label', label);
  }

  function updateRuns(next) {
    for (const id of Object.keys(live)) {
      if (!next[id]) delete workerHealth[id];
    }
    live = next;
    drawHeader();
  }

  function header(workers) {
    if (workers) workerHealth = {...workers};
    drawHeader();
    if (Date.now() - lastHeader < 8000 || document.hidden) return;
    const requested = lastHeader = Date.now();
    fetch(url() + '/header', {cache: 'no-store', signal: AbortSignal.timeout(5000)})
      .then(res => res.ok ? res.json() : {}).catch(() => ({}))
      .then(data => { if (lastHeader === requested) updateRuns(data); });
  }

  async function api(path, body) {
    const res = await fetch(url() + path, {method: body ? 'POST' : 'GET',
      headers: {'X-Admin-Token': token(), ...(body ? {'Content-Type': 'application/json'} : {})},
      body: body && JSON.stringify(body), cache: 'no-store', signal: AbortSignal.timeout(26000)});
    if (!res.ok) {
      const message = (await res.json().catch(() => ({}))).detail;
      throw new Error(typeof message === 'string' ? message : 'Notebook controls unavailable on this backend.');
    }
    return body && ['download', 'colab'].includes(body.action) ? res.blob() : res.json();
  }

  async function quota(force = false) {
    if (!report?.kaggle || quotaBusy || (!force && Date.now() - lastQuota < 60000)) return;
    const current = generation;
    quotaBusy = true;
    lastQuota = Date.now();
    el('refresh').disabled = true;
    try {
      const q = await api('/quota');
      if (current !== generation) return;
      text('balance', hours(q.available) + ' available of ' + hours(q.total));
      el('used').style.width = Math.min(100, 100 * q.used / (q.total || 1)) + '%';
      el('held').style.width = Math.min(100, 100 * q.reserved / (q.total || 1)) + '%';
      text('quota', hours(q.used) + ' used · ' + hours(q.reserved) + ' reserved · '
        + (q.refresh ? 'Resets ' + date(q.refresh) : 'Reset unknown') + ' · Checked ' + date(q.checked * 1000));
    } catch (err) {
      if (current !== generation) return;
      text('balance', 'Allowance unavailable');
      el('used').style.width = el('held').style.width = '0%';
      text('quota', err.message);
    } finally {
      quotaBusy = false;
      el('refresh').disabled = !report?.kaggle;
    }
  }


  let changing = false, uploading = false, selectedTargets = '', currentJob;
  const alive = j => j && !j.confirmed;
  const span = (start, end) => start && end ? seconds(Math.max(0, (Date.parse(end) - Date.parse(start)) / 1000)) : '\u2014';

  function drawPower() {
    const p = report?.power;
    if (!p) return;
    const j = p.job, active = alive(j), enabled = p.enabled === true;
    const connected = Object.values(report.roles).filter(r => r.provider === 'kaggle' && !r.prepare && running(r));
    const pending = active && j.command === 'stop' || connected.some(r => r.state === 'stopping');
    const other = connected[0] || Object.values(report.roles).find(r => r.provider === 'kaggle' && !r.prepare && r.started);
    const current = new Date(report.now * 1000).toISOString();
    currentJob = j;
    const master = el('power');
    master.disabled = changing || p.enabled === null || (!enabled && (!report.kaggle || pending));
    master.setAttribute('aria-checked', String(enabled));
    master.textContent = p.error ? 'Unknown' : enabled ? 'On' : 'Off';
    el('power-panel').dataset.state = p.error ? 'error' : pending ? 'pending' : enabled ? 'on' : 'off';
    const summary = p.error ? 'Shutdown unverified' : pending ? 'Stopping \u00b7 waiting for Kaggle'
      : active ? roles[j.role] + ' \u00b7 ' + j.state : connected.length ? connected.length + ' active notebook(s)'
      : enabled ? 'Ready \u00b7 no active job' : 'Off \u00b7 starts blocked';
    text('power-status', summary);
    const mode = p.full ? 'Full jobs start only from Data and exit after one CSV.'
      : 'Model only. Set NEWSREC_KAGGLE_JOBS=1 on a backend with a reachable database for full CSV jobs.';
    text('power-detail', p.error || (pending ? 'Open the private notebook to cancel a queued session or verify GPU release.' :
      mode + ' Off requests shutdown of every managed Kaggle run. Manual sessions and Colab are separate.'));
    const finish = j?.finished || current;
    text('submitted', j ? date(j.created) : other?.started ? date(other.started * 1000) : '\u2014');
    text('startup', j ? span(j.created, j.started || finish) : other?.startup != null ? seconds(other.startup) : '\u2014');
    text('duration', j ? span(j.started, finish) : seconds(other?.jobs?.[0]?.elapsed ?? other?.last?.elapsed));
    text('elapsed', j ? span(j.created, j.confirmed || current) :
      other?.started ? seconds((other.ended || report.now) - other.started) : '\u2014');
    const m = j?.metrics || {};
    const lastSeen = j?.heartbeat && Math.max(0, report.now - Date.parse(j.heartbeat) / 1000);
    text('session', j ? [roles[j.role], j.result || j.state, j.provider, j.version && 'v' + j.version,
      j.claimed && 'Worker started ' + date(j.claimed), j.started && 'Compute started ' + date(j.started),
      j.confirmed && 'Closed ' + date(j.confirmed), j.minutes + ' min limit',
      active && j.heartbeat && (lastSeen > 20 ? 'Heartbeat delayed \u00b7 ' : 'Last seen ') + seconds(lastSeen) + ' ago',
      m.cpu != null && 'CPU ' + m.cpu + '% \u00b7 RAM ' + m.ram + '%',
      ...(m.devices || []).map(d => d.name + ' \u00b7 ' + d.used + '/' + d.total + ' MiB' + (d.usage == null ? '' : ' \u00b7 ' + d.usage + '%')),
      m.error_type, j.result === 'failed' && 'Check Kaggle Secrets, GPU access and database connectivity'
    ].filter(Boolean).join(' \u00b7 ') : p.changed ? 'Power changed ' + date(p.changed) : '');
    el('session-link').hidden = !j?.notebook;
    if (j) el('session-link').href = j.notebook;
    el('confirm').hidden = !(active && !j.version && j.command === 'stop' && report.now - Date.parse(j.created)/1000 >= 60);
    const id = role(), targets = id === 'v2c' ? [{id:'v2c', name:'V2-C corpus'}] : p.targets?.[id] || [];
    const key = JSON.stringify([id, targets]);
    if (selectedTargets !== key) {
      const old = el('target').value;
      el('target').replaceChildren(...targets.map(d => new Option(d.name, d.id)));
      if (targets.some(d => d.id === old)) el('target').value = old;
      selectedTargets = key;
    }
    if (active) {
      el('target').value = j.dataset;
      el('batch').value = String(j.batch);
      el('limit').value = String(j.minutes);
      el('limit').disabled = true;
    }
    const blocked = p.error || (!enabled ? 'Turn Kaggle on in System Settings.' : !p.full ? mode :
      !report.kaggle ? 'Configure Kaggle access.' : active ? 'Wait for the current job to finish.' :
      id === 'v2c' && !p.v2c ? 'Set NEWSREC_KAGGLE_V2C=1 to allow remote V2-C writes.' :
      !targets.length ? 'Create or connect a dataset for this pipeline first.' :
      Object.values(report.roles).some(r => running(r)) ? 'Close connected notebooks first.' : '');
    el('role').disabled = busy || uploading || !!active;
    el('target').disabled = !!blocked || uploading || id === 'v2c';
    el('batch').disabled = el('file').disabled = !!blocked || uploading;
    el('start-job').disabled = !!blocked || uploading || !el('file').files?.length || !el('target').value;
    text('data-title', uploading ? 'Uploading to the database\u2026' : summary);
    text('data-hint', blocked || 'One run \u00b7 ' + el('limit').value + ' min limit \u00b7 CPU and GPU on Kaggle \u00b7 Results saved to the selected database.');
    el('progress').hidden = !j;
    if (!j) return;
    text('phase', roles[j.role] + ' / ' + j.dataset + ' \u00b7 ' + (j.result || j.state) + (m.phase ? ' \u00b7 ' + m.phase : ''));
    text('count', (m.processed ?? m.input ?? 0) + (m.total ? ' / ' + m.total : '') + ' articles \u00b7 ' + (m.batches ?? 0) + ' batches');
    const bar = el('bar');
    bar.hidden = !active && j.result !== 'completed';
    bar.max = m.total || 1;
    if (j.result === 'completed') bar.value = bar.max;
    else if (m.total) bar.value = m.processed || 0;
    else bar.removeAttribute('value');
    const elapsed = (Date.parse(finish) - Date.parse(j.started)) / 1000;
    text('throughput', [span(j.created, j.confirmed || current) + ' elapsed',
      elapsed > 0 && m.processed && (m.processed / elapsed).toFixed(1) + ' articles/s',
      active && 'Pause holds GPU time for up to 2 min', m.error_type].filter(Boolean).join(' \u00b7 '));
    el('pause-job').hidden = el('stop-job').hidden = !active || !!j.finished;
    el('pause-job').disabled = changing || !['running', 'paused', 'pausing'].includes(j.state);
    el('stop-job').disabled = changing || j.command === 'stop';
    text('pause-job', j.command === 'pause' ? 'Resume' : 'Pause');
  }

  async function request(path, body) {
    if (!token() || changing || !report?.power) return;
    const upload = path === '/jobs';
    if (upload && uploading) return;
    if (upload) uploading = true;
    else changing = true;
    text('error', '');
    text('job-error', '');
    drawPower();
    try {
      if (upload) {
        const res = await fetch(url() + path, {method:'POST', body, headers:{'X-Admin-Token':token()}});
        if (!res.ok) {
          const msg = (await res.json().catch(() => ({}))).detail;
          throw new Error(typeof msg === 'string' ? msg : 'Upload unconfirmed. Refresh before retrying.');
        }
        el('file').value = '';
      } else await api(path, body);
    } catch (err) {
      text('error', err.message);
      text('job-error', err.message);
    } finally {
      if (upload) uploading = false;
      else changing = false;
      refresh();
    }
  }

  el('settings').onclick = async () => {
    await window.setAppRole('admin');
    el('desk').scrollIntoView({block:'start'});
  };
  el('pick').onclick = async () => {
    await window.setAppRole('editor');
    el('data').scrollIntoView({block:'start'});
    el('role').focus();
  };
  el('file').onchange = el('target').onchange = el('limit').onchange = drawPower;
  el('power').onclick = () => request('/power', {enabled: !report.power.enabled});
  const jobAction = action => request('/jobs/control', {id:currentJob.id, action});
  el('pause-job').onclick = () => jobAction(currentJob.command === 'pause' ? 'resume' : 'pause');
  el('stop-job').onclick = () => jobAction('stop');
  el('confirm').onclick = () => {
    if (confirm('Confirm you checked the private notebook and the session is no longer running.')) jobAction('confirm-ended');
  };
  el('start-job').onclick = () => {
    if (el('start-job').disabled) return;
    const form = new FormData();
    for (const [key, value] of Object.entries({role:role(), dataset:el('target').value, batch:el('batch').value,
      minutes:el('limit').value, generation:report.power.generation, file:el('file').files[0]})) form.append(key, value);
    return request('/jobs', form);
  };

  function draw() {
    if (!report) return;
    const id = role(), r = report.roles[id], active = running(r);
    const job = r.jobs[0], sample = job || r.last;
    el('model-start').hidden = !!report.power?.full;
    el('model-run').hidden = !!report.power?.full && !active && !sample && !r.message;
    el('pick').disabled = false;
    el('confirm').disabled = changing;
    const blocked = busy || active || job || !r.enabled || !report.secret;
    const managed = active && !r.prepare && r.state !== 'stopping';
    const paused = job && ['paused', 'pausing'].includes(job.state);
    const saving = job?.state === 'saving';
    const device = r.metrics?.devices || [];
    const allowed = {download: true, colab: !blocked && report.callback, start: !blocked && report.kaggle && !!report.power?.enabled && !report.power?.full,
      prepare: !busy && !active && !alive(report.power?.job) && (report.power?.full || !blocked) && report.kaggle, auto: managed, stop: managed && !job, pause: job && !paused && !saving,
      resume: paused, 'save-stop': job && !saving};
    el('desk').querySelectorAll('[data-gpu]').forEach(b => { b.disabled = busy || !allowed[b.dataset.gpu]; });
    el('auto').disabled = busy || (active && !managed);
    if (active && !busy) el('auto').checked = r.auto_stop;
    el('role').disabled = busy;
    el('limit').disabled = busy || !!active;
    if (active && r.minutes) el('limit').value = String(r.minutes);
    el('open').disabled = busy || (id === 'v2c' && !r.enabled);
    el('refresh').disabled = !report.kaggle || quotaBusy;
    el('private').hidden = !r.notebook;
    if (r.notebook) el('private').href = r.notebook;
    el('local').hidden = ConnectionManager.usesLaptop();
    el('local').href = 'http://127.0.0.1:5000/?compute=' + id;
    text('route', (report.render ? 'Render' : ConnectionManager.usesLaptop() ? 'Laptop' : 'Current backend') +
      ' / ' + r.name + ' · ' + (!r.enabled ? 'GPU disabled here. Check backend settings or open the laptop app.'
        : id === 'v2c' ? 'Local PostgreSQL only' : 'Uses the database selected in Compute. Opening the laptop app changes backend and does not transfer data.'));
    text('k-help', !report.secret ? 'Set REMOTE_MODEL_TOKEN on this backend.'
      : !report.kaggle ? 'Set KAGGLE_USERNAME and KAGGLE_API_TOKEN on this backend to enable private runs.'
      : 'Use Save setup copy only once per pipeline. Open Private notebook and grant access to WORKER_TOKEN in Kaggle Secrets. Start model only runs a new private version and connects automatically.');
    if (report.power?.full) {
      text('route', 'Data / ' + roles[id] + ' / Full CSV job on Kaggle');
      text('k-help', 'Grant the private notebook NEWSREC_KAGGLE_DATABASE_URL in Kaggle Secrets. Split precompute also needs NEWSREC_KAGGLE_CACHED_DATABASE_URL. Choose a pipeline and CSV in Data.');
    }
    text('c-help', !report.secret ? 'Set REMOTE_MODEL_TOKEN on this backend.'
      : !report.callback ? 'Standalone downloads work now. For automatic pairing, set NEWSREC_DASHBOARD_URL to this backend’s public HTTPS address.'
      : 'Pair & download connects ' + r.name + ' automatically after you run the cells with WORKER_TOKEN. No worker URL to paste.');
    text('state', roles[id] + ' / ' + (providers[r.provider] || 'GPU') + ' · ' + (r.state || 'idle'));
    el('state').dataset.active = active ? 'yes' : 'no';
    text('device', device.map(d => d.name + ' · ' + d.used + '/' + d.total + ' MiB' +
      (d.usage == null ? '' : ' · ' + d.usage + '%')).join(' / ') || '—');
    text('uptime', seconds(r.metrics?.uptime));
    text('compute', sample ? (r.jobs.length > 1 ? r.jobs.length + ' jobs · ' : '') + sample.state + ' · ' + seconds(sample.elapsed) : 'No jobs yet');
    text('batches', sample ? sample.batches + ' · ' + sample.reused + ' from cache' : '—');
    text('log', [r.version && 'v' + r.version, r.provider_state,
      active && r.provider === 'kaggle' && !r.prepare && 'Requested limit ' + r.minutes + ' min', ...(r.events || []), r.message,
      r.seen && 'Last seen ' + date(r.seen * 1000), r.jobs.length > 1 && 'Controls affect all active jobs in this pipeline.']
      .filter(Boolean).join(' · ') || 'Choose your pipeline in Data, start its notebook, then open Compute.');
    lastHeader = Date.now();
    drawPower();
    const entries = Object.fromEntries(Object.entries(report.roles).filter(([, value]) => running(value)));
    const fullJob = report.power?.job;
    if (alive(fullJob)) entries[fullJob.role] = {provider:'kaggle', state:fullJob.state};
    updateRuns(entries);
  }

  async function refresh() {
    clearTimeout(timer);
    if (!open || !token()) return;
    const current = generation;
    try {
      if (document.hidden) return;
      const next = await api('');
      if (current !== generation) return;
      if (disconnected) text('notice', '');
      disconnected = false;
      if (alive(next.power?.job)) el('role').value = next.power.job.role;
      report = next;
      draw();
      quota();
    } catch (err) {
      if (current === generation) {
        disconnected = true;
        workerHealth = {};
        updateRuns({});
        report = null;
        text('power-status', 'Power unverified');
        text('data-title', 'Status unavailable');
        el('progress').hidden = true;
        el('start-job').disabled = el('file').disabled = true;
        text('state', 'Status unavailable');
        el('state').dataset.active = 'no';
        el('auto').disabled = el('role').disabled = el('limit').disabled = true;
        for (const id of ['device', 'uptime', 'compute', 'batches', 'log']) text(id, '');
        text('notice', err.message);
        el('power').disabled = true;
        el('desk').querySelectorAll('button').forEach(b => { b.disabled = true; });
      }
    } finally {
      if (current === generation && open) {
        clearTimeout(timer);
        timer = setTimeout(refresh, alive(report?.power?.job) || report && Object.values(report.roles).some(r => running(r) || r.jobs.length) ? 3500 : 18000);
      }
    }
  }

  async function act(action) {
    if (busy || !report || !token()) return;
    busy = true;
    text('notice', 'Sending request…');
    const id = role();
    draw();
    try {
      const result = await api('', {role: id, action, auto_stop: el('auto').checked, minutes: Number(el('limit').value)});
      if (result instanceof Blob) {
        const link = document.createElement('a');
        link.href = URL.createObjectURL(result);
        link.download = 'newsrec-colab-' + id + '.ipynb';
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      }
      text('notice', action === 'colab' ? 'Open the paired file on your own runtime. Waiting for connection.' : '');
    } catch (err) {
      text('notice', err.message);
    } finally {
      busy = false;
      draw();
      refresh();
    }
  }

  function access(value) {
    generation++;
    clearTimeout(timer);
    open = value && !!token() && ['admin', 'editor'].includes(document.getElementById('app').dataset.desk);
    if (open) refresh();
    else {
      report = null;
      lastQuota = 0;
      el('start-job').disabled = el('file').disabled = true;
      el('progress').hidden = true;
      if (!token()) {
        text('data-title', 'Run a CSV job');
        text('data-hint', 'Unlock System Settings to check Kaggle power.');
        el('target').textContent = '';
        selectedTargets = '';
      }
    }
  }

  function select(value) {
    if (!roles[value]) return;
    el('role').value = value;
    text('notice', '');
    el('auto').checked = true;
    draw();
    drawHeader();
    if (open && document.getElementById('app').dataset.desk === 'admin') el('desk').scrollIntoView({block: 'start'});
  }

  el('role').onchange = () => { el('file').value = ''; select(role()); };
  el('desk').querySelectorAll('[data-gpu]').forEach(b => {
    b.disabled = true;
    b.onclick = () => act(b.dataset.gpu);
  });
  el('refresh').onclick = () => quota(true);
  el('auto').onchange = () => { if (running(report?.roles[role()])) act('auto'); };
  el('open').onclick = async () => {
    const id = role();
    if (report?.power?.full) return el('pick').onclick();
    await window.setAppRole(id === 'v2c' ? 'v2c' : 'editor');
    if (id !== 'v2c') document.getElementById(id === 'live' ? 'tab-btn-live' : 'tab-btn-cached')?.click();
  };
  setInterval(() => { if (!open && Object.keys(live).length) header(); }, 12000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) open ? refresh() : header(); });
  return {access, select, header};
})();
