/* Notebook control. Credentials remain on the selected API server. */
window.GpuDesk = (() => {
  const el = id => document.getElementById('gpu-' + id);
  const roles = {precompute: 'Precompute', live: 'Live', v2c: 'V2-C'};
  const providers = {kaggle: 'Kaggle', colab: 'Colab'};
  const terminal = ['failed', 'ended', 'prepared', 'expired'];
  const running = r => r?.state && !terminal.includes(r.state);
  const byId = id => document.getElementById(id);
  const role = () => byId('backend-role').value;
  const csvRole = () => el('role').value;
  const backendRole = () => byId('backend-role').value;
  const stateName = state => ({ready:'Online', submitting:'Starting', waiting:'Waiting', starting:'Starting',
    unreachable:'Unreachable', stopping:'Stopping'}[state] || (state ? state[0].toUpperCase() + state.slice(1) : 'Offline'));
  const token = () => sessionStorage.getItem('newsrec_admin_token');
  const url = () => ConnectionManager.apiBase() + '/admin/control/gpu';
  const text = (id, value) => { el(id).textContent = value; };
  const seconds = n => Number.isFinite(n) ? Math.floor(n / 60) + 'm ' + Math.floor(n % 60) + 's' : '—';
  const hours = n => Number.isFinite(n) ? (n / 3600).toFixed(1) + ' h' : '—';
  const date = d => new Date(d).toLocaleString([], {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'});
  let report, timer, open = false, busy = false, workerHealth = {}, live = {}, lastHeader = 0;
  let lastQuota = 0, generation = 0, quotaBusy = false, disconnected = false;

  let powered = null, serverNow = 0, observedAt = 0;
  const destinations = {};
  function powerState(value, now) {
    powered = value;
    observedAt = Date.now();
    serverNow = (now || observedAt / 1000) * 1000;
  }

  function drawHeader() {
    const pill = byId('worker-live-indicator');
    if (!pill) return;
    const ids = [...Object.keys(roles), 'v2c_b'];
    const runs = ids.filter(id => live[id] && !live[id].prepare);
    const selected = runs.find(id => live[id].full_job) || (runs.includes(role()) ? role() :
      runs.find(id => live[id].state === 'ready') || runs[0] || ids.find(id => workerHealth[id]?.online));
    const describe = id => {
      const r = live[id];
      const provider = providers[r?.provider || workerHealth[id]?.health?.provider] || 'GPU';
      const state = r?.state || 'ready';
      const age = serverNow + Date.now() - observedAt - Date.parse(r?.heartbeat);
      const work = r?.full_job && ['running','paused','pausing'].includes(state);
      const stale = work && !(age <= 30000);
      const online = state === 'ready' || (work && !stale);
      const hardware = r?.check_only ? 'CPU check' : r?.gpu || r?.metrics?.devices?.length ? 'GPU' : '';
      const detail = stale ? 'Checking' : [hardware, stateName(state)].filter(Boolean).join(' ');
      return {label:[provider, id === 'v2c_b' ? 'V2-C B' : roles[id], detail].join(' · '), state:online ? 'online' : 'checking'};
    };
    const idle = disconnected || powered == null ? {label:'GPU · Unknown', state:'checking'}
      : powered ? {label:'Kaggle on · GPU idle', state:'idle'} : {label:'GPU · Offline', state:'offline'};
    const {label, state} = selected ? describe(selected) : idle;
    pill.textContent = label + (runs.length > 1 ? ' +' + (runs.length - 1) : '');
    pill.dataset.state = state;
    pill.title = (runs.map(id => describe(id).label).join('\n') || label) +
      (selected ? ' · Open Computation' : ' · Open Kaggle power in Settings');
    pill.setAttribute('aria-label', pill.title);
    pill.onclick = () => selected ? (live[selected]?.full_job ? openData('kaggle', selected === 'v2c_b' ? 'v2c' : selected).then(() => {
      if (selected === 'v2c_b') el('b-desk').scrollIntoView({block:'start'});
    }) : settings(selected))
      : settings(csvRole(), 'power');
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
    fetch(url() + '/header?activity=true', {cache: 'no-store', signal: AbortSignal.timeout(5000)})
      .then(res => res.ok ? res.json() : null).catch(() => null)
      .then(data => {
        if (lastHeader !== requested) return;
        if (!data) workerHealth = {};
        disconnected = !data || !!data.queue_unknown;
        powerState(data?.kaggle_enabled, data?.now);
        updateRuns(data?.workers || data || {});
        if (document.getElementById('app')?.dataset.desk !== 'monitor') {
          PipelineActivity.badge(data?.states, !data || data.queue_unknown);
        }
      });
  }

  async function api(path, body) {
    const upload = typeof FormData !== 'undefined' && body instanceof FormData;
    const res = await fetch(url() + path, {method: body ? 'POST' : 'GET',
      headers: {'X-Admin-Token': token(), ...(body && !upload ? {'Content-Type': 'application/json'} : {})},
      body: upload ? body : body && JSON.stringify(body), cache: 'no-store', signal: AbortSignal.timeout(upload ? 300000 : 26000)});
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

  let uploadingB = false, targetsB = '', destinationB = '';
  const hasB = p => p?.secondary && (p.secondary.available || p.secondary.enabled || p.secondary.job);
  const masterOn = p => p?.enabled || p?.secondary?.enabled || false;
  const busyB = () => uploadingB || report?.submitting_b || alive(report?.power?.secondary?.job);

  const routeName = value => ({direct:'Kaggle → RDS', relay:'Kaggle → Render → RDS'}[value] || '');
  function drawRoute(prefix, power, job, locked, visible) {
    const select = el(prefix + 'transport');
    const active = alive(job);
    const routes = [];
    if (prefix ? power.secondary.v2c_direct : power.v2c_direct) routes.push('direct');
    if (power.relay_available ?? (prefix ? power.secondary.available : power.v2c_relay)) routes.push('relay');
    const chosen = active ? job.transport || (prefix ? 'relay' : routes[0]) :
      routes.includes(select.value) ? select.value : routes[0];
    const options = active && chosen ? [chosen] : routes;
    const signature = options.join(',');
    if (select.dataset.routes !== signature) {
      select.replaceChildren(...options.map(key => new Option(routeName(key), key)));
      select.dataset.routes = signature;
    }
    select.value = chosen || '';
    el(prefix + 'transport-label').hidden = !visible || !options.length;
    select.disabled = locked || options.length < 2;
    return visible ? chosen : '';
  }

  function drawPower() {
    const p = report?.power;
    if (!p) return;
    const active = alive(p.job), enabled = p.enabled === true;
    const connected = Object.values(report.roles).filter(r => r.provider === 'kaggle' && !r.prepare && running(r));
    const workerId = Object.keys(report.roles).find(key => running(report.roles[key]) && !report.roles[key].prepare);
    const pending = active && p.job.command === 'stop' || connected.some(r => r.state === 'stopping');
    const j = active || !connected.length ? p.job : null;
    const other = connected.find(r => r === report.roles[role()]) || connected[0] || Object.values(report.roles).find(r => r.provider === 'kaggle' && !r.prepare && r.started);
    const current = new Date(report.now * 1000).toISOString();
    currentJob = p.job;
    const master = el('power'), on = masterOn(p), b = p.secondary;
    const stopping = pending || (alive(b?.job) && b.job.command === 'stop');
    master.disabled = changing || busy || p.enabled === null || (!on && (!report.kaggle || stopping));
    master.setAttribute('aria-checked', String(on));
    master.textContent = p.error ? 'Unknown' : on ? 'On' : 'Off';
    el('power-panel').dataset.state = p.error ? 'error' : stopping ? 'pending' : on ? 'on' : 'off';
    el('data').dataset.state = el('power-panel').dataset.state;
    const summary = p.error ? 'Shutdown unverified' : pending ? 'Stopping \u00b7 waiting for Kaggle'
      : active ? roles[j.role] + ' \u00b7 ' + j.state : connected.length ? connected.length + ' active notebook(s)'
      : enabled ? 'On · no active job' : 'Off · no active session';
    text('power-status', !hasB(p) ? summary : stopping ? 'Waiting for Kaggle to release a session' :
      on ? 'On · ' + [active, alive(b.job), ...connected].filter(Boolean).length + ' active sessions' : 'Off · no active session');
    drawSecondary(p, current);
    const mode = p.full ? 'Full jobs start only from Computation and exit after one CSV.'
      : 'Model only. Set NEWSREC_KAGGLE_JOBS=1 on a backend with a reachable database for full CSV jobs.';
    text('power-detail', p.error || (stopping ? 'Job access revoked. Open the matching notebook → Active Events → cancel its queued version. Check release in Computation.' :
      mode + (hasB(p) ? ' On enables A. Off stops both workers. Each notebook uses the same account allowance.' :
        ' Off requests shutdown of every managed Kaggle run. Manual sessions and Colab are separate.')));
    drawSession('', p, j, current, other);
    const id = csvRole(), targets = p.targets?.[id] || [];
    const key = JSON.stringify([id, targets.map(t => [t.id, t.name])]);
    if (selectedTargets !== key) {
      const old = destinations[id];
      el('target').replaceChildren(...targets.map(d => new Option(d.name + ' · ' + d.id, d.id)));
      if (!targets.length) el('target').replaceChildren(new Option('No dataset available', ''));
      if (targets.some(d => d.id === old)) el('target').value = old;
      else {
        el('target').value = targets.length === 1 ? targets[0].id : '';
        if (targets.length > 1) {
          el('target').prepend(new Option('Choose a database', ''));
          el('target').value = '';
        }
        el('file').value = '';
      }
      if (el('target').value) destinations[id] = el('target').value;
      selectedTargets = key;
    }
    if (active) {
      if (!targets.some(d => d.id === j.dataset)) el('target').replaceChildren(new Option(j.dataset, j.dataset));
      el('target').value = j.dataset;
      if (!j.check_only) {
        el('batch').value = String(j.batch);
        el('job-limit').value = String(j.minutes);
      }
      selectedTargets = '';
    }
    const locked = changing || busy || uploading || report.submitting || !!active;
    el('create').hidden = !p.full || !!locked;
    const manage = !active && workerId && !locked;
    text('settings', manage ? 'Manage ' + roles[workerId] + ' worker ↗' : 'Kaggle settings ↗');
    el('settings').onclick = () => manage ? settings(workerId) : settings(id, 'power');
    const blocked = p.error || (active ? 'The notebook closes automatically when the job finishes.' :
      !p.full ? mode : !report.kaggle ? 'Configure Kaggle access in Settings.' :
      !enabled ? (hasB(p) ? 'Turn on Worker A in Settings.' : 'Turn on master power in Settings. Run on Kaggle starts its own notebook.') :
      report.submitting ? 'Submitting a CSV job…' :
      id === 'v2c' && !p.v2c ? 'Set NEWSREC_KAGGLE_V2C=1 to allow remote V2-C writes.' :
      p.local_targets?.includes(id) ? 'Kaggle cannot reach localhost. Connect a remote database in Settings.' :
      !targets.length ? 'Create or connect a dataset for this pipeline first.' :
      !el('target').value ? 'Choose the destination database before selecting a CSV.' :
      workerId ? 'Stop the ' + roles[workerId] + ' worker in Backend processing before starting a full job.' :
      Object.values(report.roles).some(r => running(r)) ? 'Wait for notebook setup to finish.' :
      report.roles[id].jobs.length ? 'Wait for backend processing to finish for this pipeline.' : '');
    el('role').disabled = !!locked;
    el('target').disabled = !!locked || !targets.length;
    el('batch').disabled = el('job-limit').disabled = !!locked;
    el('file').disabled = !!blocked || !!locked;
    const check = id === 'v2c' && p.full && p.v2c;
    el('check').hidden = !check;
    el('check').disabled = !check || el('file').disabled;
    const route = drawRoute('', p, j, locked, check);
    const relay = route === 'relay', direct = route === 'direct';
    el('db-setup').hidden = !check;
    el('db-notebook').hidden = !report.roles[id].notebook;
    if (report.roles[id].notebook) el('db-notebook').href = report.roles[id].notebook + (relay || direct ? '' : '/edit');
    text('db-instructions', direct
      ? 'Kaggle writes directly to RDS. Check database uses CPU only. ' +
        (p.v2c_checkpoints ? 'Results save every 10,000 articles and at the end of the CSV. Retry with the same file and database within 7 days.'
          : 'Each job gets a temporary login and access from one IP.')
      : relay
      ? 'Kaggle runs the models. Render publishes to the primary database. No database secret needed in Kaggle. Check database uses CPU only.'
      : 'Enable NEWSREC_KAGGLE_DATABASE_URL in the private notebook’s Secrets. Check access before using GPU time.');
    el('start-job').disabled = el('file').disabled || !el('file').files?.length || !el('target').value;
    if (blocked && !active && !p.error) el('data').dataset.state = 'blocked';
    text('data-title', uploading ? 'Uploading CSV…' : active ? summary : blocked ? 'Unavailable' : 'Choose a CSV');
    text('data-hint', blocked || 'Up to 2 hours to claim the CSV · ' + el('job-limit').value + ' min session · ' +
      (direct ? 'Kaggle → RDS · Temporary writer' : relay ? 'Kaggle → Render → V2-C corpus' : 'Results go directly to the selected database.'));
    drawProgress('', j, id, el('target').value, current);
  }

  function drawSession(prefix, p, j, current, other) {
    const active = alive(j), finish = j?.finished || current;
    text(prefix + 'submitted', j ? date(j.created) : other?.started ? date(other.started * 1000) : '\u2014');
    text(prefix + 'startup', j ? span(j.created, j.started || finish) : other?.startup != null ? seconds(other.startup) : '\u2014');
    text(prefix + 'duration', j ? span(j.started, finish) : seconds(other?.jobs?.[0]?.elapsed ?? other?.last?.elapsed));
    text(prefix + 'elapsed', j ? span(j.created, j.confirmed || current) :
      other?.started ? seconds((other.ended || report.now) - other.started) : '\u2014');
    const m = j?.metrics || {};
    const lastSeen = j?.heartbeat && Math.max(0, report.now - Date.parse(j.heartbeat) / 1000);
    text(prefix + 'session', j ? [roles[j.role], j.result || j.state, routeName(j.transport), j.provider, j.version && 'v' + j.version,
      j.claimed && 'Worker started ' + date(j.claimed), j.started && 'Compute started ' + date(j.started),
      j.confirmed && 'Closed ' + date(j.confirmed), j.minutes + ' min limit',
      active && j.heartbeat && (lastSeen > 20 ? 'Heartbeat delayed \u00b7 ' : 'Last seen ') + seconds(lastSeen) + ' ago',
      m.cpu != null && 'CPU ' + m.cpu + '% \u00b7 RAM ' + m.ram + '%',
      ...(m.devices || []).map(d => d.name + ' \u00b7 ' + d.used + '/' + d.total + ' MiB' + (d.usage == null ? '' : ' \u00b7 ' + d.usage + '%')),
      j.check_only && 'CPU database check', m.error_type, j.result === 'failed' &&
        (m.hint || (j.role === 'v2c' && p.v2c_direct ? 'Check the direct RDS connection and writer permissions.' :
          j.role === 'v2c' && p.v2c_relay ? 'Check the Kaggle run and Render connection.' :
          'Check Kaggle Secrets, GPU access and database connectivity'))
    ].filter(Boolean).join(' \u00b7 ') : p.changed ? 'Power changed ' + date(p.changed) : '');
    el(prefix + 'session-link').hidden = !j?.notebook;
    if (j) el(prefix + 'session-link').href = j.notebook;
    text(prefix + 'session-link', active && j.command === 'stop' ?
      'Cancel ' + (j.version ? 'v' + j.version + ' ' : '') + 'on Kaggle ↗' : 'Check session ↗');
    el(prefix + 'confirm').hidden = !(active && !j.version && j.command === 'stop' && report.now - Date.parse(j.created)/1000 >= 60);
  }

  function drawProgress(prefix, j, id, dataset, current) {
    const active = alive(j), m = j?.metrics || {}, finish = j?.finished || current;
    const route = el(prefix + 'transport').value;
    el(prefix + 'progress').hidden = !j || j.role !== id || (!active &&
      (j.dataset !== dataset || (j.check_only && j.transport && route && j.transport !== route)));
    if (el(prefix + 'progress').hidden) return;
    const stopping = active && j.command === 'stop';
    const waiting = active && !stopping && !j.check_only && !j.claimed && !j.finished &&
      ['queued', 'starting', 'submitting'].includes(j.state);
    const waitLabel = j.provider === 'QUEUED' ? 'Waiting for a Kaggle GPU' :
      j.provider === 'RUNNING' ? 'Notebook running · Waiting for CSV pickup' : 'Checking Kaggle status';
    const version = j.version ? 'v' + j.version : '';
    const name = (j.check_only ? 'V2-C database check' : roles[j.role]) + ' / ' + j.dataset;
    text(prefix + 'phase', [name, routeName(j.transport), version, active && !waiting && j.provider,
      stopping ? 'Awaiting Kaggle release' : waiting ? waitLabel : j.result || j.state, !stopping && m.phase].filter(Boolean).join(' · '));
    const processed = (m.processed ?? m.input ?? 0) + (m.total ? ' / ' + m.total : '');
    const v2cBuild = j.role === 'v2c' && !j.check_only;
    const unit = v2cBuild ? ' processed' + (m.staged != null ? ' · ' + m.staged + ' staged' : '') : ' articles';
    const protectedRows = v2cBuild && m.checkpointed != null;
    const saved = protectedRows && j.result !== 'completed' ? ' · ' + m.checkpointed.toLocaleString('en-IN') + ' checkpointed' : '';
    const resumed = protectedRows && m.resumed ? ' · ' + m.resumed.toLocaleString('en-IN') + ' reused from RDS' : '';
    text(prefix + 'count', j.check_only ? 'CPU only' : processed + unit + saved + resumed + ' · ' + (m.batches ?? 0) + ' batches');
    const stopped = v2cBuild && ['stopped', 'failed'].includes(j.result);
    if (waiting) text(prefix + 'count', span(j.created, current) + ' since submission');
    const hint = stopping ? (m.hint || (j.claimed ? 'Stop requested.' : 'CSV revoked before processing.')) + ' ' +
      (j.provider === 'CANCEL_REQUESTED' ? 'Kaggle is cancelling this session.' :
       'Open Kaggle → Active Events at the lower left. Cancel only ' + (version || 'this session') +
       ' for Worker ' + (prefix ? 'B' : 'A') + ', then check release here.') :
      m.hint || (stopped && protectedRows
      ? 'Run the same CSV on this database again within 7 days. Matching checkpoints skip inference. Articles appear after publication.'
      : stopped ? 'Staged rows are temporary. Check saved article counts in System settings before retrying.' : '');
    el(prefix + 'diagnosis').hidden = !hint;
    text(prefix + 'diagnosis', hint);
    const bar = el(prefix + 'bar');
    bar.hidden = waiting || stopping || !active && j.result !== 'completed';
    bar.max = m.total || 1;
    if (j.result === 'completed') bar.value = bar.max;
    else if (m.total) bar.value = m.processed || 0;
    else bar.removeAttribute('value');
    const elapsed = (Date.parse(finish) - Date.parse(j.started)) / 1000;
    const deadline = waiting && j.claim_deadline;
    text(prefix + 'throughput', deadline ? [
      j.provider === 'QUEUED' && 'Kaggle provides no GPU ETA or queue position.',
      Date.parse(deadline) <= Date.parse(current) ? 'CSV expired' :
        'CSV expires ' + date(deadline) + ' (' + span(current, deadline) + ' left to claim)'
    ].filter(Boolean).join(' ') : [span(j.created, j.confirmed || current) + ' elapsed',
      elapsed > 0 && m.processed && (m.processed / elapsed).toFixed(1) + ' articles/s',
      active && !stopping && !waiting && !j.check_only && 'Pause holds GPU time for up to 2 min', m.error_type].filter(Boolean).join(' \u00b7 '));
    const link = el(prefix + 'cancel-link');
    link.hidden = !stopping || !j.notebook;
    if (!link.hidden) {
      link.href = j.notebook;
      link.textContent = 'Cancel ' + (version ? version + ' ' : '') + 'on Kaggle ↗';
    }
    el(prefix + 'release').hidden = !active || !j.version || !(stopping || j.finished);
    el(prefix + 'release').disabled = changing;
    el(prefix + 'stop-job').hidden = stopping || !active || !!j.finished;
    text(prefix + 'stop-job', 'Stop ' + (prefix ? 'B' : 'A') + (version ? ' · ' + version : ''));
    el(prefix + 'pause-job').hidden = el(prefix + 'stop-job').hidden || !!j.check_only;
    el(prefix + 'pause-job').disabled = changing || !['running', 'paused', 'pausing'].includes(j.state);
    el(prefix + 'stop-job').disabled = changing || j.command === 'stop';
    text(prefix + 'pause-job', j.command === 'pause' ? 'Resume' : 'Pause');
  }

  function hideSecondary() {
    for (const key of ['a-controls','b-controls','b-panel','b-desk']) el(key).hidden = true;
    el('b-file').disabled = el('b-check').disabled = el('b-start-job').disabled = true;
  }

  function drawSecondary(p, current) {
    if (!hasB(p)) return hideSecondary();
    el('b-panel').hidden = el('b-desk').hidden = false;
    const b = p.secondary, j = b.job, active = alive(j);
    for (const [id, slot] of [['a',p], ['b',b]]) {
      const toggle = el(id + '-power'), run = slot.job;
      el(id + '-controls').hidden = false;
      toggle.disabled = changing || busy || (!slot.enabled && (!report.kaggle ||
        (id === 'b' && !b.available) || (alive(run) && run.command === 'stop')));
      toggle.setAttribute('aria-checked', String(slot.enabled));
      toggle.textContent = slot.enabled ? 'On' : 'Off';
      text(id + '-status', alive(run) ? [roles[run.role], run.dataset, stateName(run.state),
        run.metrics?.phase].filter(Boolean).join(' · ') : slot.enabled ? 'Ready for a CSV' : 'Off');
    }
    drawSession('b-', {...b, v2c_relay:!b.v2c_direct}, j, current);
    el('b-confirm').disabled = changing;
    const targets = p.targets?.v2c || [], select = el('b-target');
    const key = JSON.stringify(targets.map(t => [t.id, t.name]));
    if (targetsB !== key || active) {
      const value = active ? j.dataset : targets.some(t => t.id === destinationB)
        ? destinationB : targets.length === 1 ? targets[0].id : '';
      if (select.value !== value) el('b-file').value = '';
      const choices = targets.map(t => new Option(t.name + ' · ' + t.id, t.id));
      if (active && !targets.some(t => t.id === value)) choices.push(new Option(value, value));
      if (!value) choices.unshift(new Option(targets.length ? 'Choose a database' : 'No database available', ''));
      select.replaceChildren(...choices);
      select.value = destinationB = value;
      targetsB = active ? '' : key;
    }
    if (active && !j.check_only) {
      el('b-batch').value = String(j.batch);
      el('b-job-limit').value = String(j.minutes);
    }
    const locked = Boolean(busyB() || changing || busy);
    const blocked = !b.available ? 'Worker B needs a public HTTPS connection to the backend.' :
      !b.enabled ? 'Turn on Worker B in Settings to run a second CSV.' :
      !report.kaggle ? 'Configure Kaggle access in Settings.' :
      !select.value ? 'Choose a V2-C database before selecting a CSV.' :
      report.roles.v2c.jobs.length || Object.values(report.roles).some(r => running(r))
        ? 'Finish backend processing and model connections before starting a job.' : '';
    const route = drawRoute('b-', p, j, locked, true);
    text('b-db-instructions', route === 'direct'
      ? 'Kaggle writes directly to RDS with its own temporary login.' +
        (p.v2c_checkpoints ? ' Saves every 10,000 articles and at the end of the CSV.' : '')
      : 'Kaggle runs the models. Render publishes to RDS. Staged rows expire if the job stops.');
    select.disabled = locked || !targets.length;
    el('b-batch').disabled = el('b-job-limit').disabled = locked;
    el('b-file').disabled = el('b-check').disabled = locked || !!blocked;
    el('b-check').hidden = false;
    el('b-start-job').disabled = el('b-file').disabled || !el('b-file').files?.length;
    el('b-notebook').hidden = !j?.notebook;
    if (j?.notebook) el('b-notebook').href = j.notebook;
    el('b-desk').dataset.state = b.enabled ? 'on' : 'off';
    text('b-title', uploadingB || report.submitting_b ? 'Submitting CSV…' :
      active ? stateName(j.state) : !b.enabled ? 'Off' : blocked ? 'Unavailable' : 'Choose a CSV');
    text('b-data-hint', active ? 'Submitted ' + date(j.created) + ' · ' + span(j.created, current) + ' elapsed' :
      blocked || 'Check database uses CPU only. Run on Kaggle B requests a GPU for one file.');
    drawProgress('b-', j, 'v2c', select.value, current);
  }

  async function request(path, body) {
    if (!token() || changing || !report?.power) return;
    const upload = path === '/jobs';
    const second = (upload ? body.get('worker') : body.worker) === 'b';
    const prefix = second ? 'b-' : '';
    if (upload && (second ? uploadingB : uploading)) return;
    if (upload && second) uploadingB = true;
    else if (upload) uploading = true;
    else changing = true;
    text('error', '');
    text(prefix + 'job-error', '');
    draw();
    try {
      if (upload) {
        const res = await fetch(url() + path, {method:'POST', body, headers:{'X-Admin-Token':token()}});
        if (!res.ok) {
          const msg = (await res.json().catch(() => ({}))).detail;
          throw new Error(typeof msg === 'string' ? msg : 'Upload unconfirmed. Refresh before retrying.');
        }
        el(prefix + 'file').value = '';
      } else await api(path, body);
    } catch (err) {
      text(path === '/power' || body.action === 'confirm-ended' ? 'error' : prefix + 'job-error', err.message);
    } finally {
      await refresh();
      if (upload && second) uploadingB = false;
      else if (upload) uploading = false;
      else changing = false;
      draw();
    }
  }

  function chooseCsv(id) {
    el('role').value = id;
    selectedTargets = '';
    el('file').value = '';
    text('job-error', '');
    drawPower();
  }

  let pendingSettings;
  function focusSettings() {
    if (!pendingSettings || byId('app').dataset.desk !== 'admin') return;
    if (byId('admin-dashboard').classList.contains('hidden')) {
      byId('admin-login').scrollIntoView({block:'start'});
      return;
    }
    const {id, target} = pendingSettings;
    pendingSettings = null;
    if (target === 'create') {
      const button = byId('admin-create-' + (id === 'precompute' ? 'cached' : id));
      button.click();
      button.scrollIntoView({block:'center'});
    } else {
      byId(target === 'power' ? 'gpu-power-panel' : 'gpu-desk').scrollIntoView({block:'start'});
    }
  }

  async function settings(id, target = 'worker') {
    if (target === 'worker' && token()) {
      await openData('backend', id);
      el('model-controls').open = true;
      el('model-controls').scrollIntoView({block:'center'});
      return;
    }
    await window.setAppRole('admin');
    pendingSettings = {id, target:target === 'worker' ? 'power' : target};
    focusSettings();
  }

  async function openData(mode, id, dataset) {
    if (dataset && mode === 'kaggle' && !alive(currentJob) && !uploading) {
      if (destinations[id] !== dataset) el('file').value = '';
      destinations[id] = dataset;
      selectedTargets = '';
    }
    await window.setAppRole('editor');
    if (mode === 'kaggle' && id && id !== csvRole() && !alive(currentJob) && !uploading) chooseCsv(id);
    window.Editor.route(mode, id, mode === 'backend');
    byId('data-' + mode + '-tab').scrollIntoView({block:'start'});
  }

  el('settings').onclick = () => settings(csvRole(), 'power');
  el('create').onclick = () => settings(csvRole(), 'create');
  byId('backend-create').onclick = () => settings(backendRole(), 'create');
  byId('backend-settings').onclick = () => settings(backendRole());
  el('pick').onclick = () => openData('kaggle');
  el('file').onchange = el('job-limit').onchange = drawPower;
  el('transport').onchange = el('b-transport').onchange = drawPower;
  const transport = prefix => !prefix && csvRole() !== 'v2c' ? 'auto' : el(prefix + 'transport').value || 'auto';
  el('target').onchange = () => {
    destinations[csvRole()] = el('target').value;
    if (csvRole() === 'v2c') window.V2C?.select(el('target').value);
    el('file').value = '';
    text('job-error', '');
    drawPower();
  };
  el('power').onclick = () => request('/power', {enabled: !masterOn(report.power)});
  el('a-power').onclick = () => request('/power', {worker:'a', enabled:!report.power.enabled});
  el('b-power').onclick = () => request('/power', {worker:'b', enabled:!report.power.secondary.enabled});
  el('b-settings').onclick = () => settings('v2c', 'power');
  el('b-file').onchange = drawPower;
  el('b-target').onchange = () => {
    destinationB = el('b-target').value;
    el('b-file').value = '';
    text('b-job-error', '');
    drawPower();
  };
  el('b-check').onclick = () => request('/jobs/check', {worker:'b', role:'v2c',
    dataset:el('b-target').value, transport:transport('b-'), generation:report.power.secondary.generation});
  const controlB = action => request('/jobs/control', {worker:'b', id:report.power.secondary.job.id, action});
  el('b-pause-job').onclick = () => controlB(report.power.secondary.job.command === 'pause' ? 'resume' : 'pause');
  el('b-release').onclick = () => controlB('refresh');
  el('b-stop-job').onclick = () => controlB('stop');
  el('b-confirm').onclick = () => {
    if (confirm('Confirm the private Worker B notebook has ended.')) return controlB('confirm-ended');
  };
  el('b-start-job').onclick = () => {
    if (el('b-start-job').disabled) return;
    const form = new FormData();
    for (const [key, value] of Object.entries({worker:'b', role:'v2c', dataset:el('b-target').value,
      transport:transport('b-'), batch:el('b-batch').value, minutes:el('b-job-limit').value,
      generation:report.power.secondary.generation, file:el('b-file').files[0]})) form.append(key, value);
    return request('/jobs', form);
  };
  el('check').onclick = () => {
    if (!el('check').disabled && csvRole() === 'v2c')
      return request('/jobs/check', {role:'v2c', dataset:el('target').value, transport:transport(''), generation:report.power.generation});
  };
  const jobAction = action => request('/jobs/control', {id:currentJob.id, action});
  el('pause-job').onclick = () => jobAction(currentJob.command === 'pause' ? 'resume' : 'pause');
  el('release').onclick = () => jobAction('refresh');
  el('stop-job').onclick = () => jobAction('stop');
  el('confirm').onclick = () => {
    if (confirm('Confirm you checked the private notebook and the session is no longer running.')) jobAction('confirm-ended');
  };
  el('start-job').onclick = () => {
    if (el('start-job').disabled) return;
    const form = new FormData();
    for (const [key, value] of Object.entries({role:csvRole(), dataset:el('target').value, batch:el('batch').value,
      transport:transport(''), minutes:el('job-limit').value, generation:report.power.generation, file:el('file').files[0]})) form.append(key, value);
    return request('/jobs', form);
  };

  const hostName = () => report?.render ? 'Render' : ConnectionManager.usesLaptop() ? 'Laptop' : 'Connected backend';

  function drawBackend() {
    const id = backendRole(), r = report?.roles[id];
    byId('backend-tab-name').textContent = hostName();
    byId('backend-host').textContent = hostName().toUpperCase();
    const dest = id === 'v2c' ? byId('backend-v2c-dataset').value : byId(id === 'live' ? 'live-active-dataset-select' : 'editor-active-dataset-select').value;
    byId('backend-create').hidden = !!dest && id !== 'v2c';
    el('model-controls').hidden = !token();
    byId('backend-settings').textContent = token() ? 'Model controls' : 'Unlock settings ↗';
    byId('backend-state').dataset.online = String(r?.state === 'ready' && !r.prepare);
    const job = r?.jobs.find(item => item.dataset === dest) || r?.jobs[0];
    const sample = job || (r?.last && r.last.dataset === dest ? r.last : null);
    byId('backend-state').textContent = !r ? (token() ? disconnected ? 'Status unavailable' : 'Checking status' : 'Controls locked')
      : job ? stateName(job.state) : running(r) && !r.prepare ? 'Worker · ' + stateName(r.state) : 'Idle';
    byId('backend-progress').hidden = !sample;
    if (!sample) return;
    const {processed, total, batches, elapsed} = sample;
    const paused = ['paused', 'pausing'].includes(sample.state);
    byId('backend-phase').textContent = [!job && 'Last job', roles[id], sample.dataset, stateName(sample.state), sample.phase].filter(Boolean).join(' · ');
    byId('backend-count').textContent = (processed ?? 0) + (total ? ' / ' + total : '') + ' articles · ' + batches + ' batches';
    const bar = byId('backend-bar');
    bar.hidden = !job && !total;
    bar.max = total || 1;
    if (total) bar.value = processed || 0;
    else bar.removeAttribute('value');
    byId('backend-throughput').textContent = [seconds(elapsed) + ' elapsed',
      elapsed > 0 && processed > 0 && (processed / elapsed).toFixed(1) + ' articles/s',
      sample.reused > 0 && sample.reused + ' reused', paused && 'Pause lasts up to 2 min',
      r.jobs.length > 1 && 'Controls affect all ' + r.jobs.length + ' jobs in this pipeline'].filter(Boolean).join(' · ');
    byId('backend-pause').textContent = paused ? 'Resume' : 'Pause';
    byId('backend-pause').hidden = byId('backend-stop').hidden = !job;
    byId('backend-pause').disabled = byId('backend-stop').disabled = busy || r.jobs.some(item => item.state === 'saving');
  }

  function draw() {
    drawBackend();
    if (!report) return;
    const id = role(), r = report.roles[id], active = running(r);
    const job = r.jobs[0], sample = job || r.last;
    el('model-run').hidden = !active && !sample && !r.message;
    el('pick').disabled = false;
    el('confirm').disabled = changing;
    const occupied = busyB() || busy || uploading || changing || report.submitting || alive(report.power?.job);
    const blocked = occupied || active || job || !r.enabled || !report.secret;
    const stopping = Object.values(report.roles).some(item => item.state === 'stopping');
    const powerKnown = report.power?.enabled != null && !report.power.error;
    const managed = active && !r.prepare && r.state !== 'stopping';
    const paused = job && ['paused', 'pausing'].includes(job.state);
    const saving = job?.state === 'saving';
    const device = r.metrics?.devices || [];
    const allowed = {download: true, colab: !blocked && report.callback, start: !blocked && report.kaggle && powerKnown && !stopping,
      prepare: !occupied && !active && !job && (report.power?.full || !blocked) && report.kaggle, auto: managed, stop: managed && !job, pause: job && !paused && !saving,
      resume: paused, 'save-stop': job && !saving};
    el('model-controls').querySelectorAll('[data-gpu]').forEach(b => { b.disabled = busy || !allowed[b.dataset.gpu]; });
    el('auto').disabled = busy || (active && !managed);
    if (active && !busy) el('auto').checked = r.auto_stop;
    byId('backend-role').disabled = busy;
    el('limit').disabled = busy || !!active;
    if (active && r.minutes) el('limit').value = String(r.minutes);
    el('refresh').disabled = !report.kaggle || quotaBusy;
    el('private').hidden = !r.notebook;
    if (r.notebook) el('private').href = r.notebook;
    el('local').hidden = ConnectionManager.usesLaptop();
    el('local').href = 'http://127.0.0.1:5000/?compute=' + id;
    text('route', hostName() + ' runs the import. The worker handles model inference for ' + roles[id] + '.');
    text('k-help', id === 'v2c' && report.power.v2c_direct
      ? 'For direct RDS writes, turn on master power and open Computation → Full Kaggle job → Live V2-C. Use Check database first. No database secret or model worker start required.'
      : id === 'v2c' && report.power.v2c_relay
      ? 'For V2-C, turn on master power and open Computation → Full Kaggle job. Render handles database access. Only a separate model worker needs WORKER_TOKEN.'
      : 'For full jobs, enable NEWSREC_KAGGLE_DATABASE_URL in the private notebook’s Secrets. Split precompute also needs NEWSREC_KAGGLE_CACHED_DATABASE_URL. Only model workers need WORKER_TOKEN.');
    text('start-hint', !powerKnown ? 'Cannot verify master power. Check the database connection.' :
      busyB() || alive(report.power.job) || report.submitting || uploading ? 'Wait for the full CSV job to close before starting a worker.' :
      active && r.prepare ? 'Saving setup only. This does not connect a worker.' :
      active && r.state === 'ready' ? 'Worker verified. Select the destination and CSV below.' :
      active ? r.message || 'Waiting for the worker to connect.' :
      stopping ? 'Waiting for Kaggle shutdown.' :
      job ? 'Wait for backend processing to finish.' :
      report.power.full && report.kaggle && !report.secret ? 'For full jobs, turn on master power and open Computation → Full Kaggle job. Start worker is for model-only processing and requires REMOTE_MODEL_TOKEN.' :
      !r.enabled ? 'GPU processing is disabled for this pipeline on this backend.' :
      !report.secret ? 'Set REMOTE_MODEL_TOKEN on this backend.' :
      !report.kaggle ? 'Set KAGGLE_USERNAME and KAGGLE_API_TOKEN on this backend.' :
      (report.power.enabled ? '' : 'Start turns on master power. ') + 'For a full Kaggle CSV job, go directly to Computation.');
    text('c-help', !report.secret ? 'Set REMOTE_MODEL_TOKEN on this backend.'
      : !report.callback ? 'Standalone downloads work now. For automatic pairing, set NEWSREC_DASHBOARD_URL to this backend’s public HTTPS address.'
      : 'Pair & download connects ' + r.name + ' automatically after you run the cells with WORKER_TOKEN. No worker URL to paste.');
    text('state', roles[id] + ' · ' + (active && !r.prepare ? (providers[r.provider] || 'GPU') + ' · ' : '') +
      (r.prepare ? 'Setup' : stateName(r.state)));
    el('state').dataset.active = r.state === 'ready' && !r.prepare ? 'yes' : 'no';
    text('device', device.map(d => d.name + ' · ' + d.used + '/' + d.total + ' MiB' +
      (d.usage == null ? '' : ' · ' + d.usage + '%')).join(' / ') || '—');
    text('uptime', seconds(r.metrics?.uptime));
    text('compute', sample ? (r.jobs.length > 1 ? r.jobs.length + ' jobs · ' : '') + sample.state + ' · ' + seconds(sample.elapsed) : 'No jobs yet');
    text('batches', sample ? sample.batches + ' · ' + sample.reused + ' from cache' : '—');
    text('log', [r.version && 'v' + r.version, r.provider_state,
      active && r.provider === 'kaggle' && !r.prepare && 'Requested limit ' + r.minutes + ' min', ...(r.events || []), r.message,
      r.seen && 'Last seen ' + date(r.seen * 1000), r.jobs.length > 1 && 'Controls affect all active jobs in this pipeline.']
      .filter(Boolean).join(' · ') || 'No worker activity yet.');
    lastHeader = Date.now();
    drawPower();
    const entries = Object.fromEntries(Object.entries(report.roles).filter(([, value]) => running(value) && !value.prepare));
    const fullJob = report.power?.job;
    const second = report.power?.secondary?.job;
    powerState(report.power?.secondary?.enabled || report.power?.enabled, report.now);
    if (alive(second)) entries.v2c_b = {provider:'kaggle', state:second.state,
      full_job:true, heartbeat:second.heartbeat, check_only:second.check_only, metrics:second.metrics};
    if (alive(fullJob)) entries[fullJob.role] = {provider:'kaggle', state:fullJob.state,
      full_job:true, heartbeat:fullJob.heartbeat, check_only:fullJob.check_only, metrics:fullJob.metrics};
    const states = Object.fromEntries(Object.entries(report.roles).map(([key, value]) =>
      [key, value.jobs.map(job => job.state)]));
    if (alive(second)) states.v2c.push(second.state);
    if (alive(fullJob)) states[fullJob.role].push(fullJob.state);
    PipelineActivity.badge(states, disconnected || Boolean(report.power?.error));
    updateRuns(entries);
  }

  let revision = 0;
  const gpu = id => byId('aws-' + id);
  let awsState, sending = false, awsRevision = 0, targetKey;
  function awsError(message) {
    gpu('error').textContent = gpu('alert').textContent = message;
  }

  function renderAws() {
    const data = awsState, job = data?.job, active = job && !job.confirmed;
    const on = data?.enabled, ready = on && data.quota > 0 && !active && !sending;
    const quota = data?.quota == null ? 'Quota unavailable' : data.quota === 0
      ? 'Waiting for AWS GPU quota · L-2F1EB012' : 'GPU quota ' + data.quota;
    const phase = job?.command === 'stop' ? 'Shutdown requested' : job?.metrics.phase || 'Provisioning';
    gpu('health').textContent = gpu('state').textContent = !data ? 'AWS status unavailable' :
      [on ? 'On' : 'Off', quota, active ? phase + ' · ' + data.provider : 'No active job'].join(' · ');
    gpu('power').textContent = on ? 'Turn off' : active ? 'Retry shutdown' : 'Turn on';
    gpu('power').disabled = !data || (!on && !active && !data.quota);
    gpu('stop').disabled = !active && !sending;
    const targets = report?.power?.targets?.v2c || [];
    const key = JSON.stringify(targets);
    if (key !== targetKey) {
      const old = gpu('target').value;
      gpu('target').replaceChildren(new Option(targets.length ? 'Choose database' : 'No V2-C database', ''),
        ...targets.map(t => new Option(t.name + ' · ' + t.id, t.id)));
      if (targets.some(t => t.id === old)) gpu('target').value = old;
      else if (targets.length === 1) gpu('target').value = targets[0].id;
      targetKey = key;
    }
    for (const id of ['file','batch','minutes','target']) gpu(id).disabled = !ready;
    gpu('run').disabled = !ready || !gpu('file').files?.length || !gpu('target').value;
    gpu('progress').textContent = sending ? 'Uploading and requesting server…' : job ?
      [job.dataset, new Date(job.created).toLocaleString(), job.minutes + ' min limit',
       (job.metrics.processed || 0) + ' processed', job.result, job.provider].filter(Boolean).join(' · ') : '';
  }

  async function syncAws(path = '', body) {
    const version = ++awsRevision, current = generation;
    try {
      const result = await api('/aws' + path, body);
      if (version !== awsRevision || current !== generation) return;
      awsState = result;
      if (body) awsError('');
      if (path === '/run') gpu('file').value = '';
    } catch (error) {
      if (version !== awsRevision || current !== generation) return;
      if (!body) awsState = null;
      awsError(error.message);
    } finally {
      if (path === '/run') sending = false;
      if (open && current === generation) renderAws();
    }
  }

  if (gpu('panel')) {
    gpu('open').onclick = () => openData('aws');
    gpu('settings').onclick = async () => {
      await window.setAppRole('admin');
      gpu('panel').scrollIntoView({block:'center'});
    };
    gpu('file').onchange = gpu('target').onchange = renderAws;
    gpu('power').onclick = () => syncAws('/power', {enabled:!awsState.enabled &&
      !(awsState.job && !awsState.job.confirmed)});
    gpu('stop').onclick = () => syncAws('/power', {enabled:false});
    gpu('run').onclick = () => {
      const minutes = gpu('minutes').value;
      if (!window.confirm('Start one paid AWS GPU for up to ' + minutes + ' minutes for ' +
          gpu('target').value + '?')) return;
      const form = new FormData();
      form.append('file', gpu('file').files[0]);
      form.append('dataset', gpu('target').value);
      form.append('batch', gpu('batch').value);
      form.append('minutes', minutes);
      form.append('generation', awsState.generation);
      sending = true;
      renderAws();
      syncAws('/run', form);
    };
  }

  async function refresh() {
    clearTimeout(timer);
    if (!open || !token()) return;
    const current = generation, requestId = ++revision;
    try {
      if (document.hidden) return;
      const next = await api('');
      if (current !== generation || requestId !== revision) return;
      if (disconnected) text('notice', '');
      disconnected = false;
      if (alive(next.power?.job) && csvRole() !== next.power.job.role) chooseCsv(next.power.job.role);
      report = next;
      if (!sending && gpu('panel')?.tagName) syncAws();
      draw();
      quota();
    } catch (err) {
      if (current === generation && requestId === revision) {
        disconnected = true;
        hideSecondary();
        PipelineActivity.badge({}, true);
        workerHealth = {};
        updateRuns({});
        report = null;
        drawBackend();
        byId('backend-state').textContent = 'Status unavailable';
        text('start-hint', '');
        text('power-status', 'Power unverified');
        text('data-title', 'Status unavailable');
        el('data').dataset.state = 'error';
        text('data-hint', 'Unable to verify Kaggle power. Check the backend connection in Settings.');
        el('target').disabled = true;
        el('progress').hidden = true;
        el('check').disabled = el('start-job').disabled = el('file').disabled = true;
        el('db-setup').hidden = true;
        text('state', 'Status unavailable');
        el('state').dataset.active = 'no';
        el('auto').disabled = el('role').disabled = el('limit').disabled = true;
        for (const id of ['device', 'uptime', 'compute', 'batches', 'log']) text(id, '');
        text('notice', err.message);
        el('power').disabled = true;
        el('model-controls').querySelectorAll('[data-gpu]').forEach(b => { b.disabled = true; });
      }
    } finally {
      if (current === generation && requestId === revision && open) {
        clearTimeout(timer);
        timer = setTimeout(refresh, (awsState?.job && !awsState.job.confirmed) || busyB() || alive(report?.power?.job) || report && Object.values(report.roles).some(r => running(r) || r.jobs.length) ? 3500 : 18000);
      }
    }
  }

  async function act(action, backend = false) {
    if (busy || !report || !token()) return;
    const id = backend ? backendRole() : role();
    const notice = backend ? byId('backend-error') : el('notice');
    busy = true;
    notice.textContent = 'Sending request…';
    draw();
    try {
      const result = await api('', {role:id, action, auto_stop:el('auto').checked, minutes:Number(el('limit').value),
        enable_power:action === 'start' && report.power.enabled === false});
      if (result instanceof Blob) {
        const link = document.createElement('a');
        link.href = URL.createObjectURL(result);
        link.download = 'newsrec-colab-' + id + '.ipynb';
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      }
      notice.textContent = action === 'colab' ? 'Open the paired file on your own runtime. Waiting for connection.' : '';
    } catch (err) {
      notice.textContent = err.message;
    } finally {
      await refresh();
      busy = false;
      draw();
    }
  }

  function access(value) {
    generation++;
    clearTimeout(timer);
    open = value && !!token() && ['admin', 'editor'].includes(document.getElementById('app').dataset.desk);
    if (byId('app').dataset.desk !== 'admin') pendingSettings = null;
    if (open) refresh();
    else {
      report = null;
      awsState = null;
      if (gpu('panel')?.tagName) {
        gpu('file').value = '';
        renderAws();
      }
      hideSecondary();
      drawBackend();
      lastQuota = 0;
      el('check').disabled = el('start-job').disabled = el('file').disabled = true;
      el('db-setup').hidden = true;
      el('progress').hidden = true;
      if (!token()) {
        el('model-controls').hidden = true;
        el('b-file').value = targetsB = destinationB = '';
        el('b-target').replaceChildren();
        el('file').value = '';
        el('create').hidden = true;
        el('settings').onclick = () => settings(csvRole(), 'power');
        text('settings', 'Unlock settings ↗');
        text('data-title', 'Settings locked');
        el('data').dataset.state = 'locked';
        el('target').disabled = true;
        text('data-hint', 'Unlock System Settings to check Kaggle power.');
        el('target').replaceChildren(new Option('Unlock settings', ''));
        selectedTargets = '';
      }
    }
  }

  function select(value) {
    if (!roles[value]) return;
    byId('backend-role').value = value;
    text('notice', '');
    el('auto').checked = true;
    draw();
    drawHeader();
  }

  el('role').onchange = () => chooseCsv(csvRole());
  byId('backend-pause').onclick = () => act(['paused','pausing'].includes(report?.roles[backendRole()].jobs[0]?.state) ? 'resume' : 'pause', true);
  byId('backend-stop').onclick = () => act('save-stop', true);
  el('model-controls').querySelectorAll('[data-gpu]').forEach(b => {
    b.disabled = true;
    b.onclick = () => act(b.dataset.gpu);
  });
  el('refresh').onclick = () => quota(true);
  el('auto').onchange = () => { if (running(report?.roles[role()])) act('auto'); };
  setInterval(() => {
    if (!open) header();
  }, 12000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) open ? refresh() : header(); });
  return {access, select, header, settings, focusSettings, openData, backend:drawBackend, refresh};
})();
