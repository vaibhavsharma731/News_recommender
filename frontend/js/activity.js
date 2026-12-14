/* Operational view. Compute, connected notebooks and serving have separate lifetimes. */
const PipelineActivity = (() => {
  const names = {precompute: 'Precompute', live: 'Live', v2c: 'Live V2-C'};
  const el = id => document.getElementById(id);
  const num = n => Number(n).toLocaleString('en-IN');
  const stamp = epoch => new Date(epoch * 1000).toLocaleTimeString([], {hour12: false});
  const epoch = value => typeof value === 'number' ? value : Date.parse(value) / 1000;
  const ago = (now, when) => Math.max(0, now - epoch(when));
  const duration = s => s >= 3600 ? Math.floor(s / 3600) + 'h ' + Math.floor(s % 3600 / 60) + 'm'
    : s >= 60 ? Math.floor(s / 60) + 'm ' + Math.floor(s % 60) + 's' : Math.floor(s) + 's';
  const title = text => String(text || '').replaceAll('_', ' ').replace(/^./, first => first.toUpperCase());
  let lastCheck, message = 'Connecting…', revision = 0;

  function node(parent, tag, text, css) {
    const element = document.createElement(tag);
    if (css) element.className = css;
    if (text != null) element.textContent = text;
    parent.appendChild(element);
    return element;
  }

  function feed() {
    const watching = el('mon-auto-refresh-toggle').checked && !document.hidden;
    const label = watching ? 'Watching' : 'Refresh paused';
    el('mon-feed').textContent = [label, message, lastCheck && 'Checked ' + stamp(lastCheck)].filter(Boolean).join(' · ');
    el('mon-feed').dataset.live = String(watching && Boolean(lastCheck));
  }

  function localJobs(role, data, info, now) {
    const local = data.local.map(job => ({...job, source: 'API host'}));
    if (role === 'v2c' && info?.job?.running) {
      const job = info.job;
      const item = local[0] || {source: 'API host', state: 'working'};
      local[0] = {...item, phase: job.phase, processed: job.processed, staged: job.staged,
        elapsed: ago(now, job.started), age: Math.min(item.age ?? Infinity, ago(now, job.updated))};
    }
    for (const [remote, source] of [[data.kaggle_b, 'Kaggle B'], [data.kaggle, data.kaggle_b ? 'Kaggle A' : 'Kaggle']]) {
      if (!remote || remote.confirmed) continue;
      local.unshift({...remote, source, elapsed: ago(now, remote.created),
        age: remote.heartbeat ? ago(now, remote.heartbeat) : null});
    }
    return local;
  }

  const labels = {working: 'Processing', running: 'Processing', saving: 'Saving & stopping',
    paused: 'Paused', pausing: 'Pausing', releasing: 'Awaiting release', stopping: 'Stopping'};

  function hardware(parent, source) {
    const load = [Number.isFinite(source.cpu) && 'CPU ' + source.cpu + '%',
      Number.isFinite(source.ram) && 'RAM ' + source.ram + '%'].filter(Boolean);
    if (load.length) node(parent, 'p', load.join(' · '));
    source.devices?.forEach((device, i) => {
      const parts = ['GPU ' + (i + 1), Number.isFinite(device.usage) && device.usage + '% busy',
        device.total > 0 && Number.isFinite(device.used) && num(device.used) + ' / ' + num(device.total) + ' MiB'];
      if (parts.filter(Boolean).length > 1) node(parent, 'p', parts.filter(Boolean).join(' · '));
    });
  }

  function jobDetails(parent, job, role, now) {
    const remote = job.source?.startsWith('Kaggle');
    const details = node(parent, 'div', null, 'mon-work');
    const name = job.dataset || names[role];
    const phase = job.result ? title(job.result) + ' · Waiting for Kaggle shutdown'
      : job.phase || labels[job.state] || title(job.state);
    node(details, 'strong', phase);
    node(details, 'p', [job.source, name, Number.isFinite(job.elapsed) && (remote ? 'Submitted ' : 'Started ') +
      stamp(now - job.elapsed), Number.isFinite(job.elapsed) && duration(job.elapsed)].filter(Boolean).join(' · '));
    if (job.total > 0) {
      const bar = node(details, 'progress');
      bar.max = job.total;
      bar.value = job.processed || 0;
      bar.setAttribute('aria-label', 'Articles processed');
    }
    const counts = [
      job.processed != null && num(job.processed) + (job.total > 0 ? ' / ' + num(job.total) : '') + ' rows',
      job.staged != null && num(job.staged) + ' staged',
      job.batches > 0 && num(job.batches) + ' batches',
    ].filter(Boolean);
    if (counts.length) node(details, 'p', counts.join(' · '));
    if (!job.result) hardware(details, job);
    if (remote && job.age == null) node(details, 'p', 'Awaiting first heartbeat');
    if (Number.isFinite(job.age)) {
      const delayed = remote ? job.age > 20 : job.age > 120 && job.state !== 'paused';
      const check = remote ? 'Heartbeat' : 'Progress update';
      node(details, 'p', check + (delayed ? ' delayed · ' : ' · ') + duration(job.age) + ' ago', delayed ? 'mon-alert' : '');
    }
  }

  function card(root, role, data, info, now, queueUnknown) {
    const t = data.traffic, worker = data.worker;
    const jobs = localJobs(role, data, info, now);
    const unknown = queueUnknown || (role === 'v2c' && !info);
    const paused = jobs.length && jobs.every(job => job.state === 'paused');
    const state = jobs.length > 1 ? jobs.length + ' jobs' : jobs.length ? labels[jobs[0].state] || title(jobs[0].state)
      : t.inflight ? 'Serving' : unknown ? 'Unverified' : 'Idle';
    const panel = node(root, 'article', null, 'mon-pipe');
    panel.dataset.tone = paused ? 'warn' : jobs.length || t.inflight ? 'active' : unknown ? 'warn' : 'idle';
    const head = node(panel, 'header');
    node(head, 'h3', names[role]);
    node(head, 'span', state, 'mon-state');
    for (const job of jobs) jobDetails(panel, job, role, now);
    if (!jobs.length) {
      node(panel, 'p', unknown ? 'Compute status incomplete' : 'No compute job running', 'mon-calm');
    }
    if (worker) {
      const seen = worker.seen ? ' · seen ' + duration(ago(now, worker.seen)) + ' ago' : '';
      node(panel, 'p', title(worker.provider) + ' worker · ' + title(worker.state) + seen, 'mon-worker');
      hardware(panel, worker);
    }
    for (const [last, name] of [[data.kaggle, data.kaggle_b ? 'Kaggle A' : 'Kaggle'], [data.kaggle_b, 'Kaggle B']]) {
      if (!last?.confirmed) continue;
      node(panel, 'p', 'Last ' + name + ' job · ' + title(last.result || last.state) + ' · ' +
        duration(ago(now, last.confirmed)) + ' ago', last.result === 'failed' ? 'mon-alert' : '');
    }
    if (role === 'v2c') {
      const status = !info ? 'Index check unavailable' : info.disabled ? 'Index disabled on this backend'
        : info.ready ? 'Index ready · ' + num(info.articles) + ' articles'
        : info.compatible === false ? 'Incompatible index · Check Settings'
        : info.initialized ? 'Unpublished · ' + (info.can_build || info.can_initialize ? 'Open Computation' : 'Read-only')
          : info.can_initialize ? 'No corpus · Create in Settings' : 'No corpus · Read-only backend';
      node(panel, 'p', (info?.dataset ? info.dataset + ' · ' : '') + status, !info || info.compatible === false ? 'mon-alert' : '');
      if (info?.job && !info.job.running) {
        const j = info.job;
        node(panel, 'p', 'Last local build · ' + (j.error && j.phase !== 'Stopped' ? 'Failed during ' : '') +
          j.phase + ' · ' + duration(ago(now, j.updated)) + ' ago', j.error ? 'mon-alert' : '');
      }
    }
    const stats = node(panel, 'div', null, 'mon-traffic');
    const last = t.last ? 'Last ' + duration(ago(now, t.last)) + ' ago' : 'No calls yet';
    node(stats, 'p', 'Requests · ' + t.inflight + ' in flight · ' + last);
    const grid = node(stats, 'dl');
    for (const [label, value] of [
      ['Results ≤500 ms', t.samples ? t.within_target + '/' + t.samples : '—'],
      ['P95', t.p95_ms == null ? '—' : t.p95_ms + ' ms'], ['Empty', t.empty], ['Errors', t.errors],
    ]) {
      const cell = node(grid, 'div');
      node(cell, 'dt', label);
      node(cell, 'dd', value, label === 'Errors' && value > 0 ? 'mon-alert' : '');
    }
    return jobs.length;
  }

  function reset() {
    ++revision;
    lastCheck = null;
    message = 'Connecting…';
    el('mon-pipelines').replaceChildren();
    feed();
  }

  function badge(states = {}, unknown = false) {
    const button = el('mon-job-count');
    const entries = Object.entries(states).flatMap(([key, jobs]) =>
      jobs.map(state => ({name: names[key], state})));
    const paused = entries.length && entries.every(item => item.state === 'paused');
    const n = entries.length;
    button.hidden = !unknown && !n;
    button.dataset.warn = String(Boolean(paused || unknown));
    button.textContent = n ? n + (paused ? ' paused' : n === 1 ? ' job' : ' jobs') : '?';
    button.parentElement.title = entries.map(item => item.name + ' · ' + (labels[item.state] || item.state))
      .concat(unknown ? ['Some job status is unavailable'] : []).join('\n') || 'Monitoring';
  }

  async function refresh(enabled) {
    const request = ++revision;
    const [snapshot, index] = await Promise.allSettled([
      Api.monitoringActivity(), enabled === false ? {disabled: true} : Api.v2cStatus(window.V2C?.dataset()),
    ]);
    if (request !== revision) return;
    const root = el('mon-pipelines');
    const view = document.createDocumentFragment();
    try {
      if (!snapshot.value) throw new Error('No activity response');
      const {sampled, pipelines, queue_unknown} = snapshot.value;
      let count = 0;
      for (const role of Object.keys(names)) {
        count += card(view, role, pipelines[role], index.value, sampled, queue_unknown);
      }
      if (queue_unknown) node(view, 'p', 'Kaggle queue unavailable. Check the database connection in Settings.', 'mon-alert');
      badge(Object.fromEntries(Object.keys(names).map(role =>
        [role, localJobs(role, pipelines[role], index.value, sampled).map(job => job.state)])), queue_unknown);
      message = count ? count + (count === 1 ? ' open job' : ' open jobs')
        : queue_unknown || !index.value ? 'Partial status' : 'No open jobs';
      lastCheck = sampled;
      root.replaceChildren(view);
    } catch {
      lastCheck = null;
      message = 'Activity unavailable';
      badge({}, true);
      root.replaceChildren();
      node(root, 'p', 'Cannot verify running jobs. Check the backend connection and refresh.', 'mon-alert');
    }
    feed();
  }
  return {refresh, feed, reset, badge};
})();
