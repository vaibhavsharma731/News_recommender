// Each reading is optional. Keep measured zeroes and omit missing values.
function fillMonitoringMetrics(list, entries) {
  list.replaceChildren();
  for (const [label, value] of entries) {
    if (value == null || value === false || value === '') continue;
    const item = document.createElement('div');
    const name = document.createElement('dt');
    const reading = document.createElement('dd');
    name.textContent = label;
    reading.textContent = value;
    item.append(name, reading);
    list.appendChild(item);
  }
  list.hidden = !list.childElementCount;
}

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
    const label = watching ? '' : 'Refresh paused';
    el('mon-feed').textContent = [label, message, lastCheck && 'Checked ' + stamp(lastCheck)].filter(Boolean).join(' · ');
    el('mon-feed').dataset.live = String(watching && Boolean(lastCheck));
  }

  // Only enrich the job for the dataset that supplied the article counters.
  function jobsFor(role, data, info, now) {
    const jobs = data.local.map(job => ({...job, source: 'API server'}));
    const job = role === 'v2c' && info?.job;
    if (job?.running) {
      const i = jobs.findIndex(item => item.dataset === info.dataset);
      if (i >= 0 || !jobs.length) {
        const item = jobs[i] || {source: 'API server', state: 'working', dataset: info.dataset};
        jobs[Math.max(0, i)] = {...item, phase: job.phase, processed: job.processed, staged: job.staged,
          elapsed: job.started ? ago(now, job.started) : item.elapsed,
          age: job.updated ? Math.min(item.age ?? Infinity, ago(now, job.updated)) : item.age};
      }
    }
    for (const [remote, slot] of [[data.kaggle, data.kaggle_b ? ' A' : ''], [data.kaggle_b, ' B']]) {
      if (!remote || remote.confirmed) continue;
      const worker = window.GpuDesk?.workerStatus?.(slot === ' B' ? 'v2c_b' : role);
      const source = worker?.fullJob && worker.provider === 'colab' ? 'Colab' : 'Kaggle' + slot;
      jobs.push({...remote, remote: true, source, elapsed: ago(now, remote.created),
        age: remote.heartbeat ? ago(now, remote.heartbeat) : null});
    }
    return jobs;
  }

  const labels = {working: 'Processing', running: 'Processing', saving: 'Saving & stopping',
    paused: 'Paused', pausing: 'Pausing', releasing: 'Awaiting release', stopping: 'Stopping'};

  function hardware(parent, source) {
    const load = [Number.isFinite(source.cpu) && 'CPU ' + source.cpu + '%',
      Number.isFinite(source.ram) && 'RAM ' + source.ram + '%'].filter(Boolean);
    source.devices?.forEach((device, i) => {
      const parts = [Number.isFinite(device.usage) && device.usage + '% busy',
        device.total > 0 && Number.isFinite(device.used) && num(device.used) + ' / ' + num(device.total) + ' MiB'];
      if (parts.some(Boolean)) load.push('GPU ' + (i + 1) + ' · ' + parts.filter(Boolean).join(' · '));
    });
    if (load.length) node(parent, 'p', load.join(' · '), 'mon-hint');
  }

  function jobDetails(parent, job, role, now, worker) {
    const panel = node(parent, 'article', null, 'mon-job');
    const delayed = Number.isFinite(job.age) && (job.remote ? job.age > 20 : job.age > 120 && job.state !== 'paused');
    const paused = ['paused', 'pausing'].includes(job.state);
    panel.dataset.tone = paused || delayed || job.result === 'failed' ? 'warn' : 'active';
    const head = node(panel, 'div', null, 'mon-job-head');
    node(head, 'h3', names[role]);
    if (job.dataset) node(head, 'code', job.dataset);
    const state = job.result ? title(job.result) : labels[job.state] || title(job.state);
    node(head, 'span', state, 'mon-state');
    const phase = job.result ? 'Waiting for notebook shutdown' : job.phase;
    if (phase && title(phase) !== state) node(panel, 'p', title(phase), 'mon-phase');

    const measured = Number.isFinite(job.processed);
    const hasTotal = measured && job.total > 0;
    const showAverage = role === 'v2c' && !job.remote && job.processed > 0 && job.elapsed >= 60;
    const metrics = node(panel, 'dl', null, 'mon-metrics');
    fillMonitoringMetrics(metrics, [
      [role === 'v2c' ? 'Articles processed' : 'Rows processed',
        measured && num(job.processed) + (hasTotal ? ' / ' + num(job.total) : '')],
      ['Staged', Number.isFinite(job.staged) && (job.remote || role !== 'v2c') && num(job.staged)],
      ['Batches', Number.isFinite(job.batches) && num(job.batches)],
      ['From cache', job.reused > 0 && num(job.reused)],
      ['Avg. articles/min', showAverage && num(+(job.processed * 60 / job.elapsed).toFixed(1))],
      [job.remote ? 'Since submission' : 'Elapsed', Number.isFinite(job.elapsed) && duration(job.elapsed)],
    ]);
    if (hasTotal) {
      const bar = node(panel, 'progress');
      bar.max = job.total;
      bar.value = job.processed;
      bar.setAttribute('aria-label', 'Processing progress');
    }
    const details = [job.source];
    if (!job.remote && worker?.provider) details.push(title(worker.provider) + ' worker ' + title(worker.state).toLowerCase());
    if (Number.isFinite(job.elapsed)) details.push((job.remote ? 'Submitted ' : 'Started ') + stamp(now - job.elapsed));
    if (job.remote && job.age == null) details.push('Waiting for first heartbeat');
    if (Number.isFinite(job.age)) {
      const check = job.remote ? 'Last heartbeat' : 'Last update';
      details.push(check + ' ' + duration(job.age) + ' ago' + (delayed ? ' (delayed)' : ''));
    }
    node(panel, 'p', details.join(' · '), delayed ? 'mon-alert' : 'mon-hint');
    if (!job.result) hardware(panel, job);
    if (!job.remote && worker) hardware(panel, worker);
  }

  function indexSummary(parent, info, now, running) {
    if (!info) {
      node(parent, 'p', 'V2-C article counts and index status are unavailable. Refresh to retry.', 'mon-alert');
      return;
    }
    if (info.disabled) return;
    const job = info.job;
    const staged = job?.running && job.staged > 0;
    const status = info.ready ? 'Published' + (Number.isFinite(info.articles) ? ' · ' + num(info.articles) + ' articles' : '')
      : info.compatible === false ? 'Incompatible index · Check Settings'
      : staged ? '' : running ? 'Awaiting publication'
      : info.initialized ? 'Unpublished · ' + (info.can_build || info.can_initialize ? 'Open Computation' : 'Read-only')
      : info.can_initialize ? 'No corpus · Create in Settings' : 'No corpus · Read-only backend';
    const parts = ['V2-C index', info.dataset, status];
    if (staged) parts.push(num(job.staged) + ' staged · Available in Live V2-C after publication');
    node(parent, 'p', parts.filter(Boolean).join(' · '), info.compatible === false ? 'mon-alert' : 'mon-hint');
    if (job && !job.running) {
      const last = ['Last local build', job.error && job.phase !== 'Stopped' ? 'Failed' : job.phase,
        Number.isFinite(job.processed) && num(job.processed) + ' processed',
        job.updated && duration(ago(now, job.updated)) + ' ago'];
      node(parent, 'p', last.filter(Boolean).join(' · '), job.error ? 'mon-alert' : 'mon-hint');
    }
  }

  function traffic(parent, role, t, now) {
    if (!t?.inflight && !t?.samples && !t?.errors) return;
    const row = node(parent, 'div', null, 'mon-requests');
    node(row, 'strong', names[role]);
    const parts = [t.inflight > 0 && num(t.inflight) + ' in flight',
      t.samples > 0 && num(t.samples) + ' recent calls',
      t.samples && Number.isFinite(t.within_target) && num(t.within_target) + ' results within 500 ms',
      Number.isFinite(t.p95_ms) && 'P95 ' + t.p95_ms + ' ms',
      t.empty > 0 && num(t.empty) + ' empty', t.last && 'Last call ' + duration(ago(now, t.last)) + ' ago'];
    node(row, 'span', parts.filter(Boolean).join(' · '));
    if (t.errors) node(row, 'span', num(t.errors) + (t.errors === 1 ? ' error' : ' errors'), 'mon-alert');
  }

  let followed;
  function reset() {
    ++revision;
    lastCheck = followed = null;
    message = 'Checking jobs…';
    el('mon-pipelines').replaceChildren();
    el('mon-traffic').replaceChildren();
    el('mon-idle').textContent = '';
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
    const root = el('mon-pipelines');
    try {
      const {sampled, pipelines, queue_unknown} = await Api.monitoringActivity();
      if (request !== revision) return;
      // One status lookup per poll. Keep the last active dataset in view through publication.
      const v2c = pipelines.v2c;
      const active = v2c.local.find(job => job.dataset) ||
        [v2c.kaggle, v2c.kaggle_b].find(job => job?.dataset && !job.confirmed);
      if (active) followed = active.dataset;
      const dataset = followed || window.V2C?.dataset();
      let info = {disabled: true};
      if (enabled !== false) {
        info = await Api.v2cStatus(dataset).catch(() => null);
        if (request !== revision) return;
        if ((dataset && info?.dataset !== dataset) || (info?.job?.dataset && info.job.dataset !== info.dataset)) info = null;
      }
      const view = document.createDocumentFragment();
      const requests = document.createDocumentFragment();
      const notes = document.createDocumentFragment();
      const states = {}, idle = [];
      let count = 0;
      for (const role of Object.keys(names)) {
        const data = pipelines[role];
        const jobs = jobsFor(role, data, info, sampled);
        const cached = window.GpuDesk?.workerStatus?.(role);
        const worker = data.worker || (cached?.fullJob ? null : cached);
        states[role] = jobs.map(job => job.state);
        count += jobs.length;
        for (const job of jobs) jobDetails(view, job, role, sampled, worker);
        if (!jobs.length && !data.traffic?.inflight && !queue_unknown && (role !== 'v2c' || (info && !info.disabled))) {
          idle.push(names[role]);
        }
        if (worker && !jobs.some(job => !job.remote)) {
          const seen = worker.seen ? ' · Seen ' + duration(ago(sampled, worker.seen)) + ' ago' : '';
          node(notes, 'p', names[role] + ' · ' + title(worker.provider) + ' worker · ' + title(worker.state) + seen, 'mon-hint');
          hardware(notes, worker);
        }
        for (const [last, name] of [[data.kaggle, data.kaggle_b ? 'Kaggle A' : 'Kaggle'], [data.kaggle_b, 'Kaggle B']]) {
          if (!last?.confirmed) continue;
          node(notes, 'p', names[role] + ' · Last ' + name + ' job · ' + title(last.result || last.state) +
            ' · ' + duration(ago(sampled, last.confirmed)) + ' ago', last.result === 'failed' ? 'mon-alert' : 'mon-hint');
        }
        traffic(requests, role, data.traffic, sampled);
      }
      if (requests.childElementCount) {
        node(requests, 'p', 'Last 150 calls per pipeline on this server. P95 excludes errors.', 'mon-hint');
      }
      const partial = queue_unknown || !info;
      if (!count && !partial) node(view, 'p', 'No compute jobs running.', 'mon-empty');
      if (queue_unknown) node(notes, 'p', 'Kaggle queue unavailable. Check the database connection in Settings.', 'mon-alert');
      indexSummary(notes, info, sampled, !!active || info?.job?.running);
      badge(states, partial);
      message = count ? count + (count === 1 ? ' open job' : ' open jobs') : partial ? 'Partial status' : '';
      lastCheck = sampled;
      root.replaceChildren(view, notes);
      el('mon-traffic').replaceChildren(requests);
      el('mon-idle').textContent = idle.length ? 'Idle · ' + idle.join(', ') : '';
    } catch {
      if (request !== revision) return;
      lastCheck = null;
      message = 'Activity unavailable';
      badge({}, true);
      root.replaceChildren();
      el('mon-traffic').replaceChildren();
      el('mon-idle').textContent = '';
      node(root, 'p', 'Cannot verify running jobs. Check the backend connection and refresh.', 'mon-alert');
    }
    feed();
  }
  return {refresh, feed, reset, badge};
})();
