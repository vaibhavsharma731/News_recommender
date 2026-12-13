/* Dedicated V2-C workspace. No shared Reader selection or persistent tuning. */
window.V2C = (() => {
  const el = key => document.getElementById('vc-' + key);
  const root = document.getElementById('v2c-view');
  const controls = [
    ['ann', 'Vector search', 'Find candidates with BGE and HNSW'],
    ['keywords', 'Headline search', 'Retrieve by words and phrases'],
    ['entities', 'Entity matches', 'Retrieve and score shared GLiNER names'],
    ['events', 'Event keys', 'Match case IDs, exams and time periods'],
    ['clusters', 'Event groups', 'Retrieve and boost a shared V2-C event'],
    ['links', 'Editorial links', 'Use related stories linked by editors'],
    ['context', 'Context score', 'Weight shared headline and lead terms'],
    ['freshness', 'Freshness score', 'Reward closer publication dates']
  ];
  const labels = {similarity:'Vector similarity', headline:'Headline overlap', context:'Context',
    entities:'Entity match', event:'Event key', link:'Editorial link', freshness:'Freshness', cluster:'Event group'};
  let active = false, info, selected, timer, poll, page, statusId = 0, uploading = false;
  let searchRequest, runRequest;
  const fmt = value => value == null ? '—' : value.toLocaleString('en-IN');
  const date = value => new Date(value).toLocaleDateString('en-IN', {day:'numeric', month:'short', year:'numeric'});
  const ms = n => Number(n).toFixed(2) + ' ms';
  const node = (tag, text, cls) => {
    const item = document.createElement(tag);
    if (text != null) item.textContent = text;
    if (cls) item.className = cls;
    return item;
  };
  function button(text, action) {
    const b = node('button', text, 'vc-link');
    b.type = 'button';
    b.onclick = action;
    return b;
  }
  function url(raw) {
    try {
      const u = new URL(raw);
      if (['https:', 'http:'].includes(u.protocol) && !u.username && !u.password) return u.href;
    } catch {}
    return '';
  }
  async function api(path, options = {}) {
    const response = await fetch(ConnectionManager.apiBase() + '/v2c/' + path, {cache:'no-store', ...options});
    if (path === 'status' && response.status === 404) {
      return {ready:false, can_build:false, reason:'Live V2-C is unavailable on this backend.'};
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'V2-C is unavailable on this backend.');
    return data;
  }
  function message(text, error = false) {
    el('message').textContent = text;
    el('message').classList.toggle('vc-error', error);
  }
  function panel(view) {
    for (const tab of ['lab','compute']) {
      el(tab).hidden = tab !== view;
      el(tab + '-tab').setAttribute('aria-pressed', String(tab === view));
    }
  }
  function picture(item) {
    const box = node('span', null, 'vc-image');
    box.setAttribute('aria-hidden', 'true');
    const fallback = () => {
      box.querySelector('img')?.remove();
      box.prepend(node('span', (item.section || 'News').slice(0, 2).toUpperCase()));
    };
    const src = url(item.image);
    if (src) {
      const img = node('img');
      img.alt = '';
      img.loading = 'lazy';
      img.referrerPolicy = 'no-referrer';
      img.onerror = fallback;
      img.src = src;
      box.append(img);
    } else fallback();
    return box;
  }
  function headline(item, linked) {
    const copy = node('div', null, 'vc-copy');
    const href = linked && url(item.url);
    const title = node(href ? 'a' : 'strong', item.title, 'vc-title');
    if (href) Object.assign(title, {href, target:'_blank', rel:'noopener noreferrer'});
    copy.append(node('span', [item.section, date(item.published), '#' + item.id].filter(Boolean).join('  ·  '), 'vc-meta'), title);
    return copy;
  }
  function enable() {
    el('run').disabled = !info?.ready || !selected || !!runRequest;
    el('submit').disabled = uploading || !info?.can_build || !info.worker_configured || !!info.job?.running;
    el('rebuild').disabled = uploading || !info?.can_build || !!info.job?.running;
    el('refresh').disabled = uploading;
  }
  function invalidate() {
    runRequest?.abort();
    runRequest = null;
    delete root.dataset.running;
    el('results').replaceChildren();
    el('ms').textContent = '— ms';
    el('timing').textContent = 'Run live to measure the complete recommendation request.';
    el('ms').classList.remove('vc-error');
    message(selected ? 'Ready to run with the selected signals.' : '');
    enable();
  }
  function closeList() {
    clearTimeout(timer);
    searchRequest?.abort();
    el('options').hidden = true;
  }
  function choose(item) {
    selected = item;
    closeList();
    el('q').value = '';
    el('source').replaceChildren(picture(item), headline(item, true));
    invalidate();
  }
  async function search(more = false) {
    clearTimeout(timer);
    searchRequest?.abort();
    if (!info?.ready) return;
    const controller = searchRequest = new AbortController();
    const params = new URLSearchParams({q:el('q').value.trim()});
    if (more && page) {
      params.set('before', page.published);
      params.set('last_id', page.id);
    }
    el('options').hidden = false;
    el('more').hidden = true;
    const list = el('list');
    if (!more) list.textContent = 'Looking up articles…';
    try {
      const data = await api('articles?' + params, {signal:controller.signal});
      if (controller.signal.aborted) return;
      if (!more) list.replaceChildren();
      if (!data.articles.length && !more) list.textContent = 'No articles found. Try fewer words or an exact ID.';
      for (const item of data.articles) {
        const b = button('', () => choose(item));
        b.className = 'vc-option';
        b.append(headline(item, false));
        list.append(b);
      }
      page = data.articles.at(-1);
      el('more').hidden = !data.more;
      if (more) list.children[list.children.length - data.articles.length]?.focus();
      else list.scrollTop = 0;
    } catch (err) {
      if (!controller.signal.aborted) list.textContent = err.message;
    }
  }
  function pair(parent, name, value) {
    const row = node('div', null, 'vc-row');
    row.append(node('span', name), node('b', value));
    parent.append(row);
  }
  function timing(t, elapsed) {
    el('ms').textContent = ms(elapsed);
    el('ms').classList.toggle('vc-error', elapsed > 500);
    const detail = el('timing');
    detail.replaceChildren();
    pair(detail, 'Dispatch and DB checkout', ms(t.dispatch_and_checkout));
    pair(detail, 'Retrieval and decoding', ms(t.retrieve));
    pair(detail, 'Ranking and filters', ms(t.rank));
    pair(detail, 'Server total', ms(t.server));
    pair(detail, 'Outside server timer', ms(Math.max(0, elapsed - t.server)));
    detail.append(node('p', 'Browser time includes transfer and JSON parsing. Server time includes checkout, the combined SQL query, ranking and cleanup. Target ≤ 500 ms.'));
  }
  function story(item, index) {
    const card = node('article', null, 'vc-box vc-card');
    const row = node('div', null, 'vc-story');
    const photo = picture(item);
    photo.append(node('b', String(index + 1).padStart(2,'0')));
    const copy = headline(item, true);
    const reasons = item.reasons;
    const tags = node('div', null, 'vc-tags');
    const chips = [reasons.cluster && 'Same event', reasons.editorial_link && 'Editorial link',
      ...reasons.entities, ...reasons.event_keys, ...reasons.common_terms].filter(Boolean);
    for (const value of chips.slice(0, 5)) tags.append(node('span', value));
    copy.append(tags);
    row.append(photo, copy);
    const details = node('details');
    const summary = node('summary');
    summary.append(node('span', 'Ranking evidence'), node('b', 'Score ' + item.score.toFixed(4)));
    const body = node('div', null, 'vc-evidence');
    for (const [name, value] of Object.entries(reasons.weights)) {
      const bar = node('div', null, 'vc-weight');
      const track = node('div');
      const fill = node('i');
      fill.style.width = (100 * value / item.score) + '%';
      track.append(fill);
      bar.append(node('span', labels[name] || name), track, node('b', '+' + value.toFixed(4)));
      body.append(bar);
    }
    pair(body, 'Cosine similarity', reasons.cosine.toFixed(4));
    pair(body, 'Publication gap', reasons.days_apart + ' days');
    for (const [name, values] of [['Names',reasons.entities],['Event keys',reasons.event_keys],
      ['Headline terms',reasons.common_terms],['Supporting terms',reasons.support_terms]]) {
      if (values.length) pair(body, name, values.join(', '));
    }
    body.append(node('p', 'Weighted signals add up to the ranking score. Higher scores rank first.'),
      button('Use as source →', () => { choose(item); el('run').focus(); }));
    details.append(summary, body);
    card.append(row, details);
    return card;
  }
  function display(data) {
    const results = el('results');
    const rejected = Object.entries(data.rejected);
    const stats = node('details', null, 'vc-audit');
    stats.append(node('summary', data.considered + ' candidates · ' + data.results.length + ' shown'));
    for (const [key, count] of rejected) pair(stats, key.replaceAll('_',' '), count);
    if (!rejected.length) stats.append(node('p', 'No candidates were rejected by the filters.'));
    if (data.source.entities.length) pair(stats, 'Source entities', data.source.entities.join(', '));
    if (data.source.event_keys.length) pair(stats, 'Source event keys', data.source.event_keys.join(', '));
    results.replaceChildren(node('h2','Recommended articles'), stats, ...data.results.map(story));
    message(data.results.length ? '' : 'No story cleared the evidence checks. Try another source or reset the signals.');
  }
  async function run() {
    if (!selected || !info?.ready) return;
    closeList();
    invalidate();
    const controller = runRequest = new AbortController();
    const params = new URLSearchParams({article_id:selected.id, top_k:el('limit').value});
    for (const [key] of controls) params.set(key, el('signal-' + key).checked);
    root.dataset.running = 'true';
    enable();
    message('Retrieving and ranking stories…');
    const start = performance.now();
    try {
      const data = await api('recommend?' + params, {signal:controller.signal});
      const elapsed = performance.now() - start;
      if (controller.signal.aborted) return;
      selected = data.source;
      el('source').replaceChildren(picture(selected), headline(selected, true));
      timing(data.timing_ms, elapsed);
      display(data);
    } catch (err) {
      if (!controller.signal.aborted) message(err.message, true);
    } finally {
      if (runRequest === controller) {
        delete root.dataset.running;
        runRequest = null;
        enable();
      }
    }
  }
  function jobView(job) {
    const box = el('job');
    box.replaceChildren();
    if (!job) return;
    box.append(node('b', job.phase));
    if (job.error) box.append(node('p', job.error, 'vc-error'));
    if (job.running) box.append(node('progress'));
    if (job.processed != null) pair(box, 'Processed / staged', fmt(job.processed) + ' / ' + fmt(job.staged));
    if (job.result) {
      if (job.result.changed != null) pair(box, 'Changed / reused', fmt(job.result.changed) + ' / ' + fmt(job.result.reused));
      pair(box, 'Event groups', fmt(job.result.clusters.events));
      for (const [stage, value] of Object.entries(job.result.timing_ms || {})) {
        if (stage !== 'total') pair(box, stage.replaceAll('_', ' '), ms(value));
      }
    }
    if (job.elapsed_ms != null) pair(box, 'Job time after upload', ms(job.elapsed_ms));
  }
  function renderStatus(data) {
    const changed = info?.built_at !== data.built_at || info?.ready !== data.ready;
    info = data;
    el('ready').textContent = data.ready ? 'Index ready' : data.reason;
    el('ready').dataset.ok = String(!!data.ready);
    el('updated').textContent = data.built_at ? 'Updated ' + new Date(data.built_at).toLocaleString('en-IN') : '';
    for (const [id, n] of [['total',data.articles],['events',data.events],['grouped',data.grouped]]) {
      el(id).textContent = fmt(n);
    }
    for (const id of ['settings', 'build', 'rebuild']) el(id).hidden = !data.can_build;
    el('worker').textContent = !data.can_build ? 'Compute is local only. Open the laptop app with a local PostgreSQL database to build the index.'
      : data.worker_configured ? 'Worker URL and token configured. Compute verifies the V2-C model versions before processing.'
      : 'Run the V2-C notebook and set NEWSREC_V2C_WORKER_URL and REMOTE_MODEL_TOKEN on the laptop. The Live worker URL in Settings is shared with Live.';
    jobView(data.job);
    for (const item of [el('q'), el('browse'), el('search-form').querySelector('button')]) item.disabled = !data.ready;
    if (changed || !data.ready) {
      selected = null;
      invalidate();
      closeList();
      el('source').replaceChildren();
      if (data.ready) {
        el('q').value = '';
        search();
      } else {
        if (data.can_build) {
          el('source').append(node('p', data.reason), button('Open Compute →', () => panel('compute')));
        } else {
          el('source').append(node('p', 'Use the laptop app to build and run V2-C. Online recommendations require an enabled backend with a published V2-C index.'));
        }
      }
    }
    enable();
  }
  async function refresh(reopen = false) {
    const id = ++statusId;
    clearTimeout(poll);
    try {
      const data = await api('status');
      if (!active || id !== statusId) return;
      const resume = reopen === true && !selected && info?.ready && info.built_at === data.built_at;
      renderStatus(data);
      if (resume && data.ready) search();
      if (data.job?.running) poll = setTimeout(refresh, 1500);
    } catch (err) {
      if (!active || id !== statusId) return;
      const retry = info?.job?.running;
      renderStatus({ready:false, reason:err.message, job:info?.job});
      if (retry) poll = setTimeout(refresh, 3000);
    }
  }
  async function compute(refreshOnly) {
    const file = el('file').files[0];
    if (!refreshOnly && (!file || file.size > 512 * 1024 * 1024 || !file.size)) {
      el('job').textContent = 'Select a nonempty CSV up to 512 MiB.';
      return;
    }
    statusId++;
    clearTimeout(poll);
    uploading = true;
    enable();
    el('job').textContent = refreshOnly ? 'Requesting a refresh…' : 'Uploading the CSV…';
    try {
      const job = await api('compute?refresh_only=' + refreshOnly + '&batch_size=' + el('batch').value, {
        method:'POST', body:refreshOnly ? null : file,
        headers:{'Content-Type':'text/csv', 'X-NewsRec-Compute':'v2c'}
      });
      info.job = job;
      jobView(job);
      if (!refreshOnly) el('file').value = '';
      if (active) refresh();
    } catch (err) {
      el('job').textContent = err.message;
    } finally {
      uploading = false;
      enable();
    }
  }
  for (const [key, title, hint] of controls) {
    const label = node('label');
    const copy = node('span');
    copy.append(node('b', title), node('small', hint));
    const input = node('input');
    Object.assign(input, {id:'vc-signal-' + key, type:'checkbox', checked:true, onchange:invalidate});
    input.setAttribute('role','switch');
    label.append(copy, input);
    el('switches').append(label);
  }
  el('lab-tab').onclick = el('back').onclick = () => panel('lab');
  el('compute-tab').onclick = () => panel('compute');
  el('settings').onclick = async () => {
    await window.setAppRole('admin');
    document.getElementById('admin-live-worker-url')?.focus();
  };
  el('build').onsubmit = event => { event.preventDefault(); compute(false); };
  el('rebuild').onclick = () => compute(true);
  el('refresh').onclick = refresh;
  el('search-form').onsubmit = event => { event.preventDefault(); search(); };
  el('q').oninput = () => {
    closeList();
    timer = setTimeout(search, 240);
  };
  el('q').onkeydown = event => { if (event.key === 'Escape') closeList(); };
  el('browse').onclick = () => { el('q').value = ''; search(); };
  el('more').onclick = () => search(true);
  el('close').onclick = closeList;
  el('run').onclick = run;
  el('limit').onchange = invalidate;
  el('default').onclick = () => {
    for (const [key] of controls) el('signal-' + key).checked = true;
    el('limit').value = '5';
    invalidate();
  };
  return {
    activate() { active = true; panel('lab'); refresh(true); },
    deactivate() {
      active = false;
      statusId++;
      clearTimeout(poll);
      closeList();
      if (runRequest) invalidate();
    },
    panel
  };
})();
