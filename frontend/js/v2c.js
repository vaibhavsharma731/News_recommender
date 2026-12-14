/* Dedicated V2-C workspace. No shared Reader selection or persistent tuning. */
window.V2C = (() => {
  const el = key => document.getElementById('vc-' + key);
  const root = document.getElementById('v2c-view');
  const chrome = document.querySelector('.wb-chrome');
  const updateOffset = () => {
    const height = getComputedStyle(chrome).position === 'sticky' ? chrome.offsetHeight : 0;
    root.style.setProperty('--vc-offset', height + 'px');
  };
  new ResizeObserver(updateOffset).observe(chrome);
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
  let searchRequest, runRequest, filterRequest, backend, current, indexBuild;
  const runs = [];
  const pickers = [el('dataset'), document.getElementById('backend-v2c-dataset')];
  let datasetId = 'v2c', catalogId = 0, hasDestination = false;

  function select(id) {
    if (!id || uploading) return;
    if (id !== datasetId) {
      datasetId = id;
      statusId++;
      clearTimeout(poll);
      filterRequest?.abort();
      closeList();
      info = selected = indexBuild = null;
      runs.length = 0;
      el('count').textContent = '0';
      renderHistory();
      clearFilters();
      el('file').value = '';
      el('source').replaceChildren();
      el('ready').textContent = 'Checking database…';
      invalidate();
    }
    for (const picker of pickers) picker.value = id;
    window.GpuDesk?.backend?.();
  }

  async function destinations(reopen = false) {
    const version = ++catalogId;
    hasDestination = false;
    enable();
    try {
      const {datasets} = await Api.v2cDatasets();
      if (!active || version !== catalogId) return;
      for (const picker of pickers) {
        picker.replaceChildren(...datasets.map(d => new Option(d.name + ' · ' + d.id, d.id)));
        if (!datasets.length) picker.replaceChildren(new Option('Create a database in Settings', ''));
      }
      hasDestination = !!datasets.length;
      select(datasets.some(d => d.id === datasetId) ? datasetId : datasets[0]?.id || 'v2c');
      enable();
      await refresh(reopen);
    } catch (err) {
      if (!active || version !== catalogId) return;
      renderStatus({ready:false, reason:err.message});
    }
  }
  for (const picker of pickers) picker.onchange = () => {
    select(picker.value);
    refresh();
  };
  const filters = ['section','from_day','to_day','grouped'];
  const presets = [
    ['All signals', controls.map(([key]) => key)],
    ['No groups', controls.map(([key]) => key).filter(key => key !== 'clusters')],
    ['Vector retrieval', ['ann']], ['Headline retrieval', ['keywords']]
  ];
  const fmt = value => value == null ? '—' : value.toLocaleString('en-IN');
  const date = value => new Date(value).toLocaleDateString('en-IN', {day:'numeric', month:'short', year:'numeric', timeZone:'Asia/Kolkata'});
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
  function api(path, options) {
    return RequestActivity.track(() => request(path, options));
  }
  async function request(path, options = {}) {
    const query = (path.includes('?') ? '&' : '?') + 'dataset=' + encodeURIComponent(datasetId);
    const response = await fetch(ConnectionManager.apiBase() + '/v2c/' + path + query, {cache:'no-store', ...options});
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
    if (view === 'history') renderHistory();
    for (const tab of ['lab','history','compute']) {
      el(tab).hidden = tab !== view;
      el(tab + '-tab').setAttribute('aria-pressed', String(tab === view));
    }
    if (view === 'lab') updateOffset();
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
    const keys = controls.map(([key]) => key).filter(key => el('signal-' + key).checked);
    el('enabled').textContent = keys.length + '/' + controls.length;
    presets.forEach(([, preset], i) => {
      const matches = keys.length === preset.length && preset.every(key => keys.includes(key));
      el('presets').children[i].setAttribute('aria-pressed', String(matches));
    });
    const canRetrieve = keys.some(key => !['context','freshness'].includes(key));
    const busy = !!runRequest || !!searchRequest?.picking;
    el('run').disabled = !info?.ready || !selected || busy || !canRetrieve;
    el('random').disabled = !info?.ready || busy;
    el('random-run').disabled = !info?.ready || busy || !canRetrieve;
    if (el('next')) el('next').disabled = el('random-run').disabled;
    el('scope').textContent = canRetrieve ? 'Filters apply to source articles only. Random picks use all matches.'
      : 'Enable a retrieval signal to run. Context and freshness only affect ranking.';
    for (const picker of pickers) picker.disabled = uploading || !hasDestination;
    el('file').disabled = uploading || !hasDestination || !info?.can_build || !!info.job?.running;
    el('submit').disabled = uploading || !hasDestination || !info?.can_build || !info.worker_configured || !!info.job?.running;
    el('rebuild').disabled = uploading || !hasDestination || !info?.can_build || !!info.job?.running;
    el('refresh').disabled = uploading;
  }
  function invalidate() {
    current = null;
    runRequest?.abort();
    runRequest = null;
    delete root.dataset.running;
    el('results').replaceChildren();
    el('ms').textContent = '— ms';
    el('timing').textContent = 'Run live to measure the complete recommendation request.';
    el('ms').classList.remove('vc-error');
    el('bar').style.width = '0';
    el('budget').textContent = 'Target ≤ 500 ms';
    enable();
    if (!selected) message('');
    else message(el('run').disabled && !searchRequest?.picking
      ? 'Select a retrieval signal to run.' : 'Ready to run with the selected signals.');
  }
  function closeList() {
    clearTimeout(timer);
    searchRequest?.abort();
    searchRequest = null;
    el('options').hidden = true;
    enable();
  }
  function choose(item) {
    selected = item;
    closeList();
    el('source').replaceChildren(picture(item), headline(item, true));
    invalidate();
  }
  async function loadSections() {
    filterRequest?.abort();
    const controller = filterRequest = new AbortController();
    const select = el('section');
    select.replaceChildren(new Option('All sections', ''));
    try {
      const {sections} = await api('filters', {signal:controller.signal});
      if (controller.signal.aborted) return;
      for (const {name, count} of sections) select.add(new Option(name + ' (' + fmt(count) + ')', name));
    } catch {
      if (!controller.signal.aborted) {
        select.options[0].textContent = 'Sections unavailable';
        filterRequest = null;
      }
    }
  }
  function clearFilters() {
    for (const id of ['q', ...filters]) el(id).value = '';
  }
  async function search(more = false, pick = '') {
    clearTimeout(timer);
    searchRequest?.abort();
    if (!info?.ready) return;
    const controller = searchRequest = new AbortController();
    controller.picking = !!pick;
    enable();
    const params = new URLSearchParams({q:el('q').value.trim()});
    for (const id of filters) {
      if (el(id).value) params.set(id, el(id).value);
    }
    if (pick) {
      params.set('shuffle', 'true');
      if (selected) params.set('avoid', selected.id);
    }
    if (more && page) {
      params.set('before', page.published);
      params.set('last_id', page.id);
    }
    el('options').hidden = false;
    el('more').hidden = true;
    const list = el('list');
    if (!more) list.textContent = pick ? 'Picking a matching article…' : 'Looking up articles…';
    try {
      const data = await api('articles?' + params, {signal:controller.signal});
      if (controller.signal.aborted) return;
      if (!more) list.replaceChildren();
      if (!data.articles.length && !more) list.textContent = 'No matching articles. Clear filters or try a different headline or ID.';
      if (pick && data.articles.length) {
        const repeated = selected?.id === data.articles[0].id;
        choose(data.articles[0]);
        if (pick === 'run') return run();
        if (repeated) message('Only one article matches these filters.');
        return;
      }
      for (const item of data.articles) {
        const b = button('', () => choose(item));
        b.className = 'vc-option';
        b.append(picture(item), headline(item, false), node('span', '→', 'vc-select'));
        list.append(b);
      }
      page = data.articles.at(-1);
      el('more').hidden = !data.more;
      if (more) list.children[list.children.length - data.articles.length]?.focus();
      else list.scrollTop = 0;
    } catch (err) {
      if (!controller.signal.aborted) list.textContent = err.message;
    } finally {
      if (searchRequest === controller) {
        searchRequest = null;
        enable();
      }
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
    el('bar').style.width = Math.min(100, elapsed / 5) + '%';
    el('budget').textContent = (elapsed <= 500 ? 'Within' : 'Over') + ' 500 ms target · View breakdown';
    const detail = el('timing');
    detail.replaceChildren();
    pair(detail, 'Dispatch and DB checkout', ms(t.dispatch_and_checkout));
    pair(detail, 'Retrieval and decoding', ms(t.retrieve));
    pair(detail, 'Ranking and filters', ms(t.rank));
    pair(detail, 'Server total', ms(t.server));
    pair(detail, 'Outside server timer', ms(Math.max(0, elapsed - t.server)));
    detail.append(node('p', 'Browser time includes transfer and JSON parsing. Server time includes checkout, the combined SQL query, ranking and cleanup. Target ≤ 500 ms.'));
  }
  const ratings = ['Relevant', 'Partial', 'Off topic'];
  function reviewed(record) {
    return record.ratings.filter(Boolean).length + '/' + record.data.results.length + ' rated';
  }
  function rate(index) {
    const box = node('div', null, 'vc-tools vc-rating');
    box.setAttribute('role','group');
    box.setAttribute('aria-label','Relevance of result ' + (index + 1));
    box.append(node('span','Relevance'));
    const sync = () => {
      for (const b of box.querySelectorAll('button')) {
        b.setAttribute('aria-pressed', String(b.textContent === current.ratings[index]));
      }
    };
    for (const name of ratings) {
      box.append(button(name, () => {
        current.ratings[index] = current.ratings[index] === name ? null : name;
        sync();
        el('rated').textContent = reviewed(current);
      }));
    }
    sync();
    return box;
  }
  function restore(record, rerun) {
    panel('lab');
    clearFilters();
    choose(record.data.source);
    el('limit').value = record.limit;
    for (const [key] of controls) el('signal-' + key).checked = record.data.controls[key];
    enable();
    if (rerun) return run();
    current = record;
    timing(record.data.timing_ms, record.elapsed_ms);
    display(record.data);
    message('Saved run · ' + new Date(record.at).toLocaleString('en-IN') +
      (info?.ready ? ' · Run live for a new measurement.' : ' · Reconnect to the index to run again.'));
  }
  function renderHistory() {
    const list = el('records');
    list.replaceChildren();
    el('export').disabled = !runs.length;
    el('summary').replaceChildren();
    if (!runs.length) {
      list.append(node('p','No runs yet. Pick an article and run live to start a review.'),
        button('Back to evaluation →', () => panel('lab')));
      return;
    }
    const all = runs.flatMap(record => record.ratings);
    const onTime = runs.filter(record => record.elapsed_ms <= 500).length;
    for (const [label, count] of [
      ['Within 500 ms', onTime + '/' + runs.length],
      ...ratings.map(name => [name, all.filter(value => value === name).length]),
      ['Unrated', all.filter(value => !value).length]
    ]) {
      const stat = node('div', label);
      stat.prepend(node('strong', count));
      el('summary').append(stat);
    }
    for (const record of runs) {
      const {data} = record;
      const row = node('article', null, 'vc-record');
      const copy = headline(data.source, false);
      const enabled = controls.filter(([key]) => data.controls[key]).map(([,title]) => title);
      const signals = enabled.length === controls.length ? 'All signals' : enabled.join(', ');
      copy.append(node('p', [new Date(record.at).toLocaleTimeString('en-IN'), signals, 'Top ' + record.limit,
        ms(record.elapsed_ms), reviewed(record)].join(' · ')));
      const actions = node('div', null, 'vc-tools');
      const again = button('Run again', () => restore(record, true));
      again.disabled = !info?.ready;
      actions.append(button('Review', () => restore(record, false)), again);
      row.append(copy, actions);
      list.append(row);
    }
  }
  function exportHistory() {
    const payload = {index_built_at:indexBuild, runs};
    const href = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type:'application/json'}));
    const link = node('a');
    Object.assign(link, {href, download:'v2c-review-' + Date.now() + '.json'});
    link.click();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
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
    card.append(row, rate(index), details);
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
    const top = node('div', null, 'vc-row vc-result-head');
    const tools = node('div', null, 'vc-tools');
    const count = node('span', reviewed(current));
    count.id = 'vc-rated';
    count.setAttribute('aria-live','polite');
    const toggle = button('Show evidence', () => {
      const details = Array.from(results.querySelectorAll('.vc-card details'));
      const open = details.some(item => !item.open);
      for (const item of details) item.open = open;
    });
    tools.append(toggle);
    tools.hidden = !data.results.length;
    top.append(node('h2','Recommendations'), tools);
    const ribbon = node('div', null, 'vc-review');
    const source = button(data.source.title, () => el('source').scrollIntoView({block:'center'}));
    source.title = 'Return to source · ' + data.source.title;
    const next = button('Pick & run ↗', () => {
      el('random-run').focus({preventScroll:true});
      el('search-form').scrollIntoView({block:'start'});
      search(false, 'run');
    });
    next.id = 'vc-next';
    const latency = button(ms(current.elapsed_ms), () => {
      el('time').open = true;
      el('time').scrollIntoView({block:'center'});
    });
    latency.title = 'View request timing';
    ribbon.append(source, count, latency, next);
    results.replaceChildren(top, stats, ribbon, ...data.results.map(story));
    for (const detail of results.querySelectorAll('.vc-card details')) {
      detail.ontoggle = () => {
        toggle.textContent = results.querySelector('.vc-card details:not([open])') ? 'Show evidence' : 'Hide evidence';
      };
    }
    message(data.results.length ? '' : 'No story cleared the evidence checks. Try another source or reset the signals.');
  }
  async function run() {
    if (!selected || !info?.ready || el('run').disabled) return;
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
      current = {at:new Date().toISOString(), limit:Number(params.get('top_k')), elapsed_ms:elapsed,
        ratings:data.results.map(() => null), data};
      runs.unshift(current);
      if (runs.length > 20) runs.pop();
      el('count').textContent = runs.length;
      if (!el('history').hidden) renderHistory();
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
  function setupPrompt(data) {
    if (data.compatible === false) return ['Incompatible index', data.reason];
    if (data.can_build && data.initialized && !data.needs_index) return ['Prepare your V2-C index',
      'Build from a CSV or refresh the event groups in Compute. Once the index is ready, you can sample stories, adjust signals and rate results without a GPU.',
      'Open Compute →', () => panel('compute')];
    if (data.can_initialize) {
      if (!data.initialized || data.needs_index) return ['Prepare the V2-C corpus',
        'Open System Settings to prepare the primary database and search index before importing a CSV.',
        'Open Settings →', () => window.GpuDesk.settings('v2c', 'create')];
      return ['Ready for a V2-C import',
        'Turn on master power in Settings. In Computation, use Check database before running your CSV on Kaggle. Once the build publishes, check again to start evaluating articles.',
        'Open full Kaggle job →', () => window.GpuDesk.openData('kaggle', 'v2c', datasetId)];
    }
    return ['No index available', data.can_initialize === false
      ? 'This backend is read-only. Connect to a backend with a published V2-C index.'
      : data.reason];
  }
  function renderStatus(data) {
    const changed = backend !== ConnectionManager.apiBase() || info?.built_at !== data.built_at || info?.ready !== data.ready;
    info = data;
    root.dataset.ready = String(!!data.ready);
    el('ready').textContent = data.ready ? 'Index ready' : data.reason;
    el('ready').dataset.ok = String(!!data.ready);
    el('updated').textContent = data.built_at ? 'Updated ' + new Date(data.built_at).toLocaleString('en-IN') : '';
    for (const [id, n] of [['total',data.articles],['events',data.events],['grouped-count',data.grouped]]) {
      el(id).textContent = fmt(n);
    }
    for (const id of ['settings','build','rebuild','local-note']) el(id).hidden = !data.can_build;
    el('full-job').hidden = !!data.can_build;
    el('worker').textContent = !data.can_build ? 'Backend builds require local PostgreSQL. For a remote database, check full Kaggle job availability in Computation.'
      : data.worker_configured ? 'Worker URL and token configured. Compute verifies the V2-C model versions before processing.'
      : 'Open model controls in Computation to connect a worker.';
    jobView(data.job);
    for (const item of [el('q'), el('browse'), el('clear'), ...filters.map(el), el('search-form').querySelector('button')]) {
      item.disabled = !data.ready;
    }
    if (backend !== ConnectionManager.apiBase() || (data.ready && indexBuild !== data.built_at)) {
      backend = ConnectionManager.apiBase();
      indexBuild = data.built_at;
      runs.length = 0;
      el('count').textContent = '0';
      renderHistory();
    }
    if (changed || !data.ready) {
      selected = null;
      invalidate();
      closeList();
      el('source').replaceChildren();
      if (data.ready) {
        clearFilters();
        loadSections();
        search();
      } else {
        filterRequest?.abort();
        filterRequest = null;
        const setup = node('div', null, 'vc-setup');
        const [title, text, label, action] = setupPrompt(data);
        setup.append(node('span', 'Source articles', 'vc-kicker'), node('h2', title), node('p', text));
        const tools = node('div', null, 'vc-tools');
        if (action) tools.append(button(label, action));
        tools.append(button('Check again', () => refresh()));
        setup.append(tools);
        el('source').append(setup);
      }
    }
    if (data.ready && !changed && !filterRequest) loadSections();
    if (changed && !el('history').hidden) renderHistory();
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
      window.GpuDesk?.refresh();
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
  for (const [label, keys] of presets) {
    el('presets').append(button(label, () => {
      for (const [key] of controls) el('signal-' + key).checked = keys.includes(key);
      invalidate();
    }));
  }
  el('history-tab').onclick = () => panel('history');
  el('export').onclick = exportHistory;
  el('lab-tab').onclick = () => panel('lab');
  el('back').onclick = () => root.contains(el('compute')) ? panel('lab') : window.setAppRole('v2c');
  el('tune').onclick = () => {
    el('default').focus({preventScroll:true});
    el('time').scrollIntoView({block:'start'});
  };
  el('back-source').onclick = () => {
    el('limit').focus({preventScroll:true});
    el('source').scrollIntoView({block:'center'});
  };
  el('compute-tab').onclick = () => panel('compute');
  el('settings').onclick = () => window.GpuDesk.settings('v2c');
  el('full-job').onclick = () => window.GpuDesk.openData('kaggle', 'v2c', datasetId);
  el('build').onsubmit = event => { event.preventDefault(); compute(false); };
  el('rebuild').onclick = () => compute(true);
  el('refresh').onclick = () => destinations();
  el('search-form').onsubmit = event => { event.preventDefault(); search(); };
  el('q').oninput = () => {
    closeList();
    timer = setTimeout(search, 240);
  };
  el('q').onkeydown = event => { if (event.key === 'Escape') closeList(); };
  el('browse').onclick = () => { el('q').value = ''; search(); };
  el('random').onclick = () => search(false, 'pick');
  el('random-run').onclick = () => search(false, 'run');
  el('clear').onclick = () => { clearFilters(); search(); };
  for (const id of filters) el(id).onchange = () => search();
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
    embed(show) {
      // Keep the same file picker, build handler and status poller on both screens.
      const dest = document.getElementById('backend-compute');
      if (show && !dest.contains(el('compute'))) {
        dest.append(el('compute'));
        active = true;
        el('compute').hidden = false;
        destinations();
      } else if (!show && dest.contains(el('compute'))) this.deactivate();
    },
    activate() {
      if (!root.contains(el('compute'))) root.append(el('compute'));
      active = true;
      if (backend && backend !== ConnectionManager.apiBase()) {
        renderStatus({ready:false, reason:'Checking index…'});
      }
      panel('lab');
      destinations(true);
    },
    deactivate() {
      if (!root.contains(el('compute'))) {
        el('compute').hidden = true;
        root.append(el('compute'));
      }
      active = false;
      catalogId++;
      statusId++;
      clearTimeout(poll);
      closeList();
      if (runRequest) invalidate();
    },
    select, dataset: () => datasetId, panel
  };
})();
