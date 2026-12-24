/* Dedicated V2-C workspace. No shared Reader selection or persistent tuning. */
window.V2C = (() => {
  const el = key => document.getElementById('vc-' + key);
  const root = document.getElementById('v2c-view');
  const chrome = document.querySelector('.wb-chrome');
  const updateOffset = () => {
    const height = getComputedStyle(chrome).position === 'sticky' ? chrome.offsetHeight : 0;
    document.querySelector('.workbench-main').style.setProperty('--vc-offset', height + 'px');
  };
  new ResizeObserver(updateOffset).observe(chrome);
  const controls = [
    ['ann', 'Vector search', 'Find stories with similar BGE embeddings'],
    ['keywords', 'Headline search', 'Retrieve by words and phrases'],
    ['entities', 'Entity matches', 'Retrieve and score shared GLiNER names'],
    ['events', 'Event keys', 'Match case IDs, exams and time periods'],
    ['clusters', 'Event groups', 'Retrieve and boost a shared V2-C event'],
    ['links', 'Editorial links', 'Use related stories linked by editors'],
    ['context', 'Context score', 'Weight shared headline and lead terms'],
    ['freshness', 'Freshness score', 'Prefer newer coverage when relevance is close']
  ];
  const labels = {similarity:'Vector similarity', headline:'Headline overlap', context:'Context',
    entities:'Entity match', event:'Event key', link:'Editorial link', freshness:'Freshness', cluster:'Event group'};
  let active = false, info, selected, timer, poll, page, statusId = 0, uploading = false;
  let searchRequest, runRequest, filterRequest, backend, current, indexBuild;
  let embedded = false, catalog = [];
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
      cancelSearch();
      info = selected = indexBuild = null;
      runs.length = 0;
      el('count').textContent = '0';
      renderHistory();
      clearFilters();
      el('file').value = '';
      el('source').replaceChildren();
      el('list').textContent = 'Checking articles…';
      el('more').hidden = true;
      el('ready').textContent = 'Checking database…';
      invalidate();
    }
    for (const picker of pickers) picker.value = id;
    window.GpuDesk?.backend?.();
  }

  async function destinations(reopen = false) {
    const version = ++catalogId;
    catalog = [];
    hasDestination = false;
    enable();
    try {
      const {datasets} = await Api.v2cDatasets(!embedded);
      if (!active || version !== catalogId) return;
      catalog = datasets;
      for (const picker of pickers) {
        picker.replaceChildren(...datasets.map(d => {
          const count = d.article_count == null ? '' : ' · ' + fmt(d.article_count) + ' articles';
          return new Option(d.name + count + ' · ' + d.id, d.id);
        }));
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
  const filters = ['match','oldest','section','from_day','to_day','grouped','has_event_key'];
  const prompts = {headline:'All headline words', phrase:'Words in this order', id:'Article ID, e.g. 1631'};
  function pairedLive() {
    const live = document.getElementById('hybrid-lab-dataset-select');
    const id = 'live_' + datasetId;
    return [...live.options].some(option => option.value === id) ? id : null;
  }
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
  function headline(item, linked, anchor) {
    const copy = node('div', null, 'vc-copy');
    const href = linked && url(item.url);
    const title = node(href ? 'a' : 'strong', item.title, 'vc-title');
    if (href) Object.assign(title, {href, target:'_blank', rel:'noopener noreferrer'});
    const gap = Date.parse(item.published) - Date.parse(anchor?.published);
    const relation = gap > 0 ? 'After anchor' : gap < 0 ? 'Before anchor' : '';
    copy.append(node('span', [item.section, date(item.published), relation, '#' + item.id].filter(Boolean).join('  ·  '), 'vc-meta'), title);
    return copy;
  }
  function enable() {
    const keys = controls.map(([key]) => key).filter(key => el('signal-' + key).checked);
    const saved = el('saved-neighbors');
    saved.disabled = !keys.includes('ann');
    el('saved-hint').textContent = saved.disabled ? 'Enable Vector search to choose a method.'
      : !saved.checked ? 'Off · Run a fresh HNSW search every time.'
      : info?.has_neighbor_table ? 'On · Use saved IDs when current. Otherwise search live.'
      : 'On · Reuse recent searches. Otherwise run HNSW.';
    el('enabled').textContent = keys.length + '/' + controls.length;
    presets.forEach(([, preset], i) => {
      const matches = keys.length === preset.length && preset.every(key => keys.includes(key));
      el('presets').children[i].setAttribute('aria-pressed', String(matches));
    });
    const canRetrieve = keys.some(key => !['context','freshness'].includes(key));
    const busy = !!runRequest || !!searchRequest?.picking;
    el('run').disabled = !info?.ready || !selected || busy || !canRetrieve;
    el('compare').hidden = !selected || !pairedLive();
    el('pool').disabled = el('random').disabled = !info?.ready || busy;
    el('limit').disabled = !info?.ready;
    if (el('next')) el('next').disabled = busy || !info?.ready || !canRetrieve;
    el('scope').textContent = canRetrieve ? ''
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
      ? 'Select a retrieval signal to run.' : '');
  }
  function cancelSearch() {
    clearTimeout(timer);
    searchRequest?.abort();
    searchRequest = null;
    el('list').removeAttribute('aria-busy');
    enable();
  }
  function highlight() {
    for (const option of el('list').children) {
      option.setAttribute('aria-pressed', String(option.dataset.id === selected?.id));
    }
  }
  function showAnchor() {
    const copy = headline(selected, true);
    if (selected.event_keys?.length) {
      const keys = node('div', null, 'vc-tags');
      for (const key of selected.event_keys) keys.append(node('span', eventName(key)));
      copy.append(keys);
    }
    el('source').replaceChildren(picture(selected), copy);
    highlight();
  }
  function choose(item) {
    selected = item;
    cancelSearch();
    showAnchor();
    invalidate();
    const position = el('source').getBoundingClientRect();
    if (position.top < chrome.offsetHeight || position.bottom > window.innerHeight) {
      el('source').scrollIntoView({block:'center'});
    }
  }
  function placeholder(data, count) {
    const empty = node('div', null, 'vc-empty');
    const title = data.ready ? 'Choose a story' : data.initialized && !data.needs_index
      ? 'No published index' : 'Articles unavailable';
    const hint = data.ready ? 'Select an article or pick a random match, then run live.'
      : data.compatible === false || !data.initialized || data.needs_index ? data.reason
      : count === 0 ? 'This database has no saved articles. Choose a published database or refresh after a run finishes in Computation.'
      : 'Recommendations will be available once this database has a published index.';
    empty.append(node('h3', title), node('p', hint));
    el('source').replaceChildren(empty);
  }
  async function loadSections() {
    filterRequest?.abort();
    const controller = filterRequest = new AbortController();
    const select = el('section');
    const yearSelect = el('year');
    select.replaceChildren(new Option('All sections', ''));
    yearSelect.replaceChildren(new Option('All years', ''));
    el('range').textContent = '';
    for (const field of [el('from_day'), el('to_day')]) field.min = field.max = '';
    try {
      const {sections, years = []} = await api('filters', {signal:controller.signal});
      if (controller.signal.aborted) return;
      for (const {name, count} of sections) select.add(new Option(name + ' (' + fmt(count) + ')', name));
      for (const {year, count} of years) yearSelect.add(new Option(year + ' (' + fmt(count) + ')', year));
      if (years.length) {
        const first = years.at(-1).first_day, last = years[0].last_day;
        for (const field of [el('from_day'), el('to_day')]) {
          field.min = first;
          field.max = last;
        }
        const day = iso => new Date(iso + 'T00:00:00Z').toLocaleDateString('en-GB',
          {day:'numeric', month:'short', year:'numeric', timeZone:'UTC'});
        el('range').textContent = day(first) + ' – ' + day(last) + ' · IST';
      }
    } catch {
      if (!controller.signal.aborted) {
        select.options[0].textContent = 'Sections unavailable';
        filterRequest = null;
      }
    }
  }
  function clearFilters() {
    for (const id of ['q', 'year', ...filters]) el(id).value = '';
    el('q').placeholder = 'Headline or article ID';
    el('filter-count').textContent = '';
  }
  let browsing = true;
  function switchPicker(all) {
    if (all === browsing) return;
    browsing = all;
    el('all').setAttribute('aria-pressed', String(all));
    el('filtered').setAttribute('aria-pressed', String(!all));
    el('filter-panel').hidden = all;
    el('all-note').hidden = !all;
    el('list').replaceChildren();
    el('more').hidden = true;
    search();
  }
  el('all').onclick = () => switchPicker(true);
  el('filtered').onclick = () => switchPicker(false);
  el('list').onscroll = () => {
    const list = el('list');
    if (browsing && !searchRequest && !el('more').hidden &&
        list.scrollHeight - list.clientHeight - list.scrollTop < 240) search(true, '', true);
  };

  async function search(more = false, pick = '', auto = false) {
    clearTimeout(timer);
    searchRequest?.abort();
    if (!active || embedded || !info?.ready) return;
    const from = el('from_day'), to = el('to_day');
    if (!browsing && (!from.validity.valid || !to.validity.valid || (from.value && to.value && from.value > to.value))) {
      cancelSearch();
      el('more').hidden = true;
      el('list').textContent = from.value && to.value && from.value > to.value
        ? 'Choose an end date on or after the start date.'
        : 'Choose a date within the archive range above.';
      return;
    }
    const controller = searchRequest = new AbortController();
    const pool = pick === 'pool';
    if (pool) pick = '';
    if (!pick) el('pool-note').hidden = true;
    controller.picking = !!pick;
    enable();
    const params = new URLSearchParams(browsing ? {} : {q:el('q').value.trim()});
    if (!browsing) for (const id of filters) {
      if (el(id).value) params.set(id, el(id).value);
    }
    if (pool) {
      params.set('pool', 'true');
      params.set('size', '40');
    }
    if (pick) {
      params.set('shuffle', 'true');
      if (selected) params.set('avoid', selected.id);
    }
    if (more && page) {
      params.set('before', page.published);
      params.set('last_id', page.id);
    }
    const count = filters.filter(id => el(id).value).length;
    el('filter-count').textContent = count ? '(' + count + ')' : '';
    const list = el('list');
    list.setAttribute('aria-busy', 'true');
    if (!pick) el('more').hidden = true;
    if (!more && !pick && !list.children.length) list.textContent = 'Looking up articles…';
    try {
      const data = await api('articles?' + params, {signal:controller.signal});
      if (controller.signal.aborted) return;
      if (!more && !pick) list.replaceChildren();
      if (!data.articles.length && !more) {
        list.textContent = 'No matches. Clear filters or try a different headline or ID.';
        el('more').hidden = true;
        return;
      }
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
        b.dataset.id = item.id;
        b.append(picture(item), headline(item, false));
        list.append(b);
      }
      highlight();
      if (pool) {
        el('pool-note').textContent = 'Random sample of ' + data.articles.length + ' matching stories. Choose an anchor below or press Anchor pool again to resample.';
        el('pool-note').hidden = false;
      }
      page = data.articles.at(-1);
      el('more').hidden = !data.more;
      if (auto) return;
      if (more) list.children[list.children.length - data.articles.length]?.focus();
      else list.scrollTop = 0;
    } catch (err) {
      if (!controller.signal.aborted) {
        if (pick || more) message(err.message, true);
        else list.textContent = err.message;
      }
    } finally {
      if (searchRequest === controller) {
        searchRequest = null;
        list.removeAttribute('aria-busy');
        enable();
      }
    }
  }
  function pair(parent, name, value) {
    const row = node('div', null, 'vc-row');
    row.append(node('span', name), node('b', value));
    parent.append(row);
  }
  function vectorMethod(data) {
    const names = {saved:'Saved IDs', cache:'Recent search', off:'Vectors off', hnsw:'Live HNSW'};
    return names[data.vector_source] || (data.archive_neighbors ? 'Saved IDs' : 'Method unavailable');
  }
  function timing(data, elapsed, preview) {
    const t = data.timing_ms;
    el('ms').textContent = ms(elapsed);
    el('ms').classList.toggle('vc-error', elapsed > 500);
    el('bar').style.width = Math.min(100, elapsed / 5) + '%';
    el('budget').textContent = (elapsed <= 500 ? 'Within' : 'Over') + ' 500 ms target · View breakdown';
    const detail = el('timing');
    detail.replaceChildren();
    pair(detail, 'Vector search', vectorMethod(data));
    if (data.hnsw_ef) pair(detail, 'HNSW search depth', data.hnsw_ef);
    if (preview != null) pair(detail, 'Early matches shown', ms(preview));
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
        if (el('history').open) renderHistory();
      }));
    }
    sync();
    return box;
  }
  function restore(record, rerun) {
    el('history').open = false;
    choose(record.data.source);
    el('source').scrollIntoView({block:'center'});
    el('limit').value = record.limit;
    el('saved-neighbors').checked = record.data.saved_neighbors !== false;
    for (const [key] of controls) el('signal-' + key).checked = record.data.controls[key];
    enable();
    if (rerun) return run();
    current = record;
    timing(record.data, record.elapsed_ms, record.preview_ms);
    display(record.data);
    message('Saved run · ' + new Date(record.at).toLocaleString('en-IN') +
      (info?.ready ? ' · Run live for a new measurement.' : ' · Reconnect to the index to run again.'));
  }
  function renderHistory() {
    const list = el('records');
    list.replaceChildren();
    el('export').disabled = !runs.length;
    el('summary').replaceChildren();
    el('history').hidden = !runs.length;
    if (!runs.length) {
      el('history').open = false;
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
        vectorMethod(data), ms(record.elapsed_ms), reviewed(record)].join(' · ')));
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
  function typedName(value) {
    const split = value.indexOf(':');
    return split < 0 ? value : value.slice(split + 1) + ' (' + value.slice(0, split) + ')';
  }
  function eventName(value) {
    const [kind, fact, ...rest] = value.split(':');
    if (kind === 'case') return 'Case ' + fact;
    if (kind === 'exam') return fact.toUpperCase() + ' · ' + (rest[0] === '?' ? 'year unknown' : rest[0]);
    if (kind === 'quarter' || kind === 'election_year') {
      const period = kind === 'quarter' ? fact.toUpperCase() : 'Election ' + fact;
      return period + ' · ' + typedName(rest.join(':'));
    }
    return value;
  }
  function groupProof(item, data) {
    const box = node('div', null, 'vc-group-proof');
    const report = node('div');
    report.setAttribute('aria-live', 'polite');
    function render({root, comparisons}) {
      report.replaceChildren(node('div', 'First report · #' + root.id + ' · ' + date(root.published), 'vc-meta'),
        node('strong', root.title),
        node('p', 'V2-C compared each later article with this report within 21 days. These grouping scores are separate from the recommendation score.'));
      for (const row of comparisons) {
        const name = (row.id === data.source.id ? 'Anchor' : 'Recommendation') + ' #' + row.id;
        const part = node('div', null, 'vc-root-match');
        report.append(part);
        if (row.unverified) {
          part.append(node('p', name + ' belongs to this group, but the original score could not be reproduced.'));
          continue;
        }
        const w = row.weights;
        part.append(node('strong', name + ' · ' + row.affinity.toFixed(4) + ' reached the ' + row.threshold + ' threshold'));
        pair(part, 'Similarity', w.similarity.toFixed(4));
        pair(part, 'Shared words · ' + row.terms.join(', '), '+' + w.words.toFixed(4));
        pair(part, 'GLiNER · ' + (row.entities.map(typedName).join(', ') || 'no shared names'), '+' + w.entities.toFixed(4));
        if (row.event_keys.length) pair(part, row.event_keys.map(eventName).join(', '), '+' + w.event.toFixed(4));
        pair(part, 'Time gap · ' + row.days_apart + ' days', '+' + w.freshness.toFixed(4));
      }
    }
    const show = button('Why were these grouped?', async () => {
      show.disabled = true;
      report.textContent = 'Checking the first report…';
      try {
        const params = new URLSearchParams({article_id:data.source.id, match_id:item.id, generation:data.index_built_at});
        const evidence = await api('event-evidence?' + params);
        if (!box.isConnected || current?.data !== data) return;
        item.event_evidence = evidence;
        render(evidence);
        show.hidden = true;
      } catch (err) {
        report.textContent = err.message;
        show.disabled = false;
      }
    });
    if (item.event_evidence) {
      render(item.event_evidence);
      show.hidden = true;
    }
    box.append(show, report);
    return box;
  }
  function explainMatch(item, data) {
    const {source, controls} = data;
    const {entities, event_keys, cluster, weights} = item.reasons;
    const section = node('div', null, 'vc-match');
    function signal(label, enabled, points, description, missing = 'No match') {
      const block = node('div');
      pair(block, label, !enabled ? 'Off' : points ? '+' + points.toFixed(3) : missing);
      block.append(node('p', description));
      section.append(block);
      return block;
    }
    const names = signal('GLiNER names', controls.entities, weights.entities,
      !controls.entities ? 'Entity matching was off for this run.' :
      entities.length ? 'Both articles share ' + entities.map(typedName).join(', ') +
        '. Each matching name and type adds 0.02, up to 0.04.' :
      !source.entities.length ? 'The anchor has no stored names.' :
      !item.entities?.length ? 'This story has no stored names.' :
      'No stored name and type matched across both articles.');
    if (controls.entities && item.entities) {
      for (const [label, list] of [['Anchor only', source.entities], ['Recommendation only', item.entities]]) {
        const other = list.filter(value => !entities.includes(value));
        if (other.length) pair(names, label, other.map(typedName).join(', '));
      }
    }
    signal('Event key', controls.events, weights.event, !controls.events ? 'Event keys were off for this run.' :
      event_keys.length ? 'Both articles match ' + event_keys.map(eventName).join(', ') + '.' :
      !source.event_keys.length ? 'The anchor has no case, exam, election or quarter key. It can still belong to an event group.' :
      !item.event_keys?.length ? 'This story has no event key to match against the anchor.' :
      'The two articles have different event keys.',
      !source.event_keys.length ? 'No anchor key' : !item.event_keys?.length ? 'No story key' : 'Different keys');
    const groups = signal('Event group', controls.clusters, weights.cluster,
      !controls.clusters ? 'Event groups were off for this run.' :
      cluster === 'event' ? 'Both articles belong to the same published event group.' :
      source.clustered ? 'This recommendation is outside the anchor’s event group.' :
      'The anchor has no published event group.', source.clustered ? 'Outside group' : 'Ungrouped anchor');
    if (cluster === 'event' && data.index_built_at) groups.append(groupProof(item, data));
    return section;
  }
  function story(item, index, data) {
    const card = node('article', null, 'vc-box vc-card');
    const row = node('div', null, 'vc-story');
    const photo = picture(item);
    photo.append(node('b', String(index + 1).padStart(2,'0')));
    const copy = headline(item, true, data.source);
    const reasons = item.reasons;
    const tags = node('div', null, 'vc-tags');
    const chips = [reasons.cluster === 'event' && 'Same event',
      reasons.entities.length && 'GLiNER · ' + reasons.entities.length + (reasons.entities.length === 1 ? ' match' : ' matches'),
      reasons.editorial_link && 'Editorial link', ...reasons.event_keys.map(eventName),
      ...reasons.entities.map(typedName), ...reasons.common_terms].filter(Boolean);
    for (const value of chips.slice(0, 5)) tags.append(node('span', value));
    copy.append(tags);
    row.append(photo, copy);
    const details = node('details');
    const summary = node('summary');
    summary.append(node('span', 'Ranking evidence'), node('b', 'Score ' + item.score.toFixed(4)));
    const body = node('div', null, 'vc-evidence');
    body.append(explainMatch(item, data), node('strong', 'Score breakdown'));
    if (item.retrieved_by) pair(body, 'Found by', controls.filter(([key]) =>
      item.retrieved_by.includes(key)).map(([,title]) => title).join(', '));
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
    pair(body, 'Time from anchor', reasons.days_apart + ' days');
    if (reasons.freshness_age_days != null) {
      const age = reasons.freshness_age_days;
      pair(body, 'Freshness', age === 0 ? 'Newest eligible match' : age + ' days behind the newest eligible match');
      body.append(node('p', 'Newer coverage can gain up to 0.01 points. This bonus halves every 365 days.'));
    }
    for (const [name, values] of [['Headline terms',reasons.common_terms],['Supporting terms',reasons.support_terms]]) {
      if (values.length) pair(body, name, values.join(', '));
    }
    body.append(node('p', 'Weighted signals add up to the ranking score. Higher scores rank first.'),
      button('Use as anchor →', () => { choose(item); el('run').focus(); }));
    details.append(summary, body);
    card.append(row, rate(index), details);
    return card;
  }
  function auditSignals(stats, data) {
    const {retrieved, scored, outgoing_links} = data.signals;
    stats.append(node('p', 'Found counts candidates before filtering. Boosted counts final stories that gained points. One story can match several signals.'));
    for (const [key, title] of controls) {
      const counts = [];
      if (key in retrieved) counts.push(retrieved[key] + ' found');
      if (key in scored) counts.push(scored[key] + ' boosted');
      if (key === 'events' && !data.source.event_keys.length) counts.splice(0, counts.length, 'No anchor key');
      if (key === 'clusters' && !data.source.clustered) counts.splice(0, counts.length, 'Ungrouped anchor');
      if (key === 'entities' && !data.source.entities.length) counts.splice(0, counts.length, 'No anchor names');
      if (key === 'links' && !outgoing_links) counts[0] = 'No outgoing links';
      pair(stats, title, data.controls[key] ? counts.join(' · ') : 'Off');
    }
    stats.append(node('p', 'Vector and headline search find candidates. Similarity and headline overlap still count in the base score. Context and freshness only affect ranking.'));
  }
  function display(data) {
    const results = el('results');
    const rejected = Object.entries(data.rejected);
    const stats = node('details', null, 'vc-audit');
    stats.append(node('summary', 'Signal details · ' + data.considered + ' candidates · ' + data.results.length + ' shown'));
    if (data.signals) auditSignals(stats, data);
    for (const [key, count] of rejected) pair(stats, key.replaceAll('_',' '), count);
    if (!rejected.length) stats.append(node('p', 'No candidates were rejected by the filters.'));
    if (data.source.entities.length) pair(stats, 'Anchor GLiNER names', data.source.entities.map(typedName).join(', '));
    if (data.source.event_keys.length) pair(stats, 'Anchor event keys', data.source.event_keys.map(eventName).join(', '));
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
    source.title = 'Return to anchor · ' + data.source.title;
    const next = button('Pick & run ↗', () => {
      el('source').scrollIntoView({block:'center'});
      search(false, 'run');
    });
    next.id = 'vc-next';
    const latency = button(vectorMethod(data) + ' · ' + ms(current.elapsed_ms), () => {
      el('time').open = true;
      el('time').scrollIntoView({block:'center'});
    });
    latency.title = 'View request timing';
    ribbon.append(source, count, latency, next);
    results.replaceChildren(top, stats, ribbon, ...data.results.map((item, i) => story(item, i, data)));
    for (const detail of results.querySelectorAll('.vc-card details')) {
      detail.ontoggle = () => {
        toggle.textContent = results.querySelector('.vc-card details:not([open])') ? 'Show evidence' : 'Hide evidence';
      };
    }
    message(data.results.length ? '' : 'No story cleared the evidence checks. Try another source or reset the signals.');
  }
  async function showPreview(params, signal, start) {
    const data = await api('preview?' + params, {signal});
    if (signal.aborted || data.article_id !== selected?.id || !data.results.length ||
        (indexBuild && data.index_built_at !== indexBuild)) return;
    const panel = node('section', null, 'vc-preview');
    panel.append(node('h2', 'Early matches'),
      node('p', 'Full ranking is still running. Stories and order may change.'));
    for (const item of data.results) {
      const row = node('div', null, 'vc-story vc-box');
      row.append(picture(item), headline(item, true, selected));
      panel.append(row);
    }
    el('results').replaceChildren(panel);
    const elapsed = performance.now() - start;
    message('Early matches in ' + ms(elapsed) + ' · Finishing the full ranking…');
    return elapsed;
  }
  async function run() {
    if (!selected || !info?.ready || el('run').disabled) return;
    invalidate();
    const controller = runRequest = new AbortController();
    const params = new URLSearchParams({article_id:selected.id, top_k:el('limit').value});
    const archive = info.articles >= 100000 || info.has_neighbor_table;
    if (archive) params.set('archive_wait', 'true');
    const saved = el('saved-neighbors').checked;
    params.set('saved_neighbors', saved);
    const prepared = saved && info.has_neighbor_table;
    for (const [key] of controls) params.set(key, el('signal-' + key).checked);
    root.dataset.running = 'true';
    enable();
    message(archive && !prepared && params.get('ann') === 'true'
      ? 'Searching the archive with HNSW. A cold index can take up to 20 seconds.'
      : 'Retrieving and ranking stories…');
    const start = performance.now();
    let previewTimer, previewMs;
    const preview = new AbortController();
    const stopPreview = () => {
      clearTimeout(previewTimer);
      preview.abort();
    };
    controller.signal.addEventListener('abort', stopPreview, {once:true});
    const enabled = key => params.get(key) === 'true';
    // Only a run with reuse enabled can warm the recent-search cache.
    const repeated = saved && runs.some(r => r.data.source.id === selected.id &&
      r.data.controls.ann && r.data.saved_neighbors);
    if (archive && enabled('ann') && ['keywords','entities','events','clusters','links'].some(enabled) &&
        !repeated) {
      previewTimer = setTimeout(async () => {
        try { previewMs = await showPreview(params, preview.signal, start); }
        catch { /* A busy or older server can still return the full ranking. */ }
      }, prepared ? 600 : 250);
    }
    try {
      const data = await api('recommend?' + params, {signal:controller.signal});
      const elapsed = performance.now() - start;
      if (controller.signal.aborted) return;
      selected = data.source;
      showAnchor();
      current = {at:new Date().toISOString(), limit:Number(params.get('top_k')), elapsed_ms:elapsed,
        preview_ms:previewMs, ratings:data.results.map(() => null), data};
      runs.unshift(current);
      if (runs.length > 20) runs.pop();
      el('count').textContent = runs.length;
      renderHistory();
      timing(data, elapsed, previewMs);
      display(data);
    } catch (err) {
      if (!controller.signal.aborted) {
        el('results').replaceChildren();
        message(err.message, true);
      }
    } finally {
      stopPreview();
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
    const changed = backend !== ConnectionManager.apiBase() || info?.built_at !== data.built_at || info?.ready !== data.ready;
    info = data;
    root.dataset.ready = String(!!data.ready);
    el('ready').textContent = data.ready ? 'Index ready' : data.reason;
    el('ready').dataset.ok = String(!!data.ready);
    el('updated').textContent = data.built_at ? 'Updated ' + new Date(data.built_at).toLocaleString('en-IN') : '';
    const stored = catalog.find(d => d.id === datasetId)?.article_count;
    for (const [id, n] of [['total',data.articles ?? stored],['events',data.events],['grouped-count',data.grouped]]) {
      el(id).textContent = fmt(n);
    }
    for (const id of ['settings','build','rebuild','local-note']) el(id).hidden = !data.can_build;
    el('full-job').hidden = !!data.can_build;
    el('worker').textContent = !data.can_build ? 'Backend builds require local PostgreSQL. For a remote database, check full Kaggle job availability in Computation.'
      : data.worker_configured ? 'Worker URL and token configured. The build verifies the V2-C model versions before processing.'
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
      cancelSearch();
      placeholder(data, stored);
      el('change').disabled = !data.ready;
      el('more').hidden = true;
      if (data.ready) {
        clearFilters();
        el('list').replaceChildren();
        if (!embedded) {
          loadSections();
          search();
        }
      } else {
        filterRequest?.abort();
        filterRequest = null;
        el('list').textContent = stored === 0 ? 'No saved articles.' : 'No published articles available.';
      }
    }
    if (data.ready && !embedded && !changed && !filterRequest) loadSections();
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
  function addSwitch(id, title, hint) {
    const label = node('label');
    const copy = node('span');
    const help = node('small', hint);
    copy.append(node('b', title), help);
    const input = node('input');
    Object.assign(input, {id:'vc-' + id, type:'checkbox', checked:true, onchange:invalidate});
    input.setAttribute('role','switch');
    input.setAttribute('aria-label',title);
    label.append(copy, input);
    el('switches').append(label);
    return help;
  }
  for (const [key, title, hint] of controls) {
    addSwitch('signal-' + key, title, hint);
    if (key === 'ann') addSwitch('saved-neighbors', 'Use saved similarities', '').id = 'vc-saved-hint';
  }
  for (const [label, keys] of presets) {
    el('presets').append(button(label, () => {
      for (const [key] of controls) el('signal-' + key).checked = keys.includes(key);
      invalidate();
    }));
  }
  el('history').ontoggle = () => { if (el('history').open) renderHistory(); };
  el('export').onclick = exportHistory;
  el('back').onclick = () => window.setAppRole('v2c');
  el('change').onclick = () => {
    const target = browsing ? el('list').querySelector('[aria-pressed=true],button') || el('all') : el('q');
    target.focus({preventScroll:true});
    target.scrollIntoView({block:'start'});
  };
  el('tune').onclick = () => {
    el('default').focus({preventScroll:true});
    el('time').scrollIntoView({block:'start'});
  };
  el('back-source').onclick = () => {
    el('limit').focus({preventScroll:true});
    el('source').scrollIntoView({block:'center'});
  };
  el('settings').onclick = () => window.GpuDesk.settings('v2c');
  el('full-job').onclick = () => window.GpuDesk.openData('kaggle', 'v2c', datasetId);
  el('build').onsubmit = event => { event.preventDefault(); compute(false); };
  el('rebuild').onclick = () => compute(true);
  el('refresh').onclick = () => destinations();
  el('search-form').onsubmit = event => { event.preventDefault(); search(); };
  el('q').oninput = () => {
    cancelSearch();
    timer = setTimeout(search, 240);
  };
  el('q').onkeydown = event => { if (event.key === 'Escape') cancelSearch(); };
  el('browse').onclick = () => { el('q').value = el('oldest').value = ''; search(); };
  el('pool').onclick = () => search(false, 'pool');
  el('design').onclick = () => {
    const modal = el('map');
    const scroll = modal.querySelector('.vc-map-scroll');
    el('map-story').textContent = selected ? 'Starting article ? ' + selected.title
      : 'Example ? How does a report about a Kohli century lead to coverage of the same match?';
    if (!scroll.querySelector('.pipeline-guide')) {
      const guide = document.getElementById('pipeline-walkthrough').cloneNode(true);
      guide.removeAttribute('id');
      guide.removeAttribute('aria-labelledby');
      delete guide.dataset.mounted;
      guide.className = 'pipeline-guide';
      guide.querySelector('.guide-head').remove();
      guide.querySelector('.guide-switch').remove();
      guide.querySelector('.guide-narration')?.remove();
      guide.querySelector('.guide-detail').setAttribute('aria-labelledby', 'vc-detail-title');
      guide.querySelector('.guide-explanation').replaceChildren();
      scroll.append(guide);
      PipelineGuide.mount(guide, 'v2c');
    }
    modal.showModal();
    scroll.scrollTop = 0;
  };
  el('random').onclick = () => search(false, 'pick');
  el('clear').onclick = () => { clearFilters(); search(); };
  el('year').onchange = () => {
    const year = el('year').value;
    const from = el('from_day'), to = el('to_day');
    from.value = year ? (from.min.startsWith(year) ? from.min : year + '-01-01') : '';
    to.value = year ? (to.max.startsWith(year) ? to.max : year + '-12-31') : '';
    search();
  };
  for (const id of filters) el(id).onchange = () => {
    if (id === 'from_day' || id === 'to_day') el('year').value = '';
    if (id === 'match') el('q').placeholder = prompts[el(id).value] || 'Headline or article ID';
    search();
  };
  el('compare').onclick = async () => {
    const anchor = selected, target = pairedLive();
    if (!anchor || !target) return;
    el('compare').disabled = true;
    try {
      const url = '/articles/' + encodeURIComponent(anchor.id) + '?dataset=' + encodeURIComponent(target);
      const response = await fetch(ConnectionManager.apiBase() + url, {signal:AbortSignal.timeout(8000)});
      if (!response.ok) throw new Error('Article unavailable');
      const article = await response.json();
      if (article.id !== anchor.id || article.title !== anchor.title) throw new Error('Article mismatch');
      if (active && !embedded && selected === anchor && pairedLive() === target) {
        window.openArticleRecommendations(target, true, article);
      }
    } catch {
      if (selected === anchor) message('Could not verify this article in the paired Live dataset.', true);
    } finally {
      el('compare').disabled = false;
    }
  };
  el('more').onclick = () => search(true);
  el('run').onclick = run;
  el('limit').onchange = invalidate;
  el('default').onclick = () => {
    for (const [key] of controls) el('signal-' + key).checked = true;
    el('saved-neighbors').checked = true;
    el('limit').value = '5';
    invalidate();
  };
  return {
    embed(show) {
      if (!show) {
        if (embedded) this.deactivate();
        return;
      }
      active = embedded = true;
      el('compute').hidden = false;
      destinations();
    },
    activate() {
      embedded = false;
      el('compute').hidden = true;
      active = true;
      updateOffset();
      if (backend && backend !== ConnectionManager.apiBase()) {
        renderStatus({ready:false, reason:'Checking index…'});
      }
      destinations(true);
    },
    deactivate() {
      active = embedded = false;
      el('compute').hidden = true;
      catalogId++;
      statusId++;
      clearTimeout(poll);
      cancelSearch();
      if (runRequest) invalidate();
    },
    select, dataset: () => datasetId, refreshComparison: enable
  };
})();
