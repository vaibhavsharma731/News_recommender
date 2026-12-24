// Run with node --test tests/gpu_dashboard.test.js. Uses the real dashboard HTML IDs.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const file = name => fs.readFileSync(path.join(__dirname, '../frontend', name), 'utf8');

test('V2-C previews an anchor before Run live and keeps builds in Computation', async () => {
  const html = file('index.html');
  const live = html.slice(html.indexOf('id="v2c-view"'), html.indexOf('id="editor-view"'));
  assert.match(live, /vc-picker[\s\S]*vc-source[\s\S]*vc-results[\s\S]*vc-dashboard/);
  assert.doesNotMatch(live, /vc-compute|vc-build|vc-file/);
  assert.match(html, /id="backend-compute"[\s\S]*id="vc-compute"/);
  const nodes = {}, requests = [];
  const element = () => ({
    validity: {valid:true}, get options() { return this.children; },
    children: [], value:'', dataset: {}, style: {setProperty() {}}, classList: {remove() {}, toggle() {}},
    set id(key) { nodes[key] = this; },
    set textContent(value) { this.text = value; this.children = []; },
    get textContent() { return this.text; },
    append(...items) { this.children.push(...items); },
    prepend(...items) { this.children.unshift(...items); },
    replaceChildren(...items) { this.children = items; },
    querySelector(key) { return key === 'button' ? {} : null; },
    getBoundingClientRect() { return {top:100, bottom:200}; },
    querySelectorAll() { return []; }, scrollIntoView() {}, add(item) { this.append(item); },
    setAttribute(key, val) { this[key] = val; }, removeAttribute(key) { delete this[key]; },
  });
  for (const [, id] of html.matchAll(/ id="([^"]+)"/g)) nodes[id] = element();
  const vc = id => nodes['vc-' + id];
  vc('limit').value = '5';
  const status = {ready:false, initialized:true, can_build:false, reason:'Awaiting publication'};
  const articles = ['North','South'].map((title,i) =>
    ({id:String(i + 1), title, published:'2026-12-01', entities:[], event_keys:[]}));
  let firePreview, finishRun;
  const sandbox = {
    setTimeout(fn) { firePreview = fn; },
    window: {}, URL, URLSearchParams, AbortController, AbortSignal, performance,
    document: {getElementById: id => nodes[id], createElement: element, querySelector: element},
    Api:{v2cDatasets:async () => ({datasets:[{id:'city',name:'City', article_count:status.ready ? 2 : 0}]})},
    Option: class {}, ResizeObserver: class { observe() {} }, getComputedStyle: () => ({}), clearTimeout,
    ConnectionManager: {apiBase: () => '/api'}, RequestActivity: {track: fn => fn()},
    fetch: async path => {
      const url = new URL(path, 'https://test.invalid');
      requests.push(url);
      if (url.pathname.endsWith('/recommend')) await new Promise(resolve => { finishRun = resolve; });
      const answers = {
        status:{...status}, filters:{sections:[], years:[{
          year:2026, count:2, first_day:'2026-01-03', last_day:'2026-12-01'
        }]}, articles:{articles}, '1':articles[0],
        preview:{article_id:url.searchParams.get('article_id'), index_built_at:status.built_at, results:[articles[1]]},
        recommend:{source:articles[0], controls:{ann:true}, considered:1, rejected:{},
          saved_neighbors:url.searchParams.get('saved_neighbors') === 'true', vector_source:'hnsw', hnsw_ef:24,
          timing_ms:{dispatch_and_checkout:1,retrieve:2,rank:1,server:4},
          results:[{...articles[1],score:0.7,reasons:{cosine:0.7, days_apart:1, weights:{},
            common_terms:[],support_terms:[],entities:[],event_keys:[]}}]},
      };
      return {ok:true, json:async () => answers[url.pathname.split('/').at(-1)]};
    },
  };
  vm.runInNewContext(file('js/v2c.js'), sandbox);
  const page = sandbox.window.V2C;
  const settle = () => new Promise(setImmediate);
  page.activate();
  await settle();
  assert.equal(vc('total').textContent, '0');
  assert.equal(vc('run').disabled, true);
  assert.equal(vc('random').disabled, true);
  assert.equal(vc('compute').hidden, true);
  assert.match(vc('source').children[0].children[1].textContent, /no saved articles/);
  page.deactivate();
  page.embed(true);
  await settle();
  assert.equal(vc('compute').hidden, false);
  Object.assign(status, {ready:true, built_at:'2026-12-13', articles:200000});
  page.activate();
  await settle();
  assert.equal(vc('compute').hidden, true);
  assert.equal(vc('list').children.length, 2);
  assert.equal(requests.at(-1).searchParams.has('pool'), false);
  vc('filtered').onclick();
  assert.equal(vc('filter-panel').hidden, false);
  await vc('pool').onclick();
  assert.equal(requests.at(-1).searchParams.get('pool'), 'true');
  assert.equal(requests.at(-1).searchParams.get('size'), '40');
  assert.equal(vc('pool-note').hidden, false);
  assert.equal(vc('run').disabled, true);
  vc('year').value = '2026';
  vc('year').onchange();
  await settle();
  assert.equal(requests.at(-1).searchParams.get('from_day'), '2026-01-03');
  assert.equal(requests.at(-1).searchParams.get('to_day'), '2026-12-01');
  vc('all').onclick();
  await settle();
  assert.equal(requests.at(-1).searchParams.has('from_day'), false);
  Object.assign(vc('list'), {scrollHeight:500, clientHeight:300, scrollTop:190});
  vc('more').hidden = false;
  vc('list').onscroll();
  await settle();
  assert.equal(requests.at(-1).searchParams.get('last_id'), '2');
  assert.equal(vc('list').children.length, 4);
  vc('filtered').onclick();
  await settle();
  assert.equal(requests.at(-1).searchParams.get('from_day'), '2026-01-03');
  const count = requests.length;
  vc('from_day').value = '2026-12-02';
  vc('from_day').onchange();
  assert.equal(requests.length, count);
  assert.match(vc('list').textContent, /end date/);
  vc('clear').onclick();
  await settle();
  assert.equal(requests.at(-1).searchParams.has('to_day'), false);
  vc('list').children[0].onclick();
  assert.equal(vc('source').children[1].children[1].textContent, 'North');
  assert.equal(vc('list').children[0]['aria-pressed'], 'true');
  assert.equal(vc('run').disabled, false);
  assert.equal(vc('compare').hidden, true);
  nodes['hybrid-lab-dataset-select'].append({value:'live_city'});
  vc('list').children[0].onclick();
  assert.equal(vc('compare').hidden, false);
  let target;
  sandbox.window.openArticleRecommendations = (...args) => { target = args; };
  await vc('compare').onclick();
  assert.deepEqual(target, ['live_city', true, articles[0]]);
  assert.equal(requests.at(-1).searchParams.get('dataset'), 'live_city');
  assert.equal(requests.some(r => r.pathname.endsWith('/recommend')), false);
  const full = vc('run').onclick();
  const request = requests.at(-1);
  await firePreview();
  assert.equal(requests.at(-1).pathname, '/api/v2c/preview');
  assert.equal(requests.at(-1).searchParams.get('dataset'), 'city');
  assert.equal(vc('results').children[0].className, 'vc-preview');
  assert.equal(vc('run').disabled, true);
  finishRun();
  await full;
  assert.equal(request.pathname, '/api/v2c/recommend');
  assert.equal(request.searchParams.get('dataset'), 'city');
  assert.equal(request.searchParams.get('article_id'), '1');
  assert.equal(request.searchParams.get('archive_wait'), 'true');
  assert.equal(request.searchParams.get('saved_neighbors'), 'true');
  assert.equal(request.searchParams.get('top_k'), '5');
  assert.equal(vc('message').textContent, '');
  assert.equal(vc('results').children.at(-1).className, 'vc-box vc-card');
  assert.equal(vc('history').hidden, false);
  firePreview = null;
  const repeat = vc('run').onclick();
  assert.equal(firePreview, null);
  finishRun();
  await repeat;
  vc('saved-neighbors').checked = false;
  vc('saved-neighbors').onchange();
  for (let i = 0; i < 2; i++) {
    firePreview = null;
    const fresh = vc('run').onclick();
    assert.equal(requests.at(-1).searchParams.get('saved_neighbors'), 'false');
    assert.equal(typeof firePreview, 'function');
    finishRun();
    await fresh;
  }
  vc('signal-ann').checked = false;
  vc('signal-ann').onchange();
  assert.equal(vc('saved-neighbors').disabled, true);
  vc('default').onclick();
  assert.equal(vc('saved-neighbors').disabled, false);
  assert.equal(vc('saved-neighbors').checked, true);
  vc('list').children[1].onclick();
  const interrupted = vc('run').onclick();
  vc('signal-events').onchange();
  await firePreview();
  finishRun();
  await interrupted;
  assert.equal(vc('results').children.length, 0);
  assert.equal(vc('list').children[0]['aria-pressed'], 'false');
  assert.equal(vc('source').children[1].children[1].textContent, 'South');
  await vc('random').onclick();
  assert.equal(requests.at(-1).searchParams.get('avoid'), '2');
  assert.equal(vc('list').children.length, 2);
  assert.equal(vc('results').children.length, 0);
});

function gpuDashboard(v2cStatus) {
  const html = file('index.html');
  const nodes = {}, buttons = {};
  for (const [, id] of html.matchAll(/ id="([^"]+)"/g)) {
    nodes[id] = {dataset: {}, style: {}, replaceChildren() {}, prepend() {}, append() {}, removeAttribute() {}, setAttribute() {}, scrollIntoView() {}};
  }
  for (const [, gpu] of html.matchAll(/data-gpu="([^"]+)"/g)) buttons[gpu] = {dataset: {gpu}};
  nodes['gpu-model-controls'].querySelectorAll = () => Object.values(buttons);
  nodes['gpu-role'].value = nodes['backend-role'].value = 'precompute';
  nodes['gpu-limit'].value = '60';
  nodes['gpu-auto'].checked = true;
  nodes.app.dataset.desk = 'admin';
  const roles = {};
  for (const id of ['precompute', 'live', 'v2c']) roles[id] = {jobs: [], enabled: true, name: id};
  const report = {power: {enabled:true, full:false}, now:1, secret: true, callback: true, kaggle: true, roles};
  const requests = [];
  const network = {offline:false};
  const sandbox = {
    Api: {v2cStatus},
    PipelineActivity: {badge() {}}, Option: class {}, window: {}, sessionStorage: {getItem: () => 'admin'},
    document: {getElementById: id => nodes[id], addEventListener() {}, createElement() { return {dataset: {}, style: {}, append() {}, replaceChildren() {}}; }},
    ConnectionManager: {apiBase: () => '/api', usesLaptop: () => false},
    clearTimeout() {}, setTimeout() {}, setInterval() {}, AbortSignal, Blob, FormData,
    async fetch(url, options) {
      if (network.offline) throw new Error('network error');
      if (options.body) requests.push(options.body instanceof FormData ? Object.fromEntries(options.body) : JSON.parse(options.body));
      const quota = {total: 7200, used: 1800, reserved: 0, available: 5400, checked: 1};
      return {ok: true, json: async () => url.endsWith('/quota') ? quota : structuredClone(report)};
    },
  };
  vm.runInNewContext(file('js/gpu.js'), sandbox);
  const desk = sandbox.window.GpuDesk;
  const refresh = async () => { desk.access(true); await new Promise(setImmediate); };
  const label = () => nodes['worker-live-indicator'].textContent;
  return {nodes, buttons, roles, report, requests, network, desk, refresh, label};
}

test('local V2-C article progress follows the CSV job in both Computation panels', async () => {
  const dataset = 'local_edition';
  const job = {dataset, running:true, phase:'Preparing articles', processed:131};
  let statusAvailable = true;
  const {nodes, roles, report, refresh} = gpuDashboard(async requested => {
    assert.equal(requested, dataset);
    if (!statusAvailable) throw new Error('status unavailable');
    return {job};
  });
  nodes['backend-role'].value = nodes['gpu-c-role'].value = 'v2c';
  nodes['backend-v2c-dataset'].value = dataset;
  const sample = {state:'working', dataset, batches:2, elapsed:4};
  roles.v2c.jobs = [sample];
  const counts = () => [nodes['backend-count'], nodes['gpu-c-run-count']].map(el => el.textContent);
  await refresh();
  assert.deepEqual(counts(), Array(2).fill('131 articles · 2 batches'));
  assert.match(nodes['gpu-c-run-log'].textContent, /131 articles/);
  assert.match(nodes['gpu-c-run-time'].textContent, /32.8 articles\/s/);
  sample.processed = 0;
  await refresh();
  assert.deepEqual(counts(), Array(2).fill('0 articles · 2 batches'));
  delete sample.processed;
  report.render = true;
  await refresh();
  assert.match(counts()[1], /unavailable/);
  report.render = false;
  statusAvailable = false;
  await refresh();
  assert.deepEqual(counts(), Array(2).fill('Article count unavailable · 2 batches'));
  assert.equal(nodes['gpu-c-run-pause'].hidden, false);
  statusAvailable = true;
  job.dataset = 'other';
  await refresh();
  assert.match(counts()[0], /unavailable/);
  job.dataset = dataset;
  job.running = false;
  await refresh();
  assert.match(counts()[0], /unavailable/);
  roles.v2c.jobs = [];
  roles.v2c.last = {...sample, state:'ended'};
  await refresh();
  assert.deepEqual(counts(), Array(2).fill('131 articles · 2 batches'));
});

test('pipeline selection, provider state, job controls and connection loss', async () => {
  const {nodes, buttons, roles, report, requests, network, desk, refresh, label} = gpuDashboard();
  await refresh();
  assert.equal(buttons.start.disabled, false);
  assert.match(nodes['gpu-balance'].textContent, /1.5 h available/);
  assert.match(nodes['gpu-k-help'].textContent, /WORKER_TOKEN/);
  assert.match(nodes['gpu-c-help'].textContent, /No worker URL/);
  assert.equal(buttons.colab.disabled, false);
  report.callback = false;
  await refresh();
  assert.equal(buttons.colab.disabled, true);
  assert.equal(buttons.download.disabled, false);
  assert.equal(buttons.start.disabled, false);
  assert.match(nodes['gpu-c-help'].textContent, /NEWSREC_DASHBOARD_URL/);
  report.callback = true;
  await refresh();
  desk.select('live');
  assert.equal(nodes['gpu-role'].value, 'precompute');
  assert.equal(nodes['backend-role'].value, 'live');
  assert.doesNotMatch(label(), /Online/);
  Object.assign(report.power, {enabled:false, full:true});
  await refresh();
  assert.equal(buttons.start.disabled, false);
  await buttons.start.onclick();
  assert.equal(requests[0].role, 'live');
  assert.equal(requests[0].enable_power, true);
  assert.equal(requests[0].auto_stop, true);
  report.power.enabled = true;

  // System Settings Kaggle & Colab per-pipeline blocks and Backend processing auto-selected GPU
  assert.match(nodes['gpu-link-nb-kaggle-v2c'].textContent, /deploy\/live_v2c\/kaggle_live_v2c\.ipynb/);
  assert.match(nodes['gpu-link-nb-colab-precompute'].textContent, /deploy\/precomputation\/colab_precomputation\.ipynb/);
  assert.equal(nodes['gpu-link-status-colab-live'].textContent, 'Offline');
  nodes['gpu-link-url-colab-live'].value = 'https://sample.trycloudflare.com';
  await nodes['gpu-link-btn-colab-live'].onclick();
  const manualReq = requests.at(-1);
  assert.equal(manualReq.role, 'live');
  assert.equal(manualReq.provider, 'colab');
  assert.equal(manualReq.url, 'https://sample.trycloudflare.com');
  roles.live.manual = true;
  roles.live.manual_provider = 'colab';
  await refresh();
  assert.equal(nodes['gpu-link-status-colab-live'].textContent, 'Connected');
  assert.equal(nodes['gpu-link-status-kaggle-live'].textContent, 'Colab connected');
  assert.equal(nodes['gpu-colab-summary'].textContent, '1 connected');
  assert.equal(nodes['gpu-manual-provider'].value, 'colab');
  assert.equal(nodes['gpu-manual-status'].textContent, 'Colab · Connected');
  assert.match(nodes['gpu-manual-notebook'].textContent, /deploy\/live_pipeline\/colab_live_worker\.ipynb/);
  roles.live.manual = false;
  delete roles.live.manual_provider;
  Object.assign(roles.live, {state:'starting', provider:'kaggle'});
  await refresh();
  assert.equal(label(), 'Kaggle · Live · Starting');
  Object.assign(roles.live, {state: 'ready', provider: 'kaggle', jobs: [{state: 'working'}]});
  await refresh();
  assert.equal(label(), 'Kaggle · Live · Online');
  assert.ok(buttons.start.disabled && buttons.stop.disabled && !buttons.pause.disabled);
  roles.live.jobs[0].state = 'paused';
  await refresh();
  assert.ok(!buttons.resume.disabled && buttons.pause.disabled);
  desk.select('v2c');
  nodes['backend-role'].value = 'live';
  roles.live.jobs[0].total = 50;
  roles.live.jobs[0].processed = 30;
  await refresh();
  assert.equal(nodes['backend-bar'].value, 30);
  await nodes['backend-pause'].onclick();
  assert.equal(requests.at(-1).action, 'resume');
  assert.equal(requests.at(-1).role, 'live');
  desk.select('v2c');
  Object.assign(roles.v2c, {state: 'ready', provider: 'colab'});
  await refresh();
  assert.match(label(), /Colab · V2-C · Online/);
  network.offline = true;
  await refresh();
  assert.doesNotMatch(label(), /Online/);
  assert.ok(Object.values(buttons).every(b => b.disabled));
  network.offline = false;
  roles.v2c.state = 'ended';
  await refresh();
  assert.equal(buttons.colab.disabled, false);
  assert.equal(label(), 'Kaggle · Live · Online');

  Object.assign(roles.live, {state:'ended', jobs:[]});
  Object.assign(report.power, {enabled:true, full:true, generation:4, v2c:true,
    job:{id:'f'.repeat(32), role:'live', dataset:'foo', created:new Date(0).toISOString(),
      started:new Date(200).toISOString(), state:'running', command:'run', minutes:60, batch:64,
      heartbeat:new Date(1000).toISOString(), metrics:{processed:2,total:5,devices:[{name:'T4'}]}}});
  await refresh();
  assert.equal(label(), 'Kaggle · Live · GPU Running');
  assert.equal(nodes['worker-live-indicator'].dataset.state, 'online');
  report.now = 75;
  await refresh();
  assert.equal(label(), 'Kaggle · Live · Checking');
  assert.equal(nodes['worker-live-indicator'].dataset.state, 'checking');
  report.now = 1;
  await refresh();
  assert.equal(nodes['gpu-bar'].value, 2);
  assert.equal(nodes['gpu-target'].value, 'foo');
  assert.equal(nodes['gpu-role'].disabled, true);
  assert.equal(buttons.start.disabled, true);
  assert.equal(nodes['backend-role'].value, 'v2c');
  await nodes['gpu-pause-job'].onclick();
  assert.equal(requests.at(-1).action, 'pause');
  await refresh();
  await nodes['gpu-power'].onclick();
  assert.equal(requests.at(-1).enabled, false);
  report.power.enabled = false;
  report.power.job.command = 'stop';
  await refresh();
  assert.match(nodes['gpu-power-status'].textContent, /Stopping/);
  assert.equal(nodes['gpu-start-job'].disabled, true);
  assert.equal(nodes['gpu-power'].disabled, true);
  report.power.job.confirmed = new Date().toISOString();
  await refresh();
  assert.match(nodes['gpu-power-status'].textContent, /Off/);
  assert.equal(nodes['gpu-file'].disabled, true);
  report.power.enabled = true;
  report.power.job = null;
  report.power.targets = {v2c:[{id:'v2c',name:'Default'}, {id:'edition',name:'March'}]};
  report.secret = false;
  roles.v2c.notebook = 'https://www.kaggle.com/code/test/newsrec-live-v2c';
  nodes['gpu-role'].value = 'v2c';
  nodes['gpu-role'].onchange();
  await refresh();
  assert.equal(label(), 'Kaggle on · GPU idle');
  assert.equal(nodes['gpu-file'].disabled, true);
  nodes['gpu-target'].value = 'edition';
  nodes['gpu-target'].onchange();
  assert.equal(nodes['gpu-check'].disabled, false);
  assert.equal(nodes['gpu-db-notebook'].href, roles.v2c.notebook + '/edit');
  assert.match(nodes['gpu-db-instructions'].textContent, /NEWSREC_KAGGLE_DATABASE_URL/);
  report.power.v2c_relay = true;
  await refresh();
  assert.equal(nodes['gpu-db-notebook'].href, roles.v2c.notebook);
  assert.match(nodes['gpu-db-instructions'].textContent, /No database secret/);
  assert.doesNotMatch(nodes['gpu-k-help'].textContent, /NEWSREC_KAGGLE_DATABASE_URL/);
  assert.match(nodes['gpu-start-hint'].textContent, /Full Kaggle job/);
  await nodes['gpu-check'].onclick();
  assert.deepEqual(requests.at(-1), {role:'v2c', dataset:'edition', transport:'relay', generation:4});
  nodes['gpu-file'].files = [new Blob(['test'])];
  nodes['gpu-file'].onchange();
  assert.equal(nodes['gpu-start-job'].disabled, false);
  await nodes['gpu-start-job'].onclick();
  assert.equal(requests.at(-1).dataset, 'edition');
  assert.equal(requests.at(-1).role, 'v2c');
  report.power.job = {role:'v2c', dataset:'v2c', check_only:true, state:'queued',
    created:new Date(0).toISOString(), minutes:10, batch:1, metrics:{}};
  await refresh();
  assert.match(label(), /CPU check/);
  assert.doesNotMatch(label(), /GPU/);
  assert.equal(nodes['gpu-count'].textContent, 'CPU only');
  assert.equal(nodes['gpu-pause-job'].hidden, true);
  assert.equal(nodes['gpu-check'].disabled, true);
  assert.notEqual(nodes['gpu-batch'].value, '1');
  Object.assign(report.power.job, {check_only:false, provider:'QUEUED', claim_deadline:new Date(7200000).toISOString()});
  await refresh();
  assert.match(nodes['gpu-phase'].textContent, /Waiting for a Kaggle GPU/);
  assert.match(nodes['gpu-throughput'].textContent, /no GPU ETA.*119m 59s left/);
  assert.equal(nodes['gpu-bar'].hidden, true);
  report.power.job.provider = 'RUNNING';
  await refresh();
  assert.match(nodes['gpu-phase'].textContent, /Waiting for CSV pickup/);
  Object.assign(report.power.job, {dataset:'edition', check_only:false, state:'ended', result:'stopped',
    confirmed:new Date().toISOString(), metrics:{processed:50000, staged:50000, batches:391}});
  await refresh();
  assert.match(nodes['gpu-count'].textContent, /50000 processed · 50000 staged · 391 batches/);
  assert.match(nodes['gpu-diagnosis'].textContent, /Staged rows are temporary/);
  Object.assign(report.power, {v2c_relay:false, v2c_direct:true, v2c_checkpoints:true});
  Object.assign(report.power.job.metrics, {checkpointed:40000, resumed:10000});
  await refresh();
  assert.match(nodes['gpu-db-instructions'].textContent, /10,000 articles/);
  assert.match(nodes['gpu-count'].textContent, /40,000 checkpointed · 10,000 reused from RDS/);
  assert.match(nodes['gpu-diagnosis'].textContent, /same CSV on this database/);
  report.power.job.result = 'completed';
  await refresh();
  assert.doesNotMatch(nodes['gpu-count'].textContent, /checkpointed/);
  assert.equal(nodes['gpu-diagnosis'].hidden, true);

  // The single Kaggle form still accepts status from a backend with a second worker.
  assert.equal(nodes['gpu-b-desk'], undefined);
  report.power.secondary = {enabled:true, available:true, v2c_direct:true, generation:7, job:null};
  report.power.job = {role:'v2c', dataset:'edition', state:'running', batch:128, minutes:30,
    created:new Date(0).toISOString(), id:'run-a', metrics:{processed:100}};
  await refresh();
  assert.equal(nodes['gpu-start-job'].disabled, true);
  report.power.secondary.job = {...report.power.job, id:'run-b', version:8, transport:'relay',
    notebook:'https://www.kaggle.com/code/example/newsrec-live-v2c-b', metrics:{processed:55}};
  await refresh();
  assert.match(nodes['gpu-count'].textContent, /100 processed/);
  assert.doesNotMatch(nodes['gpu-count'].textContent, /55 processed/);
  assert.match(label(), /\+1/);
  report.power.enabled = false;
  report.power.job = null;
  await refresh();
  assert.match(label(), /V2-C B/);
  assert.equal(nodes['gpu-progress'].hidden, true);
  await nodes['gpu-power'].onclick();
  assert.deepEqual(requests.at(-1), {enabled:false});
  network.offline = true;
  await refresh();
  assert.doesNotMatch(label(), /V2-C B/);
});
