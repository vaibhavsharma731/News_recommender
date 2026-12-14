// Run with node --test tests/gpu_dashboard.test.js. Uses the real dashboard HTML IDs.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const file = name => fs.readFileSync(path.join(__dirname, '../frontend', name), 'utf8');

test('unpublished V2-C opens the appropriate setup or import screen', async () => {
  const nodes = {}, visits = [];
  const element = () => ({
    children: [], dataset: {}, style: {setProperty() {}}, classList: {remove() {}, toggle() {}},
    set id(key) { nodes[key] = this; },
    append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; },
    querySelector() { return {}; }, contains() { return true; }, setAttribute() {},
  });
  for (const [, id] of file('index.html').matchAll(/ id="([^"]+)"/g)) nodes[id] = element();
  const status = {ready:false, can_initialize:true, initialized:false, can_build:false};
  const sandbox = {
    window: {GpuDesk: {
      settings: (...args) => visits.push(args),
      openData: (...args) => visits.push(args),
    }},
    document: {getElementById: id => nodes[id], createElement: element, querySelector: element},
    Api:{v2cDatasets:async () => ({datasets:status.initialized ? [{id:'v2c',name:'Default'}] : []})},
    Option: class {}, ResizeObserver: class { observe() {} }, getComputedStyle: () => ({}), clearTimeout,
    ConnectionManager: {apiBase: () => '/api'}, RequestActivity: {track: fn => fn()},
    fetch: async () => ({ok:true, json:async () => ({...status})}),
  };
  vm.runInNewContext(file('js/v2c.js'), sandbox);
  async function actions() {
    sandbox.window.V2C.activate();
    await new Promise(setImmediate);
    return nodes['vc-source'].children[0].children.at(-1).children;
  }
  (await actions())[0].onclick();
  assert.deepEqual(visits.pop(), ['v2c', 'create']);
  status.initialized = true;
  (await actions())[0].onclick();
  assert.deepEqual(visits.pop(), ['kaggle', 'v2c', 'v2c']);
  status.can_initialize = false;
  assert.deepEqual((await actions()).map(b => b.textContent), ['Check again']);
  status.can_build = status.can_initialize = true;
  (await actions())[0].onclick();
  assert.equal(nodes['vc-compute'].hidden, false);
});

test('pipeline selection, provider state, job controls and connection loss', async () => {
  const html = file('index.html');
  const nodes = {}, buttons = {};
  for (const [, id] of html.matchAll(/ id="([^"]+)"/g)) {
    nodes[id] = {dataset: {}, style: {}, replaceChildren() {}, prepend() {}, removeAttribute() {}, setAttribute() {}, scrollIntoView() {}};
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
  let offline = false;
  const sandbox = {
    PipelineActivity: {badge() {}}, Option: class {}, window: {}, sessionStorage: {getItem: () => 'admin'},
    document: {getElementById: id => nodes[id], addEventListener() {}},
    ConnectionManager: {apiBase: () => '/api', usesLaptop: () => false},
    clearTimeout() {}, setTimeout() {}, setInterval() {}, AbortSignal, Blob, FormData,
    async fetch(url, options) {
      if (offline) throw new Error('network error');
      if (options.body) requests.push(options.body instanceof FormData ? Object.fromEntries(options.body) : JSON.parse(options.body));
      const quota = {total: 7200, used: 1800, reserved: 0, available: 5400, checked: 1};
      return {ok: true, json: async () => url.endsWith('/quota') ? quota : report};
    },
  };
  vm.runInNewContext(file('js/gpu.js'), sandbox);
  const desk = sandbox.window.GpuDesk;
  const refresh = async () => { desk.access(true); await new Promise(setImmediate); };
  const label = () => nodes['worker-live-indicator'].textContent;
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
  desk.backend();
  assert.equal(nodes['backend-bar'].value, 30);
  await nodes['backend-pause'].onclick();
  assert.equal(requests.at(-1).action, 'resume');
  assert.equal(requests.at(-1).role, 'live');
  desk.select('v2c');
  Object.assign(roles.v2c, {state: 'ready', provider: 'colab'});
  await refresh();
  assert.match(label(), /Colab · V2-C · Online/);
  offline = true;
  await refresh();
  assert.doesNotMatch(label(), /Online/);
  assert.ok(Object.values(buttons).every(b => b.disabled));
  offline = false;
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
  assert.deepEqual(requests.at(-1), {role:'v2c', dataset:'edition', generation:4});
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
});
