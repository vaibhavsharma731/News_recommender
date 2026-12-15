// Run with node --test tests/monitoring_dashboard.test.js. No network or workers.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const file = name => fs.readFileSync(path.join(__dirname, '../frontend', name), 'utf8');

function dashboard() {
  function node(tag) {
    return {
      tag, children: [], dataset: {}, style: {}, parentElement: {}, value: '', textContent: '',
      get childElementCount() { return this.children.length; },
      appendChild(item) { this.children.push(item); },
      append(...items) { this.children.push(...items); },
      replaceChildren(...items) { this.children = items; this.textContent = ''; },
      addEventListener() {}, setAttribute() {}, removeAttribute() {}, querySelectorAll() { return []; },
    };
  }
  const nodes = Object.fromEntries([...file('index.html').matchAll(/\bid="([^"]+)"/g)].map(m => [m[1], node()]));
  const document = {...node(), getElementById: id => nodes[id], createElement: node, createDocumentFragment: node};
  const descendants = item => [item, ...item.children.flatMap(descendants)];
  const text = id => descendants(nodes[id]).map(item => item.textContent).filter(Boolean).join(' ');
  const jobs = () => descendants(nodes['mon-pipelines']).filter(item => item.tag === 'article');
  const pipelines = Object.fromEntries(['precompute', 'live', 'v2c'].map(k => [k, {local: [], traffic: {samples: 0}}]));
  const snapshot = {sampled: 1000, pipelines};
  const lookups = [];
  const Api = {
    databaseConfig: async () => ({v2c: true}),
    monitoringActivity: async () => snapshot,
    v2cStatus: async dataset => { lookups.push(dataset); return {dataset, initialized: true}; },
    monitoringResources: async () => ({cpu_percent: 0, gpu_available: false, ram_mb: null}),
    monitoringStorage: async () => ({database_size_pretty: '72 MB', total_articles: 0, embedded_articles: 0}),
    monitoringLiveStats: async () => ({window_size: 0, percentiles: {avg_ms: 0}}),
    monitoringRecords: async () => ({total: 0, records: []}),
  };
  const window = {V2C: {dataset: () => 'selected'}, GpuDesk: {workerStatus: () => null}};
  const context = vm.createContext({Api, window, document, console, titleCase: String, escHtml: String});
  vm.runInContext(file('js/activity.js') + '\n' + file('js/monitoring.js'), context);
  return {Api, window, snapshot, pipelines, jobs, text, nodes, lookups,
    activity: vm.runInContext('PipelineActivity', context), monitoring: window.Monitoring};
}

test('active V2-C dataset supplies the counts, including a manual worker and the final publication', async () => {
  const {Api, window, pipelines, activity, text, jobs, lookups} = dashboard();
  pipelines.v2c.local.push({dataset: 'import', state: 'working', batches: 8, age: 4});
  window.GpuDesk.workerStatus = role => role === 'v2c' && {provider: 'colab', state: 'ready'};
  const job = {dataset: 'import', running: true, started: 880, updated: 996, phase: 'Embedding', processed: 1024, staged: 1024};
  Api.v2cStatus = async dataset => { lookups.push(dataset); return {dataset, job, ready: !job.running}; };
  await activity.refresh(true);
  assert.deepEqual(lookups, ['import']);
  assert.equal(jobs().length, 1);
  assert.match(text('mon-pipelines'), /Embedding Articles processed 1,024 Batches 8 Avg. articles\/min 512/);
  assert.match(text('mon-pipelines'), /Colab worker ready/);
  assert.match(text('mon-pipelines'), /1,024 staged/);
  assert.match(text('mon-idle'), /Precompute, Live/);
  assert.equal(window.V2C.dataset(), 'selected');
  pipelines.v2c.local = [];
  job.running = false;
  job.phase = 'Published';
  await activity.refresh(true);
  assert.equal(jobs().length, 0);
  assert.match(text('mon-pipelines'), /import · Published/);
  activity.reset();
  await activity.refresh(true);
  assert.deepEqual(lookups, ['import', 'import', 'selected']);
});

test('unavailable or mismatched counters never become zero or attach to another job', async () => {
  const {Api, pipelines, activity, text} = dashboard();
  pipelines.v2c.local.push({dataset: 'active', state: 'working', batches: 7});
  Api.v2cStatus = async () => ({dataset: 'other', job: {running: true, processed: 500}});
  await activity.refresh(true);
  assert.match(text('mon-pipelines'), /Batches 7/);
  assert.doesNotMatch(text('mon-pipelines'), /500|Articles processed/);
  Api.v2cStatus = async () => { throw Error('timeout'); };
  await activity.refresh(true);
  assert.match(text('mon-pipelines'), /counts and index status are unavailable/);
  assert.match(text('mon-pipelines'), /Batches 7/);
  Api.monitoringActivity = async () => { throw Error('offline'); };
  await activity.refresh(true);
  assert.match(text('mon-pipelines'), /Cannot verify/);
  assert.equal(text('mon-idle'), '');
});

test('paused and delayed jobs stay visible, traffic appears only with requests', async () => {
  const {pipelines, activity, text, nodes, lookups, jobs} = dashboard();
  pipelines.live.kaggle = {state: 'paused', created: 800, heartbeat: 950, processed: 0, total: 50};
  pipelines.precompute.traffic = {samples: 2, errors: 1, p95_ms: 35, within_target: 1};
  await activity.refresh(false);
  assert.deepEqual(lookups, []);
  assert.equal(jobs().length, 1);
  assert.match(text('mon-pipelines'), /Paused Rows processed 0 \/ 50/);
  assert.match(text('mon-pipelines'), /delayed/);
  assert.equal(nodes['mon-job-count'].dataset.warn, 'true');
  assert.match(text('mon-traffic'), /Precompute .*P95 35 ms.*1 error/);
  assert.doesNotMatch(text('mon-traffic'), /Live|null|undefined|—/);
});

test('leaving Monitoring ignores late results and skips pending status checks', async () => {
  const {Api, activity, text, snapshot, lookups} = dashboard();
  let done;
  Api.monitoringActivity = () => new Promise(resolve => { done = resolve; });
  const pending = activity.refresh(true);
  activity.reset();
  done(snapshot);
  await pending;
  assert.deepEqual(lookups, []);
  assert.equal(text('mon-pipelines'), '');
});

test('no fake metrics for empty tables or unmeasured latency, measured zero and stale readings survive', async () => {
  const {Api, monitoring, text, nodes} = dashboard();
  await monitoring.init();
  monitoring.activate();
  await monitoring.refreshAll();
  assert.equal(text('mon-host-metrics'), 'CPU 0%');
  assert.equal(text('mon-storage-metrics'), 'Database size 72 MB');
  for (const id of ['mon-process', 'mon-tables', 'mon-latency-details', 'mon-chart-wrap', 'mon-history-list', 'mon-paging']) {
    assert.equal(nodes[id].hidden, true, id);
  }
  Api.monitoringResources = async () => { throw Error('offline'); };
  Api.monitoringLiveStats = async () => ({window_size: 2, percentiles: {p95_ms: 42, p99_ms: null}});
  Api.monitoringRecords = async () => ({total: 1, records: [{articles_total: 0, articles_success: 200, duration_ms: 1500}]});
  await monitoring.refreshAll();
  assert.equal(text('mon-host-metrics'), 'CPU 0%');
  assert.equal(nodes['mon-sampled'].dataset.state, 'stale');
  assert.equal(text('mon-times'), 'P95 42 ms');
  assert.equal(nodes['mon-latency-details'].hidden, false);
  assert.equal(nodes['mon-chart-wrap'].hidden, true);
  assert.doesNotMatch(nodes['mon-columns'].innerHTML, /Version|Throughput/);
  assert.match(nodes['execution-history-body'].children[0].innerHTML, /<td>200<\/td>/);
  monitoring.deactivate();
});
