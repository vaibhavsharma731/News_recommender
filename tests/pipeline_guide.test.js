// node --test tests/pipeline_guide.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../frontend/js/pipeline_guide.js'), 'utf8');
// Inspect the same map and routing functions used in the browser without
// exposing test helpers on the public PipelineGuide object.
const { pipelines, diagram, drawEdges } = vm.runInNewContext(
  source.replace('return { mount };', 'return { pipelines, diagram, drawEdges };') + '\nPipelineGuide'
);
const rows = pipeline => pipeline.stages.flatMap(stage => stage.rows);

test('each pipeline displays its complete path once with accessible component buttons', () => {
  for (const [id, total] of Object.entries({ saved: 26, live: 29, v2c: 37 })) {
    const flow = pipelines[id];
    const html = diagram(flow);
    assert.equal(flow.stages.map(s => s.name).join('/'), 'Prepare/Retrieve/Score/Boosts/Deliver');
    const boxes = rows(flow).flat();
    assert.equal(new Set(boxes.map(b => b.title)).size, total);
    assert.equal(boxes[0].kind, 'start');
    assert.equal(boxes.at(-1).kind, 'end');
    assert.equal(html.match(/aria-haspopup="dialog"/g).length, total);
    assert.doesNotMatch(html, /undefined/);
    boxes.forEach(({ title, metric, body, note }, i) => {
      assert.ok(title && metric && body && note);
      assert.ok(html.includes('data-index="' + i + '"'));
      assert.ok(html.includes('<span>' + title + '<small>' + metric));
    });
  }
});

test('normal Live shows only the active ranking path and separates optional outputs', () => {
  const flow = pipelines.live;
  const detail = JSON.stringify(flow);
  assert.doesNotMatch(detail, /BM25|Level 2|shadow mode|experimental|model influence/i);
  assert.match(detail, /ts_rank_cd/);
  const delivery = flow.stages.at(-1).rows;
  assert.equal(delivery.at(-2).map(b => b.title).join(), 'Confidence estimate,More from the section');
  assert.match(delivery.at(-2)[0].metric, /Display only/);
  assert.match(delivery.at(-2)[1].metric, /Only if slots remain/);
  assert.match(JSON.stringify(pipelines.saved), /BM25/);
  for (const file of ['index.html', 'js/api.js', 'js/hybrid_lab.js', 'js/ui.js', 'js/monitoring.js']) {
    const ui = fs.readFileSync(path.join(__dirname, '../frontend', file), 'utf8');
    assert.doesNotMatch(ui, /live-l2-|experimental_ranker|experimentalInfluence|l2_mode|candidate_bm25|bm25_raw/i);
  }
});

test('Live evidence separates confidence from ranking and hides unused scoring stages', () => {
  const ui = fs.readFileSync(path.join(__dirname, '../frontend/js/ui.js'), 'utf8');
  const drawer = ui.slice(ui.indexOf('const EvidenceDrawer ='), ui.indexOf('window.EvidenceDrawer ='));
  const signals = vm.runInNewContext(drawer.replace('return { open, close };', 'return formatSignals;') + '\nEvidenceDrawer');
  const evidence = {
    qualification: 'direct_development', lexical_method: 'ts_rank_cd',
    score_breakdown: { lexical_absolute: 0.12, dense_absolute: 0.74, story_relevance: 0.89 },
    domain_boosts: { editorial: 1.4, section: 1, agreement_adjustment: 0 },
    entity_adjustment: { applied: true, multiplier: 1.08, shared: [{ surface: 'Metro' }] },
  };
  const rec = { rank: 1, agreement_count: 2, score: 0.92, confidence_band: 'HIGH' };
  const rows = signals(rec, evidence, 'live');
  assert.ok(rows.some(row => row.label === 'Editorial Link' && row.text === '×1.400'));
  assert.ok(rows.some(row => row.label === 'Shared Entities' && row.sub === 'Metro'));
  assert.ok(rows.some(row => row.label === 'Retrieval agreement' && row.sub.includes('Confidence only')));
  assert.doesNotMatch(JSON.stringify(rows), /Cross-Encoder|Signal Agreement|Section Boost|BM25|Not applied/);
  const raw = signals({ ...rec, confidence_band: 'RAW' }, evidence, 'live');
  assert.doesNotMatch(JSON.stringify(raw), /Retrieval agreement|Calibration/);
});

test('retrieval routes, model outputs and scoring signals have separate branches', () => {
  const widths = (flow, index) => flow.stages[index].rows.filter(row => row.length > 1).map(row => row.length).join();
  assert.equal(widths(pipelines.saved, 1), '2');
  assert.equal(widths(pipelines.saved, 2), '3');
  assert.equal(widths(pipelines.live, 1), '4');
  assert.equal(widths(pipelines.live, 2), '3');
  assert.equal(widths(pipelines.v2c, 1), '6');
  assert.equal(widths(pipelines.v2c, 2), '2');
  for (const flow of [pipelines.live, pipelines.v2c]) {
    const models = rows(flow).find(row => row.some(node => node.title.startsWith('BGE')));
    assert.ok(models.some(node => node.title.includes('GLiNER')));
  }
});

test('editorial multipliers and V2-C additions keep their distinct worked scores', () => {
  const boosts = flow => rows(flow).flat().filter(node => node.kind === 'boost');
  const calculations = flow => boosts(flow).map(node => node.note.split(' = ').at(-1)).join();
  assert.equal(calculations(pipelines.saved), '0.840,0.660,0.630,0.609,0.624,0.630');
  assert.equal(calculations(pipelines.live), '0.840,0.660,0.630,0.609,0.624,0.648');
  assert.equal(calculations(pipelines.v2c), '0.700,0.640,0.660,0.655,0.740,0.650');
  assert.match(boosts(pipelines.live)[4].body, /730 days/);
  assert.match(boosts(pipelines.v2c)[0].metric, /\+0.20/);
  assert.match(boosts(pipelines.v2c)[5].metric, /\+0.10/);
});

function renderEdges(layout) {
  const wires = {};
  drawEdges({
    offsetWidth: 600,
    querySelectorAll: () => layout.map(children => ({ children })),
    querySelector: () => wires,
  });
  return wires.innerHTML;
}

test('every branch has its own route into and out of the adjacent rows', () => {
  for (const flow of Object.values(pipelines)) {
    const layout = rows(flow).map((row, i) => row.map((_, j) => ({
      offsetLeft: j * 100, offsetTop: i * 100, offsetWidth: 90, offsetHeight: 60,
    })));
    let expected = 0;
    for (let i = 1; i < layout.length; i++) {
      // Each set of branches has a single entry and a single merge.
      assert.equal(Math.min(layout[i - 1].length, layout[i].length), 1);
      expected += layout[i - 1].length * layout[i].length;
    }
    const svg = renderEdges(layout);
    assert.equal(svg.match(/<path d=/g).length, expected);
    assert.equal(svg.match(/l-4 -7h8Z/g).length, layout.flat().length - 1);
    assert.doesNotMatch(svg, /NaN|undefined/);
    assert.match(svg, /guide-pulses/);
  }
});

test('stacked mobile branches connect through side rails without linking siblings', () => {
  const box = offsetTop => ({ offsetTop, offsetLeft: 20, offsetWidth: 240, offsetHeight: 60 });
  const svg = renderEdges([[box(0)], [box(100), box(170)], [box(270)]]);
  for (const y of [130, 200]) {
    assert.ok(svg.includes('L20,' + y + '"'));
    assert.ok(svg.includes('L260,' + y + '"'));
  }
  assert.equal(svg.match(/M140,60/g).length, 2);
  assert.equal(svg.match(/M140,270Q|M140,270L/g).length, 2);
  assert.equal(svg.match(/l-7 -4v8Z/g).length, 2);
});
