/**
 * compare.js — Algorithm Lab: Side-by-Side Recommendation Comparison
 */
const Compare = (() => {
  let activeArticle = null;
  let isRunning = false;
  let datasetTypes = new Map();
  let discoveryControls = null;
  let discoveryFilters = {section: '', subsection: '', dateFrom: '', dateTo: '', sort: 'newest'};
  let suggestionVersion = 0;

  const dom = {};

  function cacheDom() {
    dom.storyInput    = document.getElementById('compare-story-input');
    dom.storyClear    = document.getElementById('compare-story-clear');
    dom.storyDropdown = document.getElementById('compare-story-dropdown');
    dom.discovery     = document.getElementById('compare-discovery-filters');
    dom.algoA         = document.getElementById('compare-algo-a');
    dom.algoB         = document.getElementById('compare-algo-b');
    dom.dsA           = document.getElementById('compare-dataset-a');
    dom.dsB           = document.getElementById('compare-dataset-b');
    dom.runBtn        = document.getElementById('compare-run-btn');
    dom.latencyBadge  = document.getElementById('compare-latency-badge');
    dom.latencyText   = document.getElementById('compare-latency-text');
    dom.sourceBox     = document.getElementById('compare-source-box');
    dom.sourceTitle   = document.getElementById('compare-source-title');
    dom.sourceMeta    = document.getElementById('compare-source-meta');
    dom.tableWrap     = document.getElementById('compare-table-wrap');
    dom.columns       = document.getElementById('compare-columns');
    dom.resultsA      = document.getElementById('compare-results-a');
    dom.resultsB      = document.getElementById('compare-results-b');
    dom.headerA       = document.getElementById('compare-header-a');
    dom.headerB       = document.getElementById('compare-header-b');
    dom.latencyA      = document.getElementById('compare-latency-a');
    dom.latencyB      = document.getElementById('compare-latency-b');
    dom.emptyState    = document.getElementById('compare-empty');
  }

  function bindEvents() {
    if (!dom.storyInput) return;

    let searchTimer = null;
    dom.storyInput.addEventListener('input', () => {
      const q = dom.storyInput.value.trim();
      clearTimeout(searchTimer);
      if (dom.storyClear) dom.storyClear.classList.toggle('hidden', !q);
      if (!q) { hideDropdown(); return; }
      searchTimer = setTimeout(() => fetchSuggestions(q), 220);
    });

    if (dom.storyClear) {
      dom.storyClear.addEventListener('click', () => {
        dom.storyInput.value = '';
        dom.storyClear.classList.add('hidden');
        activeArticle = null;
        if (dom.runBtn) dom.runBtn.disabled = true;
        hideDropdown();
        resetUI();
      });
    }

    document.addEventListener('click', (e) => {
      if (!dom.storyDropdown) return;
      if (!dom.storyDropdown.contains(e.target) && e.target !== dom.storyInput) {
        hideDropdown();
      }
    });

    if (dom.runBtn) {
      dom.runBtn.addEventListener('click', runComparison);
    }

    dom.dsA?.addEventListener('change', async () => {
      activeArticle = null;
      dom.runBtn.disabled = true;
      dom.storyInput.value = '';
      hideDropdown();
      resetUI();
      await discoveryControls?.setDataset(dom.dsA.value);
      window.syncNewsroomHeader?.();
    });
  }

  async function fetchSuggestions(q) {
    const token = ++suggestionVersion;
    try {
      const data = await Api.articles({
        page: 1, perPage: 8, search: q, dataset: dom.dsA?.value || 'default', ...discoveryFilters,
      });
      if (token !== suggestionVersion) return;
      showDropdown(data.articles || []);
    } catch (_) { if (token === suggestionVersion) hideDropdown(); }
  }

  function showDropdown(arts) {
    if (!dom.storyDropdown) return;
    if (!arts.length) { hideDropdown(); return; }
    dom.storyDropdown.innerHTML = arts.map((a, idx) => `
      <div class="story-finder-item" data-idx="${idx}" data-id="${escapeHtml(String(a.id || ''))}">
        <div class="story-finder-item-content">
          <div class="story-finder-item-title">${escapeHtml(String(a.title || ''))}</div>
          <div class="story-finder-item-meta">
            <span class="story-finder-item-sec">${escapeHtml(String(a.section || 'General'))}</span>
            <span>${escapeHtml(formatEditorialDate(a.date))}</span>
          </div>
        </div>
      </div>
    `).join('');
    dom.storyDropdown.classList.remove('hidden');
    dom.storyDropdown.querySelectorAll('.story-finder-item').forEach(el => {
      el.addEventListener('click', () => {
        const idx = Number.parseInt(el.dataset.idx, 10);
        const art = arts[idx] || {
          id: el.dataset.id,
          title: el.querySelector('.story-finder-item-title')?.textContent || '',
          section: '',
          date: '',
        };
        selectArticle(art);
        dom.storyInput.value = art.title || '';
        if (dom.storyClear) dom.storyClear.classList.remove('hidden');
        hideDropdown();
      });
    });
  }

  function hideDropdown() {
    if (dom.storyDropdown) dom.storyDropdown.classList.add('hidden');
  }

  function selectArticle(art) {
    activeArticle = art;
    if (dom.runBtn) dom.runBtn.disabled = false;

    if (dom.sourceBox) {
      dom.sourceBox.style.display = 'block';
      if (dom.sourceTitle) dom.sourceTitle.textContent = art.title || '';
      if (dom.sourceMeta) {
        dom.sourceMeta.textContent = [titleCase(art.section || ''), formatEditorialDate(art.date)].filter(Boolean).join(' · ');
      }
    }
    resetResults();
  }

  function resetResults() {
    if (dom.columns) { dom.columns.style.display = 'none'; }
    if (dom.emptyState) dom.emptyState.style.display = 'block';
    if (dom.latencyBadge) dom.latencyBadge.style.display = 'none';
  }

  function resetUI() {
    if (dom.sourceBox) dom.sourceBox.style.display = 'none';
    resetResults();
  }

  const ALGO_LABELS = {
    'hybrid+rerank': 'Precomputed Hybrid + Reranker',
    'hybrid':        'Live Hybrid (lexical + dense)',
    'live-v1':       'Live V1',
    'live-v2':       'Live V2 (experimental)',
    'semantic':      'Semantic Dense Only',
    'bm25':          'BM25 Lexical Only',
  };

  async function runComparison() {
    if (!activeArticle || isRunning) return;
    const methodA = dom.algoA?.value || 'hybrid+rerank';
    const methodB = dom.algoB?.value || 'hybrid';
    const dsA = dom.dsA?.value || 'default';
    const dsB = dom.dsB?.value || 'default';

    if (methodA === methodB && dsA === dsB) {
      showToast('Select different algorithms or datasets to compare.', 'warn');
      return;
    }

    isRunning = true;
    if (dom.runBtn) {
      dom.runBtn.disabled = true;
      dom.runBtn.textContent = 'Running Comparison…';
    }

    if (dom.headerA) dom.headerA.textContent = `${ALGO_LABELS[methodA] || methodA} · ${dsA}`;
    if (dom.headerB) dom.headerB.textContent = `${ALGO_LABELS[methodB] || methodB} · ${dsB}`;

    if (dom.resultsA) dom.resultsA.innerHTML = renderLoading();
    if (dom.resultsB) dom.resultsB.innerHTML = renderLoading();
    if (dom.tableWrap) dom.tableWrap.classList.add('hidden');

    if (dom.columns) {
      dom.columns.classList.remove('hidden');
      dom.columns.style.display = 'grid';
    }
    if (dom.emptyState) {
      dom.emptyState.classList.add('hidden');
      dom.emptyState.style.display = 'none';
    }

    const artId = String(activeArticle.id);

    try {
      const t0 = performance.now();
      const [resA, resB] = await Promise.all([
        fetchRecs(artId, methodA, dsA),
        fetchRecs(artId, methodB, dsB),
      ]);
      const wallMs = Math.round(performance.now() - t0);

      const rankMapA = new Map((resA.recs || []).map(r => [String(r.id), r.rank]));
      const rankMapB = new Map((resB.recs || []).map(r => [String(r.id), r.rank]));

      renderComparisonTable(resA.recs || [], resB.recs || [], methodA, methodB, dsA, dsB);

      if (dom.resultsA) renderPane(dom.resultsA, resA.recs || [], rankMapB, methodA === 'hybrid+rerank' ? 'precomputed' : 'live', dsA);
      if (dom.resultsB) renderPane(dom.resultsB, resB.recs || [], rankMapA, methodB === 'hybrid+rerank' ? 'precomputed' : 'live', dsB);

      if (dom.latencyA) dom.latencyA.textContent = `${resA.ms} ms`;
      if (dom.latencyB) dom.latencyB.textContent = `${resB.ms} ms`;

      if (dom.latencyBadge) {
        dom.latencyBadge.classList.remove('hidden');
        dom.latencyBadge.style.display = 'inline-flex';
        const faster = resA.ms < resB.ms
          ? `System A faster by ${resB.ms - resA.ms} ms`
          : (resB.ms < resA.ms ? `System B faster by ${resA.ms - resB.ms} ms` : 'Equal latency');
        dom.latencyText.textContent = `Wall: ${wallMs} ms · A: ${resA.ms} ms · B: ${resB.ms} ms (${faster})`;
      }
    } catch (err) {
      const errHtml = `<div class="empty-state" style="border:0;"><p>${escapeHtml(err.message)}</p></div>`;
      if (dom.resultsA) dom.resultsA.innerHTML = errHtml;
      if (dom.resultsB) dom.resultsB.innerHTML = errHtml;
    } finally {
      isRunning = false;
      if (dom.runBtn) {
        dom.runBtn.disabled = false;
        dom.runBtn.textContent = 'Run Comparison';
      }
    }
  }

  function renderComparisonTable(recsA, recsB, methodA, methodB, dsA, dsB) {
    if (!dom.tableWrap) return;
    const byId = new Map();
    recsA.forEach((r, idx) => {
      byId.set(String(r.id), { item: r, rankA: r.rank, scoreA: r.score, idxA: idx, rankB: null, scoreB: null, idxB: -1 });
    });
    recsB.forEach((r, idx) => {
      const id = String(r.id);
      if (byId.has(id)) {
        const entry = byId.get(id);
        entry.rankB = r.rank;
        entry.scoreB = r.score;
        entry.idxB = idx;
      } else {
        byId.set(id, { item: r, rankA: null, scoreA: null, idxA: -1, rankB: r.rank, scoreB: r.score, idxB: idx });
      }
    });

    const rows = [...byId.values()];
    if (!rows.length) {
      dom.tableWrap.classList.add('hidden');
      return;
    }

    const table = document.createElement('table');
    table.className = 'compare-table';
    table.innerHTML = `
      <thead>
        <tr>
          <th>Article</th>
          <th>Rank A</th>
          <th>Rank B</th>
          <th>Diff</th>
          <th>Score A / B</th>
          <th>Evidence</th>
        </tr>
      </thead>
      <tbody></tbody>`;
    const tbody = table.querySelector('tbody');

    const rawListA = recsA.map(r => r.raw);
    const rawListB = recsB.map(r => r.raw);

    rows.forEach((entry) => {
      const r = entry.item;
      const tr = document.createElement('tr');
      let diffLabel = 'Only A';
      let diffClass = 'compare-badge-unique';
      if (entry.rankA != null && entry.rankB != null) {
        const delta = entry.rankB - entry.rankA;
        diffLabel = delta === 0 ? 'Matched (0)' : (delta > 0 ? `+${delta} in A` : `${delta} in A`);
        diffClass = 'compare-badge-shared';
      } else if (entry.rankA == null) {
        diffLabel = 'Only B';
      }

      const thumbHtml = r.image && isSafeHttpUrl(r.image)
        ? `<div class="compare-table-thumb"><img src="${escapeHtml(r.image)}" alt="" loading="lazy" onerror="this.parentElement.remove()" /></div>`
        : '';
      const hlHtml = isSafeHttpUrl(r.url)
        ? `<a class="compare-table-hl" href="${escapeHtml(r.url)}" target="_blank" rel="noopener">${escapeHtml(r.title || 'Untitled')}</a>`
        : `<span class="compare-table-hl">${escapeHtml(r.title || 'Untitled')}</span>`;
      const dateStr = formatEditorialDate(r.date);
      const scoreAStr = typeof entry.scoreA === 'number' ? entry.scoreA.toFixed(3) : '—';
      const scoreBStr = typeof entry.scoreB === 'number' ? entry.scoreB.toFixed(3) : '—';

      tr.innerHTML = `
        <td>
          <div class="compare-table-article">
            ${thumbHtml}
            <div style="min-width:0;">
              ${hlHtml}
              <div class="compare-table-meta">${[r.section, dateStr].filter(Boolean).map(escapeHtml).join(' · ')}</div>
            </div>
          </div>
        </td>
        <td class="compare-mono-cell">${entry.rankA != null ? `#${entry.rankA}` : '—'}</td>
        <td class="compare-mono-cell">${entry.rankB != null ? `#${entry.rankB}` : '—'}</td>
        <td><span class="${diffClass}">${escapeHtml(diffLabel)}</span></td>
        <td class="compare-mono-cell">${scoreAStr} / ${scoreBStr}</td>
        <td><button type="button" class="btn btn-sm compare-row-ev-btn">View</button></td>`;

      tr.querySelector('.compare-row-ev-btn')?.addEventListener('click', () => {
        const useA = entry.idxA >= 0;
        EvidenceDrawer.open({
          items: useA ? rawListA : rawListB,
          activeIndex: useA ? entry.idxA : entry.idxB,
          sourceArticle: activeArticle,
          mode: (useA ? methodA : methodB) === 'hybrid+rerank' ? 'precomputed' : 'live',
          dataset: useA ? dsA : dsB,
        });
      });
      tbody.appendChild(tr);
    });

    dom.tableWrap.replaceChildren(table);
    dom.tableWrap.classList.remove('hidden');
  }

  async function fetchRecs(articleId, method, dataset = 'default') {
    const t0 = performance.now();
    let recs = [];
    if (method === 'hybrid+rerank' && datasetTypes.get(dataset) === 'cached') {
      const data = await Api.precomputedRecs(articleId, 10, dataset);
      recs = (data.recommendations || []).map((r, i) => ({
        id:      String(r.id || r.recommended_article_id || ''),
        rank:    r.rank || (i + 1),
        title:   r.title || '',
        section: r.section || '',
        date:    r.date || '',
        image:   r.image || '',
        url:     r.url || '',
        score:   r.score ?? r.confidence ?? null,
        raw:     r,
      }));
    } else {
      const profile = method.startsWith('live-') ? method.slice(5) : undefined;
      if (profile && datasetTypes.get(dataset) !== 'live') throw new Error('Select a live dataset for this comparison.');
      const data = await Api.recommend({ articleId, method: profile ? 'hybrid' : method, algorithm: profile, freshLiveRun: Boolean(profile), dataset, topK: 10, useBoosts: true, diversify: true, calibrate: true });
      recs = (data.recommendations || []).map((r, i) => {
        const art = r.article || {};
        return {
          id:      String(art.id || ''),
          rank:    r.rank || (i + 1),
          title:   art.title || '',
          section: art.section || '',
          date:    art.date || '',
          image:   art.image || '',
          url:     art.url || '',
          score:   r.score ?? null,
          raw:     r,
        };
      });
    }
    const ms = Math.round(performance.now() - t0);
    return { recs, ms };
  }

  function renderLoading() {
    return Array.from({ length: 5 }, () => `
      <div style="padding:12px 14px;border-bottom:1px solid var(--border-color);">
        <div class="compare-skeleton" style="height:15px;width:82%;margin-bottom:6px;"></div>
        <div class="compare-skeleton" style="height:11px;width:48%;"></div>
      </div>`).join('');
  }

  function renderPane(container, recs, otherRankMap, mode, dataset) {
    container.replaceChildren();
    if (!recs.length) {
      container.innerHTML = '<div class="empty-state" style="border:0;"><p>No recommendations returned.</p></div>';
      return;
    }

    const rawItems = recs.map((r) => r.raw);

    recs.forEach((r, idx) => {
      const otherRank = otherRankMap.get(String(r.id));
      const isShared = otherRank !== undefined;
      const row = document.createElement('div');
      row.className = `compare-rec-row ${isShared ? 'is-shared' : 'is-unique'} ${r.image ? '' : 'no-thumb'}`;

      let deltaBadge = '';
      if (isShared) {
        const diff = otherRank - r.rank;
        const deltaText = diff === 0 ? `Same (#${otherRank})` : (diff > 0 ? `+${diff} vs #${otherRank}` : `${diff} vs #${otherRank}`);
        deltaBadge = `<span class="compare-badge-delta">${escapeHtml(deltaText)}</span>`;
      }

      const thumbHtml = r.image
        ? `<div class="compare-thumb"><img src="${escapeHtml(r.image)}" alt="" loading="lazy" onerror="this.parentElement.remove()" /></div>`
        : '';

      const titleHtml = isSafeHttpUrl(r.url)
        ? `<a href="${escapeHtml(r.url)}" target="_blank" rel="noopener">${escapeHtml(r.title || 'Untitled')}</a>`
        : escapeHtml(r.title || 'Untitled');

      const dateStr = formatEditorialDate(r.date);
      const scoreStr = typeof r.score === 'number' ? `Score ${r.score.toFixed(3)}` : '';

      row.innerHTML = `
        <div class="compare-rank-num">#${escapeHtml(r.rank)}</div>
        ${thumbHtml}
        <div style="min-width:0;">
          <div class="compare-rec-title">${titleHtml}</div>
          <div class="compare-rec-meta">
            ${r.section ? `<span style="color:var(--accent-primary);font-weight:600;text-transform:uppercase;">${escapeHtml(r.section)}</span>` : ''}
            ${dateStr ? `<span>${escapeHtml(dateStr)}</span>` : ''}
            ${scoreStr ? `<span>${escapeHtml(scoreStr)}</span>` : ''}
            <span class="${isShared ? 'compare-badge-shared' : 'compare-badge-unique'}">${isShared ? 'Matched' : 'Unique'}</span>
            ${deltaBadge}
            <button type="button" class="editorial-extra-inspect" style="margin-left:auto;">Evidence</button>
          </div>
        </div>`;

      row.querySelector('.editorial-extra-inspect')?.addEventListener('click', () => {
        EvidenceDrawer.open({
          items: rawItems,
          activeIndex: idx,
          sourceArticle: activeArticle,
          mode,
          dataset,
        });
      });

      container.appendChild(row);
    });
  }

  function escapeHtml(s) {
    return String(s || '').replace(/[&<>"']/g, m => ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[m]));
  }

  async function populateDatasets() {
    try {
      const res = await Api.listDatasets();
      const datasets = (res.datasets || []).filter(d => ['cached', 'live'].includes(d.pipeline_type));
      datasetTypes = new Map(datasets.map(d => [d.id, d.pipeline_type]));
      const opts = datasets.map(d => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.name)} (${escapeHtml(d.pipeline_type)})</option>`).join('');
      if (dom.dsA && opts) {
        const curA = dom.dsA.value;
        dom.dsA.innerHTML = opts;
        if (curA) dom.dsA.value = curA;
      }
      if (dom.dsB && opts) {
        const curB = dom.dsB.value;
        dom.dsB.innerHTML = opts;
        if (curB) dom.dsB.value = curB;
      }
      await discoveryControls?.setDataset(dom.dsA?.value || '');
    } catch (_) {}
  }

  function init() {
    cacheDom();
    if (dom.discovery) {
      discoveryControls = createDiscoveryFilters(dom.discovery, filters => {
        discoveryFilters = filters;
        ++suggestionVersion;
      }, {defaultSort: 'newest', allowConfidence: false});
    }
    bindEvents();
    populateDatasets();
  }

  return { init, populateDatasets };
})();

window.Compare = Compare;
