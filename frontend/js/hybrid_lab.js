/**
 * hybrid_lab.js — Editorial Live Recommendations Workspace (Zero-Model PostgreSQL Retrieval).
 */
const HybridLab = (() => {
  const byId = id => document.getElementById(id);
  const stages = {
    source_lookup: 'Database connection and source lookup',
    source_preparation: 'Source preparation',
    retrieval_setup: 'Retrieval setup',
    dense: 'Dense vector retrieval (exact KNN / HNSW)',
    lexical: 'Story term retrieval (GIN)',
    identifiers: 'Story identifier retrieval',
    editorial_links: 'Editorial link lookup',
    candidate_merge_and_load: 'Candidate merge and loading',
    eligibility: 'Story eligibility',
    scoring_and_freshness: 'Relevance and freshness scoring',
    metadata_boosts: 'Section and popularity boosts',
    ranking: 'Relevance ordering',
    mmr: 'MMR diversification',
    calibration: 'Confidence calibration',
    section_reading: 'Additional section recommendations',
    evidence_and_response: 'Evidence and response assembly',
  };

  let picker, dataset, article, version = 0;
  let lastPayload = null;

  function element(tag, value, className) {
    const el = document.createElement(tag);
    el.textContent = value;
    if (className) el.className = className;
    return el;
  }

  function resetReport() {
    ++version;
    lastPayload = null;
    byId('live-timing-details').hidden = true;
    byId('live-timing-details').open = false;
    byId('live-run').disabled = !article || !dataset;
    byId('live-duration').textContent = '—';
    byId('live-result-count').textContent = '—';
    const dsSelect = byId('hybrid-lab-dataset-select');
    const dsLabel = dsSelect?.selectedOptions?.[0]?.textContent || dataset || '—';
    const summaryDs = byId('live-summary-dataset');
    if (summaryDs) summaryDs.textContent = dsLabel;
    byId('live-timing').textContent = 'Run a source article to inspect stage timings.';
    byId('live-results').textContent = 'Choose an anchor article, then click Find Related Articles.';
  }

  function selectArticle(value) {
    article = value;
    picker.highlight(article?.id);

    const card = byId('live-source-card');
    const media = byId('live-source-media');
    const link = byId('live-source-link');

    if (card) card.classList.toggle('no-article', !article);
    byId('live-source-title').textContent = article?.title || 'Choose an article from the archive';

    const metaParts = article
      ? [titleCase(article.section || ''), titleCase(article.subsection || ''), formatEditorialDate(article.date)].filter(Boolean)
      : [];
    byId('live-source-meta').textContent = metaParts.join(' · ');
    byId('live-source-description').textContent = article?.description || article?.snippet || '';

    if (media) {
      media.replaceChildren();
      if (article) {
        media.classList.remove('hidden');
        if (article.image) {
          const img = document.createElement('img');
          img.src = article.image;
          img.alt = article.title || '';
          img.loading = 'lazy';
          img.addEventListener('error', () => {
            media.innerHTML = '<div class="editorial-thumb-placeholder">No Image</div>';
          });
          media.appendChild(img);
        } else {
          media.innerHTML = '<div class="editorial-thumb-placeholder">No Image</div>';
        }
      } else {
        media.classList.add('hidden');
      }
    }

    if (link) {
      if (article && isSafeHttpUrl(article.url)) {
        link.href = article.url;
        link.classList.remove('hidden');
      } else {
        link.removeAttribute('href');
        link.classList.add('hidden');
      }
    }

    resetReport();
  }

  function renderTiming(timings, elapsed) {
    byId('live-timing-details').hidden = false;
    const target = byId('live-timing');
    byId('live-duration').textContent = `${timings.total_ms.toFixed(2)} ms`;
    const meta = element('p', `${elapsed.toFixed(1)} ms round trip · ${timings.candidate_count} candidates · ${timings.eligible_count} eligible`, 'time-meta');
    const table = document.createElement('table');
    table.className = 'latency-table';
    table.innerHTML = '<thead><tr><th scope="col">Pipeline stage</th><th scope="col">Duration (ms)</th></tr></thead>';
    const rows = table.createTBody();
    for (const [key, label] of Object.entries(stages)) {
      const ms = timings.stages_ms?.[key];
      const row = rows.insertRow();
      row.insertCell().textContent = label;
      const cell = row.insertCell();
      cell.textContent = Number.isFinite(ms) ? ms.toFixed(3) : 'Skipped';
      if (Number.isFinite(ms)) {
        const bar = document.createElement('span');
        bar.className = 'latency-bar';
        bar.style.width = `${Math.min(100, 100 * ms / (timings.total_ms || 1))}%`;
        cell.prepend(bar);
      }
    }
    target.replaceChildren(meta, table);
  }

  function sortedRecs(recs) {
    const mode = byId('live-result-sort')?.value || 'backend';
    const copy = (recs || []).slice();
    if (mode === 'recent') {
      copy.sort((a, b) => new Date((b.article || b).date || 0) - new Date((a.article || a).date || 0));
    } else if (mode === 'score') {
      copy.sort((a, b) => Number(b.score || 0) - Number(a.score || 0));
    }
    return copy;
  }

  function renderResults(payload) {
    lastPayload = payload;
    const recs = sortedRecs(payload.recommendations || []);
    const fallback = payload.fallback;
    const timings = payload.timings;
    const list = byId('live-results');
    const additional = fallback?.items || [];
    const requested = State.get().topK;

    byId('live-result-count').textContent = `${recs.length} of ${requested}`;
    const dsSelect = byId('hybrid-lab-dataset-select');
    const summaryDs = byId('live-summary-dataset');
    const summaryMode = byId('live-summary-mode');
    if (summaryDs) summaryDs.textContent = dsSelect?.selectedOptions?.[0]?.textContent || dataset || '—';
    if (summaryMode) summaryMode.textContent = [payload.method || 'live_story_hybrid', payload.algorithm].filter(Boolean).join(' · ');

    list.replaceChildren();
    if (!recs.length && !additional.length) {
      list.innerHTML = '<div style="padding:18px;color:var(--ink-secondary);">No related stories passed the live eligibility rules for this article.</div>';
      return;
    }

    if (recs.length) {
      const resultsWrap = document.createElement('div');
      resultsWrap.className = 'live-results-list';
      recs.forEach((rec, idx) => {
        resultsWrap.appendChild(buildEditorialArticleRow(rec, {
          index: idx,
          sourceArticle: payload.source_article || article,
          mode: 'live',
          allItems: recs,
          timings,
          dataset,
        }));
      });
      list.appendChild(resultsWrap);
    } else {
      list.appendChild(element('p', 'No strong related stories passed the live eligibility rules.', 'feed-recs-empty'));
    }

    if (additional.length) {
      const fallbackBlock = document.createElement('section');
      fallbackBlock.className = 'live-fallback-block';
      fallbackBlock.append(element('h4', fallback.heading), element('p', fallback.note));
      const grid = document.createElement('div');
      grid.className = 'feed-fallback-grid';
      for (const story of additional) {
        const item = document.createElement('a');
        item.className = 'feed-fallback-item';
        if (isSafeHttpUrl(story.url)) {
          item.href = story.url;
          item.target = '_blank';
          item.rel = 'noopener';
        }
        item.innerHTML = `
          <span class="feed-fallback-sec">${escHtml((story.section || 'General').toUpperCase())}</span>
          <span class="feed-fallback-hl">${escHtml(story.title || 'Untitled story')}</span>
          <span class="feed-fallback-meta">${escHtml(formatEditorialDate(story.date))}${story.pageViews ? ` · ${Number(story.pageViews).toLocaleString()} views` : ''}</span>`;
        grid.appendChild(item);
      }
      fallbackBlock.appendChild(grid);
      list.appendChild(fallbackBlock);
    }
  }

  async function run() {
    if (!article || !dataset || byId('live-run').disabled) return;
    resetReport();
    const token = version;
    byId('live-run').disabled = true;
    byId('live-timing').textContent = 'Measuring live pipeline…';
    byId('live-results').innerHTML = '<div style="padding:18px;color:var(--ink-secondary);">Retrieving related articles from PostgreSQL…</div>';
    const start = performance.now();
    try {
      const data = await Api.recommend({
        dataset,
        articleId: article.id,
        method: 'hybrid',
        freshLiveRun: true,
        topK: State.get().topK,
        diversify: byId('live-mmr').checked,
        calibrate: byId('live-calibration').checked,
        useBoosts: byId('live-boosts').checked,
      });
      if (token !== version) return;
      if (data.source_article && !article.image && data.source_article.image) {
        article = data.source_article;
      }
      renderTiming(data.timings, performance.now() - start);
      renderResults(data);
    } catch (error) {
      if (token !== version) return;
      byId('live-timing').textContent = 'No timing report is available for this run.';
      byId('live-results').innerHTML = `<div style="padding:18px;color:var(--status-error);">Live run failed: ${escHtml(error.message)}</div>`;
    } finally {
      if (token === version) byId('live-run').disabled = false;
    }
  }

  function init() {
    picker = createArchivePicker(byId('live-picker'), selectArticle, () => {
      selectArticle(null);
      window.shuffleRandomizer?.();
    }, {yearOnly: true});

    byId('live-run').addEventListener('click', run);
    for (const input of document.querySelectorAll('.live-options input')) input.addEventListener('change', resetReport);

    const sortSel = byId('live-result-sort');
    if (sortSel) {
      sortSel.addEventListener('change', () => {
        if (lastPayload) renderResults(lastPayload);
      });
    }

    const count = byId('live-top-k');
    const value = byId('live-top-k-value');
    if (count && value) {
      count.value = String(State.get().topK);
      value.value = count.value;
      value.textContent = count.value;
      count.addEventListener('input', () => {
        const topK = Number.parseInt(count.value, 10);
        value.value = String(topK);
        value.textContent = String(topK);
        State.set({topK});
        resetReport();
        const cachedSlider = byId('top-k-slider');
        const cachedValue = byId('top-k-value');
        if (cachedSlider) cachedSlider.value = String(topK);
        if (cachedValue) cachedValue.textContent = String(topK);
      });
    }
  }

  function setDataset(id, force = false) {
    if (dataset === id && !force) return;
    dataset = id;
    selectArticle(null);
    picker.setDataset(id, force);
    window.syncNewsroomHeader?.();
  }

  return {init, selectArticle, setDataset, selectedYear: () => picker?.selectedYear()};
})();
