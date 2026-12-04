/** Explicit, uncached article-to-article evaluation for a registered live dataset. */
const HybridLab = (() => {
  const byId = id => document.getElementById(id);
  const stages = {
    source_lookup: 'Database connection and source lookup',
    source_preparation: 'Source preparation',
    retrieval_setup: 'Retrieval setup',
    dense: 'Dense vector retrieval (adaptive exact KNN / HNSW)',
    lexical: 'Story term retrieval (GIN)',
    identifiers: 'Story identifier retrieval',
    editorial_links: 'Editorial link lookup',
    candidate_merge_and_load: 'Candidate merge and article loading',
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

  function element(tag, value, className) {
    const el = document.createElement(tag);
    el.textContent = value;
    if (className) el.className = className;
    return el;
  }

  function resetReport() {
    ++version;
    byId('live-run').disabled = !article || !dataset;
    byId('live-duration').textContent = '';
    byId('live-result-count').textContent = '';
    byId('live-timing').textContent = 'Run a source article to measure each stage.';
    byId('live-results').textContent = 'Results appear after a live run.';
  }

  function selectArticle(value, runNow = true) {
    article = value;
    picker.highlight(article?.id);
    byId('live-source-title').textContent = article?.title || 'Choose an article';
    byId('live-source-meta').textContent = article ? [article.section, article.date].filter(Boolean).join(' · ') : '';
    byId('live-source-description').textContent = article?.snippet || article?.description || '';
    resetReport();
    if (article && runNow) queueMicrotask(run);
  }

  function renderTiming(timings, elapsed) {
    const target = byId('live-timing');
    byId('live-duration').textContent = `${timings.total_ms.toFixed(2)} ms pipeline`;
    const meta = element('p', `${elapsed.toFixed(1)} ms browser round trip · ${timings.candidate_count} candidates · ${timings.eligible_count} eligible`, 'time-meta');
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

  function storyTitle(story) {
    const title = element('h4', story.title);
    if (/^https?:\/\//i.test(story.url || '')) {
      const link = element('a', story.title);
      link.href = story.url;
      link.target = '_blank';
      link.rel = 'noopener';
      title.replaceChildren(link);
    }
    return title;
  }

  function renderResults(recs, fallback) {
    const list = byId('live-results');
    const additional = fallback?.items || [];
    const requested = State.get().topK;
    byId('live-result-count').textContent = `${recs.length} of ${requested}`;
    list.replaceChildren();
    if (!recs.length && !additional.length) {
      list.textContent = 'No recommendations found for this story across all years in the selected database.';
      return;
    }

    const tray = document.createElement('section');
    tray.className = 'recommendation-tray recommendation-tray-live';
    const header = document.createElement('header');
    header.className = 'tray-header';
    header.append(
      element('span', 'In focus · live', 'tray-kicker'),
      element('h3', article?.title || 'Selected story', 'tray-source-title'),
    );
    const grid = document.createElement('div');
    grid.className = 'tray-grid';
    const sourceCopy = document.createElement('div');
    sourceCopy.className = 'tray-source-copy';
    sourceCopy.append(
      element('span', [article?.date, article?.section].filter(Boolean).join(' · ') || 'Recent', 'tray-source-meta'),
      element('p', article?.snippet || article?.description || ''),
    );
    if (/^https?:\/\//i.test(article?.url || '')) {
      const sourceLink = element('a', 'Read source story');
      sourceLink.className = 'feed-read-link';
      sourceLink.href = article.url;
      sourceLink.target = '_blank';
      sourceLink.rel = 'noopener';
      sourceCopy.append(sourceLink);
    }
    const media = document.createElement('div');
    media.className = 'tray-source-media';
    media.append(element('span', 'NEWS', 'tray-media-fallback'));
    if (article?.image) {
      const image = document.createElement('img');
      image.src = article.image;
      image.alt = '';
      image.loading = 'lazy';
      image.addEventListener('error', () => image.remove());
      media.append(image);
    }
    const related = document.createElement('div');
    related.className = 'tray-recommendations';
    related.setAttribute('aria-label', 'Live recommended stories');
    for (const rec of recs) {
      const story = rec.article;
      const item = document.createElement('article');
      item.className = 'tray-row live-tray-row';
      item.append(element('span', String(rec.rank), 'tray-rank'));
      const content = document.createElement('div');
      content.className = 'tray-row-copy';
      const title = storyTitle(story);
      const score = rec.confidence_band === 'RAW' ? `Raw score ${rec.score.toFixed(3)}` : `${Math.round(rec.score * 100)}% calibrated confidence`;
      const date = story.date ? new Date(story.date).toLocaleDateString(undefined, {timeZone:'Asia/Kolkata'}) : '';
      const label = rec.evidence.qualification === 'broader_topic' ? 'Broader topic' : '';
      content.append(title, element('small', [label, story.section, date, score].filter(Boolean).join(' · ')));
      const evidence = document.createElement('details');
      evidence.append(element('summary', 'Ranking evidence'), element('p', rec.evidence.summary),
        element('p', `Retrieval signals · ${rec.evidence.retrieval_branches.map(s => s.replaceAll('_', ' ')).join(', ')}`),
        element('p', `Relevance rank ${rec.rank_raw} · Final rank ${rec.rank}`));
      for (const [key, value] of Object.entries(rec.evidence.score_breakdown)) {
        if (key === 'freshness') continue; // Alias of recency_multiplier in the API.
        evidence.append(element('p', `${key.replaceAll('_', ' ')} · ${value}`));
      }
      if (rec.evidence.freshness_reference_date) {
        const reference = new Date(rec.evidence.freshness_reference_date).toLocaleDateString(undefined, {timeZone:'Asia/Kolkata'});
        evidence.append(element('p', `Recency is measured from the newest eligible article (${reference}).`));
      }
      content.append(evidence);
      item.append(content);
      related.append(item);
    }
    if (!recs.length) related.append(element('p', 'No strong related stories passed the live eligibility rules.', 'feed-recs-empty'));
    grid.append(sourceCopy, media, related);
    tray.append(header, grid, element('footer', `${recs.length} eligible related stories · PostgreSQL live retrieval`, 'tray-footer'));
    list.append(tray);
    if (additional.length) {
      const fallbackBlock = document.createElement('section');
      fallbackBlock.className = 'live-fallback-block';
      fallbackBlock.append(element('h4', fallback.heading), element('p', fallback.note));
      for (const story of additional) {
        const item = document.createElement('article');
        item.className = 'live-result';
        item.append(storyTitle(story), element('p', story.date));
        fallbackBlock.append(item);
      }
      list.append(fallbackBlock);
    }
  }

  async function run() {
    if (!article || !dataset || byId('live-run').disabled) return;
    resetReport();
    const token = version;
    byId('live-run').disabled = true;
    byId('live-timing').textContent = 'Measuring live pipeline…';
    byId('live-results').textContent = 'Retrieving related articles…';
    const start = performance.now();
    try {
      const data = await Api.recommend({dataset, articleId: article.id, method: 'hybrid', freshLiveRun: true,
        topK: State.get().topK, diversify: byId('live-mmr').checked,
        calibrate: byId('live-calibration').checked, useBoosts: byId('live-boosts').checked});
      if (token !== version) return;
      renderTiming(data.timings, performance.now() - start);
      renderResults(data.recommendations, data.fallback);
    } catch (error) {
      if (token !== version) return;
      byId('live-timing').textContent = 'No timing report is available for this run.';
      byId('live-results').textContent = `Live run failed. ${error.message}`;
    } finally {
      if (token === version) byId('live-run').disabled = false;
    }
  }

  function init() {
    picker = createArchivePicker(byId('live-picker'), selectArticle, () => {
      selectArticle(null, false);
      window.shuffleRandomizer?.();
    }, {allYearsByDefault: true});
    byId('live-run').addEventListener('click', run);
    for (const input of document.querySelectorAll('.live-options input')) input.addEventListener('change', resetReport);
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
    selectArticle(null, false);
    picker.setDataset(id, force);
  }
  return {init, selectArticle, setDataset, selectedYear: () => picker?.selectedYear()};
})();
