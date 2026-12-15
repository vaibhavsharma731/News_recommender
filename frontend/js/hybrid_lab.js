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
    scoring_and_freshness: 'Base relevance scoring',
    metadata_boosts: 'Editorial, popularity and freshness boosts',
    entity_ranking: 'Stored GLiNER matches',
    ranking: 'Relevance ordering',
    mmr: 'MMR diversification',
    calibration: 'Confidence estimate for display',
    section_reading: 'Additional section recommendations',
    evidence_and_response: 'Evidence and response assembly',
  };

  let picker, dataset, article, version = 0;
  let lastPayload = null;
  const requestedCount = () => byId('live-top-k').valueAsNumber;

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
    byId('live-result-count').textContent = '';
    byId('live-result-sort').closest('.live-results-toolbar').hidden = true;
    const dsSelect = byId('hybrid-lab-dataset-select');
    const dsLabel = dsSelect?.selectedOptions?.[0]?.textContent || dataset || '—';
    const summaryDs = byId('live-summary-dataset');
    if (summaryDs) summaryDs.textContent = dsLabel;
    byId('live-timing').textContent = 'Run a source article to inspect stage timings.';
    byId('live-results').textContent = article
      ? 'Select “Find related articles” to rank matches for this story.'
      : 'Ranked matches and query time will appear here.';
    byId('live-feature-summary')?.classList.add('hidden');
  }

  function selectArticle(value) {
    article = value;
    picker.highlight(article?.id);

    const card = byId('live-source-card');
    const media = byId('live-source-media');
    const link = byId('live-source-link');

    if (card) card.classList.toggle('no-article', !article);
    byId('live-source-title').textContent = article?.title || (dataset ? 'Choose an article' : 'Select a Live dataset');
    byId('live-change').disabled = !dataset;
    byId('live-change').textContent = article ? 'Change article ↑' : 'Choose article ↑';

    const metaParts = article
      ? [titleCase(article.section || ''), titleCase(article.subsection || ''), formatEditorialDate(article.date)].filter(Boolean)
      : [];
    byId('live-source-meta').textContent = metaParts.join(' · ');
    byId('live-source-description').textContent = article
      ? article.description || article.snippet || ''
      : dataset ? 'Search or browse the article list to find a story to match.'
        : 'Choose a dataset above. You can create a Live dataset in System settings.';

    if (media) {
      media.replaceChildren();
      media.classList.toggle('hidden', !article?.image);
      if (article?.image) {
        const img = document.createElement('img');
        img.alt = article.title || '';
        img.loading = 'lazy';
        img.addEventListener('error', () => {
          if (media.contains(img)) media.classList.add('hidden');
        });
        media.appendChild(img);
        img.src = article.image;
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
    const extras = [timings.cache_hit ? 'cache hit' : 'fresh'];
    if (Number.isFinite(timings.entity_ms) && timings.entity_ms > 0) extras.push(`entity ${timings.entity_ms.toFixed(2)} ms`);
    const meta = element('p', `${elapsed.toFixed(1)} ms round trip · ${timings.candidate_count ?? 0} candidates · ${timings.eligible_count ?? 0} eligible · ${extras.join(' · ')}`, 'time-meta');
    const table = document.createElement('table');
    table.className = 'latency-table';
    table.innerHTML = '<thead><tr><th scope="col">Pipeline stage</th><th scope="col">Duration (ms)</th></tr></thead>';
    const rows = table.createTBody();
    for (const [key, label] of Object.entries(stages)) {
      const ms = timings.stages_ms?.[key];
      if (!Number.isFinite(ms)) continue;
      const row = rows.insertRow();
      row.insertCell().textContent = label;
      const cell = row.insertCell();
      cell.textContent = ms.toFixed(3);
      const bar = document.createElement('span');
      bar.className = 'latency-bar';
      bar.style.width = `${Math.min(100, 100 * ms / (timings.total_ms || 1))}%`;
      cell.prepend(bar);
    }
    target.replaceChildren(meta, table);
  }

  function chip(label, value, kind) {
    const el = document.createElement('span');
    el.className = `live-feature-chip${kind ? ' ' + kind : ''}`;
    el.textContent = `${label}: ${value}`;
    return el;
  }

  function renderFeatureSummary(payload) {
    const host = byId('live-feature-summary');
    if (!host) return;
    const requested = payload.requested_settings || {};
    const effective = payload.effective_settings || {};
    const entityDiag = payload.entity_diagnostics || {};
    host.replaceChildren();
    host.classList.remove('hidden');
    host.appendChild(chip('Retrieval', requested.retrieval_mode || payload.candidate_strategy || 'hybrid'));
    const retrieval = payload.retrieval_diagnostics || {};
    const method = { ts_rank_cd: 'PostgreSQL · ts_rank_cd', none: 'off' }[retrieval.lexical_method];
    if (method) host.appendChild(chip('Keyword scoring', method));
    const inherited = entityDiag.requested == null ? 'default' : `default (${entityDiag.requested ? 'on' : 'off'})`;
    host.appendChild(chip('Entity requested', requested.use_entity_ranking == null ? inherited : (requested.use_entity_ranking ? 'on' : 'off')));
    host.appendChild(chip('Entity effective', effective.entity_status || (effective.use_entity_ranking ? 'active' : 'off'),
      effective.use_entity_ranking ? 'ok' : 'off'));
    if (entityDiag.candidate_coverage != null) {
      host.appendChild(chip('Entity coverage', `${Math.round(entityDiag.candidate_coverage * 100)}%`));
    }
    if (Number.isFinite(entityDiag.adjustments) && entityDiag.adjustments > 0) {
      host.appendChild(chip('Entity adjustments', String(entityDiag.adjustments)));
    }
    if (entityDiag.reason) host.appendChild(element('p', entityDiag.reason, 'live-feature-note'));
  }

  function featureControls() {
    const entityMode = byId('live-entity-ranking')?.value;
    const entityStrength = Number.parseInt(byId('live-entity-strength')?.value || '100', 10) / 100;
    return {
      retrievalMode: byId('live-retrieval-mode')?.value || 'hybrid',
      useEntityRanking: entityMode === 'on' ? true : entityMode === 'off' ? false : null,
      entityStrength,
    };
  }

  async function refreshFeatureStatus() {
    const selectedDataset = dataset;
    const defaultOption = byId('live-entity-ranking')?.querySelector('option[value="default"]');
    if (defaultOption) defaultOption.textContent = 'Pipeline default';
    const entStatus = byId('live-entity-status');
    const backfillStatus = byId('live-entity-backfill-status');
    const btn = byId('live-entity-backfill');
    if (entStatus) entStatus.textContent = dataset ? 'Checking entity coverage…' : 'Select a Live dataset.';
    if (backfillStatus) backfillStatus.textContent = '';
    if (btn) btn.disabled = true;
    if (!dataset) return;
    try {
      const data = await Api.liveFeatures(selectedDataset);
      if (dataset !== selectedDataset) return;
      const ent = data.entity || {};
      const stats = data.entity_stats || {};
      if (defaultOption && typeof ent.ranking_enabled === 'boolean') {
        defaultOption.textContent = `Pipeline default (${ent.ranking_enabled ? 'on' : 'off'})`;
      }
      if (entStatus) {
        const mode = ent.client?.mode || (ent.extraction_enabled ? 'ready' : 'disabled');
        const parts = [
          ent.extraction_enabled ? `Extraction on (${mode})` : 'Extraction off',
          ent.ranking_enabled ? 'ranking on by default' : 'ranking off by default',
        ];
        if (Number.isFinite(ent.max_boost)) parts.push(`up to +${Math.round(ent.max_boost * 100)}% at full strength`);
        if (stats.current_with_entities != null) parts.push(`${stats.current_with_entities}/${stats.total} with current entities`);
        entStatus.textContent = parts.join(' · ');
      }
      if (btn) btn.disabled = !ent.extraction_enabled || !dataset;
      if (backfillStatus && stats.total != null) {
        const complete = stats.current_complete == null ? '' : `Processed ${stats.current_complete}/${stats.total} · `;
        backfillStatus.textContent = `${complete}failed ${stats.failed || 0} · no entities ${stats.no_entities || 0}`;
      }
    } catch (error) {
      if (dataset !== selectedDataset) return;
      if (entStatus) entStatus.textContent = 'Coverage unavailable. Pipeline default still follows the server.';
    }
  }

  async function startBackfill() {
    if (!dataset) return;
    const btn = byId('live-entity-backfill');
    const status = byId('live-entity-backfill-status');
    if (btn) btn.disabled = true;
    if (status) status.textContent = 'Starting entity backfill…';
    try {
      const res = await Api.startEntityBackfill({ dataset, batchSize: 64 });
      if (status) status.textContent = `Backfill ${res.job_id} started for ${res.candidates ?? 0} candidates (resumable).`;
      for (let attempt = 0; attempt < 1800; attempt += 1) {
        const job = await Api.jobStatus(res.job_id, dataset);
        if (status && job.message) status.textContent = job.message.replace(/^STAGE:[^|]+\|/, '');
        if (!['pending', 'processing'].includes(job.status)) break;
        await new Promise((resolve) => setTimeout(resolve, 1500));
      }
      await refreshFeatureStatus();
    } catch (error) {
      if (status) status.textContent = `Backfill unavailable: ${error.message}`;
    } finally {
      if (btn) btn.disabled = false;
    }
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
    const requested = requestedCount();
    byId('live-result-sort').closest('.live-results-toolbar').hidden = recs.length < 2;

    renderFeatureSummary(payload);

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
    const features = featureControls();
    try {
      const data = await Api.recommend({
        dataset,
        articleId: article.id,
        method: 'hybrid',
        freshLiveRun: true,
        topK: requestedCount(),
        diversify: byId('live-mmr').checked,
        calibrate: byId('live-calibration').checked,
        useBoosts: byId('live-boosts').checked,
        ...features,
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
    const browser = byId('live-picker');
    picker = createArchivePicker(browser, value => {
      selectArticle(value);
      if (window.matchMedia('(max-width: 780px)').matches) {
        byId('live-source-box').scrollIntoView({block: 'start'});
        byId('live-run').focus({preventScroll: true});
      }
    }, () => selectArticle(null), {collapsibleFilters: true});
    byId('live-change').addEventListener('click', () => browser.querySelector('.archive-search').focus());

    byId('live-run').addEventListener('click', run);
    for (const input of byId('live-view').querySelectorAll('.live-options input, .live-options select')) {
      input.addEventListener('change', resetReport);
    }

    const sortSel = byId('live-result-sort');
    if (sortSel) {
      sortSel.addEventListener('change', () => {
        if (lastPayload) renderResults(lastPayload);
      });
    }

    const count = byId('live-top-k');
    const value = byId('live-top-k-value');
    count.addEventListener('input', () => {
      value.value = count.value;
      resetReport();
    });

    const entityStrength = byId('live-entity-strength');
    const entityStrengthValue = byId('live-entity-strength-value');
    if (entityStrength && entityStrengthValue) {
      const sync = () => { entityStrengthValue.textContent = `${entityStrength.value}%`; };
      sync();
      entityStrength.addEventListener('input', sync);
    }
    byId('live-entity-backfill')?.addEventListener('click', startBackfill);
    refreshFeatureStatus();
  }

  function setDataset(id, force = false) {
    if (dataset === id && !force) return;
    dataset = id;
    selectArticle(null);
    picker.setDataset(id, force);
    window.syncNewsroomHeader?.();
    refreshFeatureStatus();
  }

  return {init, selectArticle, setDataset};
})();
