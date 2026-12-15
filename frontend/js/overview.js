/** Overview dataset totals, recent stories, activity and navigation shortcuts. */
const Overview = (() => {
  let overviewRequest = 0;
  let guideScrollY = null;
  async function refresh() {
    const request = ++overviewRequest;
    const view = document.getElementById('overview-view');
    view.setAttribute('aria-busy', 'true');
    document.getElementById('ov-active-dataset-name').textContent = 'Checking registered datasets…';
    try {
      const {activePrecompDataset, activeLiveDataset} = State.get();
      const activeDataset = activePrecompDataset || activeLiveDataset || '';
      const liveOnly = !activePrecompDataset && !!activeLiveDataset;
      const openRecent = document.getElementById('ov-goto-discover');
      openRecent.querySelector('span').textContent = liveOnly ? 'Open Live' : 'Open Recommend';
      openRecent.onclick = () => setAppRole(liveOnly ? 'live' : 'reader');
      const [registry, history, articleResponse] = await Promise.all([
        Api.listDatasets().catch(() => null),
        Api.monitoringRecords({ page: 1, perPage: 5 }).catch(() => null),
        activeDataset ? Api.articles({ dataset: activeDataset, sort: 'newest', perPage: 6 }).catch(() => null) : Promise.resolve({ articles: [] }),
      ]);
      if (request !== overviewRequest) return;
      const datasets = registry?.datasets || [];
      const cached = datasets.filter(d => d.pipeline_type === 'cached');
      const live = datasets.filter(d => d.pipeline_type === 'live');
      const unavailable = registry?.unavailable_stores || [];
      const countsComplete = registry && !unavailable.length && datasets.every(d => !d.error && Number.isFinite(d.article_count));
      view.dataset.registry = countsComplete ? 'complete' : registry ? 'partial' : 'unavailable';
      const totalArticles = datasets.reduce((sum, d) => sum + (Number(d.article_count) || 0), 0);

      const setEl = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
      setEl('ov-cached-count', registry && !unavailable.includes('cached') ? String(cached.length) : '—');
      setEl('ov-live-count', registry && !unavailable.includes('live') ? String(live.length) : '—');
      setEl('ov-total-articles', countsComplete ? totalArticles.toLocaleString() : '—');
      setEl('ov-active-dataset-name', !registry ? 'Dataset registry unavailable' : countsComplete ? 'Across registered datasets' : 'Some dataset counts unavailable');

      renderRecentArticles(articleResponse, activeDataset, liveOnly);
      renderActivity(history);
    } catch (error) {
      console.warn('Overview refresh failed', error);
    } finally {
      if (request === overviewRequest) {
        view.removeAttribute('aria-busy');
        // Startup can refresh again when the dataset registry arrives.
        // Keep the fragment in place only until the reader scrolls away.
        if (guideScrollY !== null) {
          const guide = document.getElementById('pipeline-walkthrough');
          if (window.scrollY === guideScrollY && guide.offsetWidth && location.hash === '#' + guide.id) {
            guide.scrollIntoView({ block: 'start' });
            guideScrollY = window.scrollY;
          } else {
            guideScrollY = null;
          }
        }
      }
    }
  }

  function renderRecentArticles(articleResponse, activeDataset, liveOnly) {
    const recentBox = document.getElementById('home-recent-articles-list');
    const articles = articleResponse?.articles || [];
    if (recentBox) {
      if (!articles.length) {
        const message = !articleResponse ? 'Recent articles are unavailable.' : activeDataset ? 'No articles in this dataset yet.' : 'Select a dataset to see recent articles.';
        recentBox.innerHTML = `<div class="home-recent-empty">${message}</div>`;
      } else {
        recentBox.replaceChildren();
        articles.forEach(art => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'home-recent-row';
          const title = document.createElement('span');
          title.className = 'home-recent-title';
          title.textContent = art.title || 'Untitled article';
          const meta = document.createElement('span');
          meta.className = 'home-recent-meta';
          meta.textContent = [art.section, formatEditorialDate(art.date)].filter(Boolean).join(' · ');
          btn.append(title, meta);
          btn.addEventListener('click', () => {
            window.openArticleRecommendations(activeDataset, liveOnly, art);
          });
          recentBox.append(btn);
        });
      }
    }
  }

  function renderActivity(history) {
    const tbody = document.getElementById('ov-recent-activity-body');
    const records = history?.records || [];
    if (tbody) {
      if (!records.length) {
        tbody.innerHTML = `<tr><td colspan="4" class="home-recent-empty">${history ? 'No recent processing jobs recorded.' : 'Processing history is unavailable.'}</td></tr>`;
      } else {
        tbody.innerHTML = records.map(r => {
          return `<tr>
            <td><strong style="font-family:var(--font-mono);font-size:0.78rem;">${escHtml(r.job_type || r.id)}</strong></td>
            <td>${escHtml(r.dataset_id || '—')}</td>
            <td><span class="status-badge" data-state="${escHtml(r.status || 'unknown')}">${escHtml(r.status || 'unknown')}</span></td>
            <td style="font-family:var(--font-mono);">${escHtml(r.articles_total != null ? String(r.articles_total) : '—')}</td>
          </tr>`;
        }).join('');
      }
    }
  }

  function bindNavigation(setAppRole) {
    const guide = document.getElementById('pipeline-walkthrough');
    if (location.hash === '#' + guide.id) guideScrollY = window.scrollY;
    PipelineGuide.mount(guide);

    // Home Search Bar & Task Launcher Shortcuts
    document.getElementById('home-search-form')?.addEventListener('submit', (e) => {
      e.preventDefault();
      const input = document.getElementById('home-search-input');
      const q = (input?.value || '').trim();
      const searchInput = document.getElementById('search-query-input');
      if (searchInput && q) searchInput.value = q;
      setAppRole('search');
      if (q) Tabs.performSearch(q);
    });

    document.getElementById('ov-btn-precomp')?.addEventListener('click', () => setAppRole('reader'));
    document.getElementById('ov-btn-live')?.addEventListener('click', () => setAppRole('live'));
    document.getElementById('ov-btn-data')?.addEventListener('click', () => setAppRole('editor'));
    document.getElementById('ov-goto-perf')?.addEventListener('click', () => setAppRole('monitor'));
  }

  return { refresh, bindNavigation };
})();
