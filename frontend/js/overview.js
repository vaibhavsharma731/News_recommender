/** Overview dataset totals, recent stories, activity and navigation shortcuts. */
const Overview = (() => {
  let overviewRequest = 0;
  async function refresh() {
    const request = ++overviewRequest;
    const view = document.getElementById('overview-view');
    view.setAttribute('aria-busy', 'true');
    document.getElementById('ov-active-dataset-name').textContent = 'Checking registered datasets…';
    try {
      const activeDataset = State.get().activePrecompDataset || State.get().activeLiveDataset || '';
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
      const datasetId = activeDataset || datasets[0]?.id || 'None';

      const setEl = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
      setEl('ov-cached-count', registry && !unavailable.includes('cached') ? String(cached.length) : '—');
      setEl('ov-live-count', registry && !unavailable.includes('live') ? String(live.length) : '—');
      setEl('ov-total-articles', countsComplete ? totalArticles.toLocaleString() : '—');
      setEl('ov-active-dataset-name', !registry ? 'Dataset registry unavailable' : countsComplete ? 'Across registered datasets' : 'Some dataset counts unavailable');

      const liveOnly = live.some(d => d.id === datasetId) && !cached.some(d => d.id === datasetId);
      renderRecentArticles(articleResponse, activeDataset, liveOnly);
      renderActivity(history);
    } catch (error) {
      console.warn('Overview refresh failed', error);
    } finally {
      if (request === overviewRequest) view.removeAttribute('aria-busy');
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
            window.setAppRole?.('reader');
            if (liveOnly) {
              Tabs.switchTab('hybrid-lab');
              HybridLab.selectArticle(art);
            } else {
              Tabs.selectArticle(art);
            }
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

    document.getElementById('ov-btn-precomp')?.addEventListener('click', () => {
      Tabs.switchTab('similar');
      setAppRole('reader');
    });
    document.getElementById('ov-btn-live')?.addEventListener('click', () => {
      setAppRole('reader');
      Tabs.switchTab('hybrid-lab');
    });
    document.getElementById('ov-btn-data')?.addEventListener('click', () => setAppRole('editor'));
    document.getElementById('ov-goto-discover')?.addEventListener('click', () => setAppRole('reader'));
    document.getElementById('ov-goto-perf')?.addEventListener('click', () => setAppRole('monitor'));
  }

  return { refresh, bindNavigation };
})();
