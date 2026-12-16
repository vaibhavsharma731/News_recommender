/** Shared, dataset-scoped discovery controls and paginated article picker. */
function createDiscoveryFilters(container, onChange = () => {}, options = {}) {
  const mode = options.sortMode || 'articles';
  const defaultSort = options.defaultSort || (mode === 'semantic' ? 'relevance' : 'newest');
  const sortOptions = mode === 'semantic'
    ? [['relevance', 'Query relevance'], ['newest', 'Newest relevant'], ['oldest', 'Oldest relevant']]
    : (options.allowConfidence === false
      ? [['newest', 'Newest first'], ['oldest', 'Oldest first']]
      : [['confidence', 'Recommendation confidence'], ['newest', 'Newest first'], ['oldest', 'Oldest first']]);

  container.classList.add('discovery-filters');
  container.innerHTML = `
    <label>Section<select class="select-input discovery-section"><option value="">All sections</option></select></label>
    <label>Subsection<select class="select-input discovery-subsection"><option value="">All subsections</option></select></label>
    <label>Publication year<select class="select-input discovery-year"><option value="">All years</option></select></label>
    <label>Order<select class="select-input discovery-sort"></select></label>
    ${options.anchorFilters ? `
    <label>From · IST<input type="date" class="select-input discovery-from"></label>
    <label>Through · IST<input type="date" class="select-input discovery-through"></label>
    <label>Search in<select class="select-input discovery-match">
      <option value="search">Headline + description</option>
      <option value="title">Headline only</option>
      <option value="articleId">Exact article ID</option>
    </select></label>` : ''}
    <button type="button" class="btn btn-secondary discovery-clear">Clear filters</button>
    <p class="discovery-validation" role="alert"></p>`;

  const section = container.querySelector('.discovery-section');
  const subsection = container.querySelector('.discovery-subsection');
  const year = container.querySelector('.discovery-year');
  const sort = container.querySelector('.discovery-sort');
  const from = container.querySelector('.discovery-from');
  const to = container.querySelector('.discovery-through');
  const match = container.querySelector('.discovery-match');
  const clear = container.querySelector('.discovery-clear');
  const validation = container.querySelector('.discovery-validation');
  sort.replaceChildren(...sortOptions.map(([value, label]) => new Option(label, value)));
  sort.value = defaultSort;

  let dataset = '';
  let facets = {sections: [], subsections: [], section_subsections: {}};
  let facetRequest = 0;

  const state = () => ({
    section: section.value,
    subsection: subsection.value,
    year: year.value,
    sort: sort.value,
    ...(match && {dateFrom:from.value, dateTo:to.value, match:match.value}),
  });

  function valid() {
    if (from && (!from.validity.valid || !to.validity.valid || (from.value && to.value && from.value > to.value))) {
      validation.textContent = 'Choose a valid date range with the end on or after the start.';
      container.classList.add('has-error');
      return false;
    }
    validation.textContent = '';
    container.classList.remove('has-error');
    return true;
  }

  function replaceOptions(select, label, values, selected = '') {
    select.replaceChildren(new Option(label, ''), ...values.map(value => new Option(value, value)));
    select.value = values.includes(selected) ? selected : '';
  }

  function updateSubsections(selected = subsection.value) {
    const values = section.value
      ? (facets.section_subsections?.[section.value] || [])
      : (facets.subsections || []);
    replaceOptions(subsection, 'All subsections', values, selected);
  }

  function emit() {
    if (valid()) onChange(state());
  }

  section.addEventListener('change', () => { updateSubsections(''); emit(); });
  subsection.addEventListener('change', emit);
  year.addEventListener('change', () => {
    if (from) from.value = to.value = '';
    emit();
  });
  for (const input of [from, to]) input?.addEventListener('change', () => {
    year.value = '';
    emit();
  });
  match?.addEventListener('change', emit);
  function resetAnchorFilters() {
    if (!match) return;
    from.value = to.value = '';
    match.value = 'search';
  }
  sort.addEventListener('change', emit);
  clear.addEventListener('click', () => {
    section.value = '';
    updateSubsections('');
    year.value = '';
    resetAnchorFilters();
    sort.value = defaultSort;
    emit();
  });

  async function setDataset(id, {preserve = false, notify = true} = {}) {
    dataset = id || '';
    const token = ++facetRequest;
    validation.textContent = '';
    container.classList.remove('has-error');
    const previous = preserve ? state() : {section: '', subsection: '', year: '', sort: defaultSort};
    for (const control of [section, subsection, year]) control.disabled = true;
    if (!preserve) {
      resetAnchorFilters();
      year.value = '';
      sort.value = defaultSort;
    }
    replaceOptions(year, 'All years', []);
    replaceOptions(section, dataset ? 'Loading sections…' : 'All sections', []);
    replaceOptions(subsection, 'All subsections', []);
    facets = {sections: [], subsections: [], section_subsections: {}};
    if (!dataset) {
      if (notify) emit();
      return;
    }
    try {
      const [data, archive] = await Promise.all([
        Api.sections('', dataset), Api.articleYears('', dataset),
      ]);
      if (token !== facetRequest || dataset !== id) return;
      if (archive.error) throw new Error(archive.error);
      replaceOptions(year, 'All years', archive.years.map(String), previous.year);
      year.disabled = false;
      facets = data;
      replaceOptions(section, 'All sections', data.sections || [], previous.section);
      updateSubsections(previous.subsection);
    } catch (error) {
      if (token === facetRequest) {
        validation.textContent = `Could not load filters. ${error.message}`;
        container.classList.add('has-error');
      }
    } finally {
      if (token === facetRequest) {
        section.disabled = subsection.disabled = year.disabled = false;
        if (notify) emit();
      }
    }
  }

  function set(values = {}, notify = true) {
    if (Object.hasOwn(values, 'section')) {
      section.value = [...section.options].some(option => option.value === values.section) ? values.section : '';
      updateSubsections(values.subsection ?? subsection.value);
    } else if (Object.hasOwn(values, 'subsection')) {
      subsection.value = values.subsection;
    }
    if (Object.hasOwn(values, 'year')) {
      year.value = [...year.options].some(option => option.value === String(values.year || '')) ? String(values.year || '') : '';
    }
    if (Object.hasOwn(values, 'sort')) sort.value = values.sort || defaultSort;
    if (notify) emit();
  }

  return {setDataset, set, get: state, isValid: valid, clear: () => clear.click()};
}

/** One paginated archive picker per reader pipeline. */
function createArchivePicker(container, onSelect, onFilterChange = () => {}, options = {}) {
  container.innerHTML = `
    <label class="archive-title-search">${options.anchorFilters ? 'Find an anchor article' : 'Search title or description'}
      <input type="search" class="select-input archive-search" placeholder="Find an article" autocomplete="off">
    </label>
    <div class="archive-discovery"></div>
    <p class="archive-count" role="status"></p>
    <div class="archive-list" aria-label="Articles"></div>
    <div class="archive-pager">
      <button type="button" class="btn btn-secondary" data-page="-1">Previous</button>
      <button type="button" class="btn btn-secondary" data-page="1">Next</button>
    </div>`;
  const filters = container.querySelector('.archive-discovery');
  if (options.collapsibleFilters) {
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = 'Filters';
    details.className = 'vc-filter-panel';
    filters.replaceWith(details);
    details.append(summary, filters);
  }
  const search = container.querySelector('.archive-search');
  const count = container.querySelector('.archive-count');
  const list = container.querySelector('.archive-list');
  const [prev, next] = container.querySelectorAll('[data-page]');
  const pageSize = 30;
  let dataset, page = 1, request = 0, timer, selectedId;

  function clearList(message) {
    ++request;
    clearTimeout(timer);
    prev.disabled = next.disabled = true;
    list.replaceChildren();
    count.textContent = message;
  }

  function highlight(id) {
    selectedId = id;
    for (const row of list.children) row.setAttribute('aria-pressed', String(row.dataset.id === String(id)));
  }

  async function load() {
    if (!controls.isValid()) return clearList('Check the publication dates above.');
    clearList('Loading articles…');
    const token = request;
    try {
      const {match = 'search', ...criteria} = controls.get();
      const data = await Api.articles({
        dataset, page, perPage: pageSize, [match]: search.value.trim(), ...criteria,
      });
      if (token !== request) return;
      if (data.error) throw new Error(data.error);
      const offset = (page - 1) * pageSize;
      count.textContent = data.total
        ? `${offset + 1}–${offset + data.articles.length} of ${data.total.toLocaleString()} articles`
        : 'No articles match these filters.';
      for (const article of data.articles) {
        const row = document.createElement('button');
        row.type = 'button';
        const imgUrl = (typeof isSafeHttpUrl === 'function' && isSafeHttpUrl(article.image_url || article.image))
          ? (article.image_url || article.image)
          : '';
        row.className = `archive-article${imgUrl ? ' has-thumb' : ''}`;
        row.dataset.id = article.id;

        if (imgUrl) {
          const thumbWrap = document.createElement('div');
          thumbWrap.className = 'archive-article-thumb';
          const img = document.createElement('img');
          img.src = imgUrl;
          img.alt = '';
          img.loading = 'lazy';
          img.onerror = () => { thumbWrap.remove(); row.classList.remove('has-thumb'); };
          thumbWrap.appendChild(img);
          row.appendChild(thumbWrap);
        }

        const copy = document.createElement('div');
        copy.className = 'archive-article-copy';
        const title = document.createElement('strong');
        title.textContent = article.title || 'Untitled article';
        const meta = document.createElement('small');
        const dateStr = (typeof formatEditorialDate === 'function' && article.date)
          ? formatEditorialDate(article.date)
          : article.date;
        meta.textContent = [dateStr, article.section, article.subsection].filter(Boolean).join(' · ');
        copy.append(title, meta);
        row.appendChild(copy);

        row.addEventListener('click', () => { highlight(article.id); onSelect(article); });
        list.append(row);
      }
      list.scrollTop = 0;
      highlight(selectedId);
      prev.disabled = page === 1;
      next.disabled = offset + data.articles.length >= data.total;
    } catch (error) {
      if (token === request) count.textContent = `Could not load articles. ${error.message}`;
    }
  }

  const controls = createDiscoveryFilters(filters, () => {
    page = 1;
    selectedId = null;
    onFilterChange();
    if (dataset) load();
  }, {defaultSort: 'newest', yearOnly: options.yearOnly, allowConfidence: options.allowConfidence === true,
      anchorFilters: options.anchorFilters});
  if (options.anchorFilters) {
    filters.addEventListener('change', () => {
      if (!controls.isValid()) {
        onFilterChange();
        clearList('Check the publication dates above.');
      }
    });
  }

  async function setDataset(id, force = false) {
    if (dataset === id && !force) return;
    dataset = id || '';
    selectedId = null;
    page = 1;
    search.value = '';
    search.disabled = !dataset;
    clearList(dataset ? 'Loading discovery filters…' : 'Select a database to browse articles.');
    // Loading the initial filters must preserve an article opened from a shortcut.
    const token = request;
    await controls.setDataset(dataset, {notify: false});
    if (token === request && dataset) load();
  }

  search.addEventListener('input', () => {
    page = 1;
    selectedId = null;
    onFilterChange();
    clearList('Loading articles…');
    timer = setTimeout(load, 180);
  });
  prev.addEventListener('click', () => { page--; load(); });
  next.addEventListener('click', () => { page++; load(); });
  return {
    setDataset,
    highlight,
    filters: () => controls.get(),
    selectedYear: () => Number(controls.get().year) || null,
  };
}
