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
    ${options.yearOnly ? '<label>Publication year<select class="select-input discovery-year"><option value="">All years</option></select></label>' : `
    <label>Published from<input type="date" class="select-input discovery-from"></label>
    <label>Published to<input type="date" class="select-input discovery-to"></label>`}
    <label>Order<select class="select-input discovery-sort"></select></label>
    <button type="button" class="btn btn-secondary discovery-clear">Clear filters</button>
    <p class="discovery-validation" role="alert"></p>`;

  const section = container.querySelector('.discovery-section');
  const subsection = container.querySelector('.discovery-subsection');
  const from = container.querySelector('.discovery-from');
  const to = container.querySelector('.discovery-to');
  const year = container.querySelector('.discovery-year');
  const sort = container.querySelector('.discovery-sort');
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
    year: year?.value,
    dateFrom: from?.value,
    dateTo: to?.value,
    sort: sort.value,
  });

  function valid() {
    const invalid = Boolean(from?.value && to.value && from.value > to.value);
    validation.textContent = invalid ? 'The start date must be on or before the end date.' : '';
    container.classList.toggle('has-error', invalid);
    return !invalid;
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
    if (year || valid()) onChange(state());
  }

  section.addEventListener('change', () => { updateSubsections(''); emit(); });
  subsection.addEventListener('change', emit);
  year?.addEventListener('change', emit);
  from?.addEventListener('change', emit);
  to?.addEventListener('change', emit);
  sort.addEventListener('change', emit);
  clear.addEventListener('click', () => {
    section.value = '';
    updateSubsections('');
    if (from) from.value = to.value = '';
    if (year) year.value = '';
    sort.value = defaultSort;
    emit();
  });

  async function setDataset(id, {preserve = false, notify = true} = {}) {
    dataset = id || '';
    const token = ++facetRequest;
    validation.textContent = '';
    container.classList.remove('has-error');
    const previous = preserve ? state() : {section: '', subsection: '', dateFrom: '', dateTo: '', sort: defaultSort};
    for (const control of [section, subsection]) control.disabled = true;
    if (!preserve) {
      if (from) from.value = to.value = '';
      if (year) year.value = '';
      sort.value = defaultSort;
    }
    if (year) {
      replaceOptions(year, 'All years', []);
      year.disabled = true;
    }
    replaceOptions(section, dataset ? 'Loading sections…' : 'All sections', []);
    replaceOptions(subsection, 'All subsections', []);
    facets = {sections: [], subsections: [], section_subsections: {}};
    if (!dataset) {
      if (notify) emit();
      return;
    }
    try {
      const [data, archive] = await Promise.all([
        Api.sections('', dataset), year ? Api.articleYears('', dataset) : null,
      ]);
      if (token !== facetRequest || dataset !== id) return;
      if (year) {
        if (archive.error) throw new Error(archive.error);
        replaceOptions(year, 'All years', archive.years.map(String), previous.year);
        year.disabled = false;
      }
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
        section.disabled = subsection.disabled = false;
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
    if (from && Object.hasOwn(values, 'dateFrom')) from.value = values.dateFrom || '';
    if (from && Object.hasOwn(values, 'dateTo')) to.value = values.dateTo || '';
    if (Object.hasOwn(values, 'sort')) sort.value = values.sort || defaultSort;
    if (notify) emit();
  }

  return {setDataset, set, get: state, isValid: valid, clear: () => clear.click()};
}

/** One paginated archive picker per reader pipeline. */
function createArchivePicker(container, onSelect, onFilterChange = () => {}, options = {}) {
  container.innerHTML = `
    <label class="archive-title-search">Search title or description
      <input type="search" class="select-input archive-search" placeholder="Find an article" autocomplete="off">
    </label>
    <div class="archive-discovery"></div>
    <p class="archive-count" role="status"></p>
    <div class="archive-list" aria-label="Articles"></div>
    <div class="archive-pager">
      <button type="button" class="btn btn-secondary" data-page="-1">Previous</button>
      <button type="button" class="btn btn-secondary" data-page="1">Next</button>
    </div>`;
  const search = container.querySelector('.archive-search');
  const count = container.querySelector('.archive-count');
  const list = container.querySelector('.archive-list');
  const [prev, next] = container.querySelectorAll('[data-page]');
  const pageSize = 30;
  let dataset = '', page = 1, request = 0, timer, selectedId;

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
    clearList('Loading articles…');
    const token = request;
    try {
      const data = await Api.articles({
        dataset, page, perPage: pageSize, search: search.value.trim(), ...controls.get(),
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

  const controls = createDiscoveryFilters(container.querySelector('.archive-discovery'), () => {
    page = 1;
    selectedId = null;
    onFilterChange();
    if (dataset) load();
  }, {defaultSort: 'newest', yearOnly: options.yearOnly, allowConfidence: options.allowConfidence === true});

  async function setDataset(id, force = false) {
    if (dataset === id && !force) return;
    dataset = id || '';
    selectedId = null;
    page = 1;
    search.value = '';
    search.disabled = !dataset;
    clearList(dataset ? 'Loading discovery filters…' : 'Select a database to browse articles.');
    await controls.setDataset(dataset);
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
