/**
 * hero.js — Compact featured/recent stories strip for the Overview dashboard.
 */
const Hero = (() => {
  let slides   = [];
  let current  = 0;
  let timer    = null;
  let navBound = false;

  const carousel = () => document.getElementById('hero-carousel');
  const dotsEl   = () => document.getElementById('hero-dots');

  function buildSlide(article) {
    const div = document.createElement('div');
    div.className = 'hero-slide';
    const imgHTML = article.image
      ? `<img src="${escHtml(article.image)}" alt="${escHtml(article.title || '')}" loading="eager" onerror="this.remove()" />`
      : `<div class="editorial-media-empty" style="aspect-ratio:16/10;border:1px solid var(--border-color);">No image available</div>`;
    const dateStr = formatEditorialDate(article.date);
    const linkHtml = isSafeHttpUrl(article.url)
      ? `<a href="${escHtml(article.url)}" target="_blank" rel="noopener" class="hero-read-btn" data-id="${escHtml(article.id)}">Open Story →</a>`
      : '';

    div.innerHTML = `
      ${imgHTML}
      <div class="hero-slide-content">
        <div class="hero-eyebrow">${escHtml(titleCase(article.section || 'Featured'))}</div>
        <h3 class="hero-title">${escHtml(article.title || 'Untitled story')}</h3>
        <p class="hero-snippet">${escHtml((article.snippet || article.description || '').slice(0, 150))}</p>
        <div class="hero-meta">
          ${dateStr ? `<div class="hero-meta-item">${escHtml(dateStr)}</div>` : ''}
        </div>
        <div class="hero-actions">${linkHtml}</div>
      </div>`;
    return div;
  }

  function buildDot(index) {
    const dot = document.createElement('div');
    dot.className = 'hero-dot' + (index === 0 ? ' active' : '');
    dot.addEventListener('click', () => goTo(index));
    return dot;
  }

  function goTo(index) {
    const c = carousel(); const d = dotsEl();
    if (!c || !d || !slides.length) return;
    c.querySelectorAll('.hero-slide').forEach((s, i) => s.classList.toggle('active', i === index));
    d.querySelectorAll('.hero-dot').forEach((dot, i) => dot.classList.toggle('active', i === index));
    current = index;
  }

  function next() { if (slides.length) goTo((current + 1) % slides.length); }
  function prev() { if (slides.length) goTo((current - 1 + slides.length) % slides.length); }

  function startAutoPlay() {
    clearInterval(timer);
    if (slides.length > 1) timer = setInterval(next, 6500);
  }

  async function init() {
    const dataset = State.get().activePrecompDataset || State.get().activeLiveDataset || 'default';
    const c = carousel(); const d = dotsEl();
    if (!c || !d) return;
    try {
      const data = await Api.trending(6, '', dataset);
      slides = data.articles || [];
      if (!slides.length) {
        c.innerHTML = '<div style="padding:28px;text-align:center;color:var(--ink-muted);font-size:0.86rem;">No stories indexed in this dataset yet.</div>';
        d.replaceChildren();
        clearInterval(timer);
        return;
      }

      c.innerHTML = '';
      d.innerHTML = '';
      slides.forEach((art, i) => {
        const slide = buildSlide(art);
        if (i === 0) slide.classList.add('active');
        c.appendChild(slide);
        d.appendChild(buildDot(i));
      });

      if (!navBound) {
        const prevBtn = document.getElementById('hero-prev');
        const nextBtn = document.getElementById('hero-next');
        if (prevBtn) prevBtn.addEventListener('click', () => { prev(); startAutoPlay(); });
        if (nextBtn) nextBtn.addEventListener('click', () => { next(); startAutoPlay(); });
        navBound = true;
      }

      startAutoPlay();
    } catch (err) {
      c.innerHTML = `<div style="padding:24px;text-align:center;color:var(--ink-muted);font-size:0.85rem;">Could not load recent stories: ${escHtml(err.message)}</div>`;
    }
  }

  return { init };
})();
