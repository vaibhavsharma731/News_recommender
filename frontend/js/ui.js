/**
 * ui.js — Shared newsroom UI helpers, editorial article rows, and 3-level Evidence Drawer.
 */

const SECTION_COLORS = {
  politics:      '#8B5E20',
  sports:        '#355E44',
  technology:    '#2D566B',
  tech:          '#2D566B',
  business:      '#5A4E6E',
  health:        '#8F3B46',
  entertainment: '#7E4863',
  environment:   '#41654D',
  education:     '#3B5B6D',
  india:         '#A52228',
  world:         '#495057',
  default:       '#62655F',
};

function sectionColor(section = '') {
  const key = String(section || '').toLowerCase().split(' ')[0];
  return SECTION_COLORS[key] || SECTION_COLORS.default;
}

function sectionEmoji() {
  return '';
}

function escHtml(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function titleCase(str = '') {
  return String(str || '')
    .replace(/[-_]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .trim();
}

/**
 * Format publication dates consistently without inventing missing dates.
 * Accepts ISO timestamps ("2025-11-20T12:00:00+00:00") or pre-formatted dates ("20 Nov 2025").
 */
function formatEditorialDate(raw) {
  if (!raw) return '';
  const text = String(raw).trim();
  if (!text) return '';
  if (/^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}$/.test(text)) return text;
  const parsed = new Date(text);
  if (!Number.isNaN(parsed.getTime())) {
    return parsed.toLocaleDateString('en-GB', {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
      timeZone: 'Asia/Kolkata',
    });
  }
  return text;
}

function isSafeHttpUrl(url) {
  return /^https?:\/\//i.test(String(url || '').trim());
}

const LUCIDE_PATHS = {
  check: '<polyline points="20 6 9 17 4 12" />',
  info: '<circle cx="12" cy="12" r="10" /><line x1="12" y1="16" x2="12" y2="12" /><line x1="12" y1="8" x2="12.01" y2="8" />',
  warn: '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" /><line x1="12" y1="9" x2="12" y2="13" /><line x1="12" y1="17" x2="12.01" y2="17" />',
  error: '<circle cx="12" cy="12" r="10" /><line x1="15" y1="9" x2="9" y2="15" /><line x1="9" y1="9" x2="15" y2="15" />',
  search: '<circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />',
  edit: '<path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7" /><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z" />',
  clock: '<circle cx="12" cy="12" r="10" /><polyline points="12 6 12 12 16 14" />',
  database: '<ellipse cx="12" cy="5" rx="9" ry="3" /><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3" /><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5" />',
  cpu: '<rect x="4" y="4" width="16" height="16" rx="2" /><rect x="9" y="9" width="6" height="6" /><line x1="9" y1="1" x2="9" y2="4" /><line x1="15" y1="1" x2="15" y2="4" /><line x1="9" y1="20" x2="9" y2="23" /><line x1="15" y1="20" x2="15" y2="23" /><line x1="20" y1="9" x2="23" y2="9" /><line x1="20" y1="14" x2="23" y2="14" /><line x1="1" y1="9" x2="4" y2="9" /><line x1="1" y1="14" x2="4" y2="14" />',
  activity: '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />',
  external: '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" /><polyline points="15 3 21 3 21 9" /><line x1="10" y1="14" x2="21" y2="3" />',
  chevronDown: '<polyline points="6 9 12 15 18 9" />',
  chevronUp: '<polyline points="18 15 12 9 6 15" />',
};

function icon(name, size = 14) {
  const paths = LUCIDE_PATHS[name] || LUCIDE_PATHS.info;
  return `<svg class="ic" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;
}

// ─── Toast ──────────────────────────────────────────────────────────────────
function showToast(message, type = 'success', duration = 3500) {
  const container = document.getElementById('toast-container');
  if (!container) return;
  const key = type === 'warn' ? 'warn' : type === 'error' ? 'error' : type === 'info' ? 'info' : 'check';
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.innerHTML = `
    <span class="toast-icon">${icon(key, 15)}</span>
    <span class="toast-msg">${escHtml(message)}</span>`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.classList.add('toast-out');
    toast.addEventListener('animationend', () => toast.remove());
  }, duration);
}

window.UI = { showToast, escHtml, formatEditorialDate, titleCase, isSafeHttpUrl, icon };

// ─── Shared 3-Level Recommendation Evidence Drawer ──────────────────────────
const EvidenceDrawer = (() => {
  let state = { items: [], activeIndex: 0, sourceArticle: null, mode: 'live', timings: null, dataset: '' };
  let bound = false;

  const byId = (id) => document.getElementById(id);

  function parseEvidence(rec) {
    if (!rec) return {};
    const raw = rec.evidence || rec.reason || (rec.article && (rec.article.evidence || rec.article.reason)) || '';
    if (raw && typeof raw === 'object') return raw;
    if (typeof raw === 'string' && raw.trim().startsWith('{')) {
      try { return JSON.parse(raw); } catch (_) { return { summary: raw }; }
    }
    return raw ? { summary: String(raw) } : {};
  }

  function isFiniteNum(v) {
    return typeof v === 'number' && Number.isFinite(v);
  }

  function asNum(v) {
    if (isFiniteNum(v)) return v;
    if (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))) return Number(v);
    return null;
  }

  function findBoostItem(boostItems, key) {
    if (!Array.isArray(boostItems)) return null;
    return boostItems.find((b) => String(b && b.name) === key) || null;
  }

  function formatSignals(rec, ev, mode) {
    const sb = ev.score_breakdown || {};
    const mr = ev.method_ranks || {};
    const comp = sb.components || {};
    const db = ev.domain_boosts || {};
    const boostItems = Array.isArray(sb.boost_items) ? sb.boost_items : [];

    const bm25Norm = asNum(comp.bm25_norm);
    const bm25Abs = asNum(sb.lexical_absolute);
    const bm25Rank = asNum(sb.bm25_rank ?? mr.bm25);
    const denseNorm = asNum(comp.dense_norm);
    const denseAbs = asNum(sb.dense_absolute);
    const cosine = asNum(ev.cosine);
    const denseRank = asNum(sb.dense_rank ?? mr.dense);
    const rawRel = asNum(sb.blend ?? sb.story_relevance);
    const ceProb = asNum(sb.reranker_prob ?? mr.reranker ?? rec.rerank_score);
    const ceUsed = (ceProb !== null && ceProb > 0) || (mr.reranker_rank != null && Number(mr.reranker_rank) < 900);

    const secMult = asNum(db.section ?? findBoostItem(boostItems, 'section')?.mult);
    const subMult = asNum(db.subsection ?? findBoostItem(boostItems, 'subsection')?.mult);
    const recencyMult = asNum(db.recency ?? sb.recency_multiplier ?? sb.freshness ?? findBoostItem(boostItems, 'recency')?.mult);
    const popMult = asNum(db.popularity ?? findBoostItem(boostItems, 'popularity')?.mult);
    const agreeAdj = asNum(db.agreement_adjustment ?? sb.agreement_adj);
    const agreeCount = asNum(rec.agreement_count ?? ev.agreement_count ?? ev.confidence?.agreement_count);

    const calProb = asNum(ev.confidence?.calibrated_prob ?? (rec.confidence_band && rec.confidence_band !== 'RAW' ? rec.score : null));
    const calBand = ev.confidence?.band || rec.confidence_band || null;

    const finalRank = rec.rank ?? ev.rank_relevance?.final_rank ?? null;
    const rawRank = rec.rank_raw ?? ev.rank_relevance?.rank_raw ?? null;
    const mmrPenalty = asNum(ev.rank_relevance?.mmr_penalty ?? sb.mmr_penalty);
    const finalBoosted = asNum(rec.boosted_score ?? sb.final ?? sb.boosted_raw);
    const displayedScore = asNum(rec.score);

    const rows = [];
    const push01 = (label, val, sub = '') => {
      if (val === null) {
        rows.push({ label, sub, text: 'Not recorded', na: true });
      } else {
        const pct = Math.max(0, Math.min(100, val * 100));
        rows.push({ label, sub, text: val.toFixed(4), barPct: pct });
      }
    };
    const pushMult = (label, mult, sub = '') => {
      if (mult === null) {
        rows.push({ label, sub, text: 'Not applied', na: true });
      } else {
        rows.push({ label, sub, text: `×${mult.toFixed(3)}` });
      }
    };

    // Lexical / BM25
    if (bm25Norm !== null) {
      push01('Lexical / BM25', bm25Norm, bm25Rank != null && bm25Rank < 900 ? `BM25 rank #${Math.round(bm25Rank)}` : '');
    } else if (bm25Abs !== null) {
      rows.push({
        label: 'Lexical / Story Terms',
        sub: bm25Abs > 0 ? 'PostgreSQL ts_rank_cd score' : 'No lexical term match',
        text: bm25Abs > 0 ? bm25Abs.toFixed(4) : 'Not matched',
        na: bm25Abs <= 0,
      });
    } else {
      rows.push({ label: 'Lexical / BM25', sub: '', text: 'Not recorded', na: true });
    }

    // Dense semantic
    if (denseNorm !== null) {
      push01('Dense Semantic', denseNorm, denseRank != null && denseRank < 900 ? `Dense rank #${Math.round(denseRank)}` : '');
    } else if (denseAbs !== null) {
      push01('Dense Semantic (Cosine)', denseAbs, 'Vector cosine similarity [0–1]');
    } else if (cosine !== null) {
      push01('Dense Semantic (Cosine)', cosine, 'Vector cosine similarity [0–1]');
    } else {
      rows.push({ label: 'Dense Semantic', sub: '', text: 'Not recorded', na: true });
    }

    // Raw relevance
    push01('Raw Relevance', rawRel, sb.blend != null ? 'Weighted signal blend' : (sb.story_relevance != null ? 'Story qualification + signal base' : ''));

    // Cross-Encoder (only when actually used)
    if (ceUsed && ceProb !== null) {
      push01('Cross-Encoder Score', ceProb, mr.reranker_rank != null ? `Reranker rank #${Math.round(mr.reranker_rank)}` : 'Neural pair score');
    } else {
      rows.push({
        label: 'Cross-Encoder Score',
        sub: mode === 'live' ? 'Zero-model live retrieval path' : 'Not used for this method',
        text: 'Not used',
        na: true,
      });
    }

    // Boosts
    pushMult('Section Boost', secMult, ev.context_facts?.same_section ? 'Same primary section' : '');
    if (subMult !== null) pushMult('Subsection Boost', subMult);
    pushMult('Recency Boost', recencyMult, ev.freshness_reference_date ? `Relative to ${formatEditorialDate(ev.freshness_reference_date)}` : '');
    pushMult('Popularity Boost', popMult);

    // Signal agreement
    if (agreeAdj !== null || agreeCount !== null) {
      const parts = [];
      if (agreeCount !== null) parts.push(`${Math.round(agreeCount)} signal${Math.round(agreeCount) === 1 ? '' : 's'} agreed`);
      if (agreeAdj !== null) parts.push(`${agreeAdj >= 0 ? '+' : ''}${agreeAdj.toFixed(4)} adj`);
      rows.push({ label: 'Signal Agreement', sub: parts.join(' · '), text: agreeAdj !== null ? `${agreeAdj >= 0 ? '+' : ''}${agreeAdj.toFixed(4)}` : `${Math.round(agreeCount)} agreed` });
    } else {
      rows.push({ label: 'Signal Agreement', sub: '', text: 'Not recorded', na: true });
    }

    // Calibration
    if (calProb !== null && calBand && calBand !== 'RAW') {
      push01('Calibration', calProb, `Confidence band: ${calBand}`);
    } else {
      rows.push({ label: 'Calibration', sub: calBand === 'RAW' ? 'Uncalibrated score mode' : '', text: 'Not applied', na: true });
    }

    // MMR & diversity
    if (finalRank != null) {
      const shifted = rawRank != null && rawRank !== finalRank;
      const mmrSub = shifted
        ? `Raw rank #${rawRank} → Final #${finalRank} (${finalRank < rawRank ? `promoted +${rawRank - finalRank}` : `shifted -${finalRank - rawRank}`})`
        : 'Matches raw relevance order';
      const mmrText = mmrPenalty !== null ? `Penalty ${mmrPenalty.toFixed(4)}` : `#${finalRank}`;
      rows.push({ label: 'MMR & Diversity', sub: mmrSub, text: mmrText });
    }

    // Final ranking score
    if (finalBoosted !== null) {
      rows.push({ label: 'Final Ranking Score', sub: 'Post-boost score used for ranking', text: finalBoosted.toFixed(4) });
    } else if (displayedScore !== null) {
      rows.push({ label: 'Final Ranking Score', sub: '', text: displayedScore.toFixed(4) });
    }

    return rows;
  }

  function renderDrawer() {
    const item = state.items[state.activeIndex];
    if (!item) return;

    const art = Object.assign({}, item.article || item);
    const ev = parseEvidence(item);
    const rank = item.rank ?? art.rank ?? (state.activeIndex + 1);
    const rawRank = item.rank_raw ?? art.rank_raw ?? rank;
    const isCalibrated = (item.confidence_band && item.confidence_band !== 'RAW') || isFiniteNum(ev.confidence?.calibrated_prob);
    const scoreVal = asNum(item.score ?? art.score);
    const boostedVal = asNum(item.boosted_score ?? ev.score_breakdown?.final ?? ev.score_breakdown?.boosted_raw);

    const kicker = byId('ev-drawer-kicker');
    const titleEl = byId('ev-drawer-title');
    const subEl = byId('ev-drawer-sub');
    const switcher = byId('ev-drawer-switcher');
    const body = byId('ev-drawer-body');

    if (kicker) {
      kicker.textContent = state.mode === 'precomputed'
        ? `Precomputed Evidence · Rank #${rank}`
        : `Live Recommendation Evidence · Rank #${rank}`;
    }
    if (titleEl) {
      titleEl.textContent = art.title || 'Untitled article';
    }
    if (subEl) {
      const parts = [art.section ? titleCase(art.section) : '', formatEditorialDate(art.date), state.dataset ? `Dataset: ${state.dataset}` : ''].filter(Boolean);
      subEl.textContent = parts.join(' · ');
    }

    if (switcher) {
      if (state.items.length > 1) {
        switcher.classList.remove('hidden');
        switcher.replaceChildren(...state.items.map((it, idx) => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'ev-drawer-slot-btn' + (idx === state.activeIndex ? ' active' : '');
          btn.textContent = `#${it.rank || idx + 1}`;
          btn.title = (it.article || it).title || `Recommendation #${idx + 1}`;
          btn.addEventListener('click', () => {
            state.activeIndex = idx;
            renderDrawer();
          });
          return btn;
        }));
      } else {
        switcher.classList.add('hidden');
        switcher.replaceChildren();
      }
    }

    // Retrieval branches
    const branches = [];
    if (Array.isArray(ev.retrieval_branches) && ev.retrieval_branches.length) {
      ev.retrieval_branches.forEach((b) => branches.push(titleCase(String(b))));
    } else {
      if (asNum(ev.score_breakdown?.bm25_rank ?? ev.method_ranks?.bm25) !== null && Number(ev.score_breakdown?.bm25_rank ?? ev.method_ranks?.bm25) < 900) branches.push('BM25 Lexical');
      if (asNum(ev.score_breakdown?.dense_rank ?? ev.method_ranks?.dense) !== null && Number(ev.score_breakdown?.dense_rank ?? ev.method_ranks?.dense) < 900) branches.push('Dense Semantic');
      if (asNum(ev.score_breakdown?.reranker_prob ?? item.rerank_score) > 0) branches.push('Cross-Encoder Reranker');
      if (item.method && !branches.length) branches.push(String(item.method));
    }

    const rawWhy = ev.verdict?.template_why || ev.template_why || ev.summary || (typeof item.reason === 'string' && !item.reason.trim().startsWith('{') ? item.reason : '');
    const qual = ev.qualification ? titleCase(ev.qualification) : '';
    const explanation = [qual ? `[${qual}]` : '', rawWhy].filter(Boolean).join(' ') || 'No textual explanation was recorded by the backend for this candidate.';

    const scoreLabel = isCalibrated ? 'Calibrated Score' : (boostedVal !== null ? 'Boosted Score' : 'Ranking Score');
    const scoreDisplay = isCalibrated && scoreVal !== null
      ? `${scoreVal.toFixed(4)} (${ev.confidence?.band || item.confidence_band || 'Calibrated'})`
      : (boostedVal !== null ? boostedVal.toFixed(4) : (scoreVal !== null ? scoreVal.toFixed(4) : 'Not recorded'));

    const signalRows = formatSignals(item, ev, state.mode);
    const signalRowsHtml = signalRows.map((row) => `
      <tr>
        <td>
          <strong>${escHtml(row.label)}</strong>
          ${row.sub ? `<span class="ev-signal-sub">${escHtml(row.sub)}</span>` : ''}
        </td>
        <td class="${row.na ? 'ev-signal-na' : ''}">
          ${row.barPct != null ? `<span class="ev-signal-bar-track" aria-hidden="true"><span class="ev-signal-bar-fill" style="width:${row.barPct.toFixed(1)}%"></span></span>` : ''}
          ${escHtml(row.text)}
        </td>
      </tr>
    `).join('');

    // Level 3 technical JSON (sanitized — no secrets, only recommendation record fields)
    const techObj = {
      source_article_id: state.sourceArticle?.id || null,
      candidate_article_id: art.id || null,
      rank,
      rank_raw: rawRank,
      pipeline_version: item.pipeline_version || ev.taxonomy_version || null,
      method: item.method || null,
      score: scoreVal,
      boosted_score: boostedVal,
      rerank_score: asNum(item.rerank_score),
      entities: ev.entities || null,
      bm25_terms: ev.bm25_terms || null,
      taxonomy: ev.taxonomy || null,
      freshness_reference_date: ev.freshness_reference_date || null,
      popularity_reference: ev.popularity_reference || null,
      context_facts: ev.context_facts || null,
      score_breakdown: ev.score_breakdown || null,
      timings: state.timings || null,
    };

    const urlLink = isSafeHttpUrl(art.url)
      ? `<a class="btn btn-secondary btn-sm" href="${escHtml(art.url)}" target="_blank" rel="noopener">Open Original Article →</a>`
      : '';

    body.innerHTML = `
      <section class="ev-level-card">
        <div class="ev-level-head">
          <span class="ev-level-label">Level 1 · Summary</span>
          <span class="ev-level-tag">${state.mode === 'precomputed' ? 'Precomputed' : 'Live Retrieval'}</span>
        </div>
        <div class="ev-level-body">
          <div class="ev-summary-metrics">
            <div class="ev-summary-metric">
              <span>Final Rank</span>
              <strong>#${escHtml(rank)}${rawRank !== rank ? ` <small style="font-size:0.75rem;color:var(--ink-muted);font-family:var(--font-sans);">(raw #${escHtml(rawRank)})</small>` : ''}</strong>
            </div>
            <div class="ev-summary-metric">
              <span>${escHtml(scoreLabel)}</span>
              <strong>${escHtml(scoreDisplay)}</strong>
            </div>
          </div>
          <div class="ev-summary-explanation">${escHtml(explanation)}</div>
          ${branches.length ? `
            <div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:var(--ink-secondary);margin-bottom:6px;">Matched Retrieval Methods</div>
            <div class="ev-branch-chips">
              ${branches.map((b) => `<span class="ev-branch-chip">${escHtml(b)}</span>`).join('')}
            </div>
          ` : ''}
          ${urlLink ? `<div style="margin-top:12px;">${urlLink}</div>` : ''}
        </div>
      </section>

      <section class="ev-level-card">
        <div class="ev-level-head">
          <span class="ev-level-label">Level 2 · Ranking Signals</span>
          <span class="ev-level-tag">Recorded components only</span>
        </div>
        <div class="ev-level-body" style="padding:8px 14px;">
          <table class="ev-signals-table">
            <thead>
              <tr><th>Signal / Adjustment</th><th style="text-align:right;">Recorded Value</th></tr>
            </thead>
            <tbody>${signalRowsHtml}</tbody>
          </table>
        </div>
      </section>

      <details class="ev-tech-details">
        <summary>Level 3 · Technical Details &amp; Diagnostics</summary>
        <div class="ev-tech-body">
          <div style="font-size:0.78rem;color:var(--ink-secondary);">
            Source ID: <code>${escHtml(state.sourceArticle?.id || '—')}</code> · Candidate ID: <code>${escHtml(art.id || '—')}</code>
          </div>
          <pre class="ev-tech-pre">${escHtml(JSON.stringify(techObj, null, 2))}</pre>
        </div>
      </details>
    `;
  }

  function bindOnce() {
    if (bound) return;
    bound = true;
    const backdrop = byId('evidence-drawer-backdrop');
    const closeBtn = byId('ev-drawer-close');
    if (closeBtn) closeBtn.addEventListener('click', close);
    if (backdrop) {
      backdrop.addEventListener('click', (e) => {
        if (e.target === backdrop) close();
      });
    }
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && backdrop && !backdrop.classList.contains('hidden')) {
        close();
      }
    });
  }

  function open({ items = [], activeIndex = 0, sourceArticle = null, mode = 'live', timings = null, dataset = '' } = {}) {
    bindOnce();
    state = {
      items: Array.isArray(items) ? items : [],
      activeIndex: Math.max(0, Math.min(activeIndex, (items?.length || 1) - 1)),
      sourceArticle,
      mode,
      timings,
      dataset,
    };
    const backdrop = byId('evidence-drawer-backdrop');
    if (!backdrop || !state.items.length) return;
    renderDrawer();
    backdrop.classList.remove('hidden');
  }

  function close() {
    byId('evidence-drawer-backdrop')?.classList.add('hidden');
  }

  return { open, close };
})();
window.EvidenceDrawer = EvidenceDrawer;

// ─── Shared Editorial Article Row (Live Recommendations & Semantic Search) ────
function buildEditorialArticleRow(rec, {
  index = 0,
  sourceArticle = null,
  mode = 'live',
  allItems = [],
  timings = null,
  dataset = '',
} = {}) {
  const art = Object.assign({}, rec.article || rec);
  const rank = rec.rank ?? art.rank ?? (index + 1);
  const rankRaw = rec.rank_raw ?? art.rank_raw ?? rank;
  const dateStr = formatEditorialDate(art.date);
  const sectionLabel = [art.section, art.subsection].filter(Boolean).map(titleCase).join(' / ');
  const desc = (art.description || art.snippet || '').trim();
  const ev = rec.evidence || {};
  const branches = Array.isArray(ev.retrieval_branches) ? ev.retrieval_branches : [];

  const row = document.createElement('article');
  row.className = 'editorial-result-row';

  const rankEl = document.createElement('div');
  rankEl.className = 'editorial-result-rank';
  rankEl.innerHTML = `#${escHtml(rank)}${rankRaw !== rank ? `<small>raw #${escHtml(rankRaw)}</small>` : ''}`;

  const thumbWrap = document.createElement('div');
  thumbWrap.className = 'editorial-result-thumb';
  if (art.image) {
    const img = document.createElement('img');
    img.src = art.image;
    img.alt = '';
    img.loading = 'lazy';
    img.addEventListener('error', () => {
      thumbWrap.innerHTML = '<div class="editorial-thumb-placeholder">No Image</div>';
    });
    thumbWrap.appendChild(img);
  } else {
    thumbWrap.innerHTML = '<div class="editorial-thumb-placeholder">No Image</div>';
  }

  const body = document.createElement('div');
  body.className = 'editorial-result-body';

  const metaLine = document.createElement('div');
  metaLine.className = 'editorial-result-meta';
  if (sectionLabel) {
    const secSpan = document.createElement('span');
    secSpan.className = 'editorial-result-section';
    secSpan.textContent = sectionLabel;
    metaLine.appendChild(secSpan);
  }
  if (dateStr) {
    const dateSpan = document.createElement('span');
    dateSpan.textContent = dateStr;
    metaLine.appendChild(dateSpan);
  }
  if (ev.qualification === 'broader_topic') {
    const qualSpan = document.createElement('span');
    qualSpan.className = 'editorial-signal-chip';
    qualSpan.textContent = 'Broader topic';
    metaLine.appendChild(qualSpan);
  }

  const titleEl = document.createElement('h4');
  titleEl.className = 'editorial-result-title';
  if (isSafeHttpUrl(art.url)) {
    const link = document.createElement('a');
    link.href = art.url;
    link.target = '_blank';
    link.rel = 'noopener';
    link.textContent = art.title || 'Untitled story';
    titleEl.appendChild(link);
  } else {
    titleEl.textContent = art.title || 'Untitled story';
  }

  body.append(metaLine, titleEl);

  if (desc) {
    const descEl = document.createElement('p');
    descEl.className = 'editorial-result-desc';
    descEl.textContent = desc;
    body.appendChild(descEl);
  }

  if (branches.length) {
    const sigWrap = document.createElement('div');
    sigWrap.className = 'editorial-result-signals';
    branches.forEach((b) => {
      const chip = document.createElement('span');
      chip.className = 'editorial-signal-chip';
      chip.textContent = titleCase(String(b));
      sigWrap.appendChild(chip);
    });
    body.appendChild(sigWrap);
  }

  const actions = document.createElement('div');
  actions.className = 'editorial-result-actions';
  if (isSafeHttpUrl(art.url)) {
    const openLink = document.createElement('a');
    openLink.className = 'btn btn-secondary btn-sm';
    openLink.href = art.url;
    openLink.target = '_blank';
    openLink.rel = 'noopener';
    openLink.textContent = 'Open article →';
    actions.appendChild(openLink);
  }
  const evBtn = document.createElement('button');
  evBtn.type = 'button';
  evBtn.className = 'btn btn-muted btn-sm';
  evBtn.textContent = 'View Evidence';
  evBtn.addEventListener('click', () => {
    EvidenceDrawer.open({
      items: allItems.length ? allItems : [rec],
      activeIndex: allItems.length ? index : 0,
      sourceArticle,
      mode,
      timings,
      dataset,
    });
  });
  actions.appendChild(evBtn);
  body.appendChild(actions);

  row.append(rankEl, thumbWrap, body);
  return row;
}

// ─── Render Search Results as Clean Editorial List ───────────────────────────
function renderCards(container, items, { dataset = '', mode = 'search', timings = null } = {}) {
  container.innerHTML = '';
  if (!items || items.length === 0) {
    container.innerHTML = `<div class="empty-state">
      <div class="empty-icon">⌕</div><h3>No articles found</h3><p>Try adjusting your filters or search terms.</p>
    </div>`;
    return;
  }
  items.forEach((item, idx) => {
    container.appendChild(buildEditorialArticleRow(item, {
      index: idx,
      allItems: items,
      mode,
      timings,
      dataset,
    }));
  });
}

// ─── Notes / Banners ─────────────────────────────────────────────────────────
function renderNotes(container, notes = [], lowConfidence = false) {
  const existing = container.querySelectorAll('.note-banner');
  existing.forEach((el) => el.remove());

  if (lowConfidence) {
    const el = document.createElement('div');
    el.className = 'note-banner warn';
    el.textContent = 'Low match confidence: showing nearest available contextual articles.';
    container.prepend(el);
  }
  notes.forEach((note) => {
    const el = document.createElement('div');
    const isSuccess = String(note).includes('Auto-corrected');
    el.className = `note-banner ${isSuccess ? 'success' : 'info'}`;
    el.textContent = String(note);
    container.prepend(el);
  });
}

// ─── Result Meta Bar ──────────────────────────────────────────────────────────
function renderResultMeta(container, result) {
  const pre = result.source === 'postgresql';
  const sourceLabel = pre ? 'Precomputed' : 'Live Retrieval';
  const latencyText = result.latency_ms !== undefined ? `${result.latency_ms} ms` : '—';
  const count = (result.recommendations || []).length;

  container.innerHTML = `
    <span><strong>${escHtml(count)}</strong> results</span>
    <span>Method: <strong>${escHtml(result.method || '')}</strong></span>
    <span>Source: <strong>${escHtml(sourceLabel)}</strong></span>
    <span>Latency: <strong>${escHtml(latencyText)}</strong></span>
    ${result.engine ? `<span>Engine: <strong>${escHtml(result.engine)}</strong></span>` : ''}
  `;
}

// ─── Category pills builder ───────────────────────────────────────────────────
function buildCategoryPills(sections, container, onChange) {
  container.innerHTML = '';
  const allBtn = document.createElement('button');
  allBtn.type = 'button';
  allBtn.className = 'cat-pill active';
  allBtn.dataset.section = '';
  allBtn.textContent = 'All';
  allBtn.addEventListener('click', () => {
    container.querySelectorAll('.cat-pill').forEach((p) => p.classList.remove('active'));
    allBtn.classList.add('active');
    onChange('');
  });
  container.appendChild(allBtn);

  sections.forEach((sec) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'cat-pill';
    btn.dataset.section = sec;
    btn.textContent = titleCase(sec);
    btn.addEventListener('click', () => {
      container.querySelectorAll('.cat-pill').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      onChange(sec);
    });
    container.appendChild(btn);
  });
}

// ─── Spinner helper ──────────────────────────────────────────────────────────
function showSpinner(container, rows = 4) {
  container.innerHTML = Array(rows).fill(
    '<div style="padding:16px;border-bottom:1px solid var(--border-color);"><div class="skeleton" style="height:18px;width:65%;margin-bottom:8px;"></div><div class="skeleton" style="height:13px;width:40%;"></div></div>'
  ).join('');
}
