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

// ─── Toast ──────────────────────────────────────────────────────────────────
function showToast(message, type = 'success', duration = 3500) {
  const container = document.getElementById('toast-container');
  if (!container) return;
  const icons = { success: '✓', info: 'i', warn: '!', error: '×' };
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.innerHTML = `
    <span class="toast-icon">${icons[type] || 'i'}</span>
    <span class="toast-msg">${escHtml(message)}</span>`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.classList.add('toast-out');
    toast.addEventListener('animationend', () => toast.remove());
  }, duration);
}

window.UI = { showToast, escHtml, formatEditorialDate, titleCase, isSafeHttpUrl };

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
      if (Array.isArray(ev.retrieval_branches) && ev.retrieval_branches.length) {
        rows.push({
          label: 'Matched Retrieval Branches',
          sub: 'PostgreSQL candidate sources',
          text: ev.retrieval_branches.join(', '),
        });
      }
      if (Array.isArray(ev.shared_story_terms)) {
        rows.push({
          label: 'Shared Distinctive Keywords',
          sub: ev.shared_story_terms.length ? ev.shared_story_terms.join(', ') : 'None',
          text: String(ev.shared_story_terms.length),
          na: ev.shared_story_terms.length === 0,
        });
      }
      if (ev.qualification_keywords?.length) {
        rows.push({ label: 'Shared Headline & Summary Keywords',
          sub: ev.qualification_keywords.join(', '), text: String(ev.qualification_keywords.length) });
      }
      rows.push({
        label: 'Raw Lexical Score',
        sub: ev.lexical_method ? `Method: ${ev.lexical_method}` : 'PostgreSQL cover-density score (ts_rank_cd)',
        text: ev.focused_query_run === false ? 'Skipped' : bm25Abs.toFixed(4),
        na: ev.focused_query_run === false,
      });
      const lexNorm = asNum(sb.lexical_normalized);
      if (lexNorm !== null) {
        push01('Normalized Lexical Score', lexNorm, 'Bounded [0–1] lexical strength');
      }
      const lexContrib = asNum(sb.lexical_contribution);
      if (lexContrib !== null) {
        rows.push({
          label: 'Actual Lexical Contribution',
          sub: 'Net lexical contribution to story relevance',
          text: `${lexContrib >= 0 ? '+' : ''}${lexContrib.toFixed(4)}`,
        });
      }
      const rawBm25 = asNum(ev.bm25_raw);
      if (rawBm25 !== null) {
        rows.push({ label: 'Candidate BM25', sub: 'Raw corpus BM25 score',
          text: rawBm25.toFixed(4) });
      }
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

    // Original Hybrid Relevance (before experimental adjustments)
    const baseScore = asNum(ev.baseline_score);
    if (baseScore !== null) {
      rows.push({ label: 'Baseline Hybrid Score', sub: 'Pre-experimental score', text: baseScore.toFixed(4) });
    }

    // Level 1 Entity Intelligence
    const entAdj = ev.entity_adjustment;
    if (entAdj && typeof entAdj === 'object') {
      const sharedEnts = Array.isArray(ev.shared_entities) ? ev.shared_entities : (Array.isArray(entAdj.shared) ? entAdj.shared : []);
      const conflictLabels = Array.isArray(ev.conflicting_entity_labels) ? ev.conflicting_entity_labels : (Array.isArray(entAdj.conflicting_labels) ? entAdj.conflicting_labels : []);
      if (sharedEnts.length) {
        rows.push({ label: 'Shared Entities (L1)', sub: sharedEnts.join(', '), text: String(sharedEnts.length) });
      }
      if (conflictLabels.length) {
        rows.push({ label: 'Conflicting Entity Labels (L1)', sub: conflictLabels.join(', '), text: String(conflictLabels.length) });
      }
      const entMult = asNum(entAdj.multiplier);
      if (entAdj.applied && entMult !== null) {
        rows.push({
          label: 'Level 1 Entity Adjustment',
          sub: `${sharedEnts.length} shared · ${conflictLabels.length} conflicting`,
          text: `×${entMult.toFixed(4)}`,
        });
      } else {
        const statusMap = {
          disabled: 'Disabled',
          unavailable: 'Unavailable',
          failed: 'Failed',
          no_source_entities: 'Skipped (no source entities)',
          no_candidates: 'Skipped',
          active: 'Skipped (no entity delta)',
        };
        const reasonText = statusMap[entAdj.reason] || (entAdj.reason ? `Skipped (${entAdj.reason})` : 'Disabled');
        rows.push({ label: 'Level 1 Entity Adjustment', sub: entAdj.reason || '', text: reasonText, na: true });
      }
    }

    // Level 2 Experimental Ranker (XGBoost)
    const l2 = ev.experimental_ranker;
    if (l2 && typeof l2 === 'object') {
      const statusTextMap = {
        disabled: 'Disabled',
        off: 'Disabled',
        not_ready: 'Unavailable',
        incompatible_features: 'Unavailable (feature parity)',
        unavailable: 'Unavailable',
        no_source_entities: 'Skipped (no source entities)',
        no_candidates: 'Skipped',
        shadow: 'Shadow mode (no reorder)',
        active: `Active (${Math.round((l2.influence || 0) * 100)}% blend)`,
      };
      if (l2.probabilities && typeof l2.probabilities === 'object') {
        const probSummary = Object.entries(l2.probabilities)
          .map(([k, v]) => `${k}: ${(Number(v) * 100).toFixed(1)}%`)
          .join(' · ');
        const utilText = l2.utility != null ? `utility ${Number(l2.utility).toFixed(4)}` : (l2.predicted_class || 'Scored');
        rows.push({
          label: l2.mode === 'shadow' ? 'Level 2 Shadow Prediction' : 'Level 2 Relationship Ranker',
          sub: `${probSummary} (Uncalibrated research output)`,
          text: `${statusTextMap[l2.mode] || l2.status} · ${utilText}`,
        });
      } else {
        rows.push({
          label: 'Level 2 Relationship Ranker',
          sub: l2.reason || '',
          text: statusTextMap[l2.status] || statusTextMap[l2.mode] || 'Disabled',
          na: true,
        });
      }
    }

    // Rank before & after experimental adjustments + MMR & diversity
    if (finalRank != null) {
      const expBaseRank = ev.baseline_rank ?? l2?.baseline_rank ?? null;
      const parts = [];
      if (expBaseRank != null && rawRank != null && expBaseRank !== rawRank) {
        parts.push(`Baseline #${expBaseRank} → Adjusted #${rawRank}`);
      }
      if (rawRank != null && rawRank !== finalRank) {
        parts.push(`MMR #${rawRank} → Final #${finalRank} (${finalRank < rawRank ? `promoted +${rawRank - finalRank}` : `shifted -${finalRank - rawRank}`})`);
      }
      const mmrSub = parts.length ? parts.join(' · ') : 'Matches baseline relevance order';
      const mmrText = mmrPenalty !== null ? `Penalty ${mmrPenalty.toFixed(4)}` : `#${finalRank}`;
      rows.push({ label: 'Rank & MMR Diversity', sub: mmrSub, text: mmrText });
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
