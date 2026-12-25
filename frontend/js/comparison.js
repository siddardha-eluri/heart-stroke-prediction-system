/* ==========================================================================
   StrokeGuard — Model Comparison Dashboard
   Loads real metrics from /api/model-comparison and renders them.
   Never displays hardcoded numbers.
   ========================================================================== */
(function () {
  'use strict';

  /* ── config ── */
  const API = (window.API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
  const METRIC_KEYS  = ['accuracy','precision','recall','f1','roc_auc','pr_auc','specificity','balanced_accuracy','mcc','brier_score'];
  const METRIC_LABELS= ['Accuracy','Precision','Recall','F1','ROC-AUC','PR-AUC','Specificity','Bal. Acc.','MCC','Brier ↓'];
  const LOWER_BETTER = new Set(['brier_score']);
  const COLORS = { proposed: '#174C3C', other: '#9CAF9A', best: '#C6A66A', burgundy: '#A34D55' };

  /* ── state ── */
  let allModels   = [];
  let summaryData = null;
  let barChart    = null;
  let cmChart     = null;
  let sortKey     = null;
  let sortAsc     = true;

  /* ── DOM refs ── */
  const $ = id => document.getElementById(id);
  const loading      = $('cmp-loading');
  const noBanner     = $('no-results-banner');
  const main         = $('cmp-main');

  /* ── boot ── */
  async function init() {
    try {
      const [cmpRes, sumRes] = await Promise.all([
        fetch(API + '/api/model-comparison'),
        fetch(API + '/api/model-comparison/summary'),
      ]);
      if (!cmpRes.ok || !sumRes.ok) throw new Error('API error');
      const cmpData = await cmpRes.json();
      summaryData   = await sumRes.json();

      if (!cmpData.results_available || !cmpData.models.length) {
        showNoResults(); return;
      }
      allModels = cmpData.models;
      hideLoading();
      buildSummaryCards();
      buildTable();
      buildCVTable();
      buildChartTabs();
      buildBarChart('roc_auc');
      buildModelSelector();
      buildConclusion();
      setupNav();
    } catch (e) {
      console.error(e);
      showNoResults();
    }
  }

  function hideLoading() {
    loading.style.display = 'none';
    main.style.display    = 'block';
  }
  function showNoResults() {
    loading.style.display    = 'none';
    noBanner.style.display   = 'block';
  }

  /* ── A. SUMMARY CARDS ── */
  function buildSummaryCards() {
    const container = $('summary-cards');
    if (!summaryData) return;

    const bestByMetric = {};
    summaryData.best_by_metric.forEach(b => { bestByMetric[b.metric] = b; });

    const bestPRAUC = bestByMetric['pr_auc'];
    const bestRecall= bestByMetric['recall'];
    const bestF1    = bestByMetric['f1'];
    const bestROC   = bestByMetric['roc_auc'];

    const cards = [
      { label: 'Algorithms Evaluated', value: `${allModels.length}`, sub: 'classifiers compared', cls: '' },
      { label: 'Proposed Model',       value: 'CatBoost',            sub: 'primary algorithm',    cls: 'cmp-card--highlight' },
      { label: 'Best ROC-AUC',         value: label(bestROC.model),  sub: `${bestROC.value.toFixed(4)}`, cls: '' },
      { label: 'Best PR-AUC',          value: label(bestPRAUC.model),sub: `${bestPRAUC.value.toFixed(4)}`, cls: '' },
      { label: 'Best Recall',          value: label(bestRecall.model),sub:`${bestRecall.value.toFixed(4)}`, cls: '' },
      { label: 'Best F1-Score',        value: label(bestF1.model),   sub: `${bestF1.value.toFixed(4)}`, cls: '' },
    ];

    container.innerHTML = cards.map(c => `
      <div class="cmp-card ${c.cls}">
        <div class="cmp-card__label">${c.label}</div>
        <div class="cmp-card__value">${c.value}</div>
        <div class="cmp-card__sub">${c.sub}</div>
      </div>`).join('');
  }

  function label(name) {
    const m = allModels.find(x => x.name === name);
    return m ? m.label : name;
  }

  /* ── B. PERFORMANCE TABLE ── */
  function buildTable(filter) {
    const tbody = $('table-body');
    // compute best per metric
    const best = {};
    METRIC_KEYS.forEach(mk => {
      const vals = allModels.map(m => m.test_metrics[mk]);
      best[mk] = LOWER_BETTER.has(mk) ? Math.min(...vals) : Math.max(...vals);
    });

    let rows = [...allModels];
    if (filter) rows = rows.filter(m => m.label.toLowerCase().includes(filter.toLowerCase()));
    if (sortKey) {
      rows.sort((a, b) => {
        const av = sortKey === 'label' ? a.label : a.test_metrics[sortKey];
        const bv = sortKey === 'label' ? b.label : b.test_metrics[sortKey];
        const dir = sortAsc ? 1 : -1;
        return typeof av === 'string' ? av.localeCompare(bv) * dir : (av - bv) * dir;
      });
    }

    tbody.innerHTML = rows.map(m => {
      const cells = METRIC_KEYS.map(mk => {
        const v   = m.test_metrics[mk];
        const isBest = Math.abs(v - best[mk]) < 1e-9;
        return `<td class="${isBest ? 'cell--best' : ''}">${v.toFixed(4)}</td>`;
      }).join('');
      return `<tr class="${m.proposed ? 'row--proposed' : ''}">
        <td class="col-model">${m.label}</td>${cells}</tr>`;
    }).join('');
  }

  // sortable headers
  document.querySelectorAll('#cmp-table th[data-sort]').forEach(th => {
    th.addEventListener('click', () => {
      const k = th.dataset.sort;
      if (sortKey === k) sortAsc = !sortAsc; else { sortKey = k; sortAsc = false; }
      document.querySelectorAll('#cmp-table th .sort-icon').forEach(el => el.textContent = '↕');
      th.querySelector('.sort-icon').textContent = sortAsc ? '↑' : '↓';
      buildTable($('table-search').value);
    });
  });
  $('table-search').addEventListener('input', e => buildTable(e.target.value));

  /* ── CV TABLE ── */
  function buildCVTable() {
    const tbody = $('cv-body');
    tbody.innerHTML = allModels.map(m => {
      const cells = METRIC_KEYS.map(mk => {
        const s = m.cv_summary[mk];
        return `<td><div class="cv-cell"><span class="cv-mean">${s.mean.toFixed(4)}</span><span class="cv-std">±${s.std.toFixed(4)}</span></div></td>`;
      }).join('');
      return `<tr class="${m.proposed ? 'row--proposed' : ''}">
        <td class="col-model">${m.label}</td>${cells}</tr>`;
    }).join('');
  }

  /* ── C. CHART TABS ── */
  function buildChartTabs() {
    document.querySelectorAll('.chart-tab').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.chart-tab').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.chart-panel').forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        const id = 'chart-' + btn.dataset.chart;
        document.getElementById(id).classList.add('active');
      });
    });

    // set figure src from API
    const API_FIGS = API + '/results/figures/';
    $('roc-img').src       = API_FIGS + 'roc_curves.png';
    $('pr-img').src        = API_FIGS + 'pr_curves.png';
    $('cv-img').src        = API_FIGS + 'cv_comparison.png';
    $('dashboard-img').src = API_FIGS + 'dashboard.png';

    $('metric-select').addEventListener('change', e => buildBarChart(e.target.value));
  }

  /* ── BAR CHART ── */
  function buildBarChart(metricKey) {
    const labels = allModels.map(m => m.label);
    const values = allModels.map(m => m.test_metrics[metricKey]);
    const bgColors = allModels.map(m => m.proposed ? COLORS.proposed : COLORS.other);

    const best = LOWER_BETTER.has(metricKey) ? Math.min(...values) : Math.max(...values);
    bgColors.forEach((_, i) => {
      if (Math.abs(values[i] - best) < 1e-9 && !allModels[i].proposed)
        bgColors[i] = COLORS.best;
    });

    const metricLabel = METRIC_LABELS[METRIC_KEYS.indexOf(metricKey)] || metricKey;

    if (barChart) barChart.destroy();
    barChart = new Chart($('barChart').getContext('2d'), {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: metricLabel,
          data: values,
          backgroundColor: bgColors,
          borderColor: '#fff',
          borderWidth: 1,
          borderRadius: 4,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: ctx => ` ${metricLabel}: ${ctx.raw.toFixed(4)}`
            }
          }
        },
        scales: {
          y: {
            beginAtZero: true,
            max: metricKey === 'mcc' ? 1 : undefined,
            grid: { color: 'rgba(0,0,0,0.05)' },
            ticks: { font: { size: 11 } },
          },
          x: { ticks: { font: { size: 11 } } },
        },
      }
    });
  }

  /* ── D. MODEL SELECTOR & DETAIL ── */
  function buildModelSelector() {
    const container = $('model-selector');
    container.innerHTML = allModels.map(m => `
      <button class="model-pill ${m.proposed ? 'model-pill--proposed' : ''}"
              data-name="${m.name}">${m.label}</button>`).join('');
    container.querySelectorAll('.model-pill').forEach(btn => {
      btn.addEventListener('click', () => {
        container.querySelectorAll('.model-pill').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        showDetail(btn.dataset.name);
      });
    });
    // auto-select CatBoost
    const catBtn = container.querySelector('[data-name="CatBoost"]');
    if (catBtn) { catBtn.click(); }
  }

  function showDetail(name) {
    const m = allModels.find(x => x.name === name);
    if (!m) return;
    $('detail-panel').style.display = 'block';
    $('detail-name').textContent    = m.label + (m.proposed ? ' ★' : '');
    $('detail-desc').textContent    = m.description;
    $('detail-params').textContent  = m.params;
    $('detail-pre').textContent     = m.preprocessing;

    // compute best per metric for highlighting
    const best = {};
    METRIC_KEYS.forEach(mk => {
      const vals = allModels.map(x => x.test_metrics[mk]);
      best[mk] = LOWER_BETTER.has(mk) ? Math.min(...vals) : Math.max(...vals);
    });

    // test metrics chips
    $('detail-metrics').innerHTML = METRIC_KEYS.map((mk, i) => {
      const v = m.test_metrics[mk];
      const isBest = Math.abs(v - best[mk]) < 1e-9;
      return `<div class="metric-chip">
        <span class="metric-chip__k">${METRIC_LABELS[i]}</span>
        <span class="metric-chip__v ${isBest ? 'metric-chip__v--best' : ''}">${v.toFixed(4)}</span>
      </div>`;
    }).join('');

    // CV chips
    $('detail-cv').innerHTML = METRIC_KEYS.map((mk, i) => {
      const s = m.cv_summary[mk];
      return `<div class="metric-chip">
        <span class="metric-chip__k">${METRIC_LABELS[i]}</span>
        <span class="metric-chip__v">${s.mean.toFixed(4)}<small style="font-size:0.7em;font-family:var(--font-sans)"> ±${s.std.toFixed(4)}</small></span>
      </div>`;
    }).join('');

    // confusion matrix
    const cm = m.test_metrics.confusion_matrix;  // [[TN,FP],[FN,TP]]
    $('cm-tn').textContent = cm[0][0];
    $('cm-fp').textContent = cm[0][1];
    $('cm-fn').textContent = cm[1][0];
    $('cm-tp').textContent = cm[1][1];
    renderCM(cm, m.label);

    $('detail-panel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  function renderCM(cm, modelLabel) {
    const flat = cm.flat();
    const labels2d = ['TN','FP','FN','TP'];
    const bgColors = [
      'rgba(156,175,154,0.6)',   // TN — green-ish
      'rgba(163,77,85,0.5)',     // FP — red-ish
      'rgba(163,77,85,0.5)',     // FN — red-ish
      'rgba(23,76,60,0.75)',     // TP — dark green
    ];
    if (cmChart) cmChart.destroy();
    cmChart = new Chart($('cmChart').getContext('2d'), {
      type: 'bar',
      data: {
        labels: labels2d,
        datasets: [{
          data: flat,
          backgroundColor: bgColors,
          borderRadius: 6,
          borderWidth: 0,
        }]
      },
      options: {
        responsive: false,
        plugins: {
          legend: { display: false },
          title:  { display: false },
          tooltip: { callbacks: { label: ctx => ` ${labels2d[ctx.dataIndex]}: ${ctx.raw}` } },
        },
        scales: {
          y: { beginAtZero: true, grid: { color: 'rgba(0,0,0,0.05)' }, ticks: { font: { size: 10 } } },
          x: { ticks: { font: { size: 11 } } },
        }
      }
    });
  }

  /* ── E. CONCLUSION ── */
  function buildConclusion() {
    if (!summaryData) return;
    const bm = {};
    summaryData.best_by_metric.forEach(b => { bm[b.metric] = b; });

    const catboost = allModels.find(m => m.name === 'CatBoost');
    const cbROC   = catboost ? catboost.test_metrics.roc_auc : 0;
    const cbPR    = catboost ? catboost.test_metrics.pr_auc : 0;
    const cbF1    = catboost ? catboost.test_metrics.f1 : 0;
    const cbRec   = catboost ? catboost.test_metrics.recall : 0;

    // find how many metrics CatBoost leads
    let cbLeads = 0;
    METRIC_KEYS.forEach(mk => {
      const b = bm[mk];
      if (b && b.model === 'CatBoost') cbLeads++;
    });

    const cards = [
      {
        icon: '🎯',
        title: 'Highest Recall',
        body: `<span class="winner">${label(bm['recall'].model)}</span> achieved the highest recall
               of <strong>${bm['recall'].value.toFixed(4)}</strong>, meaning it identified the most
               true stroke cases relative to all actual positives.`,
      },
      {
        icon: '📊',
        title: 'Best PR-AUC',
        body: `<span class="winner">${label(bm['pr_auc'].model)}</span> achieved the highest PR-AUC
               of <strong>${bm['pr_auc'].value.toFixed(4)}</strong> — the most informative metric
               for imbalanced classification tasks.`,
      },
      {
        icon: '⚖️',
        title: 'Best F1-Score',
        body: `<span class="winner">${label(bm['f1'].model)}</span> achieved the best harmonic
               balance between precision and recall with an F1 of
               <strong>${bm['f1'].value.toFixed(4)}</strong>.`,
      },
      {
        icon: '🔬',
        title: 'CatBoost (Proposed)',
        body: `CatBoost achieved ROC-AUC <strong>${cbROC.toFixed(4)}</strong>, PR-AUC
               <strong>${cbPR.toFixed(4)}</strong>, Recall <strong>${cbRec.toFixed(4)}</strong>,
               and F1 <strong>${cbF1.toFixed(4)}</strong>. It ranked best in
               <strong>${cbLeads}</strong> of ${METRIC_KEYS.length} metrics and provides
               native categorical support and built-in SHAP explainability.`,
      },
    ];

    $('conclusion-grid').innerHTML = cards.map(c => `
      <div class="conclusion-card">
        <div class="conclusion-card__icon">${c.icon}</div>
        <h4>${c.title}</h4>
        <p>${c.body}</p>
      </div>`).join('');
  }

  /* ── NAV (mobile toggle) ── */
  function setupNav() {
    const toggle  = document.querySelector('.nav__toggle');
    const navList = document.getElementById('nav-list');
    if (!toggle || !navList) return;
    toggle.addEventListener('click', () => {
      const open = navList.classList.toggle('open');
      toggle.setAttribute('aria-expanded', String(open));
    });
    navList.querySelectorAll('a').forEach(a => {
      a.addEventListener('click', () => {
        navList.classList.remove('open');
        toggle.setAttribute('aria-expanded', 'false');
      });
    });
  }

  init();
})();
