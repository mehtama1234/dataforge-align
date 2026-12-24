/* DataForge Align Guide pages. Every number comes from the workbench's own endpoints. */
(function () {
  'use strict';
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var NW = '— · not wired';
  function esc(s) { return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function fmt(v, d) { return (v == null || isNaN(+v)) ? NW : (+v).toLocaleString('en-US', { maximumFractionDigits: d == null ? 2 : d, minimumFractionDigits: d == null ? 0 : d }); }
  function pct(v, d) { return (v == null || isNaN(+v)) ? NW : fmt(100 * v, d == null ? 2 : d) + ' %'; }

  /* One state machine for every data view: loading -> error(+retry) | empty | populated. */
  function load(el, req, render, emptyMsg) {
    el.setAttribute('aria-busy', 'true'); el.dataset.state = 'loading';
    el.innerHTML = '<div class="skel" role="status"><span class="sr">Loading</span></div>';
    return req().then(function (data) {
      var html = render(data);
      el.removeAttribute('aria-busy');
      if (html == null) { el.dataset.state = 'empty'; el.innerHTML = '<div class="notice ghostbox"><p>' + esc(emptyMsg) + '</p></div>'; return data; }
      el.dataset.state = 'populated'; el.innerHTML = html; return data;
    }, function (err) {
      el.removeAttribute('aria-busy'); el.dataset.state = 'error';
      el.innerHTML = '<div class="notice err-box" role="alert"><p><strong>Could not load.</strong> ' + esc(err.message) + '</p><button type="button" class="cta ghost" data-retry>Retry</button></div>';
      $('[data-retry]', el).addEventListener('click', function () { load(el, req, render, emptyMsg); });
      return null;
    });
  }
  function getJSON(url, opt) {
    return fetch(url, opt).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (b) {
        if (!r.ok) throw new Error('HTTP ' + r.status + (b && b.detail ? ' · ' + (typeof b.detail === 'string' ? b.detail : JSON.stringify(b.detail)) : ''));
        return b;
      });
    });
  }
  function postAudit(body) { return getJSON('/v1/audit/dataset', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) }); }

  function chrome() {
    var b = $('.menu-btn'), n = $('#nav');
    if (b && n) b.addEventListener('click', function () { var o = n.classList.toggle('open'); b.setAttribute('aria-expanded', String(o)); });
  }

  /* ---------- overview ---------- */
  function floorSVG(a, led, wide) {
    var lk = a && a.leakage;
    var row0 = [
      { variant: 'sheets', tag: 'D1', name: 'Datasets · preferences_raw + holdout_eval', href: '/guide/audit' },
      { variant: 'press', tag: 'X2', name: 'Dedup · SHA-256 + MinHash/LSH · dedup.py', href: '#audit' },
      { variant: 'tower', tag: 'L3', name: 'Leakage auditor · leakage.py', focus: true, href: '#audit' },
      { variant: 'flask', tag: 'P4', name: 'Preference audit · pref_audit.py', href: '#audit' }
    ];
    var row1 = [
      { variant: 'chip', tag: 'T5', name: 'CPU DPO sweep · trainer.py', href: '#ledger' },
      { variant: 'container', tag: 'H6', name: 'Hash-chained ledger · ledger.py', href: '#ledger' },
      { ghost: true, tag: 'G7', name: 'GPU LoRA run · no record', href: '/guide/evidence#gpu-run' }
    ];
    var leaders = wide ? [
      { n: 1, label: 'Leakage rate', value: lk ? pct(lk.leakage_rate) : NW, x: 30, y: 30, z: 98, dx: 70, dy: -100, len: 24 },
      { n: 2, label: 'Quarantined', value: lk ? fmt(lk.contaminated_count, 0) : NW, x: 72, y: 20, z: 110, dx: 120, dy: -50, len: 24 },
      { n: 3, label: 'Holdout indexed', value: lk ? fmt(lk.holdout_records_indexed, 0) : NW, x: 72, y: 50, z: 60, dx: 170, dy: -20, len: 24 }
    ] : null;
    return Guide.floor({ cols: 4, G: 96, rows: [row0, row1], leaders: leaders, padL: 16, padR: 16, padTop: 150, extraR: wide ? 230 : 0,
      alt: 'Scale model of the DataForge Align pipeline: datasets, dedup, leakage auditor in rust, preference audit, CPU DPO sweep, ledger and a ghost GPU run.' });
  }
  function legendHTML(a, led) {
    var lk = a && a.leakage, li = [
      ['D1', 'Datasets'], ['X2', 'Dedup' + (a ? ' · ' + fmt(a.dedup.exact_duplicates_removed + a.dedup.near_duplicates_removed, 0) + ' removed' : '')],
      ['L3', 'Leakage auditor · focus', 1], ['P4', 'Preference audit' + (a ? ' · ' + fmt(a.dropped_by_preference_audit.length, 0) + ' dropped' : '')],
      ['T5', 'CPU DPO sweep'], ['H6', 'Ledger' + (led ? ' · ' + fmt(led.entry_count, 0) + ' entries' : '')], ['G7', 'GPU LoRA run · ' + NW]
    ].map(function (x) { return '<li' + (x[2] ? ' class="focus"' : '') + '><span class="tg">' + x[0] + '</span><span>' + esc(x[1]) + '</span></li>'; });
    li.push('<li class="focus"><span class="tg">①</span><span>Leakage rate ' + (lk ? pct(lk.leakage_rate) : NW) + '</span></li>');
    li.push('<li class="focus"><span class="tg">②</span><span>Quarantined ' + (lk ? fmt(lk.contaminated_count, 0) : NW) + '</span></li>');
    li.push('<li class="focus"><span class="tg">③</span><span>Holdout indexed ' + (lk ? fmt(lk.holdout_records_indexed, 0) : NW) + '</span></li>');
    return li.join('');
  }
  function auditTiles(a) {
    if (!a || !a.raw_count) return null;
    var t = [
      ['Raw records', fmt(a.raw_count, 0), 'preference pairs'],
      ['Duplicates removed', fmt(a.dedup.exact_duplicates_removed, 0) + ' + ' + fmt(a.dedup.near_duplicates_removed, 0), 'exact + near · ' + pct(a.dedup.duplicate_rate)],
      ['Leaks quarantined', fmt(a.leakage.contaminated_count, 0), 'leakage ' + pct(a.leakage.leakage_rate)],
      ['Pref-audit drops', fmt(a.dropped_by_preference_audit.length, 0), 'flips, collisions, truncations'],
      ['Length bias r', fmt(a.preference.length_preference_correlation, 4), 'chosen vs rejected'],
      ['Clean retained', fmt(a.cleaned_count, 0), pct(a.retention_rate) + ' of raw']
    ];
    return '<div class="tiles">' + t.map(function (x) { return '<div class="tile"><p class="eyebrow">' + esc(x[0]) + '</p><div class="v">' + esc(x[1]) + '</div><div class="u">' + esc(x[2]) + '</div></div>'; }).join('') + '</div>';
  }
  function ledgerTable(d) {
    if (!d || !d.entries || !d.entries.length) return null;
    var rows = d.entries.map(function (e) {
      return '<tr><td>' + esc(e.entry_id) + '</td><td>' + esc(e.run_mode) + '</td><td class="n">' + fmt(e.best_beta) + '</td>' +
        '<td class="n">' + pct(e.uncleaned_holdout_win_rate) + ' → ' + pct(e.cleaned_holdout_win_rate) + '</td><td class="n">' + fmt(100 * e.win_rate_delta, 2) + ' pp</td>' +
        '<td class="n">' + fmt(e.kl_divergence, 4) + '</td><td><code>' + esc(String(e.entry_hash).slice(0, 12)) + '…</code></td></tr>';
    }).join('');
    return '<p class="cap">Chain ' + (d.chain_valid ? 'verified' : '<strong>broken</strong>: ' + esc(d.verification_errors.join('; '))) + ' · ' + fmt(d.entry_count, 0) + ' entr' + (d.entry_count === 1 ? 'y' : 'ies') + ' · ' + esc(d.ledger_path) + '</p>' +
      '<div class="tbl-wrap"><table><caption class="sr">Ledger entries from /v1/ledger</caption><thead><tr><th scope="col">Entry</th><th scope="col">Run mode</th><th scope="col">Best β</th><th scope="col">Holdout win-rate</th><th scope="col">Δ</th><th scope="col">KL</th><th scope="col">Entry hash</th></tr></thead><tbody>' + rows + '</tbody></table></div>';
  }
  function overviewPage() {
    var fig = $('#floor'), leg = $('#legend'), tb = $('#tb'), state = { a: null, l: null };
    function wide() { return window.matchMedia('(min-width:1200px)').matches; }
    function draw() { fig.innerHTML = floorSVG(state.a, state.l, wide()); leg.innerHTML = legendHTML(state.a, state.l); }
    function title(h, l) {
      tb.innerHTML = Guide.svg('titleblock', { w: 440, dwg: 'DF-01 PIPELINE', rev: h && h.version ? 'v' + h.version : NW, scale: '1 : MODULE',
        status: h ? String(h.status).toUpperCase() + (l ? ' · ' + (l.chain_valid ? 'CHAIN OK' : 'CHAIN BROKEN') : '') : 'OFFLINE' });
    }
    function refresh() {
      var hp = getJSON('/health').catch(function () { return null; });
      load($('#audit-body'), function () { return postAudit({}); }, function (d) { state.a = d; draw(); return auditTiles(d); },
        'The default dataset is empty: no records to audit.').then(function (d) { if (!d) { state.a = null; draw(); } });
      var lp = load($('#ledger-body'), function () { return getJSON('/v1/ledger'); }, function (d) { state.l = d; draw(); return ledgerTable(d); },
        'The ledger has no entries yet. Run dataforge-align train-smoke to append one.');
      Promise.all([hp, lp]).then(function (r) { title(r[0], r[1]); });
    }
    draw(); title(null, null); refresh();
    $('#refresh').addEventListener('click', refresh);
    var mq = window.matchMedia('(min-width:1200px)'); if (mq.addEventListener) mq.addEventListener('change', draw);
  }

  /* ---------- hygiene audit ---------- */
  function funnel(a) {
    var stages = [['Raw', a.raw_count], ['After dedup', a.dedup.unique_records], ['After leakage', a.dedup.unique_records - a.leakage.contaminated_count, 1], ['Clean', a.cleaned_count]];
    var max = Math.max(a.raw_count, 1);
    return '<div class="kvfig">' + stages.map(function (x) {
      var h = Math.max(6, Math.round(140 * x[1] / max));
      return '<figure' + (x[2] ? ' class="focus"' : '') + '>' + Guide.svg('block', { a: 64, b: 48, h: h, focus: !!x[2], sx: 3, sy: 2, sz: 1, alt: x[0] + ' ' + fmt(x[1], 0) + ' records' }) + '<figcaption>' + esc(x[0]) + '<br>' + fmt(x[1], 0) + '</figcaption></figure>';
    }).join('') + '</div>';
  }
  function auditResult(a) {
    if (!a || !a.raw_count) return null;
    var byType = a.leakage.counts_by_type || {}, p = a.preference;
    var cells = [
      ['Exact duplicates', fmt(a.dedup.exact_duplicates_removed, 0)], ['Near duplicates', fmt(a.dedup.near_duplicates_removed, 0)],
      ['Duplicate rate', pct(a.dedup.duplicate_rate)], ['Leakage rate', pct(a.leakage.leakage_rate)],
      ['Leaks by type', Object.keys(byType).length ? Object.keys(byType).map(function (k) { return esc(k) + ' ' + fmt(byType[k], 0); }).join(' · ') : 'none'],
      ['Label flips', fmt(p.suspected_label_flip_count, 0)], ['Collisions', fmt(p.collision_count, 0)], ['Empty / truncated', fmt(p.empty_or_truncated_count, 0)],
      ['Length bias r', fmt(p.length_preference_correlation, 4)], ['Clean retained', fmt(a.cleaned_count, 0) + ' · ' + pct(a.retention_rate)]
    ];
    return '<div class="sheet">' + funnel(a) + '<div class="figfoot"><p class="cap">FIG. 2 — Records surviving each stage, drawn to one vertical scale (' + fmt(a.raw_count, 0) + ' raw). Rust: what remains after the leakage quarantine.</p></div></div>' +
      '<dl class="kvd" style="margin-top:24px">' + cells.map(function (c) { return '<div><dt>' + c[0] + '</dt><dd>' + c[1] + '</dd></div>'; }).join('') + '</dl>' +
      '<p class="cap" style="margin-top:16px">Cleaned set SHA-256 <code>' + esc(a.cleaned_dataset_sha256) + '</code></p>';
  }
  function auditPage() {
    var f = $('#auditform'), out = $('#run-body'), status = $('#audit-status');
    function body() {
      var o = {}; Array.prototype.forEach.call(f.elements, function (el) { if (!el.name) return; o[el.name] = el.type === 'number' ? +el.value : el.value === 'true'; }); return o;
    }
    f.addEventListener('submit', function (e) {
      e.preventDefault();
      var np = f.elements.num_perm, lb = f.elements.lsh_bands;
      np.setCustomValidity(''); lb.setCustomValidity('');
      if (np.checkValidity() && lb.checkValidity() && (+np.value) % (+lb.value) !== 0) lb.setCustomValidity('Permutations must divide evenly by bands.');
      var bad = Array.prototype.filter.call(f.elements, function (el) { return el.willValidate && !el.checkValidity(); });
      Array.prototype.forEach.call(f.elements, function (el) { if (el.willValidate) el.setAttribute('aria-invalid', String(!el.checkValidity())); });
      if (bad.length) { status.textContent = 'Fix the highlighted field · nothing sent.' + (bad[0].validationMessage ? ' ' + bad[0].validationMessage : ''); bad[0].focus(); return; }
      status.textContent = 'Sent to POST /v1/audit/dataset.';
      load(out, function () { return postAudit(body()); }, auditResult, 'The audit returned no records.');
    });
  }

  /* ---------- evidence ---------- */
  function cite(x) { return '<li><span class="cite">' + esc(x.file) + ':' + x.line + '</span><br><code>' + esc(x.text) + '</code></li>'; }
  function evidenceHTML(d) {
    if (!d || !d.catches || !d.catches.length) return null;
    return '<div class="ev">' + d.catches.map(function (c, i) {
      return '<article class="card" id="' + esc(c.id) + '"><p class="eyebrow">Catch ' + (i + 1) + '</p><h3>' + esc(c.title) + '</h3>' +
        '<p class="eyebrow">README says</p><ul>' + c.claim.map(cite).join('') + '</ul>' +
        '<p class="eyebrow">Code does</p><ul>' + c.code.map(cite).join('') + '</ul>' +
        '<blockquote>' + esc(c.fact) + '</blockquote></article>';
    }).join('') + '</div>';
  }
  function evidencePage() {
    var el = $('#ev-body');
    load(el, function () { return getJSON('/guide/api/evidence'); }, evidenceHTML, 'No catches found: README and code agree on every checked claim.')
      .then(function (d) { if (!d && /404/.test(el.textContent)) el.innerHTML = '<div class="hatch"><span class="ghostline">' + NW + '</span><p>The source tree is not next to this install, so README and code cannot be compared here. Run the workbench from a checkout.</p></div>'; });
  }

  document.addEventListener('DOMContentLoaded', function () {
    chrome();
    var pg = document.body.dataset.page;
    ({ overview: overviewPage, audit: auditPage, evidence: evidencePage }[pg] || function () {})();
    document.documentElement.setAttribute('data-ready', pg);
  });
})();
