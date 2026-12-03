/* LayerSpace figures: every plot draws in the browser from the numbers embedded in its page.
   One grammar: stronger blue = more alike (smaller angle, larger affinity excess); hue = category; dashed = reference. */
'use strict';
const FIG = {};
const STATE = {};
const DRAWN = new Set();
const DATA = {};

function merge(a, b) {
  const o = Object.assign({}, a);
  for (const k of Object.keys(b || {})) {
    o[k] = (b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a && a[k] && typeof a[k] === 'object') ? merge(a[k], b[k]) : b[k];
  }
  return o;
}
function TH() {
  const s = getComputedStyle(document.documentElement), g = k => s.getPropertyValue(k).trim();
  const dark = s.getPropertyValue('color-scheme').trim() === 'dark';
  return {dark, surface: g('--surface'), ink: g('--ink'), ink2: g('--ink-2'), muted: g('--muted'), grid: g('--grid'), axis: g('--axis'),
    neutral: g('--neutral'), mid: g('--mid'), S: [1, 2, 3, 4, 5, 6, 7, 8].map(i => g('--s' + i))};
}
const FONT = 'Inter, system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif';
function AX(extra) {
  const t = TH();
  return merge({gridcolor: t.grid, linecolor: t.axis, zerolinecolor: t.axis, tickcolor: t.axis, ticks: 'outside', ticklen: 4,
    automargin: true, showline: true, title: {font: {size: 12.5, color: t.ink2}, standoff: 6}, tickfont: {size: 11, color: t.ink2}}, extra || {});
}
function L(extra) {
  const t = TH();
  return merge({paper_bgcolor: t.surface, plot_bgcolor: t.surface, font: {family: FONT, size: 12, color: t.ink2},
    margin: {l: 58, r: 16, t: 30, b: 48}, xaxis: AX(), yaxis: AX(), showlegend: false,
    legend: {orientation: 'h', x: 0, y: 1.12, font: {size: 12, color: t.ink2}, bgcolor: 'rgba(0,0,0,0)'},
    hoverlabel: {font: {family: FONT, size: 12}}, hovermode: 'closest', height: 380}, extra || {});
}
const CONFIG = {displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d', 'toggleSpikelines']};
function seq() {   // magnitude ramp; index 1 = strongest
  return TH().dark
    ? [[0, '#1f2226'], [0.2, '#143a6a'], [0.4, '#1c5cab'], [0.6, '#3987e5'], [0.8, '#86b6ef'], [1, '#d9e8fb']]
    : [[0, '#f6f9fd'], [0.15, '#d7e7fb'], [0.3, '#a9cbf4'], [0.45, '#6da7ec'], [0.6, '#3987e5'], [0.75, '#256abf'], [0.9, '#184f95'], [1, '#0d366b']];
}
function div() {
  const t = TH();
  return t.dark
    ? [[0, '#e66767'], [0.25, '#9a3f3f'], [0.5, t.mid], [0.75, '#1c5cab'], [1, '#86b6ef']]
    : [[0, '#a8322f'], [0.25, '#e98a87'], [0.5, t.mid], [0.75, '#86b6ef'], [1, '#184f95']];
}
const ANG = 1.5708;     // every angle axis runs 0 .. pi/2 rad
function angAxis(title, extra) { return AX(merge({title: {text: title}, range: [0, ANG], tickvals: [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5], ticktext: ['0', '0.25', '0.5', '0.75', '1.0', '1.25', '1.5']}, extra || {})); }
function f2(v) { return v == null ? 'n/a' : Number(v).toFixed(2); }
function f3(v) { return v == null ? 'n/a' : Number(v).toFixed(3); }
function pct(v) { return v == null ? 'n/a' : (100 * v).toFixed(0) + '%'; }
function cbar(title, extra) { const t = TH(); return merge({title: {text: title, side: 'right', font: {size: 12, color: t.ink2}}, thickness: 12, len: 0.9, outlinewidth: 0, tickfont: {size: 11, color: t.ink2}}, extra || {}); }
function sub(el, n, cls) {   // n child plot divs inside el (created once)
  if (el.dataset.sub !== String(n)) {
    el.innerHTML = '';
    for (let i = 0; i < n; i++) { const d = document.createElement('div'); d.className = cls || 'cellplot'; el.appendChild(d); }
    el.dataset.sub = String(n);
  }
  return Array.from(el.children);
}
function gridCells(el, titles, cols, span) {   // a responsive grid of titled plot cells; `span` lists cells that take a whole row
  if (el.dataset.grid !== titles.join('|')) {
    el.innerHTML = '';
    const g = document.createElement('div'); g.className = 'figgrid'; g.style.gridTemplateColumns = window.innerWidth < 760 ? '1fr' : `repeat(${cols}, minmax(0, 1fr))`;
    titles.forEach((t, i) => { const w = document.createElement('div'); if ((span || []).includes(i)) w.style.gridColumn = '1 / -1';
      w.innerHTML = `<div class="celltitle">${t}</div><div class="cellplot"></div>`; g.appendChild(w); });
    el.appendChild(g); el.dataset.grid = titles.join('|');
  }
  return Array.from(el.querySelectorAll('.cellplot'));
}
function hline(y, x0, x1, color, dash, xref, yref) { return {type: 'line', x0, x1, y0: y, y1: y, xref: xref || 'x', yref: yref || 'y', line: {color, width: 1.3, dash: dash || 'dash'}}; }
function legendOnly(name, color, extra) { return merge({x: [null], y: [null], type: 'scatter', mode: 'lines', name, line: {color, width: 2}, hoverinfo: 'skip', showlegend: true}, extra || {}); }

/* ======================================================================= Stage 1 */

FIG['s1-excess'] = (el, d, c) => {
  const t = TH(), n = d.nets.length, S = d.sites.length, L_ = n * S;
  const bySite = c.order === 'site';
  const order = [];
  if (bySite) { for (let s = 0; s < S; s++) for (let a = 0; a < n; a++) order.push(a * S + s); }
  else { for (let a = 0; a < n; a++) for (let s = 0; s < S; s++) order.push(a * S + s); }
  const lab = order.map(i => d.sites[i % S] + ' · ' + d.nets[Math.floor(i / S)]);
  const z = order.map(i => order.map(j => d.z[i][j]));
  const blocks = bySite ? S : n, size = bySite ? n : S, shapes = [];
  for (let b = 1; b < blocks; b++) {
    const p = b * size - 0.5;
    shapes.push({type: 'line', x0: p, x1: p, y0: -0.5, y1: L_ - 0.5, line: {color: t.surface, width: 1}});
    shapes.push({type: 'line', y0: p, y1: p, x0: -0.5, x1: L_ - 0.5, line: {color: t.surface, width: 1}});
  }
  const tv = [], tt = [];
  for (let b = 0; b < blocks; b++) { tv.push(b * size + (size - 1) / 2); tt.push(bySite ? d.sites[b] : d.nets[b]); }
  const idx = order.map((_, k) => k);
  const narrow = el.clientWidth < 600;
  const ax = {tickvals: tv, ticktext: narrow ? tt.map((x, i) => (i % 2 ? '' : x)) : tt, showgrid: false, ticks: '', range: [-0.5, L_ - 0.5], tickfont: {size: narrow ? 8 : bySite ? 11 : 9.5}, zeroline: false};
  Plotly.react(el, [{type: 'heatmap', z, x: idx, y: idx, hovertemplate: 'excess %{z:.3f}<extra></extra>', colorscale: seq(), zmin: 0, zmax: d.zmax,
    colorbar: cbar('affinity excess over the permutation reference')}],
    L({height: Math.min(760, Math.max(380, el.clientWidth * 0.86)), margin: narrow ? {l: 40, r: 4, t: 10, b: 60} : {l: 78, r: 10, t: 10, b: 70},
      xaxis: AX(merge(ax, {title: {text: bySite ? 'site blocks; within each block the 23 networks in roster order' : 'network blocks; within each block the 12 sites, stem to last'}, tickangle: bySite ? 0 : -60})),
      yaxis: AX(merge(ax, {autorange: false, range: [L_ - 0.5, -0.5], scaleanchor: 'x', title: {text: ''}})), shapes}), CONFIG);
  el.__labels = lab;   // the line under the plot names the two layers under the pointer
  if (!el.__hoverBound) {
    el.__hoverBound = true;
    el.on('plotly_hover', ev => {
      const p = ev.points[0]; const box = el.parentElement.querySelector('.hoverline');
      if (box) box.textContent = `${el.__labels[p.y]}  ×  ${el.__labels[p.x]}: affinity excess ${Number(p.z).toFixed(3)}`;
    });
  }
};

FIG['s1-close'] = (el, d, c) => {
  const t = TH(), ratio = c.y === 'ratio';
  const titles = d.types.map(ty => `${ty.name} <span style="font-weight:500;color:var(--muted)">(${ty.n} pair${ty.n > 1 ? 's' : ''})</span>`);
  const cells = gridCells(el, titles, 4);
  const xs = d.sites.map((_, i) => i);
  d.types.forEach((ty, k) => {
    const tr = [];
    if (!ratio) {
      tr.push({x: xs.concat(xs.slice().reverse()), y: ty.band_hi.concat(ty.band_lo.slice().reverse()), type: 'scatter', fill: 'toself', mode: 'lines',
        line: {width: 0}, fillcolor: t.dark ? 'rgba(235,104,52,0.20)' : 'rgba(235,104,52,0.16)', hoverinfo: 'skip', name: 'adjacent-step band'});
    }
    const pairs = ty.pairs.filter(p => !p.init).concat(ty.pairs.filter(p => p.init));
    for (const p of pairs) {
      tr.push({x: xs, y: ratio ? p.ratio : p.angle, type: 'scatter', mode: 'lines', line: {color: p.init ? t.S[6] : t.S[0], width: p.init ? 2 : 1.1},
        opacity: p.init ? 1 : (ty.pairs.length > 20 ? 0.45 : 0.8), name: p.a + ' / ' + p.b,
        hovertemplate: `${p.a} / ${p.b}<br>%{text}: ${ratio ? 'ratio %{y:.2f}' : '%{y:.3f} rad'}<extra></extra>`, text: d.sites});
    }
    const shapes = [];
    if (!ratio) {
      tr.push({x: xs, y: ty.perm, type: 'scatter', mode: 'lines', line: {color: t.ink2, width: 1.4, dash: 'dash'}, hovertemplate: 'permutation reference %{y:.3f} rad<extra></extra>'});
      tr.push({x: xs, y: ty.cls, type: 'scatter', mode: 'lines', line: {color: t.ink2, width: 1.4, dash: 'dot'}, hovertemplate: 'within-class reference %{y:.3f} rad<extra></extra>'});
    } else shapes.push(hline(1, -0.5, 11.5, t.S[1], 'dash'));
    const first = k % 4 === 0;
    Plotly.react(cells[k], tr, L({height: 250, margin: {l: first ? 52 : 40, r: 6, t: 6, b: 54}, shapes,
      xaxis: AX({tickvals: xs, ticktext: d.sites, tickangle: -60, range: [-0.4, 11.4], tickfont: {size: 9.5}, title: {text: 'site'}}),
      yaxis: ratio ? AX({type: 'log', range: [Math.log10(0.25), Math.log10(16)], tickvals: [0.25, 0.5, 1, 2, 4, 8, 16], ticktext: ['¼', '½', '1', '2', '4', '8', '16'], title: {text: first ? 'same-site angle ÷ adjacent step' : ''}})
        : angAxis(first ? 'same-site angle (rad)' : '')}), CONFIG);
  });
};

FIG['s1-nearest'] = (el, d, c) => {
  const t = TH(), S = d.sites.length, xs = d.sites.map((_, i) => i);
  const titles = d.types.map(ty => `${ty.name} <span style="font-weight:500;color:var(--muted)">(${ty.n})</span>`);
  const cells = gridCells(el, titles, 4);
  d.types.forEach((ty, k) => {
    const first = k % 4 === 0;
    Plotly.react(cells[k], [
      {type: 'heatmap', z: ty.share, x: xs, y: xs, colorscale: seq(), zmin: 0, zmax: 1, showscale: k === d.types.length - 1,
        colorbar: cbar('share of queries', {len: 0.8, x: 1.08}), xaxis: 'x', yaxis: 'y',
        hovertemplate: 'query site %{y}<br>nearest site %{x}<br>share %{z:.2f}<extra></extra>'},
      {type: 'bar', orientation: 'h', x: ty.med, y: xs, xaxis: 'x2', yaxis: 'y', marker: {color: t.S[0]}, width: 0.55,
        hovertemplate: 'query site %{y}: median nearest angle %{x:.3f} rad<extra></extra>'}],
      L({height: 270, margin: {l: first ? 52 : 40, r: 8, t: 6, b: 56},
        shapes: [{type: 'line', x0: -0.5, y0: -0.5, x1: S - 0.5, y1: S - 0.5, xref: 'x', yref: 'y', line: {color: t.S[1], width: 1, dash: 'dot'}}],
        xaxis: AX({domain: [0, 0.68], tickvals: xs, ticktext: d.sites, tickangle: -60, tickfont: {size: 9}, title: {text: 'nearest site'}, showgrid: false, range: [-0.5, S - 0.5]}),
        xaxis2: AX({domain: [0.74, 1], range: [0, ANG], tickvals: [0, 0.75, 1.5], title: {text: 'rad'}, tickfont: {size: 9}}),
        yaxis: AX({tickvals: xs, ticktext: first ? d.sites : d.sites.map(() => ''), autorange: false, range: [S - 0.5, -0.5], tickfont: {size: 9}, showgrid: false,
          title: {text: first ? 'query site' : ''}})}), CONFIG);
  });
};

FIG['s1-ident'] = (el, d, c) => {
  const t = TH(), within = c.depth === 'within';
  const cells = gridCells(el, [within ? 'Depth identification, within one site, by pair type' : 'Depth identification, exact site, by pair type',
    'Recipe identification by query recipe'], 2);
  const refShapes = (n, refT, refH) => { const out = [];
    for (let x = 0; x < n; x++) [[x - 0.19, refT[x]], [x + 0.19, refH[x]]].forEach(([c, y]) => out.push({type: 'line', x0: c - 0.17, x1: c + 0.17, y0: y, y1: y, line: {color: t.ink, width: 2.6}}));
    return out; };
  let refName = '';
  const bars = (labels, trunk, head, refT, refH, halfT, halfH, ntxt) => {
    const xs = labels.map((_, i) => i), w = 0.36, tr = [];
    tr.push({type: 'bar', x: xs.map(x => x - 0.19), y: trunk, width: w, name: 'trunk queries (stem to b9)', marker: {color: t.S[0]}, customdata: labels.map((l, i) => [l, ntxt.trunk[i]]),
      hovertemplate: '%{customdata[0]}<br>trunk: %{y:.2f} (%{customdata[1]})<extra></extra>', showlegend: true});
    tr.push({type: 'bar', x: xs.map(x => x + 0.19), y: head, width: w, name: 'head queries (pool, last)', marker: {color: t.S[2]}, customdata: labels.map((l, i) => [l, ntxt.head[i]]),
      hovertemplate: '%{customdata[0]}<br>head: %{y:.2f} (%{customdata[1]})<extra></extra>', showlegend: true});
    tr.push(legendOnly(refName, t.ink, {line: {color: t.ink, width: 2.6}}));
    const hx = [], hy = [];
    xs.forEach(x => { (halfT[x] || []).forEach((v, k) => { hx.push(x - 0.19 + (k - 2.5) * 0.04); hy.push(v); }); (halfH[x] || []).forEach((v, k) => { hx.push(x + 0.19 + (k - 2.5) * 0.04); hy.push(v); }); });
    tr.push({type: 'scatter', mode: 'markers', x: hx, y: hy, marker: {size: 5, color: t.surface, line: {width: 1.2, color: t.ink}}, name: 'split halves (6)', showlegend: true,
      hovertemplate: 'half-probe value %{y:.2f}<extra></extra>'});
    return tr;
  };
  const D = d.depth, key = within ? 'w1' : 'exact';
  refName = 'chance';
  Plotly.react(cells[0], bars(D.types, D.trunk[key], D.head[key], D.types.map(() => D.chance[key].trunk), D.types.map(() => D.chance[key].head), D.halves.trunk[key], D.halves.head[key],
      {trunk: D.n_q.trunk.map(n => n + ' queries'), head: D.n_q.head.map(n => n + ' queries')}),
    L({height: 400, showlegend: true, legend: {y: 1.16}, margin: {l: 56, r: 10, t: 40, b: 110}, barmode: 'overlay',
      shapes: refShapes(D.types.length, D.types.map(() => D.chance[key].trunk), D.types.map(() => D.chance[key].head)),
      xaxis: AX({tickvals: D.types.map((_, i) => i), ticktext: D.types.map((x, i) => `${x} (${D.n_pairs[i]})`), tickangle: -35, tickfont: {size: 10.5}}),
      yaxis: AX({range: [0, 1.04], title: {text: within ? 'share of queries, nearest site within one' : 'share of queries, nearest site exact'}, tickformat: '.0%'})}), CONFIG);
  const R = d.recipe;
  refName = 'shuffled-twin reference';
  Plotly.react(cells[1], bars(R.recipes, R.trunk, R.head, R.shuf_trunk, R.shuf_head, R.halves.trunk, R.halves.head, {trunk: R.recipes.map(() => R.n_q.trunk + ' queries'), head: R.recipes.map(() => R.n_q.head + ' queries')}),
    L({height: 400, showlegend: true, legend: {y: 1.16}, margin: {l: 56, r: 10, t: 40, b: 110}, barmode: 'overlay',
      shapes: [hline(R.uniform, -0.5, R.recipes.length - 0.5, t.S[1], 'dot')].concat(refShapes(R.recipes.length, R.shuf_trunk, R.shuf_head)),
      xaxis: AX({tickvals: R.recipes.map((_, i) => i), ticktext: R.recipes.map(r => `${r}`), tickangle: -35, tickfont: {size: 10.5}, title: {text: 'query recipe (20 trunk and 4 head queries each)'}}),
      yaxis: AX({range: [0, 1.04], title: {text: 'share of queries, twin nearest'}, tickformat: '.0%'})}), CONFIG);
};

FIG['s1-h2h'] = (el, d, c) => {
  const t = TH(), names = d.rows.map(r => r.label), ys = names.map((_, i) => i);
  const panels = [
    {key: ['ratio_trunk', 'ratio_head'], names: ['trunk sites', 'head sites'], title: 'Closeness ratio, trained twins (dashed: one adjacent step)', range: [0, 2.6], ref: 1, fmt: '.2f'},
    {key: ['d_twin', 'd_other'], names: ['trained twins', 'other classifier recipe'], title: 'Depth identification, exact site (dashed: chance 1/12)', range: [0, 1], ref: 1 / 12, fmt: '.0%'},
    {key: ['r_trunk', 'r_head'], names: ['trunk queries', 'head queries'], title: 'Recipe identification (dashed: uniform 12/264)', range: [0, 1], ref: d.uniform, fmt: '.0%'},
    {key: ['agree_depth', 'agree_recipe'], names: ['depth winners', 'recipe winners'], title: 'Same winner as the primary', range: [0, 1.02], ref: null, fmt: '.0%'}];
  const cells = gridCells(el, panels.map(p => p.title), 2);
  panels.forEach((p, k) => {
    const tr = p.key.map((kk, j) => ({type: 'scatter', mode: 'markers', x: d.rows.map(r => r[kk]), y: ys, name: p.names[j],
      marker: {size: 9, color: j ? t.surface : t.S[0], symbol: j ? 'diamond' : 'circle', line: {width: 1.8, color: j ? t.S[1] : t.S[0]}},
      hovertemplate: `%{text}<br>${p.names[j]}: %{x:${p.fmt}}<extra></extra>`, text: names, showlegend: true}));
    const shapes = d.groups.map(g => ({type: 'line', x0: 0, x1: 1, xref: 'paper', y0: g - 0.5, y1: g - 0.5, line: {color: t.axis, width: 1}}));
    if (p.ref != null) shapes.push({type: 'line', x0: p.ref, x1: p.ref, y0: -0.5, y1: names.length - 0.5, line: {color: t.ink2, dash: 'dash', width: 1.2}});
    Plotly.react(cells[k], tr, L({height: 420, showlegend: true, legend: {y: 1.09}, margin: {l: 196, r: 14, t: 30, b: 40}, shapes,
      xaxis: AX({range: p.range, tickformat: p.fmt === '.0%' ? '.0%' : ''}),
      yaxis: AX({tickvals: ys, ticktext: names, autorange: false, range: [names.length - 0.5, -0.5], tickfont: {size: 11}})}), CONFIG);
  });
};

FIG['s1-spear'] = (el, d, c) => {
  const t = TH(), M = d.strata[c.stratum], n = d.names.length, narrow = el.clientWidth < 600;
  const ann = [];
  if (!narrow) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) ann.push({x: j, y: i, text: M[i][j].toFixed(2), showarrow: false, font: {size: 10, color: M[i][j] > 0.93 ? '#ffffff' : t.ink}});
  Plotly.react(el, [{type: 'heatmap', z: M, x: d.names.map((_, i) => i), y: d.names.map((_, i) => i), colorscale: seq(), zmin: 0.7, zmax: 1,
    colorbar: cbar('Spearman correlation'), hovertemplate: '%{customdata}<br>Spearman %{z:.3f}<extra></extra>',
    customdata: d.names.map(a => d.names.map(b => a + ' vs ' + b))}],
    L({height: narrow ? 420 : 600, margin: narrow ? {l: 90, r: 4, t: 10, b: 90} : {l: 200, r: 10, t: 10, b: 110}, annotations: ann,
      xaxis: AX({tickvals: d.names.map((_, i) => i), ticktext: d.short, tickangle: -45, showgrid: false, ticks: '', tickfont: {size: narrow ? 9 : 11}}),
      yaxis: AX({tickvals: d.names.map((_, i) => i), ticktext: narrow ? d.short : d.names, autorange: 'reversed', showgrid: false, ticks: '', scaleanchor: 'x', tickfont: {size: narrow ? 9 : 11}})}), CONFIG);
};

function pathPanels(el, d, c, panels, colorOf, legend) {
  const t = TH(), narrow = el.clientWidth < 760, tr = [], lay = {}, ann = [];
  const hl = c.highlight && c.highlight !== 'none' ? c.highlight : null;
  panels.forEach((p, k) => {
    const xa = 'x' + (k ? k + 1 : ''), ya = 'y' + (k ? k + 1 : '');
    const one = panels.length === 1;
    const dom = one ? {x: [0, 1], y: [0, 1]} : narrow ? {x: [0, 1], y: k ? [0, 0.46] : [0.54, 1]} : {x: k ? [0.53, 1] : [0, 0.47], y: [0, 1]};
    lay['xaxis' + (k ? k + 1 : '')] = AX({domain: dom.x, anchor: ya, title: {text: p.xt}, zeroline: false});
    lay['yaxis' + (k ? k + 1 : '')] = AX({domain: dom.y, anchor: xa, title: {text: p.yt}, zeroline: false, scaleanchor: xa});
    ann.push({text: p.title, x: (dom.x[0] + dom.x[1]) / 2, y: dom.y[1] + 0.005, xref: 'paper', yref: 'paper', yanchor: 'bottom', showarrow: false, font: {size: 12, color: t.ink}});
    d.nets.forEach((net, i) => {
      const on = !hl || hl === d.group[i];
      const pts = d.chains[i].map(j => p.xy[j]);
      tr.push({type: 'scatter', mode: 'lines+markers', x: pts.map(q => q[0]), y: pts.map(q => q[1]), xaxis: xa, yaxis: ya,
        line: {color: on ? colorOf(i) : t.axis, width: on && hl ? 2.2 : 1.3}, opacity: on ? 0.95 : 0.45,
        marker: {size: d.chains[i].map((_, s) => s === 0 ? 9 : 4), symbol: d.chains[i].map((_, s) => s === 0 ? 'circle-open' : 'circle'), color: on ? colorOf(i) : t.axis},
        text: d.siteNames[i].map(s => net + ' · ' + s), hovertemplate: '%{text}<extra></extra>', showlegend: false});
    });
  });
  legend.forEach(([name, col]) => tr.push(legendOnly(name, col)));
  Plotly.react(el, tr, L(merge({height: panels.length === 1 ? (narrow ? 460 : 620) : (narrow ? 860 : 520), showlegend: true, legend: {y: -0.12, x: 0}, margin: {l: 50, r: 10, t: 26, b: 40}, annotations: ann}, lay)), CONFIG);
}

FIG['s1-path'] = (el, d, c) => {
  const t = TH(), col = k => ({classifier: t.S[0], autoencoder: t.S[1], untrained: t.S[2], 'random labels': t.neutral})[k];
  pathPanels(el, d, c, [
    {xy: d.mds, title: `<b>Classical MDS</b> · keeps ${(100 * d.mds_share).toFixed(0)}% of squared distance`, xt: 'MDS 1 (chord)', yt: 'MDS 2 (chord)'},
    {xy: d.joint, title: `<b>Joint readout</b> · diffusion coordinates 1 and 2`, xt: `λ₁ψ₁ (λ₁ = ${d.lams[0].toFixed(3)})`, yt: `λ₂ψ₂ (λ₂ = ${d.lams[1].toFixed(3)})`}],
    i => col(d.kind[i]), [['classifier', t.S[0]], ['autoencoder', t.S[1]], ['untrained', t.S[2]], ['random labels', t.neutral], ['○ = stem (first site)', t.axis]]);
};

FIG['s1-joint'] = (el, d, c) => {
  const t = TH();
  const cells = gridCells(el, ['Eigenvalues of the lazy walk over layers, and the gap after each mode', `Mode ${c.mode} over (network, site)`], 2);
  const ks = d.eig.map((_, i) => i);
  const gaps = d.eig.slice(0, -1).map((v, i) => v - d.eig[i + 1]);
  Plotly.react(cells[0], [
    {type: 'scatter', mode: 'markers', x: ks, y: d.eig, marker: {size: 7, color: t.S[0]}, name: 'eigenvalue', hovertemplate: 'mode %{x}: %{y:.4f}<extra></extra>'},
    {type: 'bar', x: ks.slice(0, -1).map(k => k + 0.5), y: gaps, xaxis: 'x', yaxis: 'y2', marker: {color: t.S[1]}, width: 0.5, name: 'gap to next mode', hovertemplate: 'gap after mode %{customdata}: %{y:.4f}<extra></extra>', customdata: ks}],
    L({height: 360, showlegend: true, legend: {y: 1.14}, margin: {l: 56, r: 10, t: 30, b: 46},
      shapes: [hline(0.02, -0.5, d.eig.length - 0.5, t.ink2, 'dash', 'x', 'y2')],
      annotations: [{text: 'block threshold 0.02', x: d.eig.length - 1, y: 0.021, xref: 'x', yref: 'y2', xanchor: 'right', yanchor: 'bottom', showarrow: false, font: {size: 10.5, color: t.ink2}}],
      xaxis: AX({title: {text: 'mode (0 = constant)'}, dtick: 2}),
      yaxis: AX({domain: [0.42, 1], title: {text: 'eigenvalue'}, range: [0.85, 1.005]}),
      yaxis2: AX({domain: [0, 0.32], title: {text: 'gap'}, range: [0, 0.03]})}), CONFIG);
  const m = d.modes[c.mode - 1], vmax = Math.max(...m.flat().map(Math.abs));
  Plotly.react(cells[1], [{type: 'heatmap', z: m, x: d.sites, y: d.nets, colorscale: div(), zmin: -vmax, zmax: vmax, colorbar: cbar('mode value'),
    hovertemplate: '%{y} · %{x}: %{z:.2f}<extra></extra>'}],
    L({height: 470, margin: {l: 70, r: 10, t: 10, b: 50}, xaxis: AX({showgrid: false, title: {text: 'site'}, tickfont: {size: 10}}),
      yaxis: AX({showgrid: false, autorange: 'reversed', tickfont: {size: 10}})}), CONFIG);
};

FIG['s1-neigh'] = (el, d, c) => {
  const t = TH(), xs = d.sites.map((_, i) => i);
  const cells = gridCells(el, d.cats.map(x => x.name), 3);
  d.cats.forEach((cat, k) => {
    Plotly.react(cells[k], [
      {x: xs, y: cat.exp, type: 'scatter', mode: 'lines', line: {color: t.ink2, dash: 'dash', width: 1.4}, name: 'share of candidates', hovertemplate: 'uniform mixing %{y:.3f}<extra></extra>'},
      {x: xs, y: cat.obs, type: 'scatter', mode: 'lines+markers', line: {color: t.S[0], width: 2}, marker: {size: 5}, name: 'observed', text: d.sites, hovertemplate: '%{text}: observed %{y:.2f}<extra></extra>'}],
      L({height: 210, margin: {l: 46, r: 6, t: 6, b: 50},
        xaxis: AX({tickvals: xs, ticktext: d.sites, tickangle: -60, tickfont: {size: 9}}),
        yaxis: AX({range: [0, 0.7], tickformat: '.0%', tickfont: {size: 10}, title: {text: k % 3 === 0 ? 'share of 5 neighbours' : ''}})}), CONFIG);
  });
};

FIG['s1-probe'] = (el, d, c) => {
  const t = TH(), cols = d.probes.map((_, i) => t.S[i]);
  const cells = gridCells(el, ['Closeness ratio, trained twins (median over pairs)', 'Depth identification (exact) by pair type',
    'Recipe identification (all queries)', 'Spearman between probes of the layer-by-layer angles'], 2);
  const xs = d.sites.map((_, i) => i);
  Plotly.react(cells[0], d.probes.map((p, i) => ({x: xs, y: d.ratio[p], type: 'scatter', mode: 'lines+markers', name: p, line: {color: cols[i], width: 2}, marker: {size: 5},
    text: d.sites, hovertemplate: p + ' · %{text}: %{y:.2f}<extra></extra>'})),
    L({height: 330, showlegend: true, legend: {y: 1.16}, shapes: [hline(1, -0.5, 11.5, t.ink2, 'dash')], margin: {l: 56, r: 10, t: 36, b: 52},
      xaxis: AX({tickvals: xs, ticktext: d.sites, tickangle: -45, tickfont: {size: 10}}),
      yaxis: AX({range: [0, 2.6], title: {text: 'same-site angle ÷ adjacent step'}})}), CONFIG);
  const ty = d.depth.types.map((_, i) => i);
  Plotly.react(cells[1], d.probes.map((p, i) => ({x: d.depth.vals[p], y: ty.map(y => y + (i - 1.5) * 0.14), type: 'scatter', mode: 'markers', name: p,
    marker: {size: 8, color: cols[i]}, text: d.depth.types, hovertemplate: p + ' · %{text}: %{x:.0%}<extra></extra>'})),
    L({height: 330, showlegend: true, legend: {y: 1.16}, margin: {l: 170, r: 10, t: 36, b: 46},
      shapes: [{type: 'line', x0: 1 / 12, x1: 1 / 12, y0: -0.5, y1: ty.length - 0.5, line: {color: t.ink2, dash: 'dash', width: 1.2}}],
      xaxis: AX({range: [0, 1], tickformat: '.0%', title: {text: 'share of queries, exact site (dashed: chance 1/12)'}}),
      yaxis: AX({tickvals: ty, ticktext: d.depth.types.map((x, i) => `${x} (${d.depth.n[i]})`), autorange: false, range: [ty.length - 0.5, -0.5], tickfont: {size: 10.5}})}), CONFIG);
  Plotly.react(cells[2], [{type: 'bar', x: d.probes, y: d.probes.map(p => d.recipe[p]), marker: {color: cols}, width: 0.5, hovertemplate: '%{x}: %{y:.1%}<extra></extra>'},
    {type: 'scatter', mode: 'markers', x: d.probes, y: d.probes.map(p => d.recipe_shuf[p]), marker: {symbol: 'line-ew', size: 40, line: {width: 2.2, color: t.ink}}, hovertemplate: 'shuffled-twin reference %{y:.3f}<extra></extra>'}],
    L({height: 330, margin: {l: 56, r: 10, t: 20, b: 46}, shapes: [hline(d.recipe_uniform, -0.5, 3.5, t.S[1], 'dot')],
      xaxis: AX({title: {text: 'probe'}}), yaxis: AX({range: [0, 1], tickformat: '.0%', title: {text: `share of ${d.recipe_nq} queries`}})}), CONFIG);
  const M = d.spear[c.stratum];
  Plotly.react(cells[3], [{type: 'heatmap', z: M, x: d.probes, y: d.probes, colorscale: seq(), zmin: 0.9, zmax: 1, colorbar: cbar('Spearman'), hovertemplate: '%{y} vs %{x}: %{z:.3f}<extra></extra>'}],
    L({height: 330, margin: {l: 60, r: 10, t: 20, b: 46},
      annotations: M.flatMap((r, i) => r.map((v, j) => ({x: d.probes[j], y: d.probes[i], text: v.toFixed(3), showarrow: false, font: {size: 11, color: v > 0.975 ? '#fff' : t.ink}}))),
      xaxis: AX({showgrid: false}), yaxis: AX({showgrid: false, autorange: 'reversed', scaleanchor: 'x'})}), CONFIG);
};

/* ======================================================================= Stage 2 */

function netBlocks(d) {   // boundaries and centres of each network's block in the layer order
  const off = [0]; d.sizes.forEach(s => off.push(off[off.length - 1] + s));
  return {off, centres: d.sizes.map((s, i) => off[i] + (s - 1) / 2)};
}

FIG['s2-excess'] = (el, d, c) => {
  const t = TH(), {off, centres} = netBlocks(d), L_ = off[off.length - 1], idx = [...Array(L_).keys()];
  const shapes = off.slice(1, -1).flatMap(p => [
    {type: 'line', x0: p - 0.5, x1: p - 0.5, y0: -0.5, y1: L_ - 0.5, line: {color: t.surface, width: 1}},
    {type: 'line', y0: p - 0.5, y1: p - 0.5, x0: -0.5, x1: L_ - 0.5, line: {color: t.surface, width: 1}}]);
  const ro = d.readout;
  Plotly.react(el, [
    {type: 'heatmap', z: d.z, x: idx, y: idx, colorscale: seq(), zmin: 0, zmax: d.zmax, colorbar: cbar('affinity excess over the permutation reference'),
      hovertemplate: 'row %{y}, column %{x}<br>excess %{z:.3f}<extra></extra>'},
    {type: 'scatter', mode: 'markers', x: ro, y: ro.map(() => -6), marker: {symbol: 'triangle-down', size: 6, color: t.S[1]}, cliponaxis: false,
      hovertemplate: 'readout site (pool or out)<extra></extra>', name: 'readout'}],
    L({height: Math.min(800, Math.max(380, el.clientWidth * 0.88)), margin: el.clientWidth < 600 ? {l: 10, r: 4, t: 24, b: 20} : {l: 92, r: 10, t: 24, b: 92}, shapes,
      xaxis: AX({tickvals: centres, ticktext: d.nets, tickangle: -60, tickfont: {size: 9}, showgrid: false, ticks: '', range: [-0.5, L_ - 0.5], zeroline: false, showticklabels: el.clientWidth >= 600}),
      yaxis: AX({tickvals: centres, ticktext: d.nets, tickfont: {size: 9}, showgrid: false, ticks: '', range: [L_ - 0.5, -8], scaleanchor: 'x', zeroline: false, showticklabels: el.clientWidth >= 600})}), CONFIG);
  if (!el.__hoverBound) {
    el.__hoverBound = true;
    const name = i => { let k = 0; while (off[k + 1] <= i) k++; return d.nets[k] + ' · ' + d.sites[k][i - off[k]]; };
    el.on('plotly_hover', ev => { const p = ev.points[0]; if (p.curveNumber) return; const box = el.parentElement.querySelector('.hoverline');
      if (box) box.textContent = `${name(p.y)}  ×  ${name(p.x)}: affinity excess ${Number(p.z).toFixed(3)}`; });
  }
};

FIG['s2-net'] = (el, d, c) => {
  const t = TH(), m = d.mats[c.matrix], n = d.nets.length, idx = [...Array(n).keys()];
  const kind = d.kinds[c.matrix];
  const cs = kind === 'angle' ? seq() : kind === 'tau' ? div() : seq();
  const z = m.map((r, i) => r.map((v, j) => (i === j ? null : v)));
  const shapes = d.groupEdges.flatMap(p => [
    {type: 'line', x0: p - 0.5, x1: p - 0.5, y0: -0.5, y1: n - 0.5, line: {color: t.ink2, width: 1}},
    {type: 'line', y0: p - 0.5, y1: p - 0.5, x0: -0.5, x1: n - 0.5, line: {color: t.ink2, width: 1}}]);
  const dir = d.directed[c.matrix];
  Plotly.react(el, [{type: 'heatmap', z, x: idx, y: idx, colorscale: cs, reversescale: kind === 'angle', zmin: d.ranges[c.matrix][0], zmax: d.ranges[c.matrix][1],
    colorbar: cbar(d.units[c.matrix]), customdata: d.nets.map(a => d.nets.map(b => [a, b])),
    hovertemplate: (dir ? 'query %{customdata[0]} → target %{customdata[1]}' : '%{customdata[0]} and %{customdata[1]}') + '<br>%{z:.3f}<extra></extra>'}],
    L({height: Math.min(720, Math.max(420, el.clientWidth * 0.78)), margin: el.clientWidth < 600 ? {l: 80, r: 4, t: 10, b: 80} : {l: 120, r: 10, t: 10, b: 120}, shapes,
      xaxis: AX({tickvals: idx, ticktext: d.nets, tickangle: -60, tickfont: {size: 10}, showgrid: false, title: {text: dir ? 'target network B' : ''}}),
      yaxis: AX({tickvals: idx, ticktext: d.nets, tickfont: {size: 10}, showgrid: false, autorange: 'reversed', scaleanchor: 'x', title: {text: dir ? 'query network A' : ''}})}), CONFIG);
};

FIG['s2-pairs'] = (el, d, c) => {
  const t = TH();
  const cells = gridCells(el, d.pairs.map(p => `${p.a} <span style="color:var(--muted)">vs</span> ${p.b}`), 3);
  d.pairs.forEach((p, k) => {
    const na = p.sa.length, nb = p.sb.length;
    Plotly.react(cells[k], [
      {type: 'heatmap', z: p.theta, x: [...Array(nb).keys()], y: [...Array(na).keys()], colorscale: seq(), reversescale: true, zmin: 0, zmax: ANG,
        showscale: k === 2, colorbar: cbar('angle (rad)', {len: 0.9}), customdata: p.sa.map(a => p.sb.map(b => [a, b])),
        hovertemplate: `${p.a} %{customdata[0]} · ${p.b} %{customdata[1]}<br>%{z:.3f} rad<extra></extra>`},
      {type: 'scatter', mode: 'markers', x: p.ab, y: [...Array(na).keys()], marker: {symbol: 'circle', size: 7, color: t.S[1], line: {width: 1, color: t.surface}}, name: `nearest in ${p.b} for each ${p.a} site`,
        hovertemplate: `${p.a} site %{y} → nearest ${p.b} site %{x}<extra></extra>`},
      {type: 'scatter', mode: 'markers', x: [...Array(nb).keys()], y: p.ba, marker: {symbol: 'x-thin', size: 8, line: {width: 2, color: t.ink}}, name: `nearest in ${p.a} for each ${p.b} site`,
        hovertemplate: `${p.b} site %{x} → nearest ${p.a} site %{y}<extra></extra>`}],
      L({height: 300, margin: {l: 64, r: 8, t: 6, b: 62},
        xaxis: AX({tickvals: [...Array(nb).keys()], ticktext: p.sb, tickangle: -70, tickfont: {size: 8.5}, showgrid: false, range: [-0.5, nb - 0.5], title: {text: p.b, standoff: 2}}),
        yaxis: AX({tickvals: [...Array(na).keys()], ticktext: p.sa, tickfont: {size: 8.5}, showgrid: false, autorange: false, range: [na - 0.5, -0.5], title: {text: p.a, standoff: 2}})}), CONFIG);
  });
};

FIG['s2-close'] = (el, d, c) => {
  const t = TH(), ratio = c.y === 'ratio';
  const typeCol = {'both labels': t.S[0], 'labels vs label-free (ImageNet-1k)': t.S[1], 'both label-free (ImageNet-1k)': t.S[2], 'other data involved': t.S[6], 'untrained involved': t.neutral};
  const cells = gridCells(el, d.families.map(f => `${f.name} <span style="color:var(--muted)">(${f.members.length} networks, ${f.pairs.length} pairs)</span>`), 3);
  d.families.forEach((f, k) => {
    const xs = f.sites.map((_, i) => i), tr = [];
    if (!ratio) tr.push({x: xs.concat(xs.slice().reverse()), y: f.band_hi.concat(f.band_lo.slice().reverse()), type: 'scatter', fill: 'toself', mode: 'lines', line: {width: 0},
      fillcolor: t.dark ? 'rgba(235,104,52,0.20)' : 'rgba(235,104,52,0.16)', hoverinfo: 'skip'});
    for (const p of f.pairs) tr.push({x: xs, y: ratio ? p.ratio : p.angle, type: 'scatter', mode: 'lines', line: {color: typeCol[p.type], width: 1.6}, opacity: 0.9,
      text: f.sites, hovertemplate: `${p.a} / ${p.b}<br>${p.type}<br>%{text}: ${ratio ? '%{y:.2f}' : '%{y:.3f} rad'}<extra></extra>`});
    const shapes = [];
    if (!ratio) {
      tr.push({x: xs, y: f.perm, type: 'scatter', mode: 'lines', line: {color: t.ink2, width: 1.4, dash: 'dash'}, hovertemplate: 'permutation reference %{y:.3f} rad<extra></extra>'});
      tr.push({x: xs, y: f.cls, type: 'scatter', mode: 'lines', line: {color: t.ink2, width: 1.4, dash: 'dot'}, hovertemplate: 'within-class reference %{y:.3f} rad<extra></extra>'});
    } else shapes.push(hline(1, -0.5, xs.length - 0.5, t.S[1], 'dash'));
    Plotly.react(cells[k], tr, L({height: 300, margin: {l: k ? 40 : 54, r: 6, t: 6, b: 54}, shapes,
      xaxis: AX({tickvals: xs, ticktext: f.sites, tickangle: -70, tickfont: {size: 9}, range: [-0.4, xs.length - 0.6]}),
      yaxis: ratio ? AX({type: 'log', range: [Math.log10(0.25), Math.log10(16)], tickvals: [0.25, 0.5, 1, 2, 4, 8, 16], ticktext: ['¼', '½', '1', '2', '4', '8', '16'], title: {text: k ? '' : 'same-site angle ÷ adjacent step'}})
        : angAxis(k ? '' : 'same-site angle (rad)')}), CONFIG);
  });
  const lg = el.parentElement.querySelector('.legendline');
  if (lg) lg.innerHTML = Object.entries(typeCol).map(([k, v]) => `<span style="white-space:nowrap"><span style="display:inline-block;width:18px;height:3px;background:${v};vertical-align:middle;margin-right:5px"></span>${k}</span>`).join(' &nbsp; ')
    + (ratio ? ' &nbsp; <span>dashed orange: one adjacent step</span>' : '<br><span>shaded: adjacent-step band · dashed: permutation reference · dotted: within-class reference</span>');
};

FIG['s2-neigh'] = (el, d, c) => {
  const t = TH(), cols = [t.S[0], t.S[1], t.S[2]];
  const cells = gridCells(el, ['Share of the 5 nearest outside layers, by category', 'Distinct networks among the 5 nearest'], 2);
  const xs = d.bins.map((_, i) => i), tr = [];
  d.cats.forEach((cat, k) => {
    const off = (k - 1) * 0.22;
    tr.push({type: 'bar', x: xs.map(x => x + off), y: cat.obs, width: 0.2, marker: {color: cols[k]}, name: cat.name, showlegend: true, hovertemplate: cat.name + '<br>observed %{y:.2f}<extra></extra>'});
    tr.push({type: 'scatter', mode: 'markers', x: xs.map(x => x + off), y: cat.cand, marker: {symbol: 'line-ew', size: 18, line: {width: 2.2, color: t.ink}}, showlegend: k === 0,
      name: 'share of candidates', hovertemplate: 'share of candidates %{y:.3f}<extra></extra>'});
  });
  Plotly.react(cells[0], tr, L({height: 400, showlegend: true, legend: {y: 1.3, orientation: 'h'}, margin: {l: 56, r: 10, t: 80, b: 60}, barmode: 'overlay',
    xaxis: AX({tickvals: xs, ticktext: d.bins.map((b, i) => `${b}<br>(${d.qcount[i]} queries)`), title: {text: 'fractional depth of the query layer'}}),
    yaxis: AX({range: [0, 1], tickformat: '.0%', title: {text: 'share of neighbours'}})}), CONFIG);
  const ramp = t.dark ? ['#184f95', '#256abf', '#3987e5', '#6da7ec', '#b7d3f6'] : ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281'];
  Plotly.react(cells[1], [1, 2, 3, 4, 5].map((k, i) => ({type: 'bar', x: xs, y: d.distinct.map((row, b) => row[i] / d.qcount[b]), name: String(k), marker: {color: ramp[i], line: {color: t.surface, width: 1}},
    hovertemplate: `${k} distinct: %{y:.0%}<extra></extra>`})).concat([{type: 'scatter', mode: 'lines+markers', x: xs, y: d.distinct_mean.map(v => v / 5), yaxis: 'y', name: 'mean ÷ 5',
      line: {color: t.S[1], width: 2}, marker: {size: 6}, customdata: d.distinct_mean, hovertemplate: 'mean %{customdata:.2f} networks<extra></extra>'}]),
    L({height: 400, showlegend: true, legend: {y: 1.3, title: {text: 'distinct networks: '}}, barmode: 'stack', margin: {l: 56, r: 10, t: 80, b: 60},
      xaxis: AX({tickvals: xs, ticktext: d.bins, title: {text: 'fractional depth of the query layer'}}), yaxis: AX({range: [0, 1], tickformat: '.0%', title: {text: 'share of queries'}})}), CONFIG);
};

FIG['s2-density'] = (el, d, c) => {
  const t = TH();
  const cells = gridCells(el, ['Symmetric mean nearest-site angle per network pair', 'Directed Kendall τ-b per ordered pair'], 2);
  const sc = (key, rng, title, unit) => [
    {type: 'scatter', mode: 'markers', x: d[key].all, y: d[key].blocks, name: 'all block outputs', marker: {size: 5, color: t.S[0], opacity: 0.7}, text: d.labels[key], hovertemplate: '%{text}<br>all sites %{x:.3f}, all blocks %{y:.3f}<extra></extra>'},
    {type: 'scatter', mode: 'markers', x: d[key].all, y: d[key].eight, name: '8 block outputs', marker: {size: 6, color: t.surface, symbol: 'diamond', line: {width: 1.3, color: t.S[1]}}, text: d.labels[key], hovertemplate: '%{text}<br>all sites %{x:.3f}, 8 blocks %{y:.3f}<extra></extra>'}];
  Plotly.react(cells[0], sc('path'), L({height: 380, showlegend: true, legend: {y: 1.14}, margin: {l: 60, r: 10, t: 36, b: 50},
    shapes: [{type: 'line', x0: 0, y0: 0, x1: 1.4, y1: 1.4, line: {color: t.ink2, dash: 'dash', width: 1}}],
    xaxis: angAxis('all stored sites (rad)', {range: [0.2, 1.4], tickvals: null, ticktext: null}), yaxis: angAxis('reduced site list (rad)', {range: [0.2, 1.4], tickvals: null, ticktext: null, scaleanchor: 'x'})}), CONFIG);
  Plotly.react(cells[1], sc('tau'), L({height: 380, showlegend: true, legend: {y: 1.14}, margin: {l: 60, r: 10, t: 36, b: 50},
    shapes: [{type: 'line', x0: -1, y0: -1, x1: 1, y1: 1, line: {color: t.ink2, dash: 'dash', width: 1}}],
    xaxis: AX({range: [-1.05, 1.05], title: {text: 'all stored sites'}}), yaxis: AX({range: [-1.05, 1.05], title: {text: 'reduced site list'}, scaleanchor: 'x'})}), CONFIG);
};

FIG['s2-h2h'] = (el, d, c) => {
  const t = TH(), n = d.names.length;
  Plotly.react(el, [{type: 'heatmap', z: d.path, x: d.names, y: d.names, colorscale: seq(), zmin: 0.7, zmax: 1, colorbar: cbar('Spearman'), hovertemplate: '%{y} vs %{x}: %{z:.3f}<extra></extra>'}],
    L({height: 380, margin: {l: 210, r: 10, t: 10, b: 150},
      annotations: d.path.flatMap((r, i) => r.map((v, j) => ({x: d.names[j], y: d.names[i], text: v.toFixed(3), showarrow: false, font: {size: 11.5, color: v > 0.93 ? '#fff' : t.ink}}))),
      xaxis: AX({showgrid: false, tickangle: -30}), yaxis: AX({showgrid: false, autorange: 'reversed', scaleanchor: 'x'})}), CONFIG);
};

FIG['s2-checks'] = (el, d, c) => {
  const t = TH();
  const cells = gridCells(el, ['Symmetric mean nearest-site angle, 23 × 23: each check against the headline',
    `Nearest-site map ${d.mae.a} → ${d.mae.b} under the two site rules`], 2);
  Plotly.react(cells[0], [
    {type: 'scatter', mode: 'markers', x: d.rule.x, y: d.rule.y, name: `site rule: pooled vs stored (Spearman ${d.rule.rho.toFixed(2)})`, marker: {size: 5, color: t.S[0], opacity: 0.75}, text: d.rule.lab, hovertemplate: '%{text}<br>stored %{x:.3f}, pooled %{y:.3f}<extra></extra>'},
    {type: 'scatter', mode: 'markers', x: d.probe.x, y: d.probe.y, name: `probe: c10up vs inval (Spearman ${d.probe.rho.toFixed(2)})`, marker: {size: 6, symbol: 'diamond', color: t.surface, line: {width: 1.3, color: t.S[1]}}, text: d.probe.lab, hovertemplate: '%{text}<br>inval %{x:.3f}, c10up %{y:.3f}<extra></extra>'}],
    L({height: 400, showlegend: true, legend: {y: 1.18}, margin: {l: 60, r: 10, t: 50, b: 50},
      shapes: [{type: 'line', x0: 0, y0: 0, x1: 1.5, y1: 1.5, line: {color: t.ink2, dash: 'dash', width: 1}}],
      xaxis: angAxis('headline: inval probe, stored rule (rad)', {range: [0.2, 1.5], tickvals: null, ticktext: null}), yaxis: angAxis('check (rad)', {range: [0.2, 1.5], tickvals: null, ticktext: null, scaleanchor: 'x'})}), CONFIG);
  const M = d.mae, nq = M.sa.length;
  Plotly.react(cells[1], [
    {type: 'scatter', mode: 'lines+markers', x: [...Array(nq).keys()], y: M.stored.index, name: 'class token (stored rule)', line: {color: t.S[0], width: 2}, marker: {size: 7},
      customdata: M.stored.angle, hovertemplate: `${M.a} %{x} → ${M.b} %{y}<br>%{customdata:.3f} rad<extra></extra>`},
    {type: 'scatter', mode: 'lines+markers', x: [...Array(nq).keys()], y: M.pooled.index, name: 'mean patch token (pooled rule)', line: {color: t.S[1], width: 2, dash: 'dot'}, marker: {size: 7, symbol: 'diamond'},
      customdata: M.pooled.angle, hovertemplate: `${M.a} %{x} → ${M.b} %{y}<br>%{customdata:.3f} rad<extra></extra>`}],
    L({height: 400, showlegend: true, legend: {y: 1.18}, margin: {l: 60, r: 10, t: 50, b: 60},
      shapes: [{type: 'line', x0: 0, y0: 0, x1: nq - 1, y1: M.sb.length - 1, line: {color: t.ink2, dash: 'dash', width: 1}}],
      xaxis: AX({tickvals: [...Array(nq).keys()], ticktext: M.sa, tickangle: -60, title: {text: `query site in ${M.a}`}, tickfont: {size: 10}}),
      yaxis: AX({tickvals: [...Array(M.sb.length).keys()], ticktext: M.sb, title: {text: `nearest site in ${M.b}`}, tickfont: {size: 10}, range: [-0.5, M.sb.length - 0.5]})}), CONFIG);
};

FIG['s2-link'] = (el, d, c) => {
  const t = TH(), key = c.dir;
  const cells = gridCells(el, ['Mean nearest-site angle, ResNet-20 recipe (rows) and pretrained network (columns); mean of the two seeds'].concat(d.examples.map(e => `Example map: ${e.a} → ${e.b}`)), 3, [0]);
  const z = d.recipes.map(r => d.pre.map(p => d.table[r][p][key].mean));
  const cd = d.recipes.map(r => d.pre.map(p => d.table[r][p][key].seeds.map(v => v.toFixed(3)).join(', ')));
  Plotly.react(cells[0], [{type: 'heatmap', z, x: d.pre, y: d.recipes, colorscale: seq(), reversescale: true, zmin: 0.4, zmax: 1.35, customdata: cd, colorbar: cbar('angle (rad)'),
    hovertemplate: (key === 'to' ? 'ResNet-20 %{y} → %{x}' : '%{x} → ResNet-20 %{y}') + '<br>mean %{z:.3f} rad<br>seeds: %{customdata}<extra></extra>'}],
    L({height: 470, margin: {l: 70, r: 10, t: 10, b: 120}, xaxis: AX({tickangle: -50, showgrid: false, tickfont: {size: 10}}), yaxis: AX({showgrid: false, autorange: 'reversed'})}), CONFIG);
  d.examples.forEach((e, k) => {
    const nq = e.sa.length;
    Plotly.react(cells[k + 1], [{type: 'scatter', mode: 'lines+markers', x: [...Array(nq).keys()], y: e.index, line: {color: t.axis, width: 1},
      marker: {size: 11, color: e.angle, colorscale: seq(), reversescale: true, cmin: 0.4, cmax: 1.35, line: {width: 1, color: t.ink2}, showscale: false},
      customdata: e.angle, hovertemplate: `${e.a} %{text} → ${e.b} %{y}<br>%{customdata:.3f} rad<extra></extra>`, text: e.sa}],
      L({height: 320, margin: {l: 64, r: 10, t: 6, b: 54},
        xaxis: AX({tickvals: [...Array(nq).keys()], ticktext: e.sa, tickangle: -60, title: {text: `query site in ${e.a}`}, tickfont: {size: 10}}),
        yaxis: AX({tickvals: [...Array(e.sb.length).keys()], ticktext: e.sb, tickfont: {size: 9}, range: [-0.5, e.sb.length - 0.5], title: {text: `nearest site in ${e.b}`}})}), CONFIG);
  });
};

FIG['s2-path'] = (el, d, c) => {
  const t = TH(), col = k => ({labels: t.S[0], 'label-free': t.S[1], 'image-text': t.S[2], none: t.neutral})[k];
  const dd = Object.assign({}, d, {group: d.nets});
  pathPanels(el, dd, c, [{xy: d.mds, title: `<b>Classical MDS of the chords</b> · keeps ${(100 * d.mds_share).toFixed(0)}% of squared distance`, xt: 'MDS 1 (chord)', yt: 'MDS 2 (chord)'}],
    i => col(d.signal[i]), [['labels', t.S[0]], ['label-free', t.S[1]], ['image-text', t.S[2]], ['untrained', t.neutral], ['○ = stem (first site)', t.axis]]);
};

/* ======================================================================= Overview */

FIG['ov-twin'] = (el, d, c) => {
  const t = TH(), xs = d.sites.map((_, i) => i), cols = [t.S[0], t.S[1], t.neutral];
  Plotly.react(el, d.lines.map((ln, i) => ({x: xs, y: ln.y, type: 'scatter', mode: 'lines+markers', name: ln.name, line: {color: cols[i], width: 2.2}, marker: {size: 5},
    text: d.sites, hovertemplate: ln.name + '<br>%{text}: %{y:.2f}<extra></extra>'})),
    L({height: 340, showlegend: true, legend: {y: 1.2}, margin: {l: 58, r: 10, t: 46, b: 46}, shapes: [hline(1, -0.5, 11.5, t.ink2, 'dash')],
      annotations: [{text: 'one adjacent step', x: 0, y: 1, xanchor: 'left', yanchor: 'bottom', showarrow: false, font: {size: 10.5, color: t.ink2}}],
      xaxis: AX({tickvals: xs, ticktext: d.sites, title: {text: 'ResNet-20 site'}}),
      yaxis: AX({type: 'log', range: [Math.log10(0.4), Math.log10(6)], tickvals: [0.5, 1, 2, 4], ticktext: ['½', '1', '2', '4'], title: {text: 'same-site angle ÷ adjacent step'}})}), CONFIG);
};

/* ======================================================================= driver */

function figState(fig) {
  const id = fig.dataset.fig;
  if (!STATE[id]) {
    STATE[id] = {};
    fig.querySelectorAll('.ctl[data-ctl]').forEach(w => { STATE[id][w.dataset.ctl] = coerce(JSON.parse(w.dataset.values), w.dataset.default); });
  }
  return STATE[id];
}
function coerce(vals, s) { const m = vals.find(x => String(x) === String(s)); return m === undefined ? vals[0] : m; }
function syncControls(fig) {
  const st = figState(fig);
  fig.querySelectorAll('.ctl[data-ctl]').forEach(w => {
    const v = st[w.dataset.ctl];
    w.querySelectorAll('.seg button').forEach(b => { const on = b.dataset.v === String(v); b.classList.toggle('active', on); b.setAttribute('aria-pressed', on); });
    const s = w.querySelector('select'); if (s) s.value = String(v);
  });
}
function dataFor(id) {
  if (!(id in DATA)) {
    const node = document.getElementById('data-' + id);
    let v = JSON.parse(node.textContent);
    if (typeof v === 'string' && v.startsWith('@')) v = dataFor(v.slice(1));
    DATA[id] = v;
  }
  return DATA[id];
}
function draw(fig) {
  const id = fig.dataset.fig, el = fig.querySelector('.plot');
  try { FIG[id](el, dataFor(id), figState(fig)); DRAWN.add(id); }
  catch (e) { el.innerHTML = '<p style="color:#b04a4a;font-family:sans-serif">draw error: ' + e.message + '</p>'; console.error(id, e); }
}
function drawAll() { document.querySelectorAll('.fig[data-fig]').forEach(f => { if (!DRAWN.has(f.dataset.fig)) draw(f); }); return DRAWN.size; }
window.__drawAll = drawAll;
window.__figCount = () => document.querySelectorAll('.fig[data-fig]').length;
window.__drawnCount = () => DRAWN.size;

function init() {
  document.querySelectorAll('.fig[data-fig]').forEach(fig => {
    figState(fig); syncControls(fig);
    fig.querySelectorAll('.ctl[data-ctl]').forEach(w => {
      const vals = JSON.parse(w.dataset.values), name = w.dataset.ctl;
      w.querySelectorAll('.seg button').forEach(b => { b.onclick = () => { figState(fig)[name] = coerce(vals, b.dataset.v); syncControls(fig); draw(fig); }; });
      const s = w.querySelector('select'); if (s) s.onchange = () => { figState(fig)[name] = coerce(vals, s.value); syncControls(fig); draw(fig); };
    });
  });
  const figs = Array.from(document.querySelectorAll('.fig[data-fig]'));
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { io.unobserve(e.target); draw(e.target); } }), {rootMargin: '700px 0px'});
    figs.forEach(f => io.observe(f));
  } else figs.forEach(draw);
  const mq = window.matchMedia('(prefers-color-scheme: dark)');
  const redraw = () => figs.forEach(f => { if (DRAWN.has(f.dataset.fig)) draw(f); });
  if (mq.addEventListener) mq.addEventListener('change', redraw);
  let rt = null;
  window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => figs.forEach(f => { if (DRAWN.has(f.dataset.fig)) { const el = f.querySelector('.plot'); delete el.dataset.grid; draw(f); } }), 250); });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
