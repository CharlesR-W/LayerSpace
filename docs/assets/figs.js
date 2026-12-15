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

/* ======================================================================= Layer map (embedding viewer) */

const EMB_NAME = {pca: 'PCA', mds: 'stress MDS', umap: 'UMAP', dmap: 'diffusion map'};
const EMB_AXN = {pca: 'PC', mds: 'MDS', umap: 'UMAP', dmap: 'diffusion'};
const EMB_ALGO = {pca: 'PCA of the centred layer vectors (linear, exact projection)', mds: 'stress MDS (SMACOF on the angles, started from PCA)',
  umap: 'UMAP on the angles (15 neighbours)', dmap: 'diffusion map (the joint readout: a perplexity-10 walk over layers)'};
const EMB_ORDER = ['mds', 'umap', 'pca', 'dmap'];
const EMB_SIG = ['labels', 'label-free', 'image-text', 'autoencoder', 'shuffled labels', 'none'];
const EMB_SIG_LAB = {labels: 'labels', 'label-free': 'label-free', 'image-text': 'image-text', autoencoder: 'autoencoder', 'shuffled labels': 'shuffled labels', none: 'none (untrained)'};
const EMB_FAM = ['ResNet-20', 'ResNet-18/50/101', 'ConvNeXt', 'ViT-S', 'ViT-B', 'ViT-L'];
const EMB_PLUM = '#b03a8c';   // autoencoder: checked with the dataviz validator against blue, orange and aqua, all pairs, light and dark
const EMB_CAM = {elev: 34, az: -58, r: 1.5};   // default camera: the layouts are rotated onto the PCA axes, so one view serves all
const EMB_LEGEND_COLLAPSE = 24;   // rosters with more networks start with each group's network names folded away
function embFam(f) {
  if (f === 'resnet20') return 'ResNet-20';
  if (f.startsWith('resnet')) return 'ResNet-18/50/101';
  if (f.startsWith('convnext')) return 'ConvNeXt';
  if (f.startsWith('vits')) return 'ViT-S';
  if (f.startsWith('vitb')) return 'ViT-B';
  if (f.startsWith('vitl')) return 'ViT-L';
  return f;
}
function embLayoutCol(t) { return {pca: t.S[0], mds: t.S[1], umap: t.S[2], dmap: t.S[6]}; }
function embCats(t, mode) {   // fixed category order and colours per colour mode; continuous modes group the legend by signal
  if (mode === 'family') return {order: EMB_FAM, lab: x => x, col: {'ResNet-20': t.S[6], 'ResNet-18/50/101': t.S[0], ConvNeXt: t.S[2], 'ViT-S': t.S[3], 'ViT-B': t.S[1], 'ViT-L': t.S[7]}, of: n => embFam(n.family)};
  if (mode === 'arch') return {order: ['convnet', 'vit'], lab: x => (x === 'vit' ? 'ViT' : 'convnet'), col: {convnet: t.S[0], vit: t.S[1]}, of: n => n.arch};
  return {order: EMB_SIG, lab: x => EMB_SIG_LAB[x], col: {labels: t.S[0], 'label-free': t.S[1], 'image-text': t.S[2], autoencoder: EMB_PLUM, 'shuffled labels': t.S[0], none: t.neutral},
    dash: {'shuffled labels': true}, of: n => n.signal};
}
function embScale(t, mode) {
  if (mode === 'depth') return t.dark ? [[0, '#3b2f8a'], [0.35, '#5d4fd0'], [0.7, '#9085e9'], [1, '#d4cefa']] : [[0, '#c3bbf3'], [0.35, '#8c7ee6'], [0.7, '#5a45cf'], [1, '#2b1b80']];
  return t.dark ? [[0, '#e66767'], [0.5, '#6f6e69'], [1, '#86b6ef']] : [[0, '#c8322f'], [0.5, '#a3a29b'], [1, '#1c5cab']];
}
function embSample(scale, u) {   // colour at u in [0, 1] on a list of [stop, hex] pairs
  u = Math.max(0, Math.min(1, u));
  for (let k = 1; k < scale.length; k++) if (u <= scale[k][0]) return embMix(scale[k - 1][1], scale[k][1], (u - scale[k - 1][0]) / (scale[k][0] - scale[k - 1][0]));
  return scale[scale.length - 1][1];
}
function embRgb(c) {
  c = String(c).trim();
  if (c[0] === '#') { let h = c.slice(1); if (h.length === 3) h = h.split('').map(x => x + x).join(''); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); }
  const m = c.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
}
function embMix(a, b, u) { const A = embRgb(a), B = embRgb(b); return 'rgb(' + A.map((v, i) => Math.round(v + (B[i] - v) * u)).join(',') + ')'; }
function embTint(t, col, depth) { const lo = t.dark ? 0.5 : 0.36; return embMix(t.surface, col, lo + (1 - lo) * Math.max(0, Math.min(1, depth))); }   // pale at the first site, full colour at the readout
function embPcCols(c, D) {   // zero-based distinct components for the axes; duplicates move to the next unused component
  const want = [c.pcx, c.pcy, c.pcz].slice(0, D).map(v => Number(v) - 1), out = [];
  for (const w of want) { let k = w; while (out.includes(k)) k = (k + 1) % 10; out.push(k); }
  return out;
}
function embCoords(R, c, D, cols) {
  if (c.layout !== 'pca') return R.layouts[c.layout + D].xyz;
  const P = R.pca.coords;   // same scale as the stored pca2 / pca3 layouts: unit RMS radius of PC 1..D
  let ss = 0; for (const p of P) for (let k = 0; k < D; k++) ss += p[k] * p[k];
  const s = 1 / Math.sqrt(ss / P.length);
  return P.map(p => cols.map(k => p[k] * s));
}
function embKnn(X, i, k) {   // indices of the k nearest points to i in the picture (ties by index), and every point's rank
  const d = X.map((p, j) => [j === i ? Infinity : p.reduce((a, v, q) => a + (v - X[i][q]) ** 2, 0), j]);
  d.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const rank = new Array(X.length); d.forEach(([, j], r) => { rank[j] = r + 1; });
  return {near: d.slice(0, k).map(x => x[1]), rank};
}
function embFidelity(R, c, D, cols, X) {   // always over every layer of the picture: view options never change these
  if (c.layout !== 'pca') { const L_ = R.layouts[c.layout + D];
    if (!L_._per) L_._per = L_.xyz.map((_, i) => { const s = new Set(R.nb[i]); return embKnn(L_.xyz, i, 10).near.filter(j => s.has(j)).length / 10; });
    return {rho: L_.rho, nn: L_.nn, per: L_._per}; }
  const key = cols.slice().sort((a, b) => a - b).join(',');
  const [rho, nn] = R.pca.subsets[key];
  R._per = R._per || {};
  if (!R._per[key]) R._per[key] = X.map((_, i) => { const s = new Set(R.nb[i]); return embKnn(X, i, 10).near.filter(j => s.has(j)).length / 10; });
  return {rho, nn, per: R._per[key]};
}
function embGeom(R, key) {   // the roster seen in one geometry: the shared layer facts plus that geometry's layouts, components and neighbours
  const g = R.geoms.find(x => x.key === key) || R.geoms.find(x => x.primary);
  if (g.primary) { R.geo = g; return R; }   // the primary geometry's fields sit at the top level of the roster
  R.__g = R.__g || {};
  if (!R.__g[g.key]) R.__g[g.key] = Object.assign({}, R, {layouts: g.layouts, pca: g.pca, nb: g.nb, nbt: g.nbt, geo: g, _per: undefined, __g: undefined});
  return R.__g[g.key];
}
const EMB_SH = new Map();
function embShared(A, B) {   // per layer: the share of its 10 nearest layers in geometry A that are also among its 10 nearest in B (symmetric)
  const k = A.key + '|' + [A.geo.key, B.geo.key].sort().join('|');
  if (!EMB_SH.has(k)) EMB_SH.set(k, A.nb.map((nb, i) => { const s = new Set(B.nb[i]); return nb.filter(j => s.has(j)).length / 10; }));
  return EMB_SH.get(k);
}
function embCamFrom(V, ev) {   // a camera move made by the reader, stored without the PCA distance factor; false if the event holds none
  if (!ev) return false;
  const f = 1 / (V.camF || 1);
  if (ev['scene.camera']) V.cam = embScaleCam(ev['scene.camera'], f);
  else if (ev['scene.camera.eye']) V.cam = embScaleCam(Object.assign({}, V.cam, {eye: ev['scene.camera.eye']}), f);
  else return false;
  return true;
}
function embCamPush(V, P) {   // move another 3-D map's camera to the shared one; one relayout in flight at a time, the latest wins
  if (!P || !P._fullLayout || !P._fullLayout.scene) return;
  if (P.__camBusy) { P.__camAgain = true; return; }
  P.__camBusy = P.__selfCam = true;
  const done = () => { P.__camBusy = P.__selfCam = false; if (P.__camAgain) { P.__camAgain = false; embCamPush(V, P); } };
  Plotly.relayout(P, {'scene.camera': embScaleCam(V.cam, V.camF || 1)}).then(done, done);
}
const EMB_RAD = Math.PI / (2 * 255);
function embByte(R, i, j) {
  if (i === j) return 0;
  if (i > j) [i, j] = [j, i];
  return R.geo.bytes[i * (2 * R.n - i - 1) / 2 + j - i - 1];
}

function embLoad(R) {
  const g = R.geo;
  const read = async (suffix, length) => {
    const file = `../data/embed/${R.key}.${g.key}.${suffix}`;
    const response = await fetch(file);
    if (!response.ok) throw Error(file + ' HTTP ' + response.status);
    const data = new Uint8Array(await response.arrayBuffer());
    if (data.length !== length) throw Error(file + ' wrong length');
    return data;
  };
  if (!g.loading) g.loading = Promise.all([read('u8', R.n * (R.n - 1) / 2), read('nearest.u8', R.n * R.nets.length)])
    .then(([bytes, nearest]) => { Object.assign(g, {bytes, nearest}); })
    .catch(err => { delete g.loading; throw err; });
  return g.loading;
}

function embNetName(n) {
  if (n.stage === 1) {
    const recipe = {c10: 'CIFAR-10 · ModelZoo', c10x: 'CIFAR-10 · DepthEmbedding', c100: 'CIFAR-100 · fine',
      c100c: 'CIFAR-100 · coarse', svhn: 'SVHN', anim: 'Animals', veh: 'Vehicles', in32: 'ImageNet 32 px',
      rand: 'Shuffled labels', ae10: 'Code width 10', ae64: 'Code width 64', init: 'Untrained'};
    return `${recipe[n.recipe] || n.recipe} · ${n.net.split('-s').pop()}`;
  }
  const family = n.family.replace(/^resnet/, 'ResNet-').replace(/^convnext_(.)/, (_, x) => 'ConvNeXt ' + x.toUpperCase())
    .replace(/^vit(.)(\d+)/, (_, x, patch) => 'ViT-' + x.toUpperCase() + '/' + patch);
  const recipe = n.recipe.split(' (')[0].replace(/^(torchvision |timm |OpenAI )/, '').replace(' 800 ep', '');
  return n.signal === 'none' || recipe === 'ConvNeXt' ? family : family + ' · ' + recipe;
}

function embLayer(R, i) {
  return R.nets[R.ni[i]].label + ' · ' + R.site[i].replace(/^b(\d+)$/, 'block $1');
}

// Rows are kept through previews and pins so pointer and keyboard focus stay on the chosen cell.
function embStrips(fig, el, R, starts, shown, depthCut, palette) {
  const rows = fig.querySelector('.embrows'), reading = fig.querySelector('.embreading');
  const groups = new Map();
  R.nets.forEach((n, k) => {
    if (!shown[k]) return;
    const group = n.stage === 1 ? 'ResNet-20 · ' + (n.signal === 'none' ? 'untrained' : n.signal) + ' · seed'
      : n.signal === 'none' ? 'Untrained controls' : n.arch === 'vit' ? 'ViTs' : 'Convnets';
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(k);
  });
  const key = R.key + '|' + el.__view.hideUn;
  const untrained = 'Untrained controls';
  if (groups.has(untrained)) {
    const ids = groups.get(untrained);
    groups.delete(untrained);
    groups.set(untrained, ids);
  }
  if (rows.dataset.key !== key) {
    rows.dataset.key = key;
    rows.innerHTML = '';
    rows.cells = [];
    rows.names = [];
    for (const [group, ids] of groups) {
      const title = document.createElement('div');
      title.className = 'embgroup'; title.textContent = group; rows.append(title);
      for (const k of ids) {
        const n = R.nets[k], row = document.createElement('div');
        row.className = 'embrow';
        const name = document.createElement('button');
        name.type = 'button'; name.className = 'embname'; name.textContent = n.label;
        name.title = n.recipe + ' · ' + n.net;
        name.onpointerenter = () => el.__preview(null, k);
        name.onpointerleave = () => el.__preview(null);
        row.append(name); rows.names[k] = name;
        const strip = document.createElement('div'); strip.className = 'embstrip';
        for (let i = starts[k]; i < starts[k] + n.n; i++) {
          const cell = document.createElement('button');
          cell.type = 'button'; cell.dataset.i = i; cell.setAttribute('aria-label', embLayer(R, i));
          cell.onpointerenter = e => { if (e.pointerType !== 'touch') el.__preview(i); };
          cell.onfocus = () => { if (cell.matches(':focus-visible')) el.__preview(i); };
          cell.onblur = () => { if (el.__tap == null) el.__preview(null); };
          cell.onclick = e => {
            if (e.pointerType === 'touch' && el.__tap !== i && el.__sel !== i) {
              el.__tap = i;
              el.__preview(i);
            } else el.__pin(i);
          };
          cell.onkeydown = e => {
            const step = {ArrowLeft: -1, ArrowRight: 1}[e.key];
            if (step && R.ni[i + step] === k) { e.preventDefault(); rows.cells[i + step].focus(); }
          };
          strip.append(cell); rows.cells[i] = cell;
        }
        strip.onpointerleave = e => { if (e.pointerType !== 'touch') el.__preview(null); };
        row.append(strip); rows.append(row);
      }
    }
  }
  fig.querySelector('.embcount').textContent = `${shown.filter(Boolean).length} networks · ${rows.cells.filter(Boolean).length} layers`;
  const scale = fig.querySelector('.embscale'), ref = R.geo.reference;
  scale.innerHTML = '<span>0 rad (same)</span><div class="embramp"></div><span>' + f2(255 * EMB_RAD) + ' rad</span>';
  const ramp = scale.querySelector('.embramp');
  ramp.style.background = 'linear-gradient(to left,' + seq().map(([u, col]) => col + ' ' + u * 100 + '%').join(',') + ')';
  if (ref != null) {
    ramp.innerHTML = `<span style="left:${100 * ref / (255 * EMB_RAD)}%">unrelated arrangements ≈ ${f2(ref)}</span>`;
  }
  return (i, k) => {
    const pin = el.__sel, source = i ?? pin;
    const confirm = reading.querySelector('.embconfirm');
    confirm.hidden = el.__tap == null;
    confirm.onclick = () => el.__pin(source);
    reading.querySelectorAll('button[aria-label]').forEach((button, b) => {
      const target = source + (b ? 1 : -1);
      button.disabled = R.ni[target] !== R.ni[source];
      button.onclick = () => {
        if (el.__tap == null) el.__pin(target);
        else { el.__tap = target; el.__preview(target); }
      };
    });
    rows.names.forEach((name, j) => {
      name.onclick = () => el.__pin(starts[j] + R.geo.nearest[pin * R.nets.length + j]);
      name.classList.toggle('pinned', j === R.ni[pin]);
      name.classList.toggle('preview', j === k);
    });
    rows.cells.forEach((cell, j) => {
      const net = R.ni[j], best = R.geo.nearest[source * R.nets.length + net];
      cell.style.backgroundColor = palette[embByte(R, source, j)];
      cell.classList.toggle('dot', net !== R.ni[source] && R.idx[j] === best);
      cell.classList.toggle('pinned', j === pin);
      cell.classList.toggle('preview', j === i && j !== pin);
      cell.classList.toggle('later', R.depth[j] > depthCut);
      cell.tabIndex = R.idx[j] === best ? 0 : -1;
    });
    reading.querySelector('output').textContent = source === pin ? 'Pinned · ' + embLayer(R, pin) + ' · 0 rad'
      : embLayer(R, source) + ' · ' + f2(embByte(R, source, pin) * EMB_RAD) + ' rad from ' + embLayer(R, pin);
  };
}

// Add a temporary path and label without rebuilding the layout or recomputing the diagnostics.
function embPreviewMap(pel, R, i, k, pin, starts, depthCut, palette) {
  if (!pel.__last || pel.__animating) return;
  const X = pel.__last.X, dims = X[0].length;
  const index = name => pel.data.findIndex(tr => tr.name === name);
  const colours = index('angle'), line = index('preview'), ring = index('peer-ring');
  if (line < 0) return;
  if (colours >= 0) {
    const values = pel.data[colours].customdata.map(j => palette[embByte(R, i ?? pin, j)]);
    Plotly.restyle(pel, {'marker.color': [values]}, [colours]);
  }
  const ids = k == null ? [] : Array.from({length: R.nets[k].n}, (_, j) => starts[k] + j).filter(j => R.depth[j] <= depthCut);
  const focus = i == null || R.depth[i] > depthCut ? [] : [i];
  const update = {};
  ['x', 'y', 'z'].slice(0, dims).forEach((axis, a) => { update[axis] = [ids, focus].map(js => js.map(j => X[j][a])); });
  const end = ids.at(-1);
  update.text = [ids.map(j => j === end ? R.nets[k].label : ''), []];
  update.textposition = [end != null && X[end][0] > 0 ? 'top left' : 'top right', 'middle center'];
  Plotly.restyle(pel, update, [line, ring]);
}

function embAxisTitle(R, c, k, cols) {
  if (c.layout === 'pca') return `PC ${cols[k] + 1} (${(100 * R.pca.share[cols[k]]).toFixed(1)}% of variance)`;
  return `${EMB_AXN[c.layout]} ${k + 1}`;
}
function embCamera(elev, az, r) {
  const e = elev * Math.PI / 180, a = az * Math.PI / 180;
  return {eye: {x: r * Math.cos(e) * Math.cos(a), y: r * Math.cos(e) * Math.sin(a), z: r * Math.sin(e)}, center: {x: 0, y: 0, z: -0.04}, up: {x: 0, y: 0, z: 1}};
}
function embScaleCam(cam, f) { const e = cam.eye; return Object.assign({}, cam, {eye: {x: e.x * f, y: e.y * f, z: e.z * f}}); }
function embStill() { return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches); }

/* gentle auto-rotation about the vertical axis: 3-D only, only while the figure is on screen, never under reduced motion,
   paused while the pointer is over the plot, stopped for good by any press, wheel or touch inside the figure */
function embRotate(el, on) {
  const V = el.__view;
  V.rot = on && !embStill();
  const btn = el.closest('.fig').querySelector('.embview .rot');
  if (btn) { btn.setAttribute('aria-pressed', String(V.rot)); btn.classList.toggle('on', V.rot); }
  if (!V.rot || V.raf) return;
  let last = performance.now();
  const tick = now => {
    V.raf = null;
    if (!V.rot || embStill()) { V.rot = false; return; }
    V.raf = requestAnimationFrame(tick);
    if (now - last < 33 || V.hover || !V.visible || document.hidden || V.dims !== 3 || !el._fullLayout || !el._fullLayout.scene) { if (now - last >= 33) last = now; return; }
    const dt = Math.min(100, now - last); last = now;
    const cam = V.cam, e = cam.eye, a = Math.atan2(e.y, e.x) + dt / 1000 * (2 * Math.PI / 80), rxy = Math.hypot(e.x, e.y);   // one turn in 80 s
    V.cam = Object.assign({}, cam, {eye: {x: rxy * Math.cos(a), y: rxy * Math.sin(a), z: e.z}});
    V.selfCam = true;
    Plotly.relayout(el, {'scene.camera': embScaleCam(V.cam, V.camF || 1)}).then(() => { V.selfCam = false; }, () => { V.selfCam = false; });
    if (V.peer) embCamPush(V, V.peer);   // side by side: the second map turns with the first
  };
  V.raf = requestAnimationFrame(tick);
}

function embBindView(el, fig) {   // once per figure: the view bar under the plot, rotation and camera bookkeeping, fullscreen
  const V = el.__view;
  const bar = fig.querySelector('.embview');
  const slider = bar.querySelector('input[type=range]'), play = bar.querySelector('.play'), hide = bar.querySelector('.hideun');
  const setDepth = v => { V.depth = v; slider.value = String(Math.round(v * 100)); draw(fig); };
  V.stopPlay = () => { V.playing = false; play.classList.remove('on'); play.setAttribute('aria-pressed', 'false'); };   // every way playback ends goes through here
  slider.addEventListener('input', () => { V.stopPlay(); setDepth(Number(slider.value) / 100); });
  play.addEventListener('click', () => {
    if (V.playing) { V.stopPlay(); return; }
    V.playing = true; play.classList.add('on'); play.setAttribute('aria-pressed', 'true');
    const start = V.depth >= 0.999 ? 0 : V.depth, t0 = performance.now(), dur = 7000 * (1 - start);
    if (embStill()) { V.stopPlay(); setDepth(1); return; }
    const step = now => {
      if (!V.playing) return;
      const u = Math.min(1, (now - t0) / Math.max(1, dur));
      setDepth(start + (1 - start) * u);
      if (u < 1) requestAnimationFrame(step); else V.stopPlay();
    };
    requestAnimationFrame(step);
  });
  hide.addEventListener('change', () => { V.hideUn = hide.checked; draw(fig); });
  bar.querySelector('.rot').addEventListener('click', () => { V.userStopped = V.rot; embRotate(el, !V.rot); });
  const ex = bar.querySelector('.expand');
  const isFull = () => document.fullscreenElement === fig || fig.classList.contains('expanded');
  const label = () => { const f = isFull(); ex.setAttribute('aria-pressed', String(f)); ex.querySelector('span').textContent = f ? 'Close' : 'Expand'; };
  ex.addEventListener('click', () => {
    if (isFull()) { if (document.fullscreenElement) document.exitFullscreen(); else { fig.classList.remove('expanded'); document.body.classList.remove('emb-lock'); label(); draw(fig); } return; }
    if (fig.requestFullscreen && document.fullscreenEnabled) fig.requestFullscreen().catch(() => { fig.classList.add('expanded'); document.body.classList.add('emb-lock'); label(); draw(fig); });
    else { fig.classList.add('expanded'); document.body.classList.add('emb-lock'); label(); draw(fig); }
  });
  document.addEventListener('fullscreenchange', () => { label(); setTimeout(() => draw(fig), 60); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && fig.classList.contains('expanded')) { fig.classList.remove('expanded'); document.body.classList.remove('emb-lock'); label(); draw(fig); } });
  // any press, wheel or touch inside the figure (other than the rotate button) stops the rotation for good
  const stop = e => { if (e.target.closest && e.target.closest('.rot')) return; V.userStopped = true; if (V.rot) embRotate(el, false); };   // also cancels a pending auto-start
  if (window.matchMedia) { const mq = window.matchMedia('(prefers-reduced-motion: reduce)'); const f = () => { if (mq.matches) { V.stopPlay(); embRotate(el, false); } };
    if (mq.addEventListener) mq.addEventListener('change', f); else if (mq.addListener) mq.addListener(f); }
  ['pointerdown', 'wheel', 'touchstart', 'keydown'].forEach(k => fig.addEventListener(k, stop, {capture: true, passive: true}));
  el.addEventListener('pointerenter', () => { V.hover = true; });
  el.addEventListener('pointerleave', () => { V.hover = false; });
  const onCam = ev => { if (V.selfCam || el.__selfCam) return; if (embCamFrom(V, ev) && V.peer) embCamPush(V, V.peer); };   // side by side: the other map follows
  el.on('plotly_relayout', onCam);
  el.on('plotly_relayouting', onCam);
  if ('IntersectionObserver' in window) new IntersectionObserver(es => es.forEach(e => { V.visible = e.isIntersecting; }), {threshold: 0.25}).observe(el);
  else V.visible = true;
}

FIG['embed'] = (el, d, c) => {
  const t = TH(), fig = el.closest('.fig'), R0 = d.rosters.find(x => x.key === c.roster) || d.rosters[0];
  // geometries: the map's own (R, the left map) and the compared one (R2: the right map, the shared colouring, the scatter);
  // a roster offers only the geometries it has, and the compared one is never the primary walk the scatter is drawn against
  const gk = R0.geoms.map(g => g.key), prim = R0.geoms.find(g => g.primary).key;
  if (!gk.includes(c.geom)) c.geom = prim;
  if (!gk.includes(c.cmp) || c.cmp === prim) c.cmp = gk.includes('cka_raw') ? 'cka_raw' : gk.filter(k => k !== prim).pop();
  fig.querySelectorAll('[data-ctl=geom], [data-ctl=cmp]').forEach(w => { if (w.dataset.ctl !== 'panels') w.querySelectorAll('.seg button').forEach(b => { b.hidden = !gk.includes(b.dataset.v); }); });
  syncControls(fig);
  const two = c.panels === 'two', R = embGeom(R0, c.geom), R2 = embGeom(R0, c.cmp), shared = embShared(R, R2);
  const checks = fig.querySelector('.embchecks'), angle = c.colour === 'angle';
  const walk = fig.querySelector('[data-ctl=geom] button[data-v="' + prim + '"]');
  walk.textContent = R0.geoms.filter(g => g.family === 'walk').length === 1 ? 'walk' : R0.geoms.find(g => g.primary).btn;
  const pending = [R, ...(two ? [R2] : [])].filter(r => !r.geo.bytes);
  el.__request = null;
  if (pending.length) {
    fig.querySelector('.embreading output').textContent = 'Loading angles…';
    const request = el.__request = Promise.all(pending.map(embLoad));
    el.__ready = request.then(() => { if (el.__request === request) draw(fig); }).catch(err => {
      if (el.__request === request) fig.querySelector('.embreading output').textContent = 'Could not load angles. Change distance to retry.';
      console.error(err);
    });
    return;
  }
  const scale = seq(), palette = Array.from({length: 256}, (_, j) => embSample(scale, 1 - j / 255));
  R.nets.forEach(net => { net.label = embNetName(net); });
  const defNet = Math.max(0, R.nets.findIndex(net => net.family === 'resnet50' && net.signal === 'labels'));
  const defaultPin = R.ni.indexOf(defNet) + Math.floor((R.nets[defNet].n - 1) / 2);
  const wrap = fig.querySelector('.embwrap'), pane2 = fig.querySelector('.embpane.p2'), el2 = pane2.querySelector('.embplot2');
  wrap.classList.toggle('two', two); pane2.hidden = !two;
  if (!two && el2.__last) { Plotly.purge(el2); el2.__last = null; el2.__clickBound = false; }
  const D = c.dims === '2' ? 2 : 3, n = R.n, narrow = el.clientWidth < 600;
  const first = !el.__view;
  if (first) el.__view = {depth: 1, hideUn: false, rot: false, cam: embCamera(EMB_CAM.elev, EMB_CAM.az, narrow ? EMB_CAM.r * 1.3 : EMB_CAM.r), visible: false, open: new Set()};
  const V = el.__view; V.dims = D;
  if (el.__roster !== R.key) { el.__roster = R.key; el.__sel = null; el.__iso = new Set(); V.open = new Set(); }
  const cols = embPcCols(c, D);
  if (c.layout === 'pca') { ['pcx', 'pcy', 'pcz'].slice(0, D).forEach((k, i) => { c[k] = String(cols[i] + 1); }); syncControls(fig); }
  const pcbar = fig.querySelector('.pcbar');
  if (pcbar) { pcbar.hidden = c.layout !== 'pca'; const z = pcbar.querySelector('[data-ctl="pcz"]'); if (z) z.style.display = D === 3 ? '' : 'none'; }
  const X = embCoords(R, c, D, cols), F = embFidelity(R, c, D, cols, X);
  const X2 = two ? embCoords(R2, c, D, cols) : null, F2 = two ? embFidelity(R2, c, D, cols, X2) : null;
  const cats = embCats(t, c.colour), cont = c.colour === 'depth' || c.colour === 'trust' || c.colour === 'shared';
  const netCat = R.nets.map(cats.of), netCol = netCat.map(k => cats.col[k] || t.neutral), netDash = netCat.map(k => !cont && !!(cats.dash && cats.dash[k]));
  const untrained = R.nets.map(N_ => N_.signal === 'none');
  const shown = R.nets.map((_, i) => !(V.hideUn && untrained[i]));   // view only: hidden networks still count in every score
  if (el.__sel == null || !shown[R.ni[el.__sel]]) el.__sel = defaultPin;
  const iso = el.__iso, sel = el.__sel != null && el.__sel < n ? el.__sel : null;
  const on = R.nets.map((_, i) => !iso.size || iso.has(i));
  const depthCut = V.depth < 0.999 ? V.depth : 1;
  let start = 0; const starts = []; R.nets.forEach(N_ => { starts.push(start); start += N_.n; });

  el.__tap = null;
  if (first) {
    checks.addEventListener('toggle', () => draw(fig));
    document.addEventListener('pointerdown', e => {
      if (el.__tap != null && !e.target.closest('.embstrip, .embreading')) { el.__tap = null; el.__preview(null); }
    });
  }
  el.__pin = i => {
    if (R.depth[i] > depthCut) { V.stopPlay(); V.depth = 1; }
    el.__sel = i;
    draw(fig);
  };
  const shade = embStrips(fig, el, R, starts, shown, depthCut, palette);
  shade(null, null);
  cancelAnimationFrame(el.__frame);
  el.__preview = (i, k = i == null ? null : R.ni[i]) => {
    cancelAnimationFrame(el.__frame);
    el.__frame = requestAnimationFrame(() => {
      shade(i, k);
      embPreviewMap(el, R, i, k, sel, starts, depthCut, palette);
      if (two) embPreviewMap(el2, R2, i, k, sel, starts, depthCut, palette);
    });
  };
  const famName = N_ => embFam(N_.family);
  // one map: the roster seen in geometry R, drawn at coordinates X with fidelity F; O is the other geometry. Returns the
  // selected layer's nearest points in this picture. Side by side, it runs once per map.
  const paint = (pel, R, X, F, O) => {
    const hover = R.ni.map((ni, i) => {
      const N_ = R.nets[ni];
      if (angle && !checks.open) return `<b>${embLayer(R, i)}</b><br>${f2(embByte(R, sel, i) * EMB_RAD)} rad from the pin`;
      return `<b>${N_.label}</b> · ${R.site[i]} <span style="opacity:.7">(site ${R.idx[i] + 1} of ${N_.n}${R.readout[i] ? ', readout' : ''})</span>` +
        `<br>${famName(N_)} · ${N_.arch === 'vit' ? 'ViT' : 'convnet'} · ${EMB_SIG_LAB[N_.signal]}` +
        `<br>relative depth ${R.depth[i].toFixed(2)} · this picture keeps <b>${Math.round(10 * F.per[i])} of 10</b> true nearest` +
        (two || c.colour === 'shared' ? `<br><b>${Math.round(10 * shared[i])} of 10</b> nearest layers the same in ${R.geo.name} and ${O.geo.name}` : '');
    });
    const sym = R.idx.map((k, i) => angle ? 'circle' : (k === 0 ? (D === 3 ? 'square' : 'circle-open') : R.readout[i] ? 'diamond' : 'circle'));   // gl3d draws open glyphs without per-point colour
    const size = R.idx.map((k, i) => angle ? (D === 3 ? 7 : 8) : (D === 3 ? (k === 0 ? 8 : R.readout[i] ? 10 : 6.5 + 1.5 * R.depth[i]) : (k === 0 ? 9.5 : R.readout[i] ? 10 : 6.5 + 1.5 * R.depth[i])));
    const val = c.colour === 'depth' ? R.depth : c.colour === 'trust' ? F.per : c.colour === 'shared' ? shared : null;
    const byDepth = c.colour === 'depth', dScale = embScale(t, 'depth');   // depth colours the lines as well as the points; trust and shared colour points only
    if (c.colour === 'trust' || c.colour === 'shared') for (let i = 0; i < size.length; i++) size[i] *= D === 3 ? 1.35 : 1.15;   // the points carry the reading, so they get bigger and the lines recede
    const ptCol = i => (cont ? null : embTint(t, netCol[R.ni[i]], R.depth[i]));
    const ghost = t.dark ? embMix(t.surface, t.ink2, 0.2) : embMix(t.surface, t.ink2, 0.16);
    const dimPt = t.dark ? embMix(t.surface, t.ink2, 0.24) : embMix(t.surface, t.ink2, 0.28);

    const selRank = sel == null ? null : embKnn(X, sel, 10);   // ranks in the settled picture: links, panel and hover agree even mid-animation
    const build = (Xc, settled) => {   // while a layout switch animates (settled false), no per-layer diagnostic is drawn: hover, links and rings wait for the final picture
      const T = [], type = D === 3 ? 'scatter3d' : 'scatter';
      const P = (i, k) => (i == null ? null : Xc[i][k]);
      const xyzOf = pts => { const o = {x: pts.map(p => (p ? p[0] : null)), y: pts.map(p => (p ? p[1] : null))}; if (D === 3) o.z = pts.map(p => (p ? p[2] : null)); return o; };
      const xyz = idx => { const o = {x: idx.map(i => P(i, 0)), y: idx.map(i => P(i, 1))}; if (D === 3) o.z = idx.map(i => P(i, 2)); return o; };
      const lineW = D === 3 ? 3 : 1.7;   // thinner than the site markers, so each layer reads as a bead on its path
      // each network's path up to the depth cut; the cut point is interpolated between two sites so the reveal is smooth
      const path = i => {
        const idx = [...Array(R.nets[i].n).keys()].map(k => starts[i] + k), pts = [], dep = [];
        for (let q = 0; q < idx.length; q++) {
          const a = idx[q];
          if (R.depth[a] <= depthCut + 1e-9) { pts.push(Xc[a]); dep.push(R.depth[a]); continue; }
          if (q > 0) { const b = idx[q - 1], u = (depthCut - R.depth[b]) / Math.max(1e-9, R.depth[a] - R.depth[b]);
            if (u > 0) { pts.push(Xc[b].map((v, k) => v + (Xc[a][k] - v) * u)); dep.push(depthCut); } }
          break;
        }
        return {idx, pts, dep};
      };
      const order = R.nets.map((_, i) => i).filter(i => shown[i]).sort((a, b) => on[a] - on[b]);   // dimmed first, so they draw underneath
      if (depthCut < 1) for (const i of order) {   // the rest of each path, faint, so the reveal keeps its context
        const {idx} = path(i);
        T.push(Object.assign({type, mode: 'lines', hoverinfo: 'skip', showlegend: false, line: {color: ghost, width: D === 3 ? 2 : 1}, opacity: 1}, xyz(idx)));
      }
      const fronts = [];
      if (D === 3) {
        for (const i of order) {
          const {pts, dep} = path(i);
          if (pts.length < 2) continue;
          const ln = {width: on[i] && iso.size ? lineW * 1.35 : lineW};
          if (angle) Object.assign(ln, {color: i === R.ni[sel] ? t.ink : ghost, width: i === R.ni[sel] ? 5 : 2});
          else if (!on[i]) Object.assign(ln, {color: ghost, width: 2});
          else if (byDepth) Object.assign(ln, {color: dep, colorscale: dScale, cmin: 0, cmax: 1});
          else if (cont) Object.assign(ln, {color: ghost, width: 2});
          else Object.assign(ln, {color: dep, colorscale: [[0, embTint(t, netCol[i], 0)], [1, netCol[i]]], cmin: 0, cmax: 1});
          if (!angle && netDash[i] && on[i]) ln.dash = 'dash';
          T.push(Object.assign({type, mode: 'lines', hoverinfo: 'skip', showlegend: false, line: ln}, xyzOf(pts)));
          if (depthCut < 1 && pts.length < R.nets[i].n + 1 && on[i]) fronts.push([pts[pts.length - 1], i]);
        }
      } else {   // 2-D lines cannot change colour along a trace, so segments are grouped by colour (five depth steps per category)
        const groups = new Map();
        for (const i of order) {
          const {pts, dep} = path(i);
          for (let q = 1; q < pts.length; q++) {
            const m = Math.round(((dep[q - 1] + dep[q]) / 2) * 4) / 4;
            const col = angle ? (i === R.ni[sel] ? t.ink : ghost) : !on[i] ? ghost : byDepth ? embSample(dScale, m) : cont ? ghost : embTint(t, netCol[i], m);
            const w = angle ? (i === R.ni[sel] ? 2.5 : 1) : !on[i] ? 1 : cont && !byDepth ? 1 : (iso.size ? lineW * 1.5 : lineW), dash = !angle && netDash[i] && on[i] ? 'dash' : 'solid';
            const key = col + '|' + w + '|' + dash;
            if (!groups.has(key)) groups.set(key, {col, w, dash, pts: []});
            groups.get(key).pts.push(pts[q - 1], pts[q], null);
          }
          if (depthCut < 1 && pts.length && on[i] && pts.length <= R.nets[i].n) fronts.push([pts[pts.length - 1], i]);
        }
        for (const g of groups.values()) T.push(Object.assign({type, mode: 'lines', hoverinfo: 'skip', showlegend: false, line: {color: g.col, width: g.w, dash: g.dash}}, xyzOf(g.pts)));
      }
      const vis = i => shown[R.ni[i]] && R.depth[i] <= depthCut + 1e-9;
      const pts = [[], []]; R.ni.forEach((ni, i) => { if (vis(i)) pts[on[ni] ? 0 : 1].push(i); });
      if (pts[1].length) T.push(Object.assign({type, mode: 'markers', showlegend: false, customdata: pts[1], text: pts[1].map(i => hover[i]), hovertemplate: '%{text}<extra></extra>',
        marker: Object.assign({color: dimPt, size: pts[1].map(i => size[i] * (D === 3 ? 0.7 : 0.85)), symbol: pts[1].map(i => sym[i]), opacity: 1},
          D === 2 ? {line: {width: pts[1].map(i => (sym[i] === 'circle-open' ? 1.3 : 0)), color: dimPt}} : {line: {width: 0, color: t.surface}})},
        settled ? {} : {hoverinfo: 'skip', hovertemplate: null}, xyz(pts[1])));
      const mk = {size: pts[0].map(i => size[i]), symbol: pts[0].map(i => sym[i]), opacity: 1};
      if (angle) mk.color = pts[0].map(i => palette[embByte(R, sel, i)]);
      else if (cont) Object.assign(mk, {color: pts[0].map(i => val[i]), colorscale: embScale(t, c.colour), cmin: 0, cmax: 1, showscale: pel === el,   // side by side, the left map carries the colour bar
        colorbar: cbar(c.colour === 'depth' ? 'relative depth (0 = first site, 1 = output)' : c.colour === 'shared' ? 'share of its 10 nearest layers the same in both geometries' : 'share of its 10 true nearest layers kept',
          narrow ? {orientation: 'h', x: 0.5, xanchor: 'center', y: -0.02, yanchor: 'top', len: 0.9, thickness: 10, title: {side: 'top'}} : {len: 0.5, x: 0.98, thickness: 11})});
      else mk.color = pts[0].map(ptCol);
      if (D === 2) mk.line = {width: pts[0].map(i => (sym[i] === 'circle-open' ? 1.8 : 0.9)), color: pts[0].map(i => (sym[i] !== 'circle-open' ? t.surface : byDepth ? embSample(dScale, R.depth[i]) : cont ? t.ink2 : ptCol(i)))};
      else mk.line = {width: 1, color: t.surface};
      if (angle) mk.line = {width: 0.7, color: t.axis};
      T.push(Object.assign({type, name: angle ? 'angle' : 'layers', mode: 'markers', showlegend: false, customdata: pts[0], text: pts[0].map(i => hover[i]), hovertemplate: '%{text}<extra></extra>', marker: mk},
        settled ? {} : {hoverinfo: 'skip', hovertemplate: null}, xyz(pts[0])));
      if (fronts.length) T.push(Object.assign({type, mode: 'markers', hoverinfo: 'skip', showlegend: false,
        marker: {size: D === 3 ? 6 : 10, symbol: 'circle', color: fronts.map(([, i]) => (cont ? t.ink2 : netCol[i])), line: {width: D === 3 ? 0 : 2, color: t.surface}}}, xyzOf(fronts.map(f => f[0]))));
      if (sel != null && vis(sel) && settled) {   // links are classified on the settled picture X (as in the side panel), drawn at the current coordinates
        const truth = checks.open ? R.nb[sel] : [], tset = new Set(truth), oset = new Set(O.nb[sel]);
        // one map: grey = kept close by the picture, red = moved away by it. Side by side: grey = among the 10 nearest in both geometries, red = in this one only
        const keep = two ? j => oset.has(j) : j => selRank.rank[j] <= 10;
        const kept = truth.filter(j => keep(j) && vis(j)), missed = truth.filter(j => !keep(j) && vis(j)), fake = two || !checks.open ? [] : selRank.near.filter(j => !tset.has(j) && vis(j));
        const seg = js => js.flatMap(j => [sel, j, null]);
        const keptCol = D === 3 ? embMix(t.surface, t.ink2, 0.6) : t.ink2;
        if (kept.length) T.push(Object.assign({type, mode: 'lines', hoverinfo: 'skip', showlegend: false, line: {color: keptCol, width: D === 3 ? 3 : 1.6}}, xyz(seg(kept))));
        if (missed.length) T.push(Object.assign({type, mode: 'lines', hoverinfo: 'skip', showlegend: false, line: D === 3 ? {color: t.S[7], width: 6.5} : {color: t.S[7], width: 2.2, dash: 'dash'}}, xyz(seg(missed))));
        const ring = (js, col, symb, s3, s2, fill) => Object.assign({type, mode: 'markers', showlegend: false, customdata: js, text: js.map(j => hover[j]), hovertemplate: '%{text}<extra></extra>',
          marker: {symbol: symb, size: D === 3 ? s3 : s2, color: fill || col, line: {width: 2, color: col}}}, xyz(js));
        if (kept.length) T.push(ring(kept, keptCol, D === 3 ? 'circle' : 'circle-open', 8, 12));
        if (missed.length) T.push(ring(missed, t.S[7], D === 3 ? 'circle' : 'circle-open', 9, 12));
        if (fake.length) T.push(ring(fake, t.S[3], D === 3 ? 'diamond' : 'diamond-open', 9, 12));
        T.push(ring([sel], D === 3 ? t.ink : t.surface, D === 3 ? 'circle' : 'star', 9, 19, t.ink));
      }
      if (settled) T.push(Object.assign({type, mode: 'lines+text', name: 'preview', hoverinfo: 'skip', showlegend: false,
        line: {color: t.S[1], width: D === 3 ? 6 : 2.5}, textfont: {family: FONT, color: t.ink, size: 13}}, xyz([])));
      if (settled) T.push(Object.assign({type, mode: 'markers', name: 'peer-ring', hoverinfo: 'skip', showlegend: false,   // filled in when the same layer is hovered in the other map
        marker: {symbol: 'circle-open', size: D === 3 ? 13 : 18, color: t.S[1], line: {width: D === 3 ? 3 : 2.5, color: t.S[1]}}}, xyz([])));
      return T;
    };
    // frame the shown layers: each axis spans its data (with a margin) and the 3-D box keeps their true proportions
    const shownIdx = R.ni.map((ni, i) => i).filter(i => shown[R.ni[i]]);
    const ranges = Xc => [0, 1, 2].slice(0, D).map(k => { let lo = Infinity, hi = -Infinity; for (const i of shownIdx) { const v = Xc[i][k]; if (v < lo) lo = v; if (v > hi) hi = v; }
      const pad = 0.06 * (hi - lo || 1); return [lo - pad, hi + pad]; });
    const full = document.fullscreenElement === fig || fig.classList.contains('expanded');
    const height = full ? Math.max(360, window.innerHeight - (pel.getBoundingClientRect().top - fig.getBoundingClientRect().top) - 74)
      : D === 2 && !two ? Math.min(520, Math.max(290, pel.clientWidth * 0.85))
      : narrow ? Math.round(Math.min(two ? 420 : 560, Math.max(two ? 340 : 400, window.innerHeight * (two ? 0.5 : 0.66))))
      : Math.round(Math.min(two ? 620 : 780, Math.max(two ? 480 : 580, window.innerHeight * (two ? 0.68 : 0.8))));
    const selLabel = embLayer(R, sel);
    const lay = (rg, Xc, settled) => {
      const pca = c.layout === 'pca';
      const ax = (k) => ({title: {text: embAxisTitle(R, c, k, cols), font: {size: 12, color: t.ink2}}, range: rg[k], tickfont: {size: 10, color: t.muted},
        gridcolor: embMix(t.surface, t.grid, t.dark ? 0.9 : 0.75), zerolinecolor: t.axis, linecolor: t.axis, showspikes: false});
      const base = {paper_bgcolor: t.surface, plot_bgcolor: t.surface, font: {family: FONT, size: 12, color: t.ink2}, showlegend: false, hovermode: 'closest',
        hoverlabel: {font: {family: FONT, size: 12.5, color: t.ink}, align: 'left', bgcolor: t.surface, bordercolor: t.axis},
        width: pel.clientWidth, height, uirevision: 'emb'};
      if (D === 3) {
        const span = rg.map(r => r[1] - r[0]), m = Math.max(...span);
        const a3 = k => Object.assign(ax(k), {showbackground: false, backgroundcolor: t.dark ? embMix(t.surface, t.ink, 0.035) : embMix(t.surface, t.ink, 0.03),
          showgrid: pca, showticklabels: pca, ticks: '', zeroline: false, showline: false, title: pca ? Object.assign(ax(k).title, {font: {size: 11.5, color: t.muted}}) : {text: ''}});
        const scene = {xaxis: a3(0), yaxis: a3(1), zaxis: a3(2), aspectmode: 'manual', aspectratio: {x: span[0] / m, y: span[1] / m, z: span[2] / m},
          camera: embScaleCam(V.cam, V.camF = pca ? 1.25 : 1), dragmode: 'orbit', domain: {x: [0, 1], y: [0, 1]}};
        if (sel != null && settled && R.depth[sel] <= depthCut + 1e-9) scene.annotations = [{x: Xc[sel][0], y: Xc[sel][1], z: Xc[sel][2], text: selLabel, showarrow: true, arrowhead: 0, arrowwidth: 1.2, arrowcolor: t.ink2,
          ax: Xc[sel][0] > 0 ? -48 : 48, ay: -48, font: {size: 12.5, color: t.ink, family: FONT}, bgcolor: t.surface, bordercolor: t.axis, borderpad: 3, opacity: 0.95}];
        const note = pca ? [] : [{xref: 'paper', yref: 'paper', x: 0.005, y: 0.005, xanchor: 'left', yanchor: 'bottom', showarrow: false, align: 'left',
          text: `axes: ${EMB_AXN[c.layout]} 1, 2, 3 (no fixed meaning)`, font: {size: 11, color: t.muted}}];
        return Object.assign(base, {margin: {l: 0, r: 0, t: 0, b: 0}, scene, annotations: note});
      }
      const ann = sel == null || !settled || R.depth[sel] > depthCut + 1e-9 ? [] : [{x: Xc[sel][0], y: Xc[sel][1], text: selLabel, showarrow: true, arrowhead: 0, arrowwidth: 1.2, arrowcolor: t.ink2, ax: Xc[sel][0] > 0 ? -48 : 48, ay: -48,
        font: {size: 12.5, color: t.ink}, bgcolor: t.surface, bordercolor: t.axis, borderpad: 3}];
      if (angle && !pca) return Object.assign(base, {annotations: ann, margin: {l: 8, r: 8, t: 8, b: 8},
        xaxis: {visible: false, range: rg[0]}, yaxis: {visible: false, scaleanchor: 'x', range: rg[1]}});
      return Object.assign(base, {annotations: ann, margin: narrow ? {l: 40, r: 8, t: 8, b: cont ? 92 : 44} : {l: 56, r: 12, t: 10, b: 50},
        xaxis: AX(Object.assign(ax(0), {zeroline: false, showgrid: pca, showticklabels: pca, ticks: pca ? 'outside' : ''})),
        yaxis: AX(Object.assign(ax(1), {scaleanchor: 'x', zeroline: false, showgrid: pca, showticklabels: pca, ticks: pca ? 'outside' : ''}))});
    };

    // animate between layouts of the same roster and dimension (coordinates are Procrustes-aligned to the PCA axes)
    const key = R.key + '|' + D, geo = c.layout + '|' + cols.join(',') + '|' + R.geo.key, prev = pel.__last;
    const tok = {}; pel.__anim = tok;
    if (prev && prev.key === key && prev.geo !== geo && !embStill() && prev.X.length === X.length && c.colour !== 'trust') {
      const X0 = prev.X, r0 = ranges(X0), r1 = ranges(X), t0 = performance.now(), dur = 750;
      pel.__animating = true; pel.__afterAnim = null;
      const step = now => {
        if (pel.__anim !== tok) return;
        let u = Math.min(1, (now - t0) / dur); u = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
        const Xi = X0.map((p, i) => p.map((v, k) => v + (X[i][k] - v) * u));
        Plotly.react(pel, build(Xi, u >= 1), lay(r0.map((v, k) => [v[0] + (r1[k][0] - v[0]) * u, v[1] + (r1[k][1] - v[1]) * u]), Xi, u >= 1), CONFIG);
        if (u < 1) requestAnimationFrame(step);
        else { pel.__animating = false; const f = pel.__afterAnim; pel.__afterAnim = null; if (f) f(); }
      };
      Plotly.react(pel, build(X0, false), lay(r0, X0, false), CONFIG);
      requestAnimationFrame(step);
    } else { pel.__animating = false; pel.__afterAnim = null; Plotly.react(pel, build(X, true), lay(ranges(X), X, true), CONFIG); }
    pel.__last = {key, geo, X};

    if (!pel.__clickBound) {
      pel.__clickBound = true;
      pel.on('plotly_click', ev => {
        const p = ev && ev.points && ev.points[0]; if (!p) return;
        const ids = p.data && p.data.customdata; const i = ids ? ids[p.pointNumber] : null;
        if (typeof i !== 'number') return;
        el.__pin(i);
      });
      if (pel === el) embBindView(el, fig);
      else {   // the right map: its camera drives the left one's (which drives it back through embCamPush's guard)
        const onCam = ev => { if (pel.__selfCam || V.selfCam) return; if (embCamFrom(V, ev)) embCamPush(V, el); };
        pel.on('plotly_relayout', onCam); pel.on('plotly_relayouting', onCam);
      }
      pel.on('plotly_hover', ev => { const p = ev && ev.points && ev.points[0], ids = p && p.data && p.data.customdata, i = ids ? ids[p.pointNumber] : null;
        if (typeof i === 'number') el.__preview(i); });
      pel.on('plotly_unhover', () => el.__preview(null));
    }
    return selRank;
  };
  const selRank = paint(el, R, X, F, R2);
  if (two) paint(el2, R2, X2, F2, R);
  V.peer = two && D === 3 ? el2 : null;
  if (first && D === 3 && !embStill()) setTimeout(() => { if (!V.userStopped) embRotate(el, true); }, 1200);
  const vb = fig.querySelector('.embview');
  vb.querySelector('.rot').hidden = D !== 3;
  vb.querySelector('.hideun').checked = V.hideUn;
  const nUn = R.nets.filter(N_ => N_.signal === 'none'), nUnL = nUn.reduce((a, N_) => a + N_.n, 0);
  vb.querySelector('.unn').textContent = `(${nUn.length})`;
  vb.querySelector('.dval').textContent = depthCut < 1 ? `relative depth ≤ ${depthCut.toFixed(2)}` : 'all sites';
  const sl = vb.querySelector('input[type=range]'); if (!V.playing && document.activeElement !== sl) sl.value = String(Math.round(V.depth * 100));
  vb.classList.toggle('cut', depthCut < 1 || !!V.playing);

  // subtitle, fidelity box, scree, selection, legend
  fig.querySelector('.embsub').textContent = `${R.title} · ${n} layers of ${R.nets.length} networks · ${two ? `${R.geo.name} (left) and ${R2.geo.name} (right)` : R.geo.name} · layout: ${EMB_ALGO[c.layout]}`;
  const pt = fig.querySelectorAll('.embptitle');
  pt[0].textContent = two ? R.geo.name : ''; pt[1].textContent = two ? R2.geo.name : '';
  fig.querySelectorAll('.embscore').forEach((node, j) => {
    const score = j ? F2 : F;
    node.textContent = score ? `${EMB_NAME[c.layout]}, ${D}-D · keeps ${pct(score.nn)} of each layer’s ${d.k} nearest layers on average` : '';
  });
  const npairs = (n * (n - 1) / 2).toLocaleString('en-US');
  const rowsF = EMB_ORDER.map(k => {
    if (k === 'pca') { const key2 = (c.layout === 'pca' ? cols.slice().sort((a, b) => a - b) : [0, 1, 2].slice(0, D)).join(','); const [rho, nn] = R.pca.subsets[key2];
      return {k, name: `PCA (${key2.split(',').map(v => +v + 1).join(',')})`, rho, nn}; }
    const L_ = R.layouts[k + D]; return {k, name: EMB_NAME[k], rho: L_.rho, nn: L_.nn};
  });
  const bestR = Math.max(...rowsF.map(x => x.rho)), bestN = Math.max(...rowsF.map(x => x.nn));
  const pcsTxt = c.layout === 'pca' ? ` · PC ${cols.map(k => k + 1).join(', ')}` : '';
  const hiddenTxt = [];
  if (V.hideUn) hiddenTxt.push(`the ${nUnL} layers of ${nUn.length} untrained networks are hidden`);
  if (depthCut < 1) hiddenTxt.push(`sites deeper than ${depthCut.toFixed(2)} are hidden`);
  fig.querySelector('.embfid').innerHTML = `<div class="card2 fidcard"><div class="label">How faithful this picture is</div>
<div class="lay">${EMB_NAME[c.layout]}, ${D}-D${pcsTxt} <span class="ro">· ${R.short} · ${R.geo.name}</span></div>
<div class="bigs"><div class="big" title="Spearman correlation between distance in this picture and true angle, over all ${npairs} layer pairs"><b>${F.rho.toFixed(2)}</b><em>distance ranks</em><span>Spearman ρ, picture distance vs true angle (${npairs} pairs)</span></div>
<div class="big" title="For each layer, the share of its 10 nearest layers by true angle that are also among its 10 nearest in this picture, averaged over layers"><b>${pct(F.nn)}</b><em>neighbours kept</em><span>of each layer's 10 true nearest are its nearest here too</span></div></div>
<table><thead><tr><th>Layout (${D}-D)</th><th class="n">distance ranks</th><th class="n">neighbours kept</th></tr></thead><tbody>${rowsF.map(x =>
  `<tr class="${x.k === c.layout ? 'cur' : 'pick'}" data-layout="${x.k}" ${x.k === c.layout ? '' : 'tabindex="0" role="button"'}><td>${x.name}</td>` +
  `<td class="n">${x.rho === bestR ? '<b>' + x.rho.toFixed(2) + '</b>' : x.rho.toFixed(2)}</td><td class="n">${x.nn === bestN ? '<b>' + pct(x.nn) + '</b>' : pct(x.nn)}</td></tr>`).join('')}
<tr class="ten"><td>★ PCA (1–10)</td><td class="n">${R.pca.rho10.toFixed(2)}</td><td class="n">${pct(R.pca.nn10)}</td></tr></tbody></table>
${two ? `<div class="note">Scores for the left map (${R.geo.name}). The right map (${R2.geo.name}) keeps distance ranks <b>${F2.rho.toFixed(2)}</b> and <b>${pct(F2.nn)}</b> of its own 10 nearest.</div>` : ''}
<div class="note">Bold: best of the four drawable layouts. Click a row to switch. The ★ row cannot be drawn; it shows what the full PCA keeps.</div>
${hiddenTxt.length ? `<div class="viewnote"><b>View only:</b> ${hiddenTxt.join('; ')}. The scores, hover counts and links are for the whole picture.</div>` : ''}</div>`;
  fig.querySelectorAll('.embfid tr.pick').forEach(tr => {
    const go = () => { const st = figState(fig); st.layout = tr.dataset.layout; syncControls(fig); draw(fig); };
    tr.onclick = go; tr.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } };
  });

  const scree = fig.querySelector('.embscree');
  if (c.layout === 'pca') {
    const shownV = cols.reduce((a, k) => a + R.pca.share[k], 0), all10 = R.pca.share.reduce((a, b) => a + b, 0);
    if (!scree.querySelector('.cellplot')) scree.innerHTML = '<div class="card2"><div class="label">Share of variance by principal component</div><div class="cellplot"></div><div class="note"></div></div>';
    scree.querySelector('.note').innerHTML = `The axes shown hold <b>${pct(shownV)}</b> of the variance; all 10 components hold ${pct(all10)}. ` +
      `Participation ratio ${R.pca.part.toFixed(1)}: the spectrum is spread over about that many directions.`;
    const ks = R.pca.share.map((_, k) => k + 1);
    Plotly.react(scree.querySelector('.cellplot'), [{type: 'bar', x: ks, y: R.pca.share, marker: {color: ks.map(k => (cols.includes(k - 1) ? t.S[0] : t.axis))},
      hovertemplate: 'PC %{x}: %{y:.1%} of variance<extra></extra>'}],
      L({height: 140, margin: {l: 46, r: 6, t: 4, b: 34}, bargap: 0.25, xaxis: AX({tickvals: ks, title: {text: 'component'}, tickfont: {size: 10}}),
        yaxis: AX({range: [0, 0.2], tickformat: '.0%', title: {text: 'variance'}, tickfont: {size: 10}})}), Object.assign({}, CONFIG, {displayModeBar: false}));
  } else scree.innerHTML = '';

  const selBox = fig.querySelector('.embsel');
  const renderSel = () => {
  if (sel == null) selBox.innerHTML = two ? `<div class="card2 hint"><div class="label">Nearest layers in each geometry</div>Click or tap any layer in either map to list its 10 nearest layers and draw links to them in both: <span class="k kept">grey</span> where the two geometries agree, <span class="k miss">${D === 3 ? 'red' : 'red dashed'}</span> where only that map's geometry has it. Hovering a layer rings it in the other map.</div>`
    : `<div class="card2 hint"><div class="label">True neighbours</div>Click or tap any layer to list its 10 nearest layers in the full space and draw links to them: <span class="k kept">grey</span> where this picture keeps them close, <span class="k miss">${D === 3 ? 'red' : 'red dashed'}</span> where it moves them away.</div>`;
  else {
    const {near, rank} = selRank, truth = R.nb[sel], tset = new Set(truth);
    const nk = truth.filter(j => rank[j] <= 10).length, fakes = near.filter(j => !tset.has(j)).length;
    const nm = j => embLayer(R, j);
    const oset = new Set(R2.nb[sel]), nBoth = truth.filter(j => oset.has(j)).length, only2 = R2.nb[sel].map((j, r) => [j, R2.nbt[sel][r]]).filter(([j]) => !tset.has(j));
    const cmpTxt = `<div class="selsum"><b>${nBoth} of 10</b> are also among its 10 nearest in ${R2.geo.name}.${only2.length ? ` ${R2.geo.name} puts these in their place:` : ''}</div>` +
      (only2.length ? `<ul class="only2">${only2.map(([j, a]) => `<li class="pick" data-i="${j}" tabindex="0" role="button"><span>${nm(j)}${R.ni[j] === R.ni[sel] ? ' <span class="ro">own</span>' : ''}</span><span class="n">${a.toFixed(3)}</span></li>`).join('')}</ul>` : '');
    selBox.innerHTML = `<div class="card2 selcard"><div class="label">${two ? 'Nearest layers in each geometry of' : 'True neighbours of'}</div><div class="lay">${nm(sel)} <span class="ro">depth ${R.depth[sel].toFixed(2)} · ${R.geo.name}</span></div>
${two ? '' : `<div class="selsum">This picture keeps <b>${nk} of 10</b> among the layer's 10 nearest on the page. ${10 - nk ? `<span class="miss">${10 - nk}</span> ${10 - nk === 1 ? 'is' : 'are'} drawn further away (${D === 3 ? 'red' : 'red dashed'} links). ` : ''}${fakes ? `${fakes} layer${fakes === 1 ? '' : 's'} drawn nearby ${fakes === 1 ? 'is' : 'are'} not among the true 10 (amber diamonds).` : ''}</div>`}
<table><thead><tr><th>#</th><th>layer</th><th class="n">angle (rad)</th>${two ? '' : '<th class="n">rank here</th>'}<th class="n" title="also among its 10 nearest in ${R2.geo.name}">in both</th></tr></thead><tbody>${truth.map((j, r) =>
  `<tr class="pick" data-i="${j}" tabindex="0" role="button"><td>${r + 1}</td><td>${nm(j)}${R.ni[j] === R.ni[sel] ? ' <span class="ro">own</span>' : ''}${!shown[R.ni[j]] ? ' <span class="ro">hidden</span>' : R.depth[j] > depthCut + 1e-9 ? ' <span class="ro">not yet drawn</span>' : ''}</td><td class="n">${R.nbt[sel][r].toFixed(3)}</td>` +
  (two ? '' : `<td class="n${rank[j] > 10 ? ' miss' : ''}">${rank[j]}</td>`) + `<td class="n${oset.has(j) ? '' : ' nob'}">${oset.has(j) ? '✓' : 'no'}</td></tr>`).join('')}</tbody></table>
${cmpTxt}<div class="note">Angles in radians. "Own": a site of the same network. "In both": also among its 10 nearest in ${R2.geo.name}. Click a row to move to that layer.</div><button type="button" class="clr">Reset pin</button></div>`;
    selBox.querySelectorAll('.pick').forEach(tr => {
      const go = () => { const j = Number(tr.dataset.i); if (!shown[R.ni[j]]) V.hideUn = false;   // reveal what the view hides, so the new selection is drawn
        if (R.depth[j] > depthCut + 1e-9) { V.stopPlay(); V.depth = 1; fig.querySelector('.embview input[type=range]').value = '100'; }
        el.__sel = j; draw(fig); };
      tr.onclick = go; tr.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } };
    });
    selBox.querySelector('.clr').onclick = () => { el.__sel = null; draw(fig); };
  }
  };
  // while a layout switch animates, the panel waits for the final picture rather than show its ranks over in-between positions
  if (sel != null && el.__animating) { selBox.innerHTML = `<div class="card2 selcard"><div class="label">True neighbours of</div><div class="lay">${R.nets[R.ni[sel]].net} · ${R.site[sel]}</div><div class="note">Redrawing for the new layout…</div></div>`; el.__afterAnim = renderSel; }
  else renderSel();

  // the compared geometry against the walk: a sample of layer pairs, the stored rank correlations and 10-nearest overlaps
  const cmpBox = fig.querySelector('.embcmp'), C = R0.cmp, gP = R0.geoms.find(g => g.primary), gC = R0.geoms.find(g => g.key === c.cmp);
  const ckey = [R0.key, c.cmp, t.dark, sel, checks.open].join('|');
  if (checks.open && cmpBox.__key !== ckey) {
    cmpBox.__key = ckey;
    const pr = C.pairs, np = pr.i.length, nSame = pr.same.reduce((a, b) => a + b, 0), xs = pr.th[C.primary], ys = pr.th[c.cmp];
    const nm = j => embLayer(R0, j);
    const tr = (want, col, name) => { const ix = pr.i.map((_, k) => k).filter(k => pr.same[k] === want);
      return {type: 'scatter', mode: 'markers', name, x: ix.map(k => xs[k]), y: ix.map(k => ys[k]), customdata: ix.map(k => pr.i[k]),
        text: ix.map(k => `${nm(pr.i[k])}<br>${nm(pr.j[k])}`), marker: {color: col, size: 4, opacity: 0.4},
        hovertemplate: `%{text}<br>${gP.btn}: %{x:.3f} rad · ${gC.btn}: %{y:.3f} rad<extra>${name}</extra>`}; };
    const T = [{type: 'scatter', mode: 'lines', x: [0, 1.6], y: [0, 1.6], line: {color: t.axis, width: 1, dash: 'dash'}, hoverinfo: 'skip', showlegend: false},
      tr(1, t.S[0], 'same network'), tr(0, t.S[1], 'other network')];
    if (sel != null) { const ix = pr.i.map((_, k) => k).filter(k => pr.i[k] === sel || pr.j[k] === sel);
      T.push({type: 'scatter', mode: 'markers', name: 'pairs with the selected layer', x: ix.map(k => xs[k]), y: ix.map(k => ys[k]), hoverinfo: 'skip', showlegend: false,
        marker: {symbol: 'circle-open', size: 8, color: t.ink, line: {width: 1.5, color: t.ink}}}); }
    const rows = R0.geoms.filter(g => !g.primary).map(g => `<tr class="${g.key === c.cmp ? 'cur' : 'pick'}" data-g="${g.key}" ${g.key === c.cmp ? '' : 'tabindex="0" role="button"'}><td>${g.name}</td>` +
      `<td class="n">${C.rho[g.key][0].toFixed(2)}</td><td class="n">${pct(C.nn[g.key])}</td></tr>`).join('');
    cmpBox.innerHTML = `<div class="card2 cmpcard"><div class="label">Each layer pair in two geometries</div>
<div class="lay">${gP.name} against ${gC.name} <span class="ro">· ${R0.short}</span></div><div class="cellplot"></div>
<div class="note">One dot per layer pair: its angle in each geometry (radians); dashed, equal angles. <span class="k same">Same network</span>, <span class="k other">other network</span>.${sel != null ? ' Rings: pairs with the selected layer.' : ''}</div>
<div class="selsum">Rank agreement over all ${(R0.n * (R0.n - 1) / 2).toLocaleString('en-US')} pairs, Spearman ρ <b>${C.rho[c.cmp][0].toFixed(2)}</b> (same network ${C.rho[c.cmp][1].toFixed(2)}, other network ${C.rho[c.cmp][2].toFixed(2)}); of each layer's 10 nearest, <b>${pct(C.nn[c.cmp])}</b> are the same.</div>
<table><thead><tr><th>Against ${gP.name}</th><th class="n">Spearman ρ</th><th class="n">10 nearest shared</th></tr></thead><tbody>${rows}</tbody></table>
<div class="note">Dots: a sample of ${np.toLocaleString('en-US')} pairs, ${pct(nSame / np)} of them within one network; the numbers are over all pairs. Click a row to compare with that geometry, a dot to select its first layer.</div></div>`;
    cmpBox.querySelector('.k.same').style.setProperty('--kc', t.S[0]); cmpBox.querySelector('.k.other').style.setProperty('--kc', t.S[1]);
    const cp = cmpBox.querySelector('.cellplot');
    Plotly.react(cp, T, L({height: 270, margin: {l: 48, r: 8, t: 6, b: 40}, showlegend: false, hovermode: 'closest',
      xaxis: AX({range: [0, 1.6], title: {text: `${gP.btn} angle`}, tickfont: {size: 10}}),
      yaxis: AX({range: [0, 1.6], title: {text: `${gC.btn} angle`}, tickfont: {size: 10}})}), Object.assign({}, CONFIG, {displayModeBar: false}));
    cp.on('plotly_click', ev => { const p = ev && ev.points && ev.points[0], i = p && p.customdata; if (typeof i === 'number') { el.__sel = i; draw(fig); } });
    cmpBox.querySelectorAll('tr.pick').forEach(row => {
      const go = () => { const st = figState(fig); st.cmp = row.dataset.g; syncControls(fig); draw(fig); };
      row.onclick = go; row.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } };
    });
  }
  if (!fig.__sbsBound) {   // the prose button under the walk equation opens the comparison
    fig.__sbsBound = true;
    document.querySelectorAll('.sbs-go').forEach(b => b.addEventListener('click', () => {
      checks.open = true;
      const st = figState(fig); Object.assign(st, {panels: 'two', geom: C.primary, cmp: 'cka_raw'}); syncControls(fig); draw(fig);
      fig.scrollIntoView({behavior: embStill() ? 'auto' : 'smooth', block: 'start'});
    }));
  }

  // legend: one row per category with its networks; clicking a name or a category isolates it
  const lg = fig.querySelector('.emblegend'), gcats = cont || angle ? embCats(t, 'signal') : cats;
  const groups = gcats.order.map(k => ({k, nets: R.nets.map((N_, i) => [N_, i]).filter(([N_]) => gcats.of(N_) === k)})).filter(g => g.nets.length);
  const fold = R.nets.length > EMB_LEGEND_COLLAPSE;
  const sw = k => { if (cont || angle) return '';
    const col = gcats.col[k], a = embTint(t, col, 0);
    return gcats.dash && gcats.dash[k] ? `<span class="sw" style="background:repeating-linear-gradient(90deg, ${col} 0 5px, transparent 5px 8px)"></span>`
      : `<span class="sw" style="background:linear-gradient(90deg, ${a}, ${col})"></span>`; };
  const keyLine = angle ? '' : `<span class="gk"><b>${D === 3 ? '■' : '○'}</b> first site</span><span class="gk"><b>◆</b> readout (pool or out)</span>` +
    (cont ? '' : `<span class="gk"><i class="grad" style="background:linear-gradient(90deg, ${embTint(t, t.ink2, 0)}, ${t.ink2})"></i> colour strengthens from first site to readout</span>`) +
    (gcats.dash && groups.some(g => gcats.dash[g.k]) && !cont ? `<span class="gk"><i class="dsh"></i> dashed: shuffled labels</span>` : '');
  lg.classList.toggle('inline', fold && !V.open.size);
  lg.innerHTML = `<div class="head"><div class="keys">${keyLine}</div><div class="hint2"><b>Networks</b> · click a name or a group to isolate it${cont ? ' (grouped by training signal)' : ''}` +
    `${iso.size ? ' <button type="button" class="all">Show all</button>' : ''}</div></div>` + groups.map(g => {
      const open = !fold || V.open.has(g.k), anyOn = g.nets.some(([, i]) => iso.has(i));
      return `<div class="grp${open ? '' : ' folded'}"><button type="button" class="cat${anyOn ? ' has' : ''}" data-k="${g.k}" aria-pressed="${g.nets.every(([, i]) => iso.has(i))}">${sw(g.k)}${gcats.lab(g.k)} <span class="cnt">${g.nets.length}</span></button>` +
        (open ? g.nets.map(([N_, i]) => `<button type="button" class="net${iso.has(i) ? ' on' : iso.size ? ' off' : ''}${shown[i] ? '' : ' hid'}" data-i="${i}" aria-pressed="${iso.has(i)}" title="${N_.recipe}">${N_.label}</button>`).join('') : '') +
        (fold ? `<button type="button" class="more" data-k="${g.k}" aria-expanded="${open}">${open ? 'fold' : `show ${g.nets.length === 1 ? 'it' : 'all ' + g.nets.length}`}</button>` : '') + '</div>';
    }).join('');
  lg.querySelectorAll('button.net').forEach(b => { b.onclick = () => { const i = Number(b.dataset.i); if (iso.has(i)) iso.delete(i); else iso.add(i); draw(fig); }; });
  lg.querySelectorAll('button.cat').forEach(b => { b.onclick = () => {
    const ids = groups.find(g => g.k === b.dataset.k).nets.map(([, i]) => i), allIn = ids.every(i => iso.has(i));
    if (allIn) ids.forEach(i => iso.delete(i)); else ids.forEach(i => iso.add(i)); draw(fig); }; });
  lg.querySelectorAll('button.more').forEach(b => { b.onclick = () => { const k = b.dataset.k; if (V.open.has(k)) V.open.delete(k); else V.open.add(k); draw(fig); }; });
  const all = lg.querySelector('button.all'); if (all) all.onclick = () => { iso.clear(); draw(fig); };
};

FIG['embed-fid'] = (el, d, c) => {
  const t = TH(), lc = embLayoutCol(t), symb = {pca: 'circle', mds: 'square', umap: 'diamond', dmap: 'triangle-up'};
  const cells = gridCells(el, d.rosters.map(R => `${R.short} <span style="font-weight:500;color:var(--muted)">(${R.n} layers)</span>`), 4);
  d.rosters.forEach((R, k) => {
    const tr = [];
    for (const lay of ['pca', 'mds', 'umap', 'dmap']) {
      const p2 = R.pts[lay + '2'], p3 = R.pts[lay + '3'];
      tr.push({type: 'scatter', mode: 'lines', x: [p2[0], p3[0]], y: [p2[1], p3[1]], line: {color: lc[lay], width: 1.5}, hoverinfo: 'skip'});
      tr.push({type: 'scatter', mode: 'markers', x: [p2[0], p3[0]], y: [p2[1], p3[1]], customdata: ['2-D', '3-D'],
        marker: {symbol: [symb[lay] + '-open', symb[lay]], size: 11, color: lc[lay], line: {width: 2, color: lc[lay]}},
        hovertemplate: `${EMB_NAME[lay]}, %{customdata}<br>distance ranks %{x:.2f}<br>neighbours kept %{y:.0%}<extra></extra>`});
    }
    tr.push({type: 'scatter', mode: 'markers', x: [R.pca10[0]], y: [R.pca10[1]], marker: {symbol: 'star', size: 14, color: t.ink},
      hovertemplate: 'PCA, all 10 components<br>distance ranks %{x:.2f}<br>neighbours kept %{y:.0%}<extra></extra>'});
    const first = k === 0 || el.clientWidth < 760;
    Plotly.react(cells[k], tr, L({height: 290, margin: {l: first ? 56 : 40, r: 8, t: 8, b: 46},
      xaxis: AX({range: [0.3, 1.0], title: {text: 'distance ranks (Spearman ρ)'}, dtick: 0.1}),
      yaxis: AX({range: [0.3, 0.8], tickformat: '.0%', title: {text: first ? 'neighbours kept (of 10)' : ''}})}), CONFIG);
  });
  const lg = el.parentElement.querySelector('.legendline');
  const glyph = {pca: '●', mds: '■', umap: '◆', dmap: '▲'};
  if (lg) lg.innerHTML = ['pca', 'mds', 'umap', 'dmap'].map(k => `<span style="white-space:nowrap"><span style="color:${lc[k]}">${glyph[k]}</span> ${EMB_NAME[k]}</span>`).join(' &nbsp; ')
    + ' &nbsp; <span style="white-space:nowrap">★ PCA, all 10 components</span> &nbsp; <span>open marker: 2-D · filled: 3-D</span>';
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
// ---------------------------------------------------------------- per-input readings page: titled line panels from one spec
// d = {panels: [{title, xt: [tick labels], xlab, ylab, yrange?, series: [{name, y, lo?, hi?, col, dash?, eb?}], hlines?: [{y, text?, at?}]}], cols?, height?}
function ptPanels(el, d) {
  const t = TH(), cols = [t.S[0], t.S[1], t.S[2], t.S[3], t.S[4], t.S[5], t.neutral, t.ink2];
  const cells = gridCells(el, d.panels.map(p => p.title), d.cols || d.panels.length);
  d.panels.forEach((p, k) => {
    const xs = p.xt.map((_, i) => i), tr = [];
    p.series.forEach(s => {
      const col = cols[s.col == null ? 0 : s.col];
      if (s.lo && !s.eb) tr.push({x: xs.concat(xs.slice().reverse()), y: s.hi.concat(s.lo.slice().reverse()), type: 'scatter', mode: 'lines', fill: 'toself', fillcolor: col,
        opacity: 0.16, line: {width: 0}, hoverinfo: 'skip', showlegend: false});
      const tre = {x: xs, y: s.y, type: 'scatter', mode: s.eb ? 'markers' : 'lines+markers', name: s.name, line: {color: col, width: s.w || 2.2, dash: s.dash || 'solid'},
        marker: {size: s.eb ? 9 : 5, color: col}, text: p.xt, hovertemplate: s.name + '<br>%{text}: %{y:.2f}<extra></extra>', connectgaps: false};
      if (s.eb) tre.error_y = {type: 'data', symmetric: false, array: s.hi.map((v, i) => v - s.y[i]), arrayminus: s.y.map((v, i) => v - s.lo[i]), color: col, thickness: 1.6, width: 5};
      tr.push(tre);
    });
    Plotly.react(cells[k], tr, L({height: d.height || 350, showlegend: (k === 0 || !!d.legendEach) && !d.nolegend, legend: {y: 1.32}, margin: {l: 58, r: 10, t: d.nolegend ? 16 : 76, b: 72},
      shapes: (p.hlines || []).map(h => hline(h.y, -0.5, xs.length - 0.5, t.ink2, h.dash || 'dash')),
      annotations: (p.hlines || []).filter(h => h.text).map(h => ({text: h.text, x: h.at == null ? 0 : h.at, y: h.y, xanchor: 'left', yanchor: 'bottom', showarrow: false,
        font: {size: 10.5, color: t.ink2}})),
      xaxis: AX({tickvals: xs, ticktext: p.xt, tickangle: p.tickangle == null ? -50 : p.tickangle, range: [-0.5, xs.length - 0.5], title: {text: p.xlab}}),
      yaxis: AX({title: {text: p.ylab}, range: p.yrange})}), CONFIG);
  });
}
['pt-main', 'pt-tracks', 'pt-ft', 'pt-vision', 'pt-smooth', 'pt-sign'].forEach(id => { FIG[id] = (el, d) => ptPanels(el, d); });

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
