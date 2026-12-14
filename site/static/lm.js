/* LayerSpace Stage 3: the sheet map and its companion figures (two language models over depth and token position).
   Loaded after figs.js, whose driver draws these figures; uses its TH, L, AX, CONFIG, seq, merge, angAxis, gridCells, cbar.
   Roster data are fetched from data/lm/ one roster at a time: <roster>.json and the strict upper triangle of each
   angle matrix, <roster>.<geometry>.u8 (byte / 255 * pi / 2 radians, numpy triu_indices(n, 1) order).
   A point is (model m, layer l, position t) at index m*S*T + l*T + t (t zero-based). */
'use strict';

const LM_ANG = Math.PI / 2;
const LM_K = 10;                                   // nearest points drawn for a selection
const LM_JSON = {}, LM_DATA = {}, LM_READY = {};   // promises by roster, and resolved rosters
const LM_GNAME = {ea50: 'walk', cka: 'unit-length CKA', cka_raw: 'raw-activation CKA'};
const LM_GSUB = {ea50: 'local: 50 neighbours', cka: 'global: the walk\'s cosine table, no neighbour graph', cka_raw: 'global, and activation lengths kept'};
function lmGeoms(V) { return V.meas === 'both' ? ['ea50', V.vs] : [V.meas]; }
function lmVs(V, g) { return g === 'ea50' ? (V.meas === 'both' || V.meas === 'ea50' ? V.vs : V.meas) : 'ea50'; }   // the geometry g is compared with
const LM_LAYOUTS = [['mds', 'stress MDS'], ['umap', 'UMAP'], ['pca', 'PCA']];
const LM_COLOURS = [['model', 'model, pale at the embedding'], ['depth', 'layer'], ['pos', 'position'], ['sel', 'angle to the clicked point'],
  ['cross', 'angle to the other model, same cell'], ['shared', 'neighbours shared by walk and CKA']];

function lmEsc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
function lmPiece(s) { return lmEsc(s).replace(/ /g, '<i class="sp">·</i>').replace(/\n/g, '↵').replace(/\t/g, '→'); }
function lmRgb(c) {
  if (c.startsWith('#')) { const h = c.length === 4 ? c.slice(1).split('').map(x => x + x).join('') : c.slice(1); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); }
  const m = c.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
}
function lmMix(a, b, u, alpha) {
  const A = lmRgb(a), B = lmRgb(b), c = A.map((v, i) => Math.round(v + (B[i] - v) * u));
  return alpha == null ? `rgb(${c})` : `rgba(${c},${alpha})`;
}
function lmRamp(scale, u, alpha) {   // colour at u in [0, 1] on [[stop, colour], ...]
  u = Math.max(0, Math.min(1, u));
  for (let i = 1; i < scale.length; i++) {
    if (u <= scale[i][0]) { const [s0, c0] = scale[i - 1], [s1, c1] = scale[i]; return lmMix(c0, c1, (u - s0) / ((s1 - s0) || 1), alpha); }
  }
  return lmMix(scale[scale.length - 1][1], scale[scale.length - 1][1], 0, alpha);
}
function lmAngCol(th, alpha) { return th == null ? null : lmRamp(seq(), 1 - Math.min(th, LM_ANG) / LM_ANG, alpha); }   // stronger blue = closer
function lmMed(a) { const v = a.filter(x => x != null && isFinite(x)).sort((x, y) => x - y); return v.length ? (v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : null; }
function lmStill() { return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches); }
function lmCam(elev, az, r) {
  const e = elev * Math.PI / 180, a = az * Math.PI / 180;
  return {eye: {x: r * Math.cos(e) * Math.cos(a), y: r * Math.cos(e) * Math.sin(a), z: r * Math.sin(e)}, up: {x: 0, y: 0, z: 1}, center: {x: 0, y: 0, z: 0}};
}
function lmPurge(gd) {   // purge a plot and give its WebGL contexts back at once (browsers cap the number alive)
  const cs = [...gd.querySelectorAll('canvas')];
  if (window.Plotly) Plotly.purge(gd);
  for (const c of cs) { try { const gl = c.getContext('webgl2') || c.getContext('webgl'), x = gl && gl.getExtension('WEBGL_lose_context'); if (x) x.loseContext(); } catch (e) { /* already gone */ } }
  gd.__lmBound = false; gd.__lmD = null;
}
function lmCrossMax(R, g) {   // colour-scale top for the angle between the models: 99th percentile, rounded up
  R.cmax = R.cmax || {};
  if (R.cmax[g] == null) { const v = R.J.grids[g].cross.flat().filter(x => x != null && isFinite(x)).sort((a, b) => a - b);
    R.cmax[g] = Math.min(LM_ANG, Math.max(0.1, Math.ceil((v[Math.floor(0.99 * (v.length - 1))] || LM_ANG) * 20) / 20)); }
  return R.cmax[g];
}
function lmRedraw(id) { const f = document.querySelector(`.fig[data-fig="${id}"]`); if (f) draw(f); }

/* ----------------------------------------------------------------------- data */

function lmJson(man, key) {
  if (!LM_JSON[key]) { const p = LM_JSON[key] = fetch(`${man.base}${key}.json?v=${man.ver}`).then(r => { if (!r.ok) throw new Error(`${key}.json: HTTP ${r.status}`); return r.json(); }).then(j => (p.done = j)); }
  return LM_JSON[key];
}
const LM_U8 = {};
function lmU8(man, key, g) {
  const k = key + '.' + g;
  if (!LM_U8[k]) LM_U8[k] = fetch(`${man.base}${k}.u8?v=${man.ver}`).then(r => { if (!r.ok) throw new Error(`${k}.u8: HTTP ${r.status}`); return r.arrayBuffer(); }).then(b => new Uint8Array(b));
  return LM_U8[k];
}
function lmGet(man, key, geoms) {   // the roster with the stored angle matrices of these geometries; resolved rosters land in LM_READY
  if (!LM_DATA[key]) LM_DATA[key] = lmJson(man, key).then(J => lmPrep(J, {}));
  return Promise.all([LM_DATA[key], ...geoms.map(g => lmU8(man, key, g))]).then(([R, ...us]) => {
    geoms.forEach((g, i) => {
      if (us[i].length !== R.n * (R.n - 1) / 2) throw new Error(`${key}.${g}: angle matrix size ${us[i].length}, expected ${R.n * (R.n - 1) / 2}`);
      R.U[g] = us[i];
    });
    LM_READY[key] = R; return R;
  });
}
function lmPrep(J, U) {   // derived per-roster facts used by every draw
  const S = J.S, T = J.T, n = 2 * S * T, M = 2;
  const off = new Uint8Array(n), rep = new Uint8Array(n), mi = new Uint8Array(n), li = new Uint8Array(n), ti = new Uint16Array(n);
  for (let m = 0; m < M; m++) for (let l = 0; l < S; l++) for (let t = 0; t < T; t++) {
    const p = m * S * T + l * T + t;
    mi[p] = m; li[p] = l; ti[p] = t; off[p] = J.off_target[m][l][t];
    rep[p] = !(J.collapsed[m][l] && t > 0);   // a collapsed layer is one state: position 1 stands for it
  }
  return {J, U, S, T, n, off, rep, mi, li, ti, idx: (m, l, t) => m * S * T + l * T + t};
}
function lmAngle(R, g, i, j) {
  if (i === j) return 0;
  if (i > j) { const k = i; i = j; j = k; }
  return R.U[g][i * R.n - i * (i + 1) / 2 + (j - i - 1)] / 255 * LM_ANG;
}
function lmRepOf(R, p) { return R.rep[p] ? p : R.idx(R.mi[p], R.li[p], 0); }
function lmNearest(R, g, p) {   // the K nearest on-target states by true angle (each collapsed layer once)
  const q = lmRepOf(R, p), out = [];
  for (let j = 0; j < R.n; j++) if (j !== q && R.rep[j] && !R.off[j]) out.push([lmAngle(R, g, q, j), j]);
  out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return out.slice(0, LM_K);
}

/* ----------------------------------------------------------------------- the sheet map */

function lmRosterKey(V) { return V.kind === 'tok' ? `tok-${V.type}-${V.doc}` : `doc-${V.type}`; }
function lmPname(R, man, p) {
  const J = R.J, t = R.ti[p], pc = J.pieces ? ` “${lmPiece(J.pieces[t])}”` : '';
  return `${man.nets[R.mi[p]]} · layer ${R.li[p]} · position ${t + 1}${pc}`;
}

FIG['lm-map'] = (el, man) => {
  let V = el.__V;
  if (!V) {
    const first = man.all.find(k => man.rosters[k]) || man.all[0], [kind, type, doc] = first.split('-');
    const narrow = window.innerWidth < 760;
    V = el.__V = {kind, type, doc: doc || 'a', meas: 'ea50', vs: 'cka_raw', mode: 'row', l: [8, 8], lock: true, t: 0, lay: 'mds', D: narrow ? 2 : 3, col: 'model',
      sel: null, hov: null, play: null, u: null, cam: lmCam(28, -60, 1.5)};
    lmBuild(el, man, V);
  }
  lmRender(el, man);
};

function lmBuild(el, man, V) {
  const seg = (k, opts) => `<span class="seg" role="group" data-k="${k}">` + opts.map(([v, lab]) => `<button type="button" data-v="${v}">${lab}</button>`).join('') + '</span>';
  const ctl = (lab, body) => `<span class="ctl"><label>${lab}</label>${body}</span>`;
  el.innerHTML = `<div class="lmwrap">
<div class="controls lmdata">${ctl('Text', seg('type', [['prose', 'prose'], ['code', 'code']]))}
${ctl('Probe', seg('kind', [['tok', 'candidate tokens'], ['doc', 'many documents']]))}
${ctl('Document', seg('doc', [['a', '1'], ['b', '2']]))}
${ctl('Distance', seg('meas', [['ea50', 'walk'], ['cka', 'unit-length CKA'], ['cka_raw', 'raw-activation CKA'], ['both', 'side by side']]))}
<span class="lmvs">${ctl('Walk beside', seg('vs', [['cka_raw', 'raw-activation CKA'], ['cka', 'unit-length CKA']]))}</span></div>
<div class="lmstripwrap"><div class="lmstriplab"></div><div class="lmstrip" role="group" aria-label="Positions of the document"></div></div>
<div class="lmmode">${seg('mode', [['sheet', 'Whole sheets'], ['row', 'One layer along the document'], ['col', 'One position through depth']])}
<div class="lmsl lrow"><label>Pythia-1B layer <input type="range" class="l0" min="0" max="16" step="1"><output class="o0"></output></label>
<label>OLMo-1B layer <input type="range" class="l1" min="0" max="16" step="1"><output class="o1"></output></label>
<label class="chk"><input type="checkbox" class="lock"> same layer for both</label></div>
<div class="lmsl lcol"><label>Position <input type="range" class="tp" min="1" max="64" step="1"><output class="ot"></output></label></div>
<button type="button" class="play" aria-pressed="false"><svg viewBox="0 0 16 16" aria-hidden="true"><path class="i-play" d="M4.5 2.8v10.4l8.8-5.2z"/><path class="i-pause" d="M4 3h2.8v10H4zM9.2 3H12v10H9.2z"/></svg><span></span></button></div>
<div class="lmpanels"></div>
<div class="lmlegend"></div>
<div class="controls lmpic">${ctl('Layout', seg('lay', LM_LAYOUTS))}${ctl('View', seg('D', [['3', '3-D'], ['2', '2-D']]))}
${ctl('Colour', '<select class="colsel">' + LM_COLOURS.map(([v, l]) => `<option value="${v}">${l}</option>`).join('') + '</select>')}</div>
<div class="lmheat"></div>
<div class="lmread" aria-live="polite"></div>
<div class="lmsel"></div></div>`;
  el.querySelectorAll('.seg[data-k] button').forEach(b => {
    b.onclick = () => {
      const k = b.parentElement.dataset.k; let v = b.dataset.v;
      if (b.disabled) return;
      if (k === 'D') v = Number(v);
      if (V[k] === v) return;
      lmStop(el, V);
      V[k] = v;
      if (['type', 'kind', 'doc'].includes(k)) { V.sel = null; V.hov = null; }
      lmRender(el, man);
    };
  });
  el.querySelector('.colsel').onchange = e => { V.col = e.target.value; lmRender(el, man); };
  const l0 = el.querySelector('.l0'), l1 = el.querySelector('.l1'), lock = el.querySelector('.lock'), tp = el.querySelector('.tp');
  l0.oninput = () => { lmStop(el, V); V.l[0] = Number(l0.value); if (V.lock) V.l[1] = V.l[0]; lmRender(el, man, true); };
  l1.oninput = () => { lmStop(el, V); V.l[1] = Number(l1.value); if (V.lock) V.l[0] = V.l[1]; lmRender(el, man, true); };
  lock.onchange = () => { V.lock = lock.checked; if (V.lock) V.l[1] = V.l[0]; lmRender(el, man, true); };
  tp.oninput = () => { lmStop(el, V); V.t = Number(tp.value) - 1; lmRender(el, man, true); };
  el.querySelector('.play').onclick = () => { if (V.play) lmStop(el, V); else lmStart(el, man, V); };
}

function lmSync(el, man, V) {   // control states from V
  const key = lmRosterKey(V), Rm = man.rosters[key];
  el.querySelectorAll('.seg[data-k]').forEach(s => {
    const k = s.dataset.k;
    s.querySelectorAll('button').forEach(b => {
      const on = String(V[k]) === b.dataset.v && !(k === 'doc' && V.kind === 'doc'); b.classList.toggle('active', on); b.setAttribute('aria-pressed', on);
      let dis = false, why = '';
      if (k === 'doc') { dis = V.kind === 'doc'; why = dis ? 'the document probe pools many documents' : ''; if (!dis && !man.rosters[`tok-${V.type}-${b.dataset.v}`]) { dis = true; why = 'not run yet'; } }
      if (k === 'type' || k === 'kind') {
        const W = Object.assign({}, V, {[k]: b.dataset.v});
        const any = W.kind === 'tok' ? ['a', 'b'].some(d => man.rosters[`tok-${W.type}-${d}`]) : !!man.rosters[`doc-${W.type}`];
        if (!any) { dis = true; why = 'not run yet'; }
      }
      b.disabled = dis; b.title = why;
    });
  });
  el.querySelector('.colsel').value = V.col;
  const T = Rm ? Rm.T : man.T;
  el.querySelector('.lmvs').hidden = V.meas !== 'both';
  el.querySelector('.lrow').hidden = V.mode !== 'row';
  el.querySelector('.lcol').hidden = V.mode !== 'col';
  el.querySelector('.play').hidden = V.mode === 'sheet';
  el.querySelector('.play span').textContent = V.play ? 'Pause' : V.mode === 'row' ? 'Play along the document' : 'Play through depth';
  el.querySelector('.play').classList.toggle('on', !!V.play); el.querySelector('.play').setAttribute('aria-pressed', !!V.play);
  const l0 = el.querySelector('.l0'), l1 = el.querySelector('.l1'), tp = el.querySelector('.tp');
  l0.value = V.l[0]; l1.value = V.l[1]; el.querySelector('.o0').textContent = V.l[0]; el.querySelector('.o1').textContent = V.l[1];
  el.querySelector('.lock').checked = V.lock;
  tp.max = T; tp.value = V.t + 1; el.querySelector('.ot').textContent = `${V.t + 1} of ${T}`;
}

function lmFixRoster(man, V) {   // keep the choice on a roster that exists
  if (man.rosters[lmRosterKey(V)]) return;
  if (V.kind === 'tok') { const d = ['a', 'b'].find(x => man.rosters[`tok-${V.type}-${x}`]); if (d) { V.doc = d; return; } }
  const k = man.all.find(x => man.rosters[x] && x.startsWith(V.kind)) || man.all.find(x => man.rosters[x]);
  const [kind, type, doc] = k.split('-'); Object.assign(V, {kind, type}); if (doc) V.doc = doc;
}

function lmRender(el, man, light) {   // light: only the overlays, heatmap marks and strip changed
  const V = el.__V;
  lmFixRoster(man, V);
  const key = lmRosterKey(V), geoms = lmGeoms(V);
  const R = LM_READY[key] && geoms.every(g => LM_READY[key].U[g]) ? LM_READY[key] : null;
  lmSync(el, man, V);
  const box = el.querySelector('.lmpanels');
  if (box.dataset.g !== geoms.join(',')) {
    box.querySelectorAll('.lmplot').forEach(lmPurge);
    box.innerHTML = geoms.map(g => `<div class="lmpanel" data-g="${g}"><div class="lmptitle"><b>${LM_GNAME[g]}</b> <span>${LM_GSUB[g]}</span></div>` +
      `<div class="lmplot"></div><div class="lmfid"></div></div>`).join('');
    box.dataset.g = geoms.join(','); box.classList.toggle('two', geoms.length === 2);
    light = false;
  }
  if (!R) {
    box.querySelectorAll('.lmplot').forEach(d => { if (!d.querySelector('.main-svg')) Plotly.newPlot(d, [], L({height: 420, xaxis: {visible: false}, yaxis: {visible: false},
      annotations: [{text: 'Loading the readings…', showarrow: false, font: {size: 14, color: TH().muted}}]}), Object.assign({}, CONFIG, {displayModeBar: false})); });
    el.querySelector('.lmheat').innerHTML = ''; const sb = el.querySelector('.lmstrip'); sb.innerHTML = ''; delete sb.dataset.key;
    lmGet(man, key, geoms).then(() => { if (lmRosterKey(el.__V) === key) lmRender(el, man); }).catch(e => {
      console.error(e);
      box.querySelectorAll('.lmplot').forEach(d => Plotly.relayout(d, {annotations: [{text: 'Could not load these readings: ' + lmEsc(e.message), showarrow: false}]}));
    });
    return;
  }
  if (V.t >= R.T) V.t = R.T - 1;
  if (box.dataset.key !== key + V.lay + V.D) light = false;
  lmStrip(el, man, R, V);
  if (!light) {
    box.dataset.key = key + V.lay + V.D;
    for (const P of box.querySelectorAll('.lmpanel')) lmPanel(el, man, R, V, P);
    lmLegend(el, man, R, V);
    lmHeat(el, man, R, V);
    lmSelBox(el, man, R, V);
  } else lmOverlays(el, R, V);
  lmHeatMarks(el, R, V);
}

function lmXYZ(R, g, V) { const L_ = R.J.view[g].lay[V.lay + V.D]; return {xyz: L_.xyz, rho: L_.rho, nn: L_.nn}; }

function lmPointCols(R, V, g, t) {   // colour of every point, in index order, as rgba strings
  const {J, S, T, n} = R, cols = new Array(n), hue = [t.S[0], t.S[1]], dim = V.mode !== 'sheet';
  const a = dim ? 0.45 : 0.95, lo = t.dark ? 0.45 : 0.32;
  const vs = lmVs(V, g) === 'ea50' ? g : lmVs(V, g), ov = J.compare[vs] && J.compare[vs].nn_overlap, cross = J.grids[g].cross;
  const posScale = [[0, lmMix(t.surface, t.S[2], 0.25)], [1, lmMix(t.S[2], t.ink, 0.35)]];
  const cmax = lmCrossMax(R, g);
  for (let p = 0; p < n; p++) {
    const m = R.mi[p], l = R.li[p], tt = R.ti[p];
    let c;
    if (V.col === 'depth') c = lmMix(t.surface, t.S[6], 0.18 + 0.82 * l / (S - 1), a);
    else if (V.col === 'pos') c = lmRamp(posScale, T > 1 ? tt / (T - 1) : 0, a);
    else if (V.col === 'sel' && V.sel != null) c = lmAngCol(lmAngle(R, g, V.sel, p), a);
    else if (V.col === 'cross') c = cross[l][tt] == null ? lmMix(t.neutral, t.neutral, 0, a) : lmRamp(seq(), 1 - Math.min(cross[l][tt], cmax) / cmax, a);
    else if (V.col === 'shared') { const q = lmRepOf(R, p), v = ov ? ov[m][R.li[q]][R.ti[q]] : null; c = v == null ? lmMix(t.neutral, t.neutral, 0, a * 0.6) : lmRamp(seq(), v, a); }
    else c = lmMix(t.surface, hue[m], lo + (1 - lo) * l / (S - 1), a);
    cols[p] = dim ? lmMix(c, t.surface, t.dark ? 0.7 : 0.6) : c;   // opaque fade: scatter3d ignores per-point alpha
  }
  return cols;
}

function lmPanel(el, man, R, V, P) {
  const t = TH(), g = P.dataset.g, D = V.D, {J, S, T, n} = R, {xyz, rho, nn} = lmXYZ(R, g, V);
  const gd = P.querySelector('.lmplot'), two = V.meas === 'both', narrow = window.innerWidth < 760;
  const hue = [t.S[0], t.S[1]], dim = V.mode !== 'sheet', big = n > 1000;
  const typ = D === 3 ? 'scatter3d' : 'scattergl';
  const C = k => xyz.map(r => r[k]);
  const X = C(0), Y = C(1), Z = D === 3 ? C(2) : null;
  if (gd.__lmD != null && gd.__lmD !== D) lmPurge(gd);   // 3-D and 2-D use different WebGL scenes
  gd.__lmD = D;
  const tr = [];
  const line = (m, along) => {   // along 'depth': one line per position; 'pos': one per layer
    const x = [], y = [], z = [];
    const outer = along === 'depth' ? T : S, inner = along === 'depth' ? S : T;
    for (let a = 0; a < outer; a++) {
      for (let b = 0; b < inner; b++) { const p = along === 'depth' ? R.idx(m, b, a) : R.idx(m, a, b); x.push(X[p]); y.push(Y[p]); if (Z) z.push(Z[p]); }
      x.push(null); y.push(null); if (Z) z.push(null);
    }
    const alpha = dim ? (t.dark ? 0.22 : 0.18) : (along === 'depth' ? 0.75 : 0.5);
    const o = {type: typ, mode: 'lines', x, y, line: {color: lmMix(hue[m], t.surface, 1 - alpha), width: along === 'depth' ? 1.6 : 1.1}, hoverinfo: 'skip', connectgaps: false};
    if (Z) o.z = z;
    return o;
  };
  for (const along of ['depth', 'pos']) for (let m = 0; m < 2; m++) tr.push(line(m, along));
  const cols = lmPointCols(R, V, g, t);
  for (let m = 0; m < 2; m++) {
    const ids = []; for (let p = m * S * T; p < (m + 1) * S * T; p++) ids.push(p);
    const sym = m === 0 ? 'circle' : 'diamond';
    const o = {type: typ, mode: 'markers', x: ids.map(p => X[p]), y: ids.map(p => Y[p]), customdata: ids,
      text: ids.map(p => lmPname(R, man, p) + (R.off[p] ? ' · off target' : '')), hovertemplate: '%{text}<extra></extra>', hoverlabel: {bgcolor: t.surface, bordercolor: t.axis, font: {color: t.ink, size: 12}},
      marker: {color: ids.map(p => cols[p]), size: D === 3 ? (big ? 3.2 : 5) : (big ? 5.5 : 9), symbol: ids.map(p => R.off[p] ? sym + '-open' : sym),
        line: {width: 0}}};
    if (Z) o.z = ids.map(p => Z[p]);
    tr.push(o);
  }
  const ov = lmOverlayTraces(R, V, g, t, xyz);
  for (const o of ov) { o.type = D === 3 ? 'scatter3d' : 'scattergl';   // same layer as the points: SVG traces sit under the WebGL canvas
    o.hoverinfo = 'skip'; tr.push(o); }
  const H = narrow ? 380 : two ? 470 : Math.max(420, Math.min(540, Math.round(el.clientWidth * 0.45)));
  const ax3 = {showticklabels: false, title: {text: ''}, showspikes: false, gridcolor: t.grid, zerolinecolor: t.grid, showbackground: false, linecolor: t.axis};
  const lay = D === 3
    ? L({height: H, margin: {l: 0, r: 0, t: 0, b: 0}, uirevision: 'lm' + V.lay + D,
      scene: {xaxis: ax3, yaxis: ax3, zaxis: ax3, aspectmode: 'data', camera: V.cam, dragmode: 'orbit'}})
    : L({height: H, margin: {l: 8, r: 8, t: 6, b: 8}, uirevision: 'lm' + V.lay + D,
      xaxis: AX({showticklabels: false, ticks: '', title: {text: ''}, zeroline: false, showline: false}),
      yaxis: AX({showticklabels: false, ticks: '', title: {text: ''}, zeroline: false, showline: false, scaleanchor: 'x'}), dragmode: 'pan'});
  lay.hoverlabel = {bgcolor: t.surface, bordercolor: t.axis, font: {color: t.ink, size: 12}};
  Plotly.react(gd, tr, lay, Object.assign({}, CONFIG, {displayModeBar: !narrow, scrollZoom: D === 2 && !narrow}));
  P.querySelector('.lmfid').innerHTML = `Picture fidelity: distance ranks ${rho.toFixed(2)}, neighbours kept ${(100 * nn).toFixed(0)}%` +
    ` · ${R.J.view[g].participation.toFixed(1)} effective dimensions in the full space`;
  if (!gd.__lmBound) {
    gd.__lmBound = true;
    gd.on('plotly_click', ev => { const pt = ev.points && ev.points.find(q => q.customdata != null); if (!pt) return;
      const V_ = el.__V; V_.sel = V_.sel === pt.customdata ? null : pt.customdata;
      lmRender(el, man); });
    // Overlays are restyled on the next frame: a restyle inside Plotly's own render callback redraws the scene under it and breaks the 3-D loop.
    const later = () => { cancelAnimationFrame(el.__lmRaf); el.__lmRaf = requestAnimationFrame(() => { const V_ = el.__V, R_ = LM_READY[lmRosterKey(V_)];
      if (R_) { lmOverlays(el, R_, V_); lmHeatMarks(el, R_, V_); } }); };
    gd.on('plotly_hover', ev => { const pt = ev.points && ev.points.find(q => q.customdata != null); if (!pt) return;
      const V_ = el.__V; if (V_.hov && V_.hov.from === gd && V_.hov.pts[0] === pt.customdata) return;
      V_.hov = {pts: [pt.customdata], cell: null, from: gd}; lmReadPoint(el, man, pt.customdata); later(); });
    gd.on('plotly_unhover', () => { const V_ = el.__V; if (V_.hov && V_.hov.from === gd) { V_.hov = null; later(); } });
    gd.on('plotly_relayout', ev => {   // one camera for every 3-D panel
      const cam = ev && ev['scene.camera']; if (!cam || gd.__lmSync) return;
      el.__V.cam = cam;
      el.querySelectorAll('.lmplot').forEach(o => { if (o !== gd && o._fullLayout && o._fullLayout.scene) { o.__lmSync = true; Plotly.relayout(o, {'scene.camera': cam}).then(() => { o.__lmSync = false; }); } });
    });
  }
}

/* overlay traces, in fixed order after the six base traces:
   6, 7 the chosen path of each model (faint, whole); 8, 9 its part played so far; 10 the playhead;
   11 links to nearest points both geometries share; 12 links only this geometry has; 13 selection and its nearest; 14 hover ring */
const LM_OV0 = 6;
function lmPath(R, V) {   // per model: point indices of the chosen path, and the head position along it (fractional)
  const {S, T} = R;
  if (V.mode === 'row') return [0, 1].map(m => ({ids: Array.from({length: T}, (_, t) => R.idx(m, V.l[m], t)), head: V.play ? V.u : V.t}));
  if (V.mode === 'col' || (V.mode === 'sheet' && V.peek != null)) {
    const tt = V.mode === 'sheet' ? V.peek : V.t;
    return [0, 1].map(m => ({ids: Array.from({length: S}, (_, l) => R.idx(m, l, tt)), head: V.play ? V.u : null}));
  }
  return null;
}
function lmOverlayTraces(R, V, g, t, xyz) {
  const D = V.D, hue = [t.S[0], t.S[1]], at = p => xyz[p];
  const pack = (pts, extra) => { const o = {x: pts.map(q => q ? q[0] : null), y: pts.map(q => q ? q[1] : null)}; if (D === 3) o.z = pts.map(q => q ? q[2] : null); return Object.assign(o, extra || {}); };
  const out = [];
  const path = lmPath(R, V);
  const lerp = (ids, u) => { const i = Math.max(0, Math.min(ids.length - 1, Math.floor(u))), j = Math.min(ids.length - 1, i + 1), f = u - i, A = at(ids[i]), B = at(ids[j]); return A.map((v, k) => v + (B[k] - v) * f); };
  for (let m = 0; m < 2; m++) {
    const ids = path ? path[m].ids : [];
    out.push(pack(ids.map(at), {mode: 'lines+markers', line: {color: lmMix(hue[m], hue[m], 0, 0.4), width: D === 3 ? 4 : 2.5},
      marker: {color: hue[m], symbol: 'square', size: ids.map((_, i) => i === 0 ? (D === 3 ? 8 : 13) : 0)}}));
  }
  for (let m = 0; m < 2; m++) {
    let pts = [];
    if (path) { const ids = path[m].ids, h = (V.play && path[m].head != null) ? path[m].head : ids.length - 1;
      for (let i = 0; i <= Math.floor(h); i++) pts.push(at(ids[i])); if (h % 1) pts.push(lerp(ids, h)); }
    out.push(pack(pts, {mode: 'lines+markers', line: {color: hue[m], width: D === 3 ? 7 : 4}, marker: {color: hue[m], size: D === 3 ? 4 : 6, symbol: m ? 'diamond' : 'circle'}}));
  }
  const heads = [];
  if (path) for (let m = 0; m < 2; m++) if (path[m].head != null) heads.push(lerp(path[m].ids, Math.min(path[m].head, path[m].ids.length - 1)));
  out.push(pack(heads, {mode: 'markers', marker: {color: heads.map((_, m) => hue[m]), size: D === 3 ? 11 : 15, symbol: heads.map((_, m) => m ? 'diamond' : 'circle'), line: {color: t.ink, width: 2}}}));
  // selection: links to its nearest points in this geometry; in side-by-side, grey where the other geometry agrees, red where it does not
  const both = [[], []], marks = [], mcol = [];
  if (V.sel != null) {
    const mine = lmNearest(R, g, V.sel).map(x => x[1]);
    const other = V.meas === 'both' ? new Set(lmNearest(R, lmVs(V, g), V.sel).map(x => x[1])) : null;
    const s = at(V.sel);
    for (const j of mine) { const k = other && !other.has(j) ? 1 : 0; both[k].push(s, at(j), null); marks.push(at(j)); mcol.push(k ? t.S[7] : t.ink2); }
    marks.push(s); mcol.push(t.ink);
  }
  out.push(pack(both[0], {mode: 'lines', line: {color: lmMix(t.ink2, t.ink2, 0, 0.75), width: 2}}));
  out.push(pack(both[1], {mode: 'lines', line: {color: t.S[7], width: 2, dash: D === 3 ? undefined : 'dot'}}));
  out.push(pack(marks, {mode: 'markers', marker: {color: mcol, size: mcol.map((_, i) => i === mcol.length - 1 ? (D === 3 ? 10 : 14) : (D === 3 ? 6 : 9)),
    symbol: mcol.map((_, i) => i === mcol.length - 1 ? 'x' : 'circle-open'), line: {color: mcol, width: 2}}}));
  const hv = V.hov ? V.hov.pts.map(at) : [];
  out.push(pack(hv, {mode: 'markers', marker: {color: 'rgba(0,0,0,0)', size: D === 3 ? 12 : 18, symbol: 'circle-open', line: {color: t.ink, width: 2.5}}}));
  return out;
}
function lmOverlays(el, R, V) {   // restyle only the overlay traces of every panel
  if (!R) return;
  const t = TH();
  el.querySelectorAll('.lmpanel').forEach(P => {
    const gd = P.querySelector('.lmplot'); if (!gd.data || gd.data.length < LM_OV0 + 9) return;
    const ov = lmOverlayTraces(R, V, P.dataset.g, t, lmXYZ(R, P.dataset.g, V).xyz);
    const upd = {x: ov.map(o => o.x), y: ov.map(o => o.y), 'marker.color': ov.map(o => o.marker ? o.marker.color : undefined),
      'marker.symbol': ov.map(o => o.marker ? o.marker.symbol : undefined), 'marker.size': ov.map(o => o.marker ? o.marker.size : undefined)};
    if (V.D === 3) upd.z = ov.map(o => o.z);
    if (gd.__lmBusy) return;
    gd.__lmBusy = true;
    try { Plotly.restyle(gd, upd, ov.map((_, i) => LM_OV0 + i)); } finally { gd.__lmBusy = false; }
  });
}

/* ----------------------------------------------------------------------- play */

function lmStart(el, man, V) {
  const R = LM_READY[lmRosterKey(V)]; if (!R || V.mode === 'sheet') return;
  const len = V.mode === 'row' ? R.T : R.S, dur = V.mode === 'row' ? Math.max(2500, Math.min(9000, R.T * 140)) : 6000;
  const still = lmStill(), t0 = performance.now();
  V.play = {t0}; V.u = 0;
  let last = 0;
  const step = now => {
    if (!V.play || V.play.t0 !== t0) return;
    let u = (now - t0) / dur * (len - 1);
    if (still) u = Math.floor(u);
    if (u >= len - 1) { V.u = len - 1; if (V.mode === 'row') V.t = len - 1; lmStop(el, V, true); lmRender(el, man, true); return; }
    if (now - last > (V.D === 3 ? 45 : 30)) {
      last = now; V.u = u; if (V.mode === 'row') V.t = Math.round(u);
      lmOverlays(el, R, V); lmHeatMarks(el, R, V); lmStripLit(el, R, V); lmSync(el, man, V);
    }
    V.play.raf = requestAnimationFrame(step);
  };
  lmSync(el, man, V);
  V.play.raf = requestAnimationFrame(step);
}
function lmStop(el, V, quiet) {
  if (!V.play) return;
  cancelAnimationFrame(V.play.raf); V.play = null; V.u = null;
  if (!quiet) { const b = el.querySelector('.play'); if (b) { b.classList.remove('on'); b.setAttribute('aria-pressed', 'false'); b.querySelector('span').textContent = V.mode === 'row' ? 'Play along the document' : 'Play through depth'; } }
}

/* ----------------------------------------------------------------------- token strip */

function lmStrip(el, man, R, V) {
  const box = el.querySelector('.lmstrip'), J = R.J, key = lmRosterKey(V);
  if (box.dataset.key !== key) {
    box.dataset.key = key;
    const lab = J.pieces ? `<b>${lmEsc(man.rosters[key].lab)}</b>: the document's first ${R.T} tokens (point or tap one to follow that position)`
      : `<b>${lmEsc(man.rosters[key].lab)}</b>: positions 1 to ${R.T}, each pooling ${J.N.toLocaleString('en')} documents (point or tap one)`;
    el.querySelector('.lmstriplab').innerHTML = lab;
    box.innerHTML = Array.from({length: R.T}, (_, t) => `<button type="button" class="tk" data-t="${t}" title="position ${t + 1}">${J.pieces ? lmPiece(J.pieces[t]) : t + 1}</button>`).join('');
    box.querySelectorAll('.tk').forEach(b => {
      const t = Number(b.dataset.t);
      b.onmouseenter = () => { const V_ = el.__V; if (V_.play) return; if (V_.mode === 'sheet') { V_.peek = t; } else if (V_.mode === 'col' || V_.mode === 'row') V_.t = t; lmRender(el, man, true); };
      b.onmouseleave = () => { const V_ = el.__V; if (V_.peek != null) { V_.peek = null; lmRender(el, man, true); } };
      b.onclick = () => { const V_ = el.__V; lmStop(el, V_); V_.peek = null; V_.t = t; if (V_.mode === 'sheet') { V_.mode = 'col'; lmRender(el, man); } else lmRender(el, man, true); };
    });
  }
  lmStripLit(el, R, V);
}
function lmStripLit(el, R, V) {
  const cur = V.mode === 'row' ? (V.play ? Math.round(V.u) : V.t) : V.mode === 'col' ? V.t : V.peek;
  el.querySelectorAll('.lmstrip .tk').forEach(b => b.classList.toggle('on', Number(b.dataset.t) === cur));
}

/* ----------------------------------------------------------------------- legend and readouts */

function lmLegend(el, man, R, V) {
  const t = TH(), lo = t.dark ? 0.45 : 0.32, sw = (c, sym) => `<i class="sym ${sym}" style="--c:${c}"></i>`;
  const grad = (a, b) => `<i class="grad" style="background:linear-gradient(90deg, ${a}, ${b})"></i>`;
  const ramp = s => `<i class="grad" style="background:linear-gradient(90deg, ${s.map(([u, c]) => `${c} ${100 * u}%`).join(', ')})"></i>`;
  const sq = seq(), rev = sq.map(([u, c]) => [1 - u, c]).reverse();
  let key = `<span>${sw(t.S[0], 'c')} ${man.nets[0]}</span><span>${sw(t.S[1], 'd')} ${man.nets[1]}</span><span>${sw(t.ink2, 'c open')} off target</span>`;
  if (V.col === 'model') key += `<span>${grad(lmMix(t.surface, t.ink2, lo), t.ink2)} embedding → last layer</span>`;
  else if (V.col === 'depth') key += `<span>layer 0 ${grad(lmMix(t.surface, t.S[6], 0.18), t.S[6])} 16</span>`;
  else if (V.col === 'pos') key += `<span>position 1 ${grad(lmMix(t.surface, t.S[2], 0.25), lmMix(t.S[2], t.ink, 0.35))} ${R.T}</span>`;
  else if (V.col === 'sel') key += V.sel == null ? '<span class="hint">Click a point to colour every point by its angle to it.</span>'
    : `<span>angle to the clicked point: 0 ${ramp(rev)} ≥ 1.57 rad</span>`;
  else if (V.col === 'cross') key += `<span>angle between the two models at the same layer and position: 0 ${ramp(rev)} ` + lmGeoms(V).map(g => `≥ ${lmCrossMax(R, g).toFixed(2)} rad${lmGeoms(V).length > 1 ? ' (' + LM_GNAME[g] + ')' : ''}`).join(', ') + '</span>';
  else if (V.col === 'shared') key += `<span>share of a point's 10 nearest points that the walk and ${LM_GNAME[lmVs(V, 'ea50')]} both have: 0 ${ramp(sq)} 100%; grey: not computed (repeated or off target)</span>`;
  if (V.col !== 'model') key += '<span class="hint">Points take this colouring; lines and highlighted paths keep the model colours.</span>';
  if (V.mode !== 'sheet') key += `<span>${sw(t.ink2, 's')} start of the highlighted path (${V.mode === 'row' ? 'position 1' : 'the embedding'})</span>`;
  if (V.sel != null) key += `<span>${sw(t.ink, 'x')} clicked point, rings: its 10 nearest by true angle${V.meas === 'both' ? `, <b style="color:${t.S[7]}">red</b> where the other geometry disagrees` : ''}</span>`;
  el.querySelector('.lmlegend').innerHTML = key;
}
function lmReadPoint(el, man, p) {
  const V = el.__V, R = LM_READY[lmRosterKey(V)]; if (!R) return;
  const geoms = lmGeoms(V);
  const l = R.li[p], tt = R.ti[p], m = R.mi[p];
  const parts = geoms.map(g => { const G = R.J.grids[g], c = G.cross[l][tt];
    return `${LM_GNAME[g]}: to the other model at this cell ${c == null ? 'n/a' : c.toFixed(2)} rad`; });
  el.querySelector('.lmread').innerHTML = `${lmPname(R, man, p)}${R.off[p] ? ' · off target' : ''} · ${parts.join(' · ')}`;
}
function lmSelBox(el, man, R, V) {
  const box = el.querySelector('.lmsel');
  if (V.sel == null) { box.innerHTML = '<div class="hint">Click or tap a point to list its 10 nearest points by true angle.</div>'; return; }
  const geoms = lmGeoms(V);
  const lists = geoms.map(g => lmNearest(R, g, V.sel));
  const sets = lists.map(L_ => new Set(L_.map(x => x[1])));
  const shared = geoms.length === 2 ? lists[0].filter(x => sets[1].has(x[1])).length : null;
  box.innerHTML = `<div class="sh"><b>${lmPname(R, man, V.sel)}</b>${shared != null ? ` · the walk and ${LM_GNAME[geoms[1]]} share <b>${shared} of ${LM_K}</b> nearest points` : ''}
<button type="button" class="clr">Clear</button></div><div class="lists">` + geoms.map((g, k) => `<table><caption>${LM_GNAME[g]}</caption>
<thead><tr><th>#</th><th>reading</th><th class="n">angle (rad)</th></tr></thead><tbody>` + lists[k].map(([a, j], r) =>
    `<tr class="pick${geoms.length === 2 && !sets[1 - k].has(j) ? ' only' : ''}" data-p="${j}" tabindex="0" role="button"><td>${r + 1}</td><td>${lmPname(R, man, j)}</td><td class="n">${a.toFixed(3)}</td></tr>`).join('') +
    '</tbody></table>').join('') + '</div>' + (geoms.length === 2 ? '<div class="note">Red rows: not among the other geometry\'s 10 nearest.</div>' : '');
  box.querySelector('.clr').onclick = () => { V.sel = null; lmRender(el, man); };
  box.querySelectorAll('tr.pick').forEach(tr => { const go = () => { V.sel = Number(tr.dataset.p); lmRender(el, man); };
    tr.onclick = go; tr.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } }; });
}

/* ----------------------------------------------------------------------- linked heatmaps (layer by position) */

const LM_HQ = [['lay', 0, 'depth step'], ['lay', 1, 'depth step'], ['tok', 0, 'token step'], ['tok', 1, 'token step'], ['cross', null, 'between the models']];
function lmHeatVal(R, g, q, m, l, t) {   // the value at cell (l, t): the step into it, or the cross-model angle there
  const G = R.J.grids[g];
  if (q === 'lay') return l > 0 ? G.layer_step[m][l - 1][t] : null;
  if (q === 'tok') return t > 0 ? G.token_step[m][l][t - 1] : null;
  return G.cross[l][t];
}
function lmHeatPts(R, q, m, l, t) {
  if (q === 'lay') return l > 0 ? [R.idx(m, l - 1, t), R.idx(m, l, t)] : [R.idx(m, l, t)];
  if (q === 'tok') return t > 0 ? [R.idx(m, l, t - 1), R.idx(m, l, t)] : [R.idx(m, l, t)];
  return [R.idx(0, l, t), R.idx(1, l, t)];
}
function lmHeat(el, man, R, V) {
  const box = el.querySelector('.lmheat'), t = TH(), geoms = lmGeoms(V);
  const {S, T} = R, sq = seq(), rev = sq.map(([u, c]) => [1 - u, c]).reverse();
  const hmaxOf = {};
  for (const g of geoms) { const G = R.J.grids[g], vals = [];
    for (const A of [G.layer_step, G.token_step, G.cross]) for (const v of A.flat(3)) if (v != null && isFinite(v)) vals.push(v);
    vals.sort((a, b) => a - b);
    hmaxOf[g] = Math.min(LM_ANG, Math.max(0.1, Math.ceil((vals[Math.floor(0.99 * (vals.length - 1))] || LM_ANG) * 20) / 20)); }
  const top = g => hmaxOf[g] < LM_ANG - 0.01 ? '≥ ' + hmaxOf[g].toFixed(2) : '1.57';
  const refs = R.J.grids.ea50.cross_perm ? lmMed(R.J.grids.ea50.cross_perm.flat()) : null;
  box.innerHTML = `<div class="hhead"><span>Angle between neighbouring readings, radians (darker is closer): 0 ` +
    `<i class="grad" style="background:linear-gradient(90deg, ${rev.map(([u, c]) => `${c} ${100 * u}%`).join(', ')})"></i> ${geoms.length > 1 ? 'top of the scale beside each row' : top(geoms[0])}` +
    (refs != null ? ` · <span class="ref">walk angle between unrelated probe arrangements (median permutation reference): ${refs.toFixed(2)}</span>` : '') +
    `</span><span class="muted">In each grid layer 0 is at the bottom, position 1 at the left. Hatched: off target. Token steps start at position 2. Black outline: the chosen layer or position; red: the cell under the pointer.</span></div>` +
    geoms.map(g => `<div class="hrow" data-g="${g}"><div class="hg"><b>${LM_GNAME[g]}</b>${geoms.length > 1 ? ` <span class="muted">scale 0 to ${top(g)} rad</span>` : ''}</div>` + LM_HQ.map(([q, m, lab], i) =>
      `<div class="hcell" data-i="${i}"><div class="ht">${m == null ? '' : `<span style="color:${t.S[m]}">${man.nets[m]}</span> `}${lab}</div>` +
      `<div class="hc"><canvas class="cv"></canvas><canvas class="mk"></canvas></div><div class="hx"><span>1</span><span>position</span><span>${T}</span></div></div>`).join('') + '</div>').join('');
  const dpr = window.devicePixelRatio || 1;
  box.querySelectorAll('.hrow').forEach(row => {
    const g = row.dataset.g;
    row.querySelectorAll('.hcell').forEach(cell => {
      const [q, m] = LM_HQ[Number(cell.dataset.i)], hc = cell.querySelector('.hc'), cv = cell.querySelector('.cv'), mk = cell.querySelector('.mk'), hmax = hmaxOf[g];
      const W = Math.max(60, hc.clientWidth), H = Math.max(68, Math.min(136, S * 6));
      for (const c of [cv, mk]) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); c.style.width = W + 'px'; c.style.height = H + 'px'; }
      hc.style.height = H + 'px';
      const x = cv.getContext('2d'); x.scale(dpr, dpr);
      const cw = W / T, ch = H / S;
      for (let l = 0; l < S; l++) for (let tt = 0; tt < T; tt++) {
        const v = lmHeatVal(R, g, q, m == null ? 0 : m, l, tt), x0 = tt * cw, y0 = (S - 1 - l) * ch;
        const off = m == null ? (R.off[R.idx(0, l, tt)] || R.off[R.idx(1, l, tt)]) : R.off[R.idx(m, l, tt)];
        x.fillStyle = v == null ? t.surface : lmRamp(sq, 1 - Math.min(v, hmax) / hmax);
        x.fillRect(x0, y0, Math.ceil(cw), Math.ceil(ch));
        if (off) { x.strokeStyle = lmMix(t.ink2, t.ink2, 0, 0.45); x.lineWidth = 1; x.beginPath(); x.moveTo(x0, y0 + ch); x.lineTo(x0 + cw, y0); x.stroke(); }
      }
      const pick = ev => { const r = mk.getBoundingClientRect(), tt = Math.floor((ev.clientX - r.left) / cw), l = S - 1 - Math.floor((ev.clientY - r.top) / ch);
        if (tt < 0 || tt >= T || l < 0 || l >= S) return null; return [l, tt]; };
      const hover = ev => { const c = pick(ev); if (!c) return; const [l, tt] = c, mm = m == null ? 0 : m, v = lmHeatVal(R, g, q, mm, l, tt);
        V.hov = {pts: lmHeatPts(R, q, mm, l, tt), cell: [l, tt]};
        const G = R.J.grids[g];
        let txt = `${LM_GNAME[g]} · ${q === 'cross' ? 'between the models' : man.nets[mm] + ' ' + (q === 'lay' ? `depth step, layer ${l - 1} to ${l}` : `token step, position ${tt} to ${tt + 1}`)}`;
        txt += q === 'cross' ? ` at layer ${l}, position ${tt + 1}` : (q === 'lay' ? ` at position ${tt + 1}` : ` at layer ${l}`);
        txt += `: ${v == null ? 'n/a' : v.toFixed(3) + ' rad'}`;
        if (q === 'cross') { const rr = G.cross_ratio[l][tt], pp = G.cross_perm ? G.cross_perm[l][tt] : null;
          txt += `${rr == null ? '' : ` = ${rr.toFixed(1)} adjacent depth steps`}${pp == null ? '' : `; permutation reference ${pp.toFixed(2)} rad`}`; }
        if (R.J.pieces) txt += ` · token “${lmPiece(R.J.pieces[tt])}”`;
        el.querySelector('.lmread').innerHTML = txt;
        lmOverlays(el, R, V); lmHeatMarks(el, R, V); };
      mk.onmousemove = hover; mk.onclick = hover;
      mk.onmouseleave = () => { V.hov = null; lmOverlays(el, R, V); lmHeatMarks(el, R, V); };
    });
  });
}
function lmHeatMarks(el, R, V) {   // the chosen path and the hovered cell on every grid
  if (!R) return;
  const t = TH(), {S, T} = R, dpr = window.devicePixelRatio || 1;
  let hc = V.hov && V.hov.cell;
  if (V.hov && !hc && V.hov.pts.length === 1) { const p = V.hov.pts[0]; hc = [R.li[p], R.ti[p]]; }
  el.querySelectorAll('.lmheat .hcell').forEach(cell => {
    const mk = cell.querySelector('.mk'), [q, m] = LM_HQ[Number(cell.dataset.i)], x = mk.getContext('2d');
    const W = mk.width / dpr, H = mk.height / dpr, cw = W / T, ch = H / S;
    x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H);
    x.strokeStyle = t.ink; x.lineWidth = 1.5;
    if (V.mode === 'row') { const ls = m == null ? [...new Set(V.l)] : [V.l[m]];
      for (const l of ls) x.strokeRect(0.75, (S - 1 - l) * ch + 0.75, W - 1.5, ch - 1.5);
      const u = V.play ? V.u : V.t; x.fillStyle = t.ink; for (const l of ls) x.fillRect(u * cw + cw / 2 - 1.5, (S - 1 - l) * ch - 2, 3, ch + 4); }
    if (V.mode === 'col' || V.peek != null) { const tt = V.mode === 'col' ? V.t : V.peek; x.strokeRect(tt * cw + 0.75, 0.75, cw - 1.5, H - 1.5);
      if (V.play) { x.fillStyle = t.ink; x.fillRect(tt * cw - 2, (S - 1 - V.u) * ch + ch / 2 - 1.5, cw + 4, 3); } }
    if (hc) { x.strokeStyle = t.S[7]; x.lineWidth = 2; x.strokeRect(hc[1] * cw + 1, (S - 1 - hc[0]) * ch + 1, Math.max(3, cw - 2), Math.max(3, ch - 2)); }
  });
}

/* ----------------------------------------------------------------------- companion figures */

FIG['lm-steps'] = (el, d, c) => {
  const t = TH(), R = d.steps[c.roster], G = R.g[c.geom], tr = [];
  for (let m = 0; m < 2; m++) {
    tr.push({type: 'scatter', mode: 'lines+markers', x: G.lay[m].map((_, l) => l + 1), y: G.lay[m], name: `${d.nets[m]}, depth step`, line: {color: t.S[m], width: 2.2},
      marker: {size: 5, symbol: m ? 'diamond' : 'circle'}, hovertemplate: `${d.nets[m]}: layer %{x} from the one below<br>median depth step %{y:.3f} rad<extra></extra>`});
    tr.push({type: 'scatter', mode: 'lines+markers', x: G.tok[m].map((_, l) => l), y: G.tok[m], name: `${d.nets[m]}, token step`, line: {color: t.S[m], width: 2.2, dash: 'dash'},
      marker: {size: 5, symbol: m ? 'diamond-open' : 'circle-open'}, hovertemplate: `${d.nets[m]}: layer %{x}<br>median token step %{y:.3f} rad<extra></extra>`});
  }
  Plotly.react(el, tr, L({height: 360, showlegend: true, legend: {orientation: 'h', x: 0, y: 1.14},
    xaxis: AX({title: {text: 'layer (0 = embedding)'}, dtick: 2, range: [-0.5, 16.5]}), yaxis: angAxis('median angle (rad)')}), CONFIG);
};

FIG['lm-corr'] = (el, d, c) => {
  const t = TH(), R = d.corr[c.roster].g[c.geom];
  const cells = gridCells(el, [0, 1].map(m => `${d.nets[m]} layer → nearest ${d.nets[1 - m]} layer${R.tau[m] == null ? '' : ` <span class="muted">(tau ${R.tau[m].toFixed(2)})</span>`}`), 2);
  [0, 1].forEach(m => {
    Plotly.react(cells[m], [{type: 'heatmap', z: R.h[m], x: [...Array(R.h[m].length).keys()], y: [...Array(R.h[m].length).keys()], zmin: 0, zmax: 1,
      colorscale: seq(), showscale: m === 1, colorbar: cbar('share of positions', {tickformat: '.0%'}),
      hovertemplate: `${d.nets[m]} layer %{y}: nearest ${d.nets[1 - m]} layer %{x} at %{z:.0%} of positions<extra></extra>`, xgap: 1, ygap: 1},
    {type: 'scatter', mode: 'lines', x: [0, 16], y: [0, 16], line: {color: t.muted, dash: 'dot', width: 1}, hoverinfo: 'skip'}],
    L({height: 330, margin: {l: 52, r: m ? 8 : 8, t: 6, b: 44}, xaxis: AX({title: {text: `${d.nets[1 - m]} layer`}, dtick: 4, constrain: 'domain'}),
      yaxis: AX({title: {text: `${d.nets[m]} layer`}, dtick: 4, scaleanchor: 'x'})}), CONFIG);
  });
};

FIG['lm-lg'] = (el, d, c) => {
  const t = TH(), A = d.agree[c.roster], man = dataFor('lm-map');
  const sc = [t.S[2], t.S[6], t.S[7]];
  const titles = d.strata.map((s, i) => `${s} <span class="muted">(Spearman ${A.sp[c.geom] && A.sp[c.geom][i] != null ? A.sp[c.geom][i].toFixed(2) : 'n/a'})</span>`)
    .concat(['every document: agreement with the walk']);
  const cells = gridCells(el, titles, 4);
  const J = LM_JSON[c.roster] && LM_JSON[c.roster].done;
  if (!J) {
    lmJson(man, c.roster).then(() => lmRedraw('lm-lg')).catch(e => console.error(e));
  }
  d.keys.forEach((s, i) => {
    const th = J ? J.scatter.theta[s] : null, x = th ? th.ea50 : [], y = th ? th[c.geom] : [];
    Plotly.react(cells[i], [{type: 'scattergl', mode: 'markers', x, y, marker: {size: 3.5, color: lmMix(sc[i], sc[i], 0, 0.45)},
      hovertemplate: 'walk %{x:.2f} rad<br>other %{y:.2f} rad<extra></extra>'},
    {type: 'scatter', mode: 'lines', x: [0, LM_ANG], y: [0, LM_ANG], line: {color: t.muted, dash: 'dash', width: 1}, hoverinfo: 'skip'}],
    L({height: 270, margin: {l: i === 0 ? 54 : 40, r: 8, t: 6, b: 44}, xaxis: angAxis('walk angle (rad)'), yaxis: angAxis(i === 0 ? `${d.names[c.geom]} (rad)` : ''),
      annotations: !J ? [{text: 'loading…', showarrow: false, x: 0.78, y: 0.78}] : x.length ? [] : [{text: 'no on-target pairs', showarrow: false, x: 0.78, y: 0.78, font: {color: t.muted}}]}), CONFIG);
  });
  const gs = ['ea15', 'ea150', 'cka', 'cka_raw'], tr = [];
  d.keys.forEach((s, i) => {
    const xs = [], ys = [], syms = [], txt = [];
    for (const [k, R] of Object.entries(d.agree)) for (const g of gs) { if (!R.sp[g] || R.sp[g][i] == null) continue;
      xs.push(R.sp[g][i]); ys.push(d.names[g]); syms.push(R.kind === 'doc' ? 'circle-open' : 'circle'); txt.push(R.lab); }
    tr.push({type: 'scatter', mode: 'markers', x: xs, y: ys, name: d.strata[i], marker: {color: sc[i], size: 9, symbol: syms, line: {width: 1.5, color: sc[i]}},
      text: txt, hovertemplate: `%{text}, ${d.strata[i]}<br>Spearman with the walk %{x:.2f}<extra>%{y}</extra>`});
  });
  const xs = [], ys = [], txt = [];
  for (const R of Object.values(d.agree)) for (const g of gs) if (R.nn[g] != null) { xs.push(R.nn[g]); ys.push(d.names[g]); txt.push(R.lab); }
  tr.push({type: 'scatter', mode: 'markers', x: xs, y: ys, name: '10 nearest shared', marker: {color: t.ink, size: 10, symbol: 'line-ns-open', line: {width: 2, color: t.ink}},
    text: txt, hovertemplate: '%{text}<br>share of the 10 nearest readings in common %{x:.0%}<extra>%{y}</extra>'});
  Plotly.react(cells[3], tr, L({height: 270, showlegend: true, legend: {orientation: 'h', x: 0, y: -0.28, font: {size: 11}}, margin: {l: 130, r: 8, t: 6, b: 40},
    xaxis: AX({range: [-0.1, 1.02], title: {text: 'agreement with the walk', font: {size: 12}}}), yaxis: AX({categoryorder: 'array', categoryarray: gs.map(g => d.names[g]), type: 'category'})}), CONFIG);
};

FIG['lm-cov'] = (el, d) => {
  const t = TH(), keys = Object.keys(d.cov);
  const cells = gridCells(el, keys.map(k => d.cov[k].lab), Math.min(2, keys.length));
  keys.forEach((k, i) => {
    const R = d.cov[k], nets = Object.keys(R.cov);
    Plotly.react(cells[i], nets.map((n, m) => ({type: 'scatter', mode: 'lines+markers', x: R.cov[n].map((_, j) => j + 1), y: R.cov[n], name: n,
      line: {color: t.S[m], width: 2}, marker: {size: 4, symbol: m ? 'diamond' : 'circle'}, text: R.pieces.map((p, j) => `“${lmEsc(p)}”, true token rank ${R.rank[n][j]}`),
      hovertemplate: `${n}, position %{x}: %{text}<br>pool holds %{y:.0%} of the probability<extra></extra>`})),
    L({height: 230, showlegend: i === 0, legend: {orientation: 'h', x: 0, y: 1.2}, margin: {l: 52, r: 8, t: 20, b: 40},
      xaxis: AX({title: {text: 'position'}}), yaxis: AX({range: [0, 1.02], tickformat: '.0%', title: {text: 'probability in pool'}})}), CONFIG);
  });
};

FIG['lm-mean'] = (el, d) => {
  const t = TH(), keys = Object.keys(d.steps);
  const cells = gridCells(el, keys.map(k => d.steps[k].lab), Math.min(2, keys.length));
  keys.forEach((k, i) => {
    const M_ = d.steps[k].mean, tr = [];
    for (let m = 0; m < 2; m++) {
      tr.push({type: 'scatter', mode: 'lines', x: M_.lay[m].map((_, l) => l + 1), y: M_.lay[m].map(r => lmMed(r)), name: `${d.nets[m]}, depth step`, line: {color: t.S[m], width: 2},
        hovertemplate: `${d.nets[m]} layer %{x}: median %{y:.2f}<extra>depth step</extra>`});
      tr.push({type: 'scatter', mode: 'lines', x: M_.tok[m].map((_, l) => l), y: M_.tok[m].map(r => lmMed(r)), name: `${d.nets[m]}, token step`, line: {color: t.S[m], width: 2, dash: 'dash'},
        hovertemplate: `${d.nets[m]} layer %{x}: median %{y:.2f}<extra>token step</extra>`});
    }
    Plotly.react(cells[i], tr, L({height: 240, showlegend: false, margin: {l: 52, r: 8, t: 10, b: 40},
      xaxis: AX({title: {text: 'layer'}, dtick: 4}), yaxis: AX({rangemode: 'tozero', title: {text: 'mean change / spread'}})}), CONFIG);
  });
};

FIG['lm-long'] = (el, d, c) => {
  const t = TH(), R = d.long[c.roster], tr = [];
  d.keys.forEach((k, m) => tr.push({type: 'scatter', mode: 'lines+markers', x: R[k].top1.map((_, l) => l), y: R[k].top1, name: d.nets[m], line: {color: t.S[m], width: 2.2},
    marker: {size: 6, symbol: m ? 'diamond' : 'circle'}, hovertemplate: `${d.nets[m]} layer %{x}: the longest input holds %{y:.1%} (median over positions)<extra></extra>`}));
  tr.push({type: 'scatter', mode: 'lines', x: [0, 16], y: [R[d.keys[0]].even, R[d.keys[0]].even], name: 'an even spread over the inputs', line: {color: t.muted, dash: 'dot', width: 1.5}, hoverinfo: 'skip'});
  Plotly.react(el, tr, L({height: 300, showlegend: true, legend: {orientation: 'h', x: 0, y: 1.16},
    xaxis: AX({title: {text: 'layer (0 = embedding)'}, dtick: 2, range: [-0.5, 16.5]}),
    yaxis: AX({title: {text: 'share of summed squared length'}, range: [-0.03, 1.03], tickformat: '.0%'})}), CONFIG);
};
