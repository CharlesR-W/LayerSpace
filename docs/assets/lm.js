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
function lmGeoms(V) { return V.two ? [V.meas, V.meas === 'ea50' ? V.vs : 'ea50'] : [V.meas]; }
function lmVs(V, g) { return g === 'ea50' ? (V.meas === 'ea50' ? V.vs : V.meas) : 'ea50'; }   // the geometry g is compared with
const LM_LAYOUTS = [['mds', 'stress MDS'], ['umap', 'UMAP'], ['pca', 'PCA']];
const LM_COLOURS = [['model', 'model, pale at the embedding'], ['depth', 'layer'], ['pos', 'position'], ['sel', 'angle to the chosen reading'],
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

/* ----------------------------------------------------------------------- the viewer: pick a reading, see the rest
   Two grids (one per model; layer up, position across) shade every reading by its true angle to one reading: the one under the
   pointer, else the pinned one (V.sel, drawn as a star). A map below draws the same angles in two or three dimensions, a ruler
   places the pinned reading's neighbours on one axis, and a list names its 10 nearest readings. */

function lmRosterKey(V) { return V.kind === 'tok' ? `tok-${V.type}-${V.doc}` : `doc-${V.type}`; }
function lmPname(R, man, p) {
  const J = R.J, t = R.ti[p], pc = J.pieces ? ` “${lmPiece(J.pieces[t])}”` : '';
  return `${man.nets[R.mi[p]]} · layer ${R.li[p]} · position ${t + 1}${pc}`;
}
const LM_SHOW = [['from', '★ the pinned reading'], ['lay', 'the layer below'], ['tok', 'the previous token'], ['cross', 'the other model, same place']];
const LM_LINES = [['col', 'the pinned position through depth'], ['row', 'the pinned layer along the document'], ['sheet', 'every line'], ['none', 'none']];
function lmFocus(V) { return V.show === 'from' && V.hov != null ? V.hov : V.sel; }   // the reading everything is measured from
function lmRef(R, g) { const G = R.J.grids[g]; return g === 'ea50' && G && G.cross_perm ? lmMed(G.cross_perm.flat()) : null; }   // walk angle between unrelated arrangements
function lmFromCap(R, g) {   // top of the colour scale for angles to one reading: 99th percentile of sampled pairs, at most the unrelated reference
  R.fcap = R.fcap || {};
  if (R.fcap[g] == null) {
    const ok = [], v = []; for (let p = 0; p < R.n; p++) if (R.rep[p] && !R.off[p]) ok.push(p);
    let s = 12345; const nx = () => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return ok[s % ok.length]; };
    for (let k = 0; k < 20000; k++) { const i = nx(), j = nx(); if (i !== j) v.push(lmAngle(R, g, i, j)); }
    v.sort((a, b) => a - b);
    let cap = Math.ceil((v[Math.floor(0.99 * (v.length - 1))] || LM_ANG) * 20) / 20;
    const ref = lmRef(R, g); if (ref != null) cap = Math.min(cap, Math.ceil(ref * 20) / 20);
    R.fcap[g] = Math.min(LM_ANG, Math.max(0.1, cap));
  }
  return R.fcap[g];
}
function lmStepCap(R, g) {   // one scale for the three kinds of neighbouring angle
  R.hmax = R.hmax || {};
  if (R.hmax[g] == null) { const G = R.J.grids[g], vals = [];
    for (const A of [G.layer_step, G.token_step, G.cross]) for (const v of A.flat(3)) if (v != null && isFinite(v)) vals.push(v);
    vals.sort((a, b) => a - b);
    R.hmax[g] = Math.min(LM_ANG, Math.max(0.1, Math.ceil((vals[Math.floor(0.99 * (vals.length - 1))] || LM_ANG) * 20) / 20)); }
  return R.hmax[g];
}
function lmCap(R, V, g) { return V.show === 'from' ? lmFromCap(R, g) : lmStepCap(R, g); }
function lmAng2(R, g, p, q) { return lmAngle(R, g, lmRepOf(R, p), lmRepOf(R, q)); }
function lmStepVal(R, g, q, m, l, t) {   // the value at cell (l, t): the step into it, or the angle to the other model there
  const G = R.J.grids[g];
  if (q === 'lay') return l > 0 ? G.layer_step[m][l - 1][t] : null;
  if (q === 'tok') return t > 0 ? G.token_step[m][l][t - 1] : null;
  return G.cross[l][t];
}
function lmOtherNearest(R, g, p) {   // the nearest on-target reading of the other model
  const m = 1 - R.mi[p]; let best = null, bv = Infinity;
  for (let j = m * R.S * R.T; j < (m + 1) * R.S * R.T; j++) if (R.rep[j] && !R.off[j]) { const a = lmAng2(R, g, p, j); if (a < bv) { bv = a; best = j; } }
  return best == null ? null : [bv, best];
}

FIG['lm-map'] = (el, man) => {
  let V = el.__V;
  if (!V) {
    const first = man.all.find(k => man.rosters[k]) || man.all[0], [kind, type, doc] = first.split('-');
    V = el.__V = {kind, type, doc: doc || 'a', meas: 'ea50', two: false, vs: 'cka_raw', show: 'from', lines: 'col', lay: 'umap', D: 2, col: 'model',
      sel: null, hov: null, cam: lmCam(28, -60, 1.5)};
    lmBuild(el, man, V);
  }
  lmRender(el, man);
};

function lmProbeCards(man) {
  const ex = man.ex || {}, N = (man.N || 1024).toLocaleString('en');
  const tk = (s, on) => `<span class="tk${on ? ' on' : ''}">${lmPiece(s)}</span>`;
  const chips = kind => man.all.filter(k => k.startsWith(kind + '-')).map(k => { const [, type, doc] = k.split('-');
    return `<button type="button" class="pchip" data-key="${k}">${type}${doc ? ' ' + (doc === 'a' ? 1 : 2) : ''}</button>`; }).join('');
  const tok = ex.tok ? ex.tok.cands.map(c => `<div class="row">${ex.tok.prefix.map(p => tk(p)).join('')}${tk(c, true)}</div>`).join('') : '';
  const doc = ex.doc ? ex.doc.rows.map(r => `<div class="row">${r.map((p, i) => tk(p, i === ex.doc.at)).join('')}<span class="tk more">…</span></div>`).join('') : '';
  return `<div class="lmcard" data-kind="tok" tabindex="0"><div class="cd">${tok}<div class="row more">… ${N} candidates in the dark place</div></div>
<div class="ct"><div class="ch">One document, ${N} candidate tokens</div>
<div class="cn">A reading is how the model arranges ${N} candidate tokens, each put in turn at that position after the document's own text.</div>
<div class="cc">${chips('tok')}</div></div></div>
<div class="lmcard" data-kind="doc" tabindex="0"><div class="cd">${doc}<div class="row more">… ${N} documents, read at the dark position</div></div>
<div class="ct"><div class="ch">${N} documents, one position</div>
<div class="cn">A reading is how the model arranges ${N} documents, each read up to that position. Their average is subtracted, so a position signal shared by all documents is not seen: a blue column means the documents are rearranged by each new token.</div>
<div class="cc">${chips('doc')}</div></div></div>`;
}

function lmBuild(el, man, V) {
  const seg = (k, opts) => `<span class="seg" role="group" data-k="${k}">` + opts.map(([v, lab]) => `<button type="button" data-v="${v}">${lab}</button>`).join('') + '</span>';
  const ctl = (lab, body) => `<span class="ctl"><label>${lab}</label>${body}</span>`;
  el.innerHTML = `<div class="lmwrap">
<div class="lmprobes" role="group" aria-label="Probe">${lmProbeCards(man)}</div>
<div class="controls lmdata">${ctl('Shade each reading by its angle to', seg('show', LM_SHOW))}
${ctl('Distance', seg('meas', [['ea50', 'walk'], ['cka', 'unit-length CKA'], ['cka_raw', 'raw-activation CKA']]))}</div>
<div class="lmstripwrap"><span class="lmstriplab">The document</span><div class="lmstrip" role="group" aria-label="Positions of the document"></div></div>
<div class="lmread" aria-live="polite"></div>
<div class="lmgrids"></div>
<div class="lmscale"></div>
<div class="lmlower"><div class="lmmapcol"><div class="lmh">The same readings as a map: close in angle is drawn close</div>
<div class="lmpanels"></div>
<div class="lmlegend"></div>
<details class="lmopts"><summary>Map options</summary><div class="controls lmpic">${ctl('Lines', seg('lines', LM_LINES))}${ctl('Layout', seg('lay', LM_LAYOUTS))}
${ctl('View', seg('D', [['2', '2-D'], ['3', '3-D']]))}
${ctl('Colour', '<select class="colsel">' + LM_COLOURS.map(([v, l]) => `<option value="${v}">${l}</option>`).join('') + '</select>')}
${ctl('Maps', seg('two', [['false', 'one distance'], ['true', 'two side by side']]))}
<span class="lmvs">${ctl('Walk beside', seg('vs', [['cka_raw', 'raw-activation CKA'], ['cka', 'unit-length CKA']]))}</span></div></details></div>
<div class="lmside"><div class="lmruler"></div><div class="lmsel"></div></div></div></div>`;
  el.querySelectorAll('.seg[data-k] button').forEach(b => {
    b.onclick = () => {
      const k = b.parentElement.dataset.k; let v = b.dataset.v;
      if (b.disabled) return;
      if (k === 'D') v = Number(v);
      if (k === 'two') v = v === 'true';
      if (V[k] === v) return;
      V[k] = v; V.hov = null;
      lmRender(el, man);
    };
  });
  el.querySelector('.colsel').onchange = e => { V.col = e.target.value; lmRender(el, man); };
  const pick = key => { const [kind, type, doc] = key.split('-'); Object.assign(V, {kind, type, hov: null}); if (doc) V.doc = doc; lmRender(el, man); };
  el.querySelectorAll('.pchip').forEach(b => { b.onclick = ev => { ev.stopPropagation(); if (!b.disabled) pick(b.dataset.key); }; });
  el.querySelectorAll('.lmcard').forEach(c => {
    const go = () => { if (V.kind === c.dataset.kind) return; V.kind = c.dataset.kind; V.hov = null; lmRender(el, man); };
    c.onclick = go; c.onkeydown = e => { if (e.target === c && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); go(); } };
  });
  if (window.ResizeObserver) { let w = el.clientWidth; new ResizeObserver(() => { if (Math.abs(el.clientWidth - w) > 8) { w = el.clientWidth; lmRender(el, man); } }).observe(el); }
}

function lmSync(el, man, V) {   // control states from V
  const key = lmRosterKey(V);
  el.querySelectorAll('.seg[data-k]').forEach(s => {
    const k = s.dataset.k;
    s.querySelectorAll('button').forEach(b => { const on = String(V[k]) === b.dataset.v; b.classList.toggle('active', on); b.setAttribute('aria-pressed', on); });
  });
  el.querySelectorAll('.lmcard').forEach(c => c.classList.toggle('on', c.dataset.kind === V.kind));
  el.querySelectorAll('.pchip').forEach(b => { const on = b.dataset.key === key, dis = !man.rosters[b.dataset.key];
    b.classList.toggle('active', on); b.setAttribute('aria-pressed', on); b.disabled = dis; b.title = dis ? 'not run yet' : man.rosters[b.dataset.key].lab; });
  el.querySelector('.colsel').value = V.col;
  el.querySelector('.lmvs').hidden = !(V.two && V.meas === 'ea50');
}

function lmFixRoster(man, V) {   // keep the choice on a roster that exists
  if (man.rosters[lmRosterKey(V)]) return;
  if (V.kind === 'tok') { const d = ['a', 'b'].find(x => man.rosters[`tok-${V.type}-${x}`]); if (d) { V.doc = d; return; } }
  const k = man.all.find(x => man.rosters[x] && x.startsWith(V.kind)) || man.all.find(x => man.rosters[x]);
  const [kind, type, doc] = k.split('-'); Object.assign(V, {kind, type}); if (doc) V.doc = doc;
}

function lmHover(el, man, p) {   // preview: measure everything from p until the pointer leaves
  const V = el.__V; if (V.hov === p) return;
  V.hov = p;
  cancelAnimationFrame(el.__lmRaf); el.__lmRaf = requestAnimationFrame(() => lmRender(el, man, true));
}
function lmPin(el, man, p) { const V = el.__V; V.sel = p; V.hov = null; cancelAnimationFrame(el.__lmRaf); lmRender(el, man, true); }

function lmRender(el, man, light) {   // light: only the reading everything is measured from changed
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
    box.querySelectorAll('.lmplot').forEach(d => { if (!d.querySelector('.main-svg')) Plotly.newPlot(d, [], L({height: 360, xaxis: {visible: false}, yaxis: {visible: false},
      annotations: [{text: 'Loading the readings…', showarrow: false, font: {size: 14, color: TH().muted}}]}), Object.assign({}, CONFIG, {displayModeBar: false})); });
    el.querySelector('.lmwrap').classList.add('loading');
    lmGet(man, key, geoms).then(() => { if (lmRosterKey(el.__V) === key) lmRender(el, man); }).catch(e => {
      console.error(e);
      box.querySelectorAll('.lmplot').forEach(d => Plotly.relayout(d, {annotations: [{text: 'Could not load these readings: ' + lmEsc(e.message), showarrow: false}]}));
    });
    return;
  }
  el.querySelector('.lmwrap').classList.remove('loading');
  if (V.sel == null || V.sel >= R.n) V.sel = R.idx(0, Math.min(8, R.S - 1), Math.min(23, R.T - 1));
  if (V.hov != null && V.hov >= R.n) V.hov = null;
  const sig = [key, V.lay, V.D, V.col, V.lines, V.show, V.meas, V.two, V.vs, TH().dark, el.clientWidth].join('|');
  if (box.dataset.key !== sig) light = false;
  lmStrip(el, man, R, V);
  if (!light) {
    box.dataset.key = sig;
    lmGrids(el, man, R, V);
    for (const P of box.querySelectorAll('.lmpanel')) lmPanel(el, man, R, V, P);
    lmLegend(el, man, R, V);
  } else { lmGridPaint(el, R, V); lmMapLight(el, R, V); }
  lmGridMarks(el, R, V);
  lmScale(el, man, R, V);
  lmRead(el, man, R, V);
  lmRuler(el, man, R, V);
  lmSelBox(el, man, R, V);
}

/* ----------------------------------------------------------------------- the two grids (layer by position) */

function lmGrids(el, man, R, V) {
  const box = el.querySelector('.lmgrids'), t = TH(), {S, T} = R;
  const sig = [lmRosterKey(V), box.clientWidth, t.dark].join('|');
  if (box.dataset.sig !== sig) {
    box.dataset.sig = sig;
    box.innerHTML = [0, 1].map(m => `<div class="lmg" data-m="${m}"><div class="gt"><b style="color:${t.S[m]}">${man.nets[m]}</b></div>` +
      `<div class="gc"><canvas class="cv"></canvas><canvas class="mk" role="img" aria-label="${man.nets[m]}: ${S} layers by ${T} positions"></canvas></div></div>`).join('');
    const dpr = window.devicePixelRatio || 1;
    box.querySelectorAll('.lmg').forEach(G => {
      const m = Number(G.dataset.m), gc = G.querySelector('.gc'), cv = G.querySelector('.cv'), mk = G.querySelector('.mk');
      const W = Math.max(200, gc.clientWidth), padL = 46, padR = 6, padT = 8, padB = 36;
      const cw = (W - padL - padR) / T, ch = Math.max(8, Math.min(17, Math.round(cw * 1.5))), H = padT + S * ch + padB;
      for (const c of [cv, mk]) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); c.style.width = W + 'px'; c.style.height = H + 'px'; }
      gc.style.height = H + 'px';
      gc.__geo = {W, H, padL, padR, padT, padB, cw, ch, dpr};
      const cell = ev => { const r = mk.getBoundingClientRect(), tt = Math.floor((ev.clientX - r.left - padL) / cw), l = S - 1 - Math.floor((ev.clientY - r.top - padT) / ch);
        return tt < 0 || tt >= T || l < 0 || l >= S ? null : R.idx(m, l, tt); };
      mk.onmousemove = ev => { const p = cell(ev); mk.style.cursor = p == null ? 'default' : 'pointer'; lmHover(el, man, p); };
      mk.onmouseleave = () => lmHover(el, man, null);
      mk.onclick = ev => { const p = cell(ev); if (p != null) lmPin(el, man, p); };
    });
  }
  lmGridPaint(el, R, V);
}
function lmGridPaint(el, R, V) {   // the cells and the axes
  const t = TH(), {S, T} = R, g = V.meas, sq = seq(), cap = lmCap(R, V, g), F = lmFocus(V);
  el.querySelectorAll('.lmgrids .lmg').forEach(G => {
    const m = Number(G.dataset.m), gc = G.querySelector('.gc'), o = gc.__geo, x = G.querySelector('.cv').getContext('2d');
    const {W, H, padL, padT, cw, ch, dpr} = o, gap = cw >= 6 ? 1 : 0;
    x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H);
    for (let l = 0; l < S; l++) for (let tt = 0; tt < T; tt++) {
      const p = R.idx(m, l, tt), x0 = padL + tt * cw, y0 = padT + (S - 1 - l) * ch;
      const v = V.show === 'from' ? lmAng2(R, g, F, p) : lmStepVal(R, g, V.show, m, l, tt);
      const off = V.show === 'cross' ? (R.off[R.idx(0, l, tt)] || R.off[R.idx(1, l, tt)]) : R.off[p];
      x.fillStyle = v == null ? t.soft || t.surface : lmRamp(sq, 1 - Math.min(v, cap) / cap);
      if (gap) x.fillRect(x0, y0, cw - gap, ch - gap); else x.fillRect(Math.floor(x0), y0, Math.ceil(cw), ch);
      if (off) { x.fillStyle = t.surface; x.globalAlpha = 0.55; x.fillRect(x0, y0, cw - gap, ch - gap); x.globalAlpha = 1;
        x.strokeStyle = lmMix(t.ink2, t.ink2, 0, 0.55); x.lineWidth = 1; x.beginPath(); x.moveTo(x0, y0 + ch - gap); x.lineTo(x0 + cw - gap, y0); x.stroke(); }
    }
    x.fillStyle = t.ink2; x.font = '11px ' + (getComputedStyle(el.querySelector('.lmwrap')).fontFamily || 'sans-serif'); x.textBaseline = 'middle'; x.textAlign = 'right';
    for (let l = 0; l < S; l += 4) x.fillText(String(l), padL - 9, padT + (S - 1 - l) * ch + ch / 2);
    x.textAlign = 'center'; x.textBaseline = 'top';
    const step = cw * 8 >= 26 ? 8 : 16;
    for (const tt of [0, ...Array.from({length: Math.floor(T / step)}, (_, i) => (i + 1) * step - 1)]) x.fillText(String(tt + 1), padL + tt * cw + cw / 2, padT + S * ch + 7);
    x.fillStyle = t.muted; x.fillText('position in the document →', padL + T * cw / 2, padT + S * ch + 21);
    x.save(); x.translate(10, padT + S * ch / 2); x.rotate(-Math.PI / 2); x.textBaseline = 'middle'; x.fillText('layer →', 0, 0); x.restore();
  });
}
function lmGridMarks(el, R, V) {   // the pinned reading, the reading under the pointer, and the other model's nearest reading
  if (!R) return;
  const t = TH(), {S} = R, g = V.meas, F = lmFocus(V), near = V.show === 'from' ? lmOtherNearest(R, g, F) : null;
  el.querySelectorAll('.lmgrids .lmg').forEach(G => {
    const m = Number(G.dataset.m), o = G.querySelector('.gc').__geo, x = G.querySelector('.mk').getContext('2d');
    const {W, H, padL, padT, cw, ch, dpr} = o;
    x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H);
    const cx = p => padL + R.ti[p] * cw + (cw - (cw >= 6 ? 1 : 0)) / 2, cy = p => padT + (S - 1 - R.li[p]) * ch + (ch - (cw >= 6 ? 1 : 0)) / 2;
    const A = V.hov != null ? V.hov : V.sel;
    // gutter ticks at the row and column of the chosen reading, on both grids
    x.fillStyle = t.ink;
    x.beginPath(); x.moveTo(padL - 2, cy(A)); x.lineTo(padL - 7, cy(A) - 4); x.lineTo(padL - 7, cy(A) + 4); x.fill();
    x.beginPath(); x.moveTo(cx(A), padT + S * ch + 1); x.lineTo(cx(A) - 4, padT + S * ch + 6); x.lineTo(cx(A) + 4, padT + S * ch + 6); x.fill();
    const ring = (p, col) => { x.strokeStyle = t.surface; x.lineWidth = 4; x.strokeRect(cx(p) - cw / 2 - 1, cy(p) - ch / 2 - 1, cw + 2, ch + 2);
      x.strokeStyle = col; x.lineWidth = 2; x.strokeRect(cx(p) - cw / 2 - 1, cy(p) - ch / 2 - 1, cw + 2, ch + 2); };
    if (near && R.mi[near[1]] === m) { const r = Math.max(4, Math.min(cw, ch) / 2 + 1.5);
      x.strokeStyle = t.surface; x.lineWidth = 4.5; x.beginPath(); x.arc(cx(near[1]), cy(near[1]), r, 0, 6.3); x.stroke();
      x.strokeStyle = t.ink; x.lineWidth = 2; x.beginPath(); x.arc(cx(near[1]), cy(near[1]), r, 0, 6.3); x.stroke(); }
    if (V.hov != null && V.hov !== V.sel && R.mi[V.hov] === m) ring(V.hov, t.ink);
    if (R.mi[V.sel] === m) { const px = Math.max(15, ch + 5);
      x.font = `${px}px sans-serif`; x.textAlign = 'center'; x.textBaseline = 'middle'; x.lineJoin = 'round';
      x.strokeStyle = t.surface; x.lineWidth = 3.5; x.strokeText('★', cx(V.sel), cy(V.sel) + 1); x.fillStyle = t.ink; x.fillText('★', cx(V.sel), cy(V.sel) + 1); }
  });
}
function lmScale(el, man, R, V) {
  const sq = seq(), rev = sq.map(([u, c]) => [1 - u, c]).reverse(), g = V.meas, cap = lmCap(R, V, g), ref = lmRef(R, g);
  const what = {from: 'Angle to the chosen reading', lay: 'Angle to the reading one layer below', tok: 'Angle to the reading one token earlier', cross: 'Angle to the other model\'s reading at the same layer and position'}[V.show];
  el.querySelector('.lmscale').innerHTML = `<span><span><b>${what}</b>, ${LM_GNAME[g]}:</span> 0 <i class="grad" style="background:linear-gradient(90deg, ${rev.map(([u, c]) => `${c} ${100 * u}%`).join(', ')})"></i> ` +
    `${cap < LM_ANG - 0.01 ? '≥ ' + cap.toFixed(2) : '1.57'} rad</span>` +
    (ref != null ? `<span>unrelated arrangements: ${ref.toFixed(2)} rad</span>` : '') +
    `<span><b class="star">★</b> pinned</span>` + (V.show === 'from' ? '<span><i class="ringo"></i> nearest reading in the other model</span>' : '') +
    `<span><i class="hatch"></i> off target, left out of the numbers</span>`;
}
function lmRead(el, man, R, V) {
  const g = V.meas, box = el.querySelector('.lmread'), h = V.hov;
  let s = `<b class="star">★</b> <b>${lmPname(R, man, V.sel)}</b>`;
  if (h != null && h !== V.sel) {
    const off = R.off[h] ? ' (off target)' : '';
    if (V.show === 'from') s = `Shading from <b>${lmPname(R, man, h)}</b>${off}, ${lmAng2(R, g, h, V.sel).toFixed(2)} rad from <b class="star">★</b> · click to pin it`;
    else { const v = lmStepVal(R, g, V.show, R.mi[h], R.li[h], R.ti[h]);
      s = `<b>${lmPname(R, man, h)}</b>${off}: ${v == null ? 'no reading before it' : v.toFixed(3) + ' rad'} to ${LM_SHOW.find(x => x[0] === V.show)[1]} · click to pin it`; }
  } else s += V.show === 'from' ? ' <span class="hint">Point at any cell to shade from it; click to pin it.</span>' : ' <span class="hint">Point at a cell to read its value.</span>';
  box.innerHTML = s;
}

/* ----------------------------------------------------------------------- the ruler: how far the chosen reading is from its neighbours */

function lmRuler(el, man, R, V) {
  const box = el.querySelector('.lmruler'), t = TH(), g = V.meas, {S, T} = R, F = lmFocus(V), m = R.mi[F], l = R.li[F], tt = R.ti[F];
  const A = q => R.off[q] ? null : lmAng2(R, g, F, q), ok = v => v != null;
  const span = ids => { const v = ids.map(A).filter(ok).sort((a, b) => a - b); return v.length ? {lo: v[0], hi: v[v.length - 1], med: lmMed(v)} : null; };
  const near = lmOtherNearest(R, g, F), other = man.nets[1 - m];
  const rows = [
    {lab: 'one layer away', pts: [l > 0 ? A(R.idx(m, l - 1, tt)) : null, l < S - 1 ? A(R.idx(m, l + 1, tt)) : null].filter(ok)},
    {lab: 'the other layers, same position', span: span(Array.from({length: S}, (_, k) => k).filter(k => k !== l).map(k => R.idx(m, k, tt)))},
    {lab: 'one token away', pts: [tt > 0 ? A(R.idx(m, l, tt - 1)) : null, tt < T - 1 ? A(R.idx(m, l, tt + 1)) : null].filter(ok), gapBefore: true},
    {lab: 'the other positions, same layer', span: span(Array.from({length: T}, (_, k) => k).filter(k => k !== tt).map(k => R.idx(m, l, k)))},
    {lab: `${other}, same layer and position`, pts: [A(R.idx(1 - m, l, tt))].filter(ok), gapBefore: true},
    {lab: `${other}, its nearest reading`, pts: near ? [near[0]] : [], note: near ? `layer ${R.li[near[1]]}, position ${R.ti[near[1]] + 1}` : ''},
  ];
  const cap = lmFromCap(R, g), ref = lmRef(R, g);
  const all = rows.flatMap(r => r.span ? [r.span.hi] : r.pts);
  const xmax = Math.min(LM_ANG, Math.max(cap, ref || 0, ...all) * 1.02);
  const W = Math.max(260, box.clientWidth), narrow = W < 420, labW = narrow ? 8 : 216, padR = 46, x = v => labW + v / xmax * (W - labW - padR);
  const top = 30, rh = narrow ? 36 : 23, gapH = 7; let y = top; for (const r of rows) { if (r.gapBefore) y += gapH; r.y = y + (narrow ? rh - 9 : rh / 2); y += rh; }
  const H = y + (ref != null ? 18 : 6), sq = seq(), rev = sq.map(([u, c]) => [1 - u, c]).reverse(), gid = 'lmrg' + (el.id || '');
  let s = `<defs><linearGradient id="${gid}" x1="0" x2="1" y1="0" y2="0">${rev.map(([u, c]) => `<stop offset="${u}" stop-color="${c}"/>`).join('')}</linearGradient></defs>`;
  s += `<rect x="${x(0)}" y="14" width="${x(Math.min(cap, xmax)) - x(0)}" height="7" rx="2" fill="url(#${gid})" stroke="${t.grid}" stroke-width="0.5"/>`;
  for (let v = 0; v <= xmax + 1e-9; v += 0.5) s += `<text x="${x(v)}" y="9" text-anchor="middle" class="tk">${v === 0 ? '0' : v.toFixed(1)}</text><line x1="${x(v)}" x2="${x(v)}" y1="${top - 4}" y2="${y}" stroke="${t.grid}" stroke-width="1"/>`;
  s += narrow ? `<text x="${W - 2}" y="9" text-anchor="end" class="tk">rad</text>` : `<text x="${labW - 10}" y="9" text-anchor="end" class="tk">angle (rad)</text>`;
  if (ref != null && ref <= xmax + 1e-9) s += `<line x1="${x(ref)}" x2="${x(ref)}" y1="${top - 6}" y2="${y + 3}" stroke="${t.ink2}" stroke-width="1.2" stroke-dasharray="3 3"/>` +
    `<text x="${x(ref)}" y="${y + 14}" text-anchor="end" class="tk">unrelated arrangements ↑</text>`;
  for (const r of rows) {
    s += narrow ? `<text x="${labW}" y="${r.y - 12}" class="lb">${lmEsc(r.lab)}</text>` : `<text x="${labW - 10}" y="${r.y + 4}" text-anchor="end" class="lb">${lmEsc(r.lab)}</text>`;
    let end = null;
    if (r.span) { s += `<line x1="${x(r.span.lo)}" x2="${x(r.span.hi)}" y1="${r.y}" y2="${r.y}" stroke="${t.ink2}" stroke-width="5" stroke-linecap="round" opacity="0.32"/>` +
      `<line x1="${x(r.span.med)}" x2="${x(r.span.med)}" y1="${r.y - 6}" y2="${r.y + 6}" stroke="${t.ink}" stroke-width="2.4"/>`; end = [r.span.hi, r.span.med.toFixed(2)]; }
    else if (r.pts.length) { for (const v of r.pts) s += `<circle cx="${x(v)}" cy="${r.y}" r="4.3" fill="${t.ink}" stroke="${t.surface}" stroke-width="1"/>`;
      end = [Math.max(...r.pts), r.pts.map(v => v.toFixed(2)).join(', ')]; }
    else s += `<text x="${x(0) + 4}" y="${r.y + 4}" class="tk">none</text>`;
    if (end) { const xe = x(end[0]) + 9, flip = xe + 7 * String(end[1]).length > W; s += `<text x="${flip ? x(r.span ? r.span.lo : Math.min(...r.pts)) - 9 : xe}" y="${r.y + 4}" text-anchor="${flip ? 'end' : 'start'}" class="vl">${end[1]}</text>`; }
  }
  const who = F === V.sel ? '<b class="star">★</b>' : 'the reading under the pointer';
  box.innerHTML = `<div class="lmh">From ${who} to…</div><svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Angles from the chosen reading to its neighbours">${s}</svg>` +
    `<div class="note">Dots: one reading each. Bars: the range over those readings, with the median marked.${near && rows[5].note ? ` Nearest in ${other}: ${rows[5].note}.` : ''}</div>`;
}

/* ----------------------------------------------------------------------- the map */

function lmXYZ(R, g, V) { const L_ = R.J.view[g].lay[V.lay + V.D]; return {xyz: L_.xyz, rho: L_.rho, nn: L_.nn}; }

function lmPointCols(R, V, g, t) {   // colour of every point, in index order, as rgba strings
  const {J, S, T, n} = R, cols = new Array(n), hue = [t.S[0], t.S[1]], dim = V.col !== 'sel' && (V.lines === 'col' || V.lines === 'row');
  const a = dim ? 0.45 : 0.95, lo = t.dark ? 0.45 : 0.32;
  const vs = lmVs(V, g) === 'ea50' ? g : lmVs(V, g), ov = J.compare[vs] && J.compare[vs].nn_overlap, cross = J.grids[g].cross;
  const posScale = [[0, lmMix(t.surface, t.S[2], 0.25)], [1, lmMix(t.S[2], t.ink, 0.35)]];
  const cmax = lmCrossMax(R, g), cap = lmFromCap(R, g), F = lmFocus(V), sq = seq();
  for (let p = 0; p < n; p++) {
    const m = R.mi[p], l = R.li[p], tt = R.ti[p];
    let c;
    if (V.col === 'depth') c = lmMix(t.surface, t.S[6], 0.18 + 0.82 * l / (S - 1), a);
    else if (V.col === 'pos') c = lmRamp(posScale, T > 1 ? tt / (T - 1) : 0, a);
    else if (V.col === 'sel') c = lmRamp(sq, 1 - Math.min(lmAng2(R, g, F, p), cap) / cap, a);
    else if (V.col === 'cross') c = cross[l][tt] == null ? lmMix(t.neutral, t.neutral, 0, a) : lmRamp(sq, 1 - Math.min(cross[l][tt], cmax) / cmax, a);
    else if (V.col === 'shared') { const q = lmRepOf(R, p), v = ov ? ov[m][R.li[q]][R.ti[q]] : null; c = v == null ? lmMix(t.neutral, t.neutral, 0, a * 0.6) : lmRamp(sq, v, a); }
    else c = lmMix(t.surface, hue[m], lo + (1 - lo) * l / (S - 1), a);
    cols[p] = dim ? lmMix(c, t.surface, t.dark ? 0.7 : 0.6) : c;   // opaque fade: scatter3d ignores per-point alpha
  }
  return cols;
}

function lmPanel(el, man, R, V, P) {
  const t = TH(), g = P.dataset.g, D = V.D, {S, T, n} = R, {xyz, rho, nn} = lmXYZ(R, g, V);
  const gd = P.querySelector('.lmplot'), narrow = window.innerWidth < 760;
  const hue = [t.S[0], t.S[1]], big = n > 1000;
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
    const alpha = along === 'depth' ? 0.5 : 0.3;
    const o = {type: typ, mode: 'lines', x, y, line: {color: lmMix(hue[m], t.surface, 1 - alpha), width: along === 'depth' ? 1.4 : 1}, hoverinfo: 'skip', connectgaps: false, visible: V.lines === 'sheet'};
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
      marker: {color: ids.map(p => cols[p]), size: D === 3 ? (big ? 3.4 : 5) : (big ? 6.5 : 9), symbol: ids.map(p => R.off[p] ? sym + '-open' : sym),
        line: D === 3 ? {width: 0} : {width: 0.6, color: lmMix(t.axis, t.surface, 0.3)}}};
    if (Z) o.z = ids.map(p => Z[p]);
    tr.push(o);
  }
  const ov = lmOverlayTraces(R, V, g, t, xyz);
  for (const o of ov) { o.type = typ;   // same layer as the points: SVG traces sit under the WebGL canvas
    o.hoverinfo = 'skip'; tr.push(o); }
  const H = narrow ? 360 : Math.max(400, Math.min(520, Math.round(gd.clientWidth * (V.two ? 0.95 : 0.62))));
  const ax3 = {showticklabels: false, title: {text: ''}, showspikes: false, gridcolor: t.grid, zerolinecolor: t.grid, showbackground: false, linecolor: t.axis};
  const lay = D === 3
    ? L({height: H, margin: {l: 0, r: 0, t: 0, b: 0}, uirevision: 'lm' + V.lay + D,
      scene: {xaxis: ax3, yaxis: ax3, zaxis: ax3, aspectmode: 'data', camera: V.cam, dragmode: 'orbit'}})
    : L({height: H, margin: {l: 8, r: 8, t: 6, b: 8}, uirevision: 'lm' + V.lay + D,
      xaxis: AX({showticklabels: false, ticks: '', title: {text: ''}, zeroline: false, showline: false, showgrid: false}),
      yaxis: AX({showticklabels: false, ticks: '', title: {text: ''}, zeroline: false, showline: false, showgrid: false, scaleanchor: 'x'}), dragmode: 'pan'});
  lay.hoverlabel = {bgcolor: t.surface, bordercolor: t.axis, font: {color: t.ink, size: 12}};
  lay.showlegend = false;
  gd.__lmF = lmFocus(V);
  Plotly.react(gd, tr, lay, Object.assign({}, CONFIG, {displayModeBar: false, scrollZoom: D === 2 && !narrow}));
  P.querySelector('.lmfid').innerHTML = `A ${D}-D picture loses some of the angles: it keeps their order with Spearman ${rho.toFixed(2)} and ${(100 * nn).toFixed(0)}% of each reading's 10 nearest readings. The grids above lose nothing.`;
  if (!gd.__lmBound) {
    gd.__lmBound = true;
    gd.on('plotly_click', ev => { const pt = ev.points && ev.points.find(q => q.customdata != null); if (pt) lmPin(el, man, pt.customdata); });
    // Hover is handled on the next frame: a restyle inside Plotly's own render callback redraws the scene under it and breaks the 3-D loop.
    gd.on('plotly_hover', ev => { const pt = ev.points && ev.points.find(q => q.customdata != null); if (pt) lmHover(el, man, pt.customdata); });
    gd.on('plotly_unhover', () => lmHover(el, man, null));
    gd.on('plotly_relayout', ev => {   // one camera for every 3-D panel
      const cam = ev && ev['scene.camera']; if (!cam || gd.__lmSync) return;
      el.__V.cam = cam;
      el.querySelectorAll('.lmplot').forEach(o => { if (o !== gd && o._fullLayout && o._fullLayout.scene) { o.__lmSync = true; Plotly.relayout(o, {'scene.camera': cam}).then(() => { o.__lmSync = false; }); } });
    });
  }
}

/* overlay traces, in fixed order after the six base traces:
   6, 7 the path of each model through the chosen reading; 8 links to nearest readings both geometries share; 9 links only this geometry has;
   10 the nearest readings; 11 the pinned reading; 12 the reading under the pointer */
const LM_OV0 = 6, LM_NOV = 7;
function lmPath(R, V) {   // per model: point indices of the path through the chosen reading
  const {S, T} = R, F = lmFocus(V);
  if (V.lines === 'row') return [0, 1].map(m => Array.from({length: T}, (_, t) => R.idx(m, R.li[F], t)));
  if (V.lines === 'col') return [0, 1].map(m => Array.from({length: S}, (_, l) => R.idx(m, l, R.ti[F])));
  return null;
}
function lmOverlayTraces(R, V, g, t, xyz) {
  const D = V.D, hue = [t.S[0], t.S[1]], at = p => xyz[p], F = lmFocus(V);
  const pack = (pts, extra) => { const o = {x: pts.map(q => q ? q[0] : null), y: pts.map(q => q ? q[1] : null)}; if (D === 3) o.z = pts.map(q => q ? q[2] : null); return Object.assign(o, extra || {}); };
  const out = [], path = lmPath(R, V);
  for (let m = 0; m < 2; m++) {
    const ids = path ? path[m] : [];
    out.push(pack(ids.map(at), {mode: 'lines+markers', line: {color: hue[m], width: D === 3 ? 5 : 2.6},
      marker: {color: hue[m], symbol: ids.map((_, i) => i === 0 ? 'square' : (m ? 'diamond' : 'circle')), size: ids.map((_, i) => i === 0 ? (D === 3 ? 7 : 11) : (D === 3 ? 2.5 : 4))}}));
  }
  // links from the chosen reading to its nearest readings; side by side: grey where the other geometry agrees, red where it does not
  const both = [[], []], marks = [], mcol = [];
  const mine = lmNearest(R, g, F).map(x => x[1]);
  const other = V.two ? new Set(lmNearest(R, lmVs(V, g), F).map(x => x[1])) : null;
  for (const j of mine) { const k = other && !other.has(j) ? 1 : 0; both[k].push(at(F), at(j), null); marks.push(at(j)); mcol.push(k ? t.S[7] : t.ink2); }
  out.push(pack(both[0], {mode: 'lines', line: {color: lmMix(t.ink2, t.surface, 0.35), width: D === 3 ? 2 : 1.2}}));
  out.push(pack(both[1], {mode: 'lines', line: {color: t.S[7], width: D === 3 ? 2 : 1.4}}));
  out.push(pack(marks, {mode: 'markers', marker: {color: mcol, size: D === 3 ? 6 : 11, symbol: 'circle-open', line: {color: mcol, width: 1.6}}}));
  out.push(pack([at(V.sel)], {mode: 'markers', marker: {color: t.ink, size: D === 3 ? 9 : 17, symbol: D === 3 ? 'x' : 'star', line: {color: t.surface, width: D === 3 ? 0 : 1.5}}}));
  out.push(pack(V.hov != null && V.hov !== V.sel ? [at(V.hov)] : [], {mode: 'markers', marker: {color: 'rgba(0,0,0,0)', size: D === 3 ? 12 : 18, symbol: 'circle-open', line: {color: t.ink, width: 2.5}}}));
  return out;
}
function lmMapLight(el, R, V) {   // restyle the point colours and the overlay traces of every panel
  if (!R) return;
  const t = TH(), F = lmFocus(V), {S, T} = R;
  el.querySelectorAll('.lmpanel').forEach(P => {
    const gd = P.querySelector('.lmplot'), g = P.dataset.g; if (!gd.data || gd.data.length < LM_OV0 + LM_NOV || gd.__lmBusy) return;
    gd.__lmBusy = true;
    try {
      if (V.col === 'sel' && gd.__lmF !== F) { gd.__lmF = F; const cols = lmPointCols(R, V, g, t);
        Plotly.restyle(gd, {'marker.color': [cols.slice(0, S * T), cols.slice(S * T)]}, [4, 5]); }
      const ov = lmOverlayTraces(R, V, g, t, lmXYZ(R, g, V).xyz);
      const upd = {x: ov.map(o => o.x), y: ov.map(o => o.y), 'marker.color': ov.map(o => o.marker ? o.marker.color : undefined),
        'marker.symbol': ov.map(o => o.marker ? o.marker.symbol : undefined), 'marker.size': ov.map(o => o.marker ? o.marker.size : undefined)};
      if (V.D === 3) upd.z = ov.map(o => o.z);
      Plotly.restyle(gd, upd, ov.map((_, i) => LM_OV0 + i));
    } finally { gd.__lmBusy = false; }
  });
}

/* ----------------------------------------------------------------------- token strip */

function lmStrip(el, man, R, V) {
  const box = el.querySelector('.lmstrip'), J = R.J, key = lmRosterKey(V);
  el.querySelector('.lmstripwrap').hidden = !J.pieces;
  if (box.dataset.key !== key) {
    box.dataset.key = key;
    box.innerHTML = J.pieces ? Array.from({length: R.T}, (_, t) => `<button type="button" class="tk" data-t="${t}" title="position ${t + 1}">${lmPiece(J.pieces[t])}</button>`).join('') : '';
    box.querySelectorAll('.tk').forEach(b => {
      const t = Number(b.dataset.t), at = () => { const V_ = el.__V; return R.idx(R.mi[V_.sel], R.li[V_.sel], t); };
      b.onmouseenter = () => lmHover(el, man, at());
      b.onmouseleave = () => lmHover(el, man, null);
      b.onclick = () => lmPin(el, man, at());
    });
  }
  const A = V.hov != null ? V.hov : V.sel;
  box.querySelectorAll('.tk').forEach(b => { const t = Number(b.dataset.t); b.classList.toggle('on', t === R.ti[V.sel]); b.classList.toggle('at', t === R.ti[A] && A !== V.sel); });
}

/* ----------------------------------------------------------------------- legend and the nearest readings */

function lmLegend(el, man, R, V) {
  const t = TH(), lo = t.dark ? 0.45 : 0.32, sw = (c, sym) => `<i class="sym ${sym}" style="--c:${c}"></i>`;
  const grad = (a, b) => `<i class="grad" style="background:linear-gradient(90deg, ${a}, ${b})"></i>`;
  const ramp = s => `<i class="grad" style="background:linear-gradient(90deg, ${s.map(([u, c]) => `${c} ${100 * u}%`).join(', ')})"></i>`;
  const sq = seq(), rev = sq.map(([u, c]) => [1 - u, c]).reverse();
  let key = `<span>${sw(t.ink2, 'c')} ${man.nets[0]}</span><span>${sw(t.ink2, 'd')} ${man.nets[1]}</span>`;
  if (V.col === 'sel') key += '<span>shaded as the grids are, by angle to the chosen reading</span>';
  else if (V.col === 'model') key += `<span>${grad(lmMix(t.surface, t.S[0], lo), t.S[0])} ${grad(lmMix(t.surface, t.S[1], lo), t.S[1])} embedding → last layer</span>`;
  else if (V.col === 'depth') key += `<span>layer 0 ${grad(lmMix(t.surface, t.S[6], 0.18), t.S[6])} 16</span>`;
  else if (V.col === 'pos') key += `<span>position 1 ${grad(lmMix(t.surface, t.S[2], 0.25), lmMix(t.S[2], t.ink, 0.35))} ${R.T}</span>`;
  else if (V.col === 'cross') key += `<span>angle between the two models at the same layer and position: 0 ${ramp(rev)} ` + lmGeoms(V).map(g => `≥ ${lmCrossMax(R, g).toFixed(2)} rad${lmGeoms(V).length > 1 ? ' (' + LM_GNAME[g] + ')' : ''}`).join(', ') + '</span>';
  else if (V.col === 'shared') key += `<span>share of a reading's 10 nearest readings that the walk and ${LM_GNAME[lmVs(V, 'ea50')]} both have: 0 ${ramp(sq)} 100%; grey: not computed (repeated or off target)</span>`;
  if (V.lines === 'col' || V.lines === 'row') key += `<span><i class="ln" style="--c:${t.S[0]}"></i><i class="ln" style="--c:${t.S[1]}"></i> ${V.lines === 'col' ? 'the same position through depth, from the embedding' : 'the same layer along the document, from position 1'} (${sw(t.ink2, 's')})</span>`;
  key += `<span><b class="star">★</b> pinned · <i class="ringo"></i> its 10 nearest by true angle${V.two ? `, <b style="color:${t.S[7]}">red</b> where the other distance disagrees` : ''}</span>`;
  key += `<span>${sw(t.ink2, 'c open')} off target</span>`;
  el.querySelector('.lmlegend').innerHTML = key;
}
function lmSelBox(el, man, R, V) {
  const box = el.querySelector('.lmsel'), F = lmFocus(V);
  const geoms = lmGeoms(V), t = TH(), sq = seq();
  const lists = geoms.map(g => lmNearest(R, g, F));
  const sets = lists.map(L_ => new Set(L_.map(x => x[1])));
  const shared = geoms.length === 2 ? lists[0].filter(x => sets[1].has(x[1])).length : null;
  const who = F === V.sel ? '<b class="star">★</b>' : 'the reading under the pointer';
  box.innerHTML = `<div class="lmh">The 10 readings nearest to ${who}${shared != null ? ` <span class="hint">· ${LM_GNAME[geoms[0]]} and ${LM_GNAME[geoms[1]]} share ${shared} of ${LM_K}</span>` : ''}</div><div class="lists">` +
    geoms.map((g, k) => `<table>${geoms.length === 2 ? `<caption>${LM_GNAME[g]}</caption>` : ''}
<thead><tr><th></th><th>reading</th><th class="n">angle (rad)</th></tr></thead><tbody>` + lists[k].map(([a, j]) =>
      `<tr class="pick${geoms.length === 2 && !sets[1 - k].has(j) ? ' only' : ''}" data-p="${j}" tabindex="0" role="button"><td><i class="swc" style="background:${lmRamp(sq, 1 - Math.min(a, lmFromCap(R, g)) / lmFromCap(R, g))}"></i></td><td>${lmPname(R, man, j)}</td><td class="n">${a.toFixed(3)}</td></tr>`).join('') +
      '</tbody></table>').join('') + '</div>' + (geoms.length === 2 ? '<div class="note">Red rows: not among the other distance\'s 10 nearest.</div>' : '');
  box.querySelectorAll('tr.pick').forEach(tr => { const go = () => lmPin(el, man, Number(tr.dataset.p));
    tr.onclick = go; tr.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } }; });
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
