/* LayerSpace Stage 3b: the sheet viewer (five language models, Mamba read twice) and the page's figures.
   Loaded after figs.js, whose driver draws these figures; uses its TH, L, AX, CONFIG, seq, merge, angAxis, gridCells, cbar.
   Files in data/lm/, fetched one roster at a time (see analyse_lm.py):
     <r>.json                 summaries, step grids, checks
     <r>.<g>.lay.json         joint layouts of the viewer points (raw and corrected) and the per-point sums s_off, s_diag
     <r>.<g>.<a>~<b>.u8       raw angles between the viewer points of sheets a and b (byte / 255 * pi / 2); a before b in
                              sheet order: the full block, a's points as rows; a == b: the strict upper triangle
     <r>.<a>~<b>.json         one pair of sheets: same-cell angles, nearest sites and points in both directions
   Viewer point index: a * S * Tv + l * Tv + v, v indexing the viewer positions (every second position of the run).
   The correction (subtract the chance level) is applied here, from the stored sums:
     E_ij = s_off_i s_off_j / (n (n - 1)) + s_diag_i s_diag_j / n,   corrected = max((s - E) / (1 - E), 0),
   with nearest points ranked on the unclipped value. */
'use strict';

const LM_ANG = Math.PI / 2;
const LM_K = 10;                                   // nearest readings listed and ringed for the reading in view
const LM_B64 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-';
const LM_GNAME = {ea50: 'walk', cka: 'unit-length CKA', cka_raw: 'raw-activation CKA'};
const LM_LAYOUTS = [['mds', 'stress MDS'], ['umap', 'UMAP'], ['pca', 'PCA']];
const LM_COLOURS = [['sheet', 'model, pale at the embedding'], ['depth', 'layer'], ['pos', 'position']];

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
function lmAngCol(th, alpha) { return lmRamp(seq(), 1 - Math.min(th, LM_ANG) / LM_ANG, alpha); }   // stronger blue = closer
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
function lmF(v, d) { return v == null || !isFinite(v) ? 'n/a' : Number(v).toFixed(d == null ? 2 : d); }
function lmP(v) { return v == null || !isFinite(v) ? 'n/a' : (100 * v).toFixed(0) + '%'; }

/* ----------------------------------------------------------------------- sheets: one colour each, everywhere */

function lmSheets(man) {   // hue index (into the site's series colours) and marker per sheet; Mamba's state sheet shares Mamba's hue, darker
  if (man.__si) return man.__si;
  const st = new Map((man.state || []).map(([b, s]) => [s, b])), base = new Set((man.state || []).map(([b]) => b));
  const hue = [], isS = [], sym = [];
  let k = 0;
  man.sheets.forEach((_, a) => { if (st.has(a)) { hue.push(null); isS.push(true); } else { hue.push(k++); isS.push(false); } });
  man.sheets.forEach((_, a) => { if (isS[a]) hue[a] = hue[st.get(a)]; sym.push(isS[a] ? 'diamond' : base.has(a) ? 'square' : 'circle'); });
  return (man.__si = {hue, isS, sym});
}
function lmCol(man, t, a) { const s = lmSheets(man); return s.isS[a] ? lmMix(t.S[s.hue[a]], t.ink, t.dark ? 0.3 : 0.42) : t.S[s.hue[a]]; }
function lmSymCls(man, a) { return {circle: 'c', square: 's', diamond: 'd'}[lmSheets(man).sym[a]]; }
function lmName(man, a) { return man.names[man.sheets[a]]; }

/* ----------------------------------------------------------------------- data */

const LM_CACHE = {}, LM_R = {};
function lmGet(man, name, kind) {   // one file, fetched once; the promise carries .done when resolved
  if (!LM_CACHE[name]) {
    const p = LM_CACHE[name] = fetch(`${man.base}${name}?v=${man.ver}`).then(r => {
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      return kind === 'u8' ? r.arrayBuffer().then(b => new Uint8Array(b)) : r.json();
    }).then(x => (p.done = x));
    p.catch(() => { delete LM_CACHE[name]; });
  }
  return LM_CACHE[name];
}
function lmHave(name) { const p = LM_CACHE[name]; return p ? p.done : undefined; }
function lmRoster(key) {
  const J = lmHave(key + '.json'); if (!J) return null;
  if (!LM_R[key]) LM_R[key] = lmPrep(J);
  return LM_R[key];
}
function lmPrep(J) {   // per-point facts used by every draw
  const M = J.sheets.length, S = J.S, T = J.T, pos = J.view_pos.map(p => p - 1), Tv = pos.length, n = M * S * Tv;
  const si = new Uint8Array(n), li = new Uint8Array(n), vi = new Uint16Array(n), off = new Uint8Array(n), rep = new Uint8Array(n);
  const vOf = new Int16Array(T).fill(-1); pos.forEach((t, v) => { vOf[t] = v; });
  for (let a = 0; a < M; a++) for (let l = 0; l < S; l++) for (let v = 0; v < Tv; v++) {
    const p = a * S * Tv + l * Tv + v;
    si[p] = a; li[p] = l; vi[p] = v; off[p] = J.off_target[a][l][pos[v]] ? 1 : 0;
    rep[p] = !(J.collapsed[a][l] && v > 0);   // a collapsed layer is one state: its first position stands for it
  }
  return {J, key: J.roster, M, S, T, Tv, n, nb: S * Tv, pos, vOf, si, li, vi, off, rep, N: J.N, idx: (a, l, v) => a * S * Tv + l * Tv + v};
}
function lmBlockName(R, g, a, b) { const s = R.J.sheets; return `${R.key}.${g}.${s[Math.min(a, b)]}~${s[Math.max(a, b)]}.u8`; }
function lmPairName(R, a, b) { const s = R.J.sheets; return `${R.key}.${s[Math.min(a, b)]}~${s[Math.max(a, b)]}.json`; }
function lmRawAngle(R, U, i, j) {   // U: the block of the sheets of i and j
  if (i === j) return 0;
  const a = R.si[i], b = R.si[j], nb = R.nb, x = i - a * nb, y = j - b * nb;
  if (a === b) { const lo = Math.min(x, y), hi = Math.max(x, y); return U[lo * nb - lo * (lo + 1) / 2 + (hi - lo - 1)] / 255 * LM_ANG; }
  return (a < b ? U[x * nb + y] : U[y * nb + x]) / 255 * LM_ANG;
}
function lmAff(R, Ly, U, i, j, cor) {   // affinity (cos of the angle), or its corrected value before clipping
  if (i === j) return 1;
  const s = Math.cos(lmRawAngle(R, U, i, j));
  if (!cor) return s;
  const n = R.N, E = Ly.s_off[i] * Ly.s_off[j] / (n * (n - 1)) + Ly.s_diag[i] * Ly.s_diag[j] / n;
  return (s - E) / (1 - E);
}
function lmAng(c) { return Math.acos(Math.max(0, Math.min(1, c))); }
function lmRep(R, p) { return R.rep[p] ? p : R.idx(R.si[p], R.li[p], 0); }
function lmNearest(R, Ly, U, p, b, cor) {   // the K nearest on-target points of sheet b (each collapsed layer once)
  const q = lmRep(R, p), out = [];
  for (let j = b * R.nb; j < (b + 1) * R.nb; j++) if (j !== q && R.rep[j] && !R.off[j]) out.push([lmAff(R, Ly, U, q, j, cor), j]);
  out.sort((x, y) => y[0] - x[0] || x[1] - y[1]);
  return out.slice(0, LM_K).map(([c, j]) => [lmAng(c), j]);
}
function lmDec(s, S, T) {   // nearest-answer string -> Int16Array (S * T, -1 = no answer)
  const o = new Int16Array(S * T);
  for (let i = 0; i < S * T; i++) o[i] = s[i] === '.' ? -1 : LM_B64.indexOf(s[i]);
  return o;
}

/* ----------------------------------------------------------------------- the viewer: pick a reading, see the rest
   One grid per sheet (layer up, viewer position across) shades every reading by its true angle to one reading: the one under the
   pointer, else the pinned one (V.sel, a star). The other shadings are the step into each reading (one layer, one token) and the angle
   to the pinned sheet's reading at the same place. Below: a ruler of the pinned reading's neighbours, its 10 nearest readings, and the
   same readings laid out as a map. Two sheets in detail (nearest-layer maps) sit in a closed section at the end. */

function lmVer(V) { return V.cor ? 'cor' : 'raw'; }
function lmLayKey(V) { return (V.cor && V.lay === 'pca' ? 'mds' : V.lay) + V.D; }
function lmPname(man, R, p) {
  const t = R.pos[R.vi[p]], pc = R.J.pieces && R.J.pieces[t] != null ? ` “${lmPiece(R.J.pieces[t])}”` : '';
  return `${lmName(man, R.si[p])} · layer ${R.li[p]} · position ${t + 1}${pc}`;
}
function lmChip(k) { const [, type, doc] = k.split('-'); return type + (doc ? ' ' + (doc === 'a' ? 1 : 2) : ''); }
const LM_SHOW = [['from', '★ the pinned reading'], ['lay', 'the layer below'], ['tok', 'the previous token'], ['cross', 'the pinned model, same place']];
const LM_LINES = [['col', 'the pinned position through depth'], ['row', 'the pinned layer along the text'], ['sheet', 'every line'], ['none', 'none']];

function lmU(R, g, a) {   // the angle blocks of sheet a against every sheet, or null until all are here
  const U = {};
  for (let b = 0; b < R.M; b++) { const u = lmHave(lmBlockName(R, g, a, b)); if (!u) return null; U[b] = u; }
  return U;
}
function lmNeed(el, man, R, g, a) {   // fetch sheet a's blocks, then draw again
  const names = Array.from({length: R.M}, (_, b) => lmBlockName(R, g, a, b));
  const tag = names.join(); el.__lmWait = el.__lmWait || new Set();
  if (el.__lmWait.has(tag)) return;
  el.__lmWait.add(tag);
  Promise.all(names.map(n => lmGet(man, n, 'u8'))).then(() => { el.__lmWait.delete(tag); const W = el.__V; if (W.roster === R.key && W.geom === g) lmRender(el, man, true); })
    .catch(e => { el.__lmWait.delete(tag); console.error(e); });
}
function lmFocus(R, V) {   // the reading everything is measured from: the hovered one when its blocks are here, else the pinned one
  return V.show === 'from' && V.hov != null && lmU(R, V.geom, R.si[V.hov]) ? V.hov : V.sel;
}
function lmTh(R, Ly, U, p, q, cor) { return lmAng(lmAff(R, Ly, U[R.si[q]], lmRep(R, p), lmRep(R, q), cor)); }   // U: blocks of p's sheet
function lmRef(R, V) { const E = R.J.removed && R.J.removed[V.geom] && R.J.removed[V.geom].E_median; return V.cor || E == null ? null : lmAng(E); }
function lmQ99(v) { v.sort((a, b) => a - b); return Math.min(LM_ANG, Math.max(0.1, Math.ceil((v[Math.floor(0.99 * (v.length - 1))] || LM_ANG) * 20) / 20)); }
function lmFromCap(R, V) {   // colour-scale top for angles to one reading: 99th percentile of the stored sample of pairs, at most the chance angle
  const k = 'f' + V.geom + lmVer(V); R.cap = R.cap || {};
  if (R.cap[k] == null) {
    const th = R.J.scatter && R.J.scatter.theta && R.J.scatter.theta[lmVer(V)], v = [];
    if (th) for (const s of Object.values(th)) for (const x of (s[V.geom] || [])) if (x != null && isFinite(x)) v.push(x);
    let cap = v.length ? lmQ99(v) : LM_ANG;
    const ref = lmRef(R, V); if (ref != null) cap = Math.min(cap, Math.ceil(ref * 20) / 20);
    R.cap[k] = cap;
  }
  return R.cap[k];
}
function lmStepCap(R, V) {   // one scale for the depth and token steps
  const k = 's' + V.geom + lmVer(V); R.cap = R.cap || {};
  if (R.cap[k] == null) { const G = R.J.grids[V.geom][lmVer(V)], v = [];
    for (const A of [G.layer_step, G.token_step]) for (const x of A.flat(3)) if (x != null && isFinite(x)) v.push(x);
    R.cap[k] = lmQ99(v); }
  return R.cap[k];
}
function lmCap(R, V) { return V.show === 'lay' || V.show === 'tok' ? lmStepCap(R, V) : lmFromCap(R, V); }
function lmShade(v, cap) { return lmRamp(seq(), 1 - Math.min(v, cap) / cap); }
function lmCellVal(R, Ly, V, Us, p, F, UF) {   // the value shaded at reading p (null: none), and whether it is off target; F, UF: the focus and its blocks
  const a = R.si[p], l = R.li[p], t = R.pos[R.vi[p]], G = R.J.grids[V.geom][lmVer(V)];
  if (V.show === 'lay') return [l > 0 ? G.layer_step[a][l - 1][t] : null, R.off[p]];
  if (V.show === 'tok') return [t > 0 ? G.token_step[a][l][t - 1] : null, R.off[p]];
  if (V.show === 'cross') { const b = R.si[V.sel], q = R.idx(b, l, R.vi[p]); return a === b || !Us ? [null, R.off[p]] : [lmTh(R, Ly, Us, q, p, V.cor), R.off[p] || R.off[q]]; }
  return [UF ? lmTh(R, Ly, UF, F, p, V.cor) : null, R.off[p]];
}
function lmNearAll(R, Ly, U, F, cor, k) {   // the k nearest on-target readings of any sheet
  const out = [];
  for (let b = 0; b < R.M; b++) out.push(...lmNearest(R, Ly, U[b], F, b, cor));
  return out.sort((x, y) => x[0] - y[0] || x[1] - y[1]).slice(0, k);
}

FIG['lm-map'] = (el, man) => {
  let V = el.__V;
  if (!V) {
    const pr = man.pair || [0, 1];
    V = el.__V = {roster: man.all.find(k => man.rosters[k]), geom: 'ea50', cor: false, show: 'from', lines: 'col', lay: 'umap', D: 2, col: 'sheet',
      drawn: man.sheets.map(() => true), A: pr[0], B: pr[1], sel: null, at: null, hov: null, cam: lmCam(28, -60, 1.5)};
    lmBuild(el, man, V);
  }
  lmRender(el, man);
};

function lmProbeCards(man) {
  const ex = man.ex || {}, N = Number(man.N).toLocaleString('en');
  const tk = (s, on) => `<span class="tk${on ? ' on' : ''}">${lmPiece(s)}</span>`;
  const chips = kind => man.all.filter(k => k.startsWith(kind + '-') && man.rosters[k]).map(k =>
    `<button type="button" class="pchip" data-key="${k}" title="${lmEsc(man.rosters[k].lab)}">${lmChip(k)}</button>`).join('');
  const tok = ex.tok ? ex.tok.cands.map(c => `<div class="row">${ex.tok.prefix.map(p => tk(p)).join('')}${tk(c, true)}</div>`).join('') : '';
  // no stored document text for the document probe: blank token boxes, the read position dark
  const doc = [0, 1, 2].map(() => `<div class="row">${[0, 1, 2, 3, 4].map(i => `<span class="tk blank${i === 3 ? ' on' : ''}"></span>`).join('')}<span class="tk more">…</span></div>`).join('');
  return `<div class="lmcard" data-kind="tok" tabindex="0" role="button"><div class="cd">${tok}<div class="row more">… ${N} candidates in the dark place</div></div>
<div class="ct"><div class="ch">One document, ${N} candidate tokens</div>
<div class="cn">A reading is how the model arranges ${N} candidate tokens, each put in turn at that position after the document's own text.</div>
<div class="cc">${chips('tok')}</div></div></div>
<div class="lmcard" data-kind="doc" tabindex="0" role="button"><div class="cd">${doc}<div class="row more">… ${N} documents, read at the dark position</div></div>
<div class="ct"><div class="ch">${N} documents, one position</div>
<div class="cn">A reading is how the model arranges ${N} documents, each read up to that position. Their average is subtracted, so a position signal shared by all documents is not seen: a blue column means the documents are rearranged by each new token.</div>
<div class="cc">${chips('doc')}</div></div></div>`;
}

function lmBuild(el, man, V) {
  const seg = (k, opts) => `<span class="seg" role="group" data-k="${k}">` + opts.map(([v, lab]) => `<button type="button" data-v="${v}">${lab}</button>`).join('') + '</span>';
  const ctl = (lab, body) => `<span class="ctl"><label>${lab}</label>${body}</span>`;
  const sh = man.sheets.map((_, a) => `<option value="${a}">${lmEsc(lmName(man, a))}</option>`).join('');
  el.innerHTML = `<div class="lmwrap">
<div class="lmprobes" role="group" aria-label="Probe">${lmProbeCards(man)}</div>
<div class="controls lmdata">${ctl('Shade each reading by its angle to', seg('show', LM_SHOW))}
${ctl('Distance', seg('geom', [['ea50', 'walk'], ['cka', 'unit-length CKA'], ['cka_raw', 'raw-activation CKA']]))}
<label class="chk lmcor"><input type="checkbox" class="cor"> subtract the chance level</label></div>
<div class="lmstripwrap"><span class="lmstriplab">The document</span><div class="lmstrip" role="group" aria-label="Positions of the document"></div></div>
<div class="lmgrids"></div>
<div class="lmscale"></div>
<div class="lmread" aria-live="polite"></div>
<div class="lmlower"><div class="lmmapcol"><div class="lmh">The same readings as a map: close in angle is drawn close</div>
<div class="lmplot"></div><div class="lmfid"></div><div class="lmlegend"></div>
<details class="lmopts"><summary>Map options</summary>
<div class="lmsheets" role="group" aria-label="Models on the map"><span class="lab">Models on the map</span>${man.sheets.map((_, a) =>
    `<button type="button" class="sheet" data-a="${a}" aria-pressed="false"><i class="sym ${lmSymCls(man, a)}"></i>${lmEsc(lmName(man, a))}</button>`).join('')}</div>
<div class="controls lmpic">${ctl('Lines', seg('lines', LM_LINES))}${ctl('Layout', seg('lay', LM_LAYOUTS))}${ctl('View', seg('D', [['2', '2-D'], ['3', '3-D']]))}
${ctl('Colour', '<select class="colsel" aria-label="Colour">' + [...LM_COLOURS, ['sel', 'angle to ★, as the grids']].map(([v, l]) => `<option value="${v}">${l}</option>`).join('') + '</select>')}</div></details></div>
<div class="lmside"><div class="lmruler"></div><div class="lmsel"></div></div></div>
<details class="lmpair"><summary>Two models in detail: where each layer's nearest reading sits in the other</summary>
<div class="lmpairhead">${ctl('Model', `<select class="pa" aria-label="First model">${sh}</select>`)}${ctl('against', `<select class="pb" aria-label="Second model">${sh}</select>`)}</div>
<div class="lmnear"></div></details></div>`;
  const go = () => { V.hov = null; lmRender(el, man); };
  el.querySelectorAll('.seg[data-k] button').forEach(b => {
    b.onclick = () => {
      const k = b.parentElement.dataset.k; let v = b.dataset.v;
      if (b.disabled) return;
      if (k === 'D') v = Number(v);
      if (V[k] === v) return;
      V[k] = v; go();
    };
  });
  el.querySelector('.cor').onchange = e => { V.cor = e.target.checked; if (V.cor && V.lay === 'pca') V.lay = 'mds'; go(); };
  el.querySelector('.colsel').onchange = e => { V.col = e.target.value; go(); };
  el.querySelectorAll('.lmsheets .sheet').forEach(b => {
    b.onclick = () => { const a = Number(b.dataset.a); V.drawn[a] = !V.drawn[a]; if (!V.drawn.some(x => x)) V.drawn[a] = true; go(); };
  });
  const pick = key => {   // another probe: keep the pinned sheet, layer and position
    if (!man.rosters[key] || key === V.roster) return;
    const R = lmRoster(V.roster);
    if (R && V.sel != null) V.at = [R.si[V.sel], R.li[V.sel], R.pos[R.vi[V.sel]]];
    V.roster = key; V.sel = null; V.hov = null; lmRender(el, man);
  };
  el.querySelectorAll('.pchip').forEach(b => { b.onclick = ev => { ev.stopPropagation(); pick(b.dataset.key); }; });
  el.querySelectorAll('.lmcard').forEach(c => {
    const choose = () => {
      const kind = c.dataset.kind; if (man.rosters[V.roster].kind === kind) return;
      const type = man.rosters[V.roster].type, ks = man.all.filter(k => man.rosters[k] && man.rosters[k].kind === kind);
      pick(ks.find(k => man.rosters[k].type === type) || ks[0]);
    };
    c.onclick = choose; c.onkeydown = e => { if (e.target === c && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); choose(); } };
  });
  const pa = el.querySelector('.pa'), pb = el.querySelector('.pb');
  pa.onchange = () => { const a = Number(pa.value); if (a === V.B) V.B = V.A; V.A = a; lmPairDraw(el, man, true); };
  pb.onchange = () => { const b = Number(pb.value); if (b === V.A) V.A = V.B; V.B = b; lmPairDraw(el, man, true); };
  el.querySelector('.lmpair').addEventListener('toggle', () => lmPairDraw(el, man, true));
  if (window.ResizeObserver) { let w = el.clientWidth; new ResizeObserver(() => { if (Math.abs(el.clientWidth - w) > 8) { w = el.clientWidth; lmRender(el, man); } }).observe(el); }
}

function lmSync(el, man, V) {   // control states from V
  const t = TH();
  el.querySelectorAll('.seg[data-k]').forEach(s => {
    const k = s.dataset.k;
    s.querySelectorAll('button').forEach(b => {
      const on = String(V[k]) === b.dataset.v || (k === 'lay' && V.cor && V.lay === 'pca' && b.dataset.v === 'mds');
      b.classList.toggle('active', on); b.setAttribute('aria-pressed', on);
      const dis = k === 'lay' && b.dataset.v === 'pca' && V.cor;
      b.disabled = dis; b.title = dis ? 'PCA needs the raw table of affinities; the corrected angles are laid out by MDS and UMAP only' : '';
    });
  });
  const kind = man.rosters[V.roster].kind;
  el.querySelectorAll('.lmcard').forEach(c => { const on = c.dataset.kind === kind; c.classList.toggle('on', on); c.setAttribute('aria-pressed', on); });
  el.querySelectorAll('.pchip').forEach(b => { const on = b.dataset.key === V.roster; b.classList.toggle('active', on); b.setAttribute('aria-pressed', on); });
  el.querySelector('.cor').checked = V.cor;
  el.querySelector('.colsel').value = V.col;
  el.querySelectorAll('.lmsheets .sheet').forEach(b => { const a = Number(b.dataset.a), on = V.drawn[a];
    b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); b.querySelector('i').style.setProperty('--c', lmCol(man, t, a)); });
  el.querySelector('.pa').value = V.A; el.querySelector('.pb').value = V.B;
}

function lmHover(el, man, p) {   // preview: measure everything from p until the pointer leaves
  const V = el.__V; if (V.hov === p) return;
  V.hov = p;
  cancelAnimationFrame(el.__lmRaf); el.__lmRaf = requestAnimationFrame(() => lmRender(el, man, true));
}
function lmPin(el, man, p) { const V = el.__V; V.sel = p; V.hov = null; cancelAnimationFrame(el.__lmRaf); lmRender(el, man, true); }

function lmDefaultPin(R, V) {   // Pythia-1B (the first sheet), layer 8, a middle drawn position; or the place pinned in the last probe
  let [a, l, t] = V.at || [0, Math.min(8, R.S - 1), R.pos[Math.floor((R.Tv - 1) / 2)]];
  let v = R.vOf[t]; if (v < 0) v = R.pos.reduce((b, x, i) => Math.abs(x - t) < Math.abs(R.pos[b] - t) ? i : b, 0);
  if (!V.at) { const ok = k => !R.off[R.idx(a, l, k)]; if (!ok(v)) { for (let d = 1; d < R.Tv; d++) { if (v + d < R.Tv && ok(v + d)) { v += d; break; } if (v - d >= 0 && ok(v - d)) { v -= d; break; } } } }
  V.at = null;
  return R.idx(Math.min(a, R.M - 1), Math.min(l, R.S - 1), v);
}

function lmRender(el, man, light) {   // light: only the reading everything is measured from changed
  const V = el.__V, g = V.geom, key = V.roster;
  const R = lmRoster(key), layName = `${key}.${g}.lay.json`, Ly = lmHave(layName), wrap = el.querySelector('.lmwrap');
  lmSync(el, man, V);
  const gd = el.querySelector('.lmplot');
  if (!R || !Ly) {
    wrap.classList.add('loading');
    if (!gd.querySelector('.main-svg')) Plotly.newPlot(gd, [], L({height: 360, xaxis: {visible: false}, yaxis: {visible: false},
      annotations: [{text: 'Loading the readings…', showarrow: false, font: {size: 14, color: TH().muted}}]}), Object.assign({}, CONFIG, {displayModeBar: false}));
    Promise.all([lmGet(man, key + '.json'), lmGet(man, layName)]).then(() => { if (el.__V.roster === key && el.__V.geom === g) lmRender(el, man); })
      .catch(e => { console.error(e); Plotly.relayout(gd, {annotations: [{text: 'Could not load these readings: ' + lmEsc(e.message), showarrow: false}]}); });
    return;
  }
  if (V.sel == null || V.sel >= R.n) V.sel = lmDefaultPin(R, V);
  if (V.hov != null && V.hov >= R.n) V.hov = null;
  const Us = lmU(R, g, R.si[V.sel]);
  if (!Us) { wrap.classList.add('loading'); lmNeed(el, man, R, g, R.si[V.sel]); if (!el.querySelector('.lmgrids .lmg')) return; }
  else wrap.classList.remove('loading');
  if (V.hov != null && V.show === 'from' && !lmU(R, g, R.si[V.hov])) lmNeed(el, man, R, g, R.si[V.hov]);
  const sig = [key, g, V.cor, V.lay, V.D, V.col, V.lines, V.drawn.join(), V.show, TH().dark, el.clientWidth, !!Us].join('|');
  if (gd.dataset.sig !== sig) light = false;
  lmStrip(el, man, R, V);
  if (!light) {
    gd.dataset.sig = sig;
    lmGrids(el, man, R, Ly, V);
    lmPanel(el, man, R, Ly, V);
    lmLegend(el, man, R, V);
  } else { lmGridPaint(el, R, Ly, V); lmMapLight(el, man, R, Ly, V); }
  lmGridMarks(el, R, Ly, V);
  lmScale(el, man, R, V);
  lmRead(el, man, R, Ly, V);
  if (lmU(R, g, R.si[lmFocus(R, V)])) { lmRuler(el, man, R, Ly, V); lmSelBox(el, man, R, Ly, V); }
  if (!light) lmPairDraw(el, man, false);
}

/* ----------------------------------------------------------------------- the grids (layer by position, one per sheet) */

function lmGrids(el, man, R, Ly, V) {
  const box = el.querySelector('.lmgrids'), t = TH(), {S, Tv} = R;
  const sig = [R.key, box.clientWidth, t.dark].join('|');
  if (box.dataset.sig !== sig) {
    box.dataset.sig = sig;
    box.innerHTML = R.J.sheets.map((_, a) => `<div class="lmg" data-a="${a}"><div class="gt"><b style="color:${lmCol(man, t, a)}">${lmEsc(lmName(man, a))}</b></div>` +
      `<div class="gc"><canvas class="cv"></canvas><canvas class="mk" role="img" aria-label="${lmEsc(lmName(man, a))}: ${S} layers by ${Tv} positions"></canvas></div></div>`).join('');
    const dpr = window.devicePixelRatio || 1;
    box.querySelectorAll('.lmg').forEach(G => {
      const a = Number(G.dataset.a), gc = G.querySelector('.gc'), cv = G.querySelector('.cv'), mk = G.querySelector('.mk');
      const W = Math.max(200, gc.clientWidth), padL = 34, padR = 4, padT = 6, padB = 32;
      const cw = (W - padL - padR) / Tv, ch = Math.max(6, Math.min(14, Math.round(cw * 0.8))), H = padT + S * ch + padB;
      for (const c of [cv, mk]) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); c.style.width = W + 'px'; c.style.height = H + 'px'; }
      gc.style.height = H + 'px';
      gc.__geo = {W, H, padL, padT, cw, ch, dpr};
      const cell = ev => { const r = mk.getBoundingClientRect(), v = Math.floor((ev.clientX - r.left - padL) / cw), l = S - 1 - Math.floor((ev.clientY - r.top - padT) / ch);
        return v < 0 || v >= Tv || l < 0 || l >= S ? null : R.idx(a, l, v); };
      mk.onmousemove = ev => { const p = cell(ev); mk.style.cursor = p == null ? 'default' : 'pointer'; lmHover(el, man, p); };
      mk.onmouseleave = () => lmHover(el, man, null);
      mk.onclick = ev => { const p = cell(ev); if (p != null) lmPin(el, man, p); };
    });
  }
  lmGridPaint(el, R, Ly, V);
}
function lmGridPaint(el, R, Ly, V) {   // the cells and the axes
  const t = TH(), {S, Tv} = R, cap = lmCap(R, V), Us = lmU(R, V.geom, R.si[V.sel]), F = lmFocus(R, V), UF = lmU(R, V.geom, R.si[F]);
  const font = '11px ' + (getComputedStyle(el.querySelector('.lmwrap')).fontFamily || 'sans-serif');
  el.querySelectorAll('.lmgrids .lmg').forEach(G => {
    const a = Number(G.dataset.a), o = G.querySelector('.gc').__geo, x = G.querySelector('.cv').getContext('2d');
    const {W, H, padL, padT, cw, ch, dpr} = o, gap = cw >= 6 ? 1 : 0;
    x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H);
    for (let l = 0; l < S; l++) for (let v = 0; v < Tv; v++) {
      const p = R.idx(a, l, v), x0 = padL + v * cw, y0 = padT + (S - 1 - l) * ch, [val, off] = lmCellVal(R, Ly, V, Us, p, F, UF);
      x.fillStyle = val == null ? t.soft || t.surface : lmShade(val, cap);
      x.fillRect(x0, y0, cw - gap, ch - gap);
      if (off) { x.fillStyle = t.surface; x.globalAlpha = 0.55; x.fillRect(x0, y0, cw - gap, ch - gap); x.globalAlpha = 1;
        x.strokeStyle = lmMix(t.ink2, t.ink2, 0, 0.55); x.lineWidth = 1; x.beginPath(); x.moveTo(x0, y0 + ch - gap); x.lineTo(x0 + cw - gap, y0); x.stroke(); }
    }
    x.fillStyle = t.ink2; x.font = font; x.textBaseline = 'middle'; x.textAlign = 'right';
    for (let l = 0; l < S; l += 4) x.fillText(String(l), padL - 8, padT + (S - 1 - l) * ch + ch / 2);
    x.textAlign = 'center'; x.textBaseline = 'top';
    const step = [1, 2, 4, 8, 16].find(k => k * cw >= 30) || 16;
    for (let v = 0; v < Tv; v += step) x.fillText(String(R.pos[v] + 1), padL + v * cw + cw / 2, padT + S * ch + 6);
    x.fillStyle = t.muted; x.fillText('position →', padL + Tv * cw / 2, padT + S * ch + 19);
    x.save(); x.translate(8, padT + S * ch / 2); x.rotate(-Math.PI / 2); x.textBaseline = 'middle'; x.fillText('layer →', 0, 0); x.restore();
  });
}
function lmGridMarks(el, R, Ly, V) {   // ★ the pinned reading, an outline on the hovered one, ○ the nearest reading in each other sheet
  const t = TH(), {S} = R, F = lmFocus(R, V), U = V.show === 'from' ? lmU(R, V.geom, R.si[F]) : null;
  const near = {};
  if (U) for (let b = 0; b < R.M; b++) if (b !== R.si[F]) { const n = lmNearest(R, Ly, U[b], F, b, V.cor)[0]; if (n) near[b] = n[1]; }
  const A = V.hov != null ? V.hov : V.sel;
  el.querySelectorAll('.lmgrids .lmg').forEach(G => {
    const a = Number(G.dataset.a), o = G.querySelector('.gc').__geo, x = G.querySelector('.mk').getContext('2d');
    const {W, H, padL, padT, cw, ch, dpr} = o, gap = cw >= 6 ? 1 : 0;
    x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H);
    const cx = p => padL + R.vi[p] * cw + (cw - gap) / 2, cy = p => padT + (S - 1 - R.li[p]) * ch + (ch - gap) / 2;
    x.fillStyle = t.ink;   // gutter ticks at the row and column of the reading in view, on every grid
    x.beginPath(); x.moveTo(padL - 1, cy(A)); x.lineTo(padL - 6, cy(A) - 3.5); x.lineTo(padL - 6, cy(A) + 3.5); x.fill();
    x.beginPath(); x.moveTo(cx(A), padT + S * ch); x.lineTo(cx(A) - 3.5, padT + S * ch + 5); x.lineTo(cx(A) + 3.5, padT + S * ch + 5); x.fill();
    if (near[a] != null) { const r = Math.max(4, Math.min(cw, ch) / 2 + 1.5), p = near[a];
      x.strokeStyle = t.surface; x.lineWidth = 4.5; x.beginPath(); x.arc(cx(p), cy(p), r, 0, 6.3); x.stroke();
      x.strokeStyle = t.ink; x.lineWidth = 2; x.beginPath(); x.arc(cx(p), cy(p), r, 0, 6.3); x.stroke(); }
    if (V.hov != null && V.hov !== V.sel && R.si[V.hov] === a) { const p = V.hov, bx = [cx(p) - cw / 2 - 1, cy(p) - ch / 2 - 1, cw + 2, ch + 2];
      x.strokeStyle = t.surface; x.lineWidth = 4; x.strokeRect(...bx); x.strokeStyle = t.ink; x.lineWidth = 2; x.strokeRect(...bx); }
    if (R.si[V.sel] === a) { const px = Math.max(14, ch + 5);
      x.font = `${px}px sans-serif`; x.textAlign = 'center'; x.textBaseline = 'middle'; x.lineJoin = 'round';
      x.strokeStyle = t.surface; x.lineWidth = 3.5; x.strokeText('★', cx(V.sel), cy(V.sel) + 1); x.fillStyle = t.ink; x.fillText('★', cx(V.sel), cy(V.sel) + 1); }
  });
}
function lmScale(el, man, R, V) {
  const sq = seq(), rev = sq.map(([u, c]) => [1 - u, c]).reverse(), cap = lmCap(R, V), ref = lmRef(R, V);
  const what = {from: 'Angle to ★, or to the reading under the pointer', lay: 'Angle to the reading one layer below', tok: 'Angle to the reading one token earlier',
    cross: `Angle to ${lmEsc(lmName(man, R.si[V.sel]))}'s reading at the same layer and position`}[V.show];
  el.querySelector('.lmscale').innerHTML = `<span><b>${what}</b>, ${LM_GNAME[V.geom]}${V.cor ? ', chance level subtracted' : ''}: 0 ` +
    `<i class="grad" style="background:linear-gradient(90deg, ${rev.map(([u, c]) => `${c} ${100 * u}%`).join(', ')})"></i> ${cap < LM_ANG - 0.01 ? '≥ ' + cap.toFixed(2) : '1.57'} rad</span>` +
    (ref != null && (V.show === 'from' || V.show === 'cross') ? `<span>chance level alone, two models at the same place (median): ${ref.toFixed(2)} rad</span>` : '') +
    `<span><b class="star">★</b> pinned</span>` + (V.show === 'from' ? '<span><i class="ringo"></i> nearest reading in each other model</span>' : '') +
    `<span><i class="hatch"></i> off target, left out of the numbers</span>`;
}
function lmRead(el, man, R, Ly, V) {
  const box = el.querySelector('.lmread'), h = V.hov;
  let s = `<b class="star">★</b> <b>${lmPname(man, R, V.sel)}</b>${R.off[V.sel] ? ' (off target)' : ''}`;
  if (h != null && h !== V.sel) {
    const off = R.off[h] ? ' (off target)' : '', Us = lmU(R, V.geom, R.si[V.sel]);
    if (V.show === 'from') s = lmFocus(R, V) === h ? `Shading from <b>${lmPname(man, R, h)}</b>${off}${Us ? `, ${lmTh(R, Ly, Us, V.sel, h, V.cor).toFixed(2)} rad from <b class="star">★</b>` : ''} · click to pin it`
      : `<b>${lmPname(man, R, h)}</b>${off} · loading its angles…`;
    else { const [v] = lmCellVal(R, Ly, V, Us, h, h, null);
      s = `<b>${lmPname(man, R, h)}</b>${off}: ${v == null ? 'none' : v.toFixed(3) + ' rad'} to ${V.show === 'cross' ? lmEsc(lmName(man, R.si[V.sel])) + ', same place' : LM_SHOW.find(x => x[0] === V.show)[1]} · click to pin it`; }
  } else s += V.show === 'from' ? ' <span class="hint">Point at any cell to shade from it; click to pin it.</span>' : ' <span class="hint">Point at a cell to read its value.</span>';
  if (R.off.every(Boolean)) s += ' <b>Every reading of this probe is off target</b> (too many of its inputs are identical), so no number uses it.';
  box.innerHTML = s;
}

/* ----------------------------------------------------------------------- the ruler: how far the chosen reading is from its neighbours */

function lmRuler(el, man, R, Ly, V) {
  const box = el.querySelector('.lmruler'), t = TH(), {S, T, Tv} = R, F = lmFocus(R, V), U = lmU(R, V.geom, R.si[F]);
  const a = R.si[F], l = R.li[F], v = R.vi[F], tt = R.pos[v], G = R.J.grids[V.geom][lmVer(V)], offAt = (l_, t_) => R.J.off_target[a][l_][t_];
  const A = q => R.off[q] ? null : lmTh(R, Ly, U, F, q, V.cor), ok = x => x != null && isFinite(x);
  const span = ids => { const x = ids.map(A).filter(ok).sort((p, q) => p - q); return x.length ? {lo: x[0], hi: x[x.length - 1], med: lmMed(x)} : null; };
  const rows = [
    {lab: 'one layer away', pts: [l > 0 && !offAt(l - 1, tt) ? G.layer_step[a][l - 1][tt] : null, l < S - 1 && !offAt(l + 1, tt) ? G.layer_step[a][l][tt] : null].filter(ok)},
    {lab: 'the other layers, same position', span: span(Array.from({length: S}, (_, k) => k).filter(k => k !== l).map(k => R.idx(a, k, v)))},
    {lab: 'one token away', pts: [tt > 0 && !offAt(l, tt - 1) ? G.token_step[a][l][tt - 1] : null, tt < T - 1 && !offAt(l, tt + 1) ? G.token_step[a][l][tt] : null].filter(ok), gapBefore: true},
    {lab: 'the other positions, same layer', span: span(Array.from({length: Tv}, (_, k) => k).filter(k => k !== v).map(k => R.idx(a, l, k)))},
  ];
  let first = true;
  for (let b = 0; b < R.M; b++) if (b !== a) {
    const n = lmNearest(R, Ly, U[b], F, b, V.cor)[0], same = A(R.idx(b, l, v));
    rows.push({lab: lmName(man, b), col: lmCol(man, t, b), pts: ok(same) ? [same] : [], ring: n ? n[0] : null, gapBefore: first,
      note: n ? `${lmName(man, b)} layer ${R.li[n[1]]}, position ${R.pos[R.vi[n[1]]] + 1}` : ''});
    first = false;
  }
  const cap = lmFromCap(R, V), ref = lmRef(R, V);
  const all = rows.flatMap(r => r.span ? [r.span.hi] : [...r.pts, ...(r.ring != null ? [r.ring] : [])]);
  const xmax = Math.min(LM_ANG, Math.max(cap, ref || 0, ...all) * 1.02);
  const W = Math.max(260, box.clientWidth), narrow = W < 420, labW = narrow ? 8 : 200, padR = 70, x = u => labW + u / xmax * (W - labW - padR);
  const top = 30, rh = narrow ? 34 : 22, gapH = 8; let y = top; for (const r of rows) { if (r.gapBefore) y += gapH; r.y = y + (narrow ? rh - 9 : rh / 2); y += rh; }
  const H = y + (ref != null ? 18 : 6), sq = seq(), rev = sq.map(([u, c]) => [1 - u, c]).reverse(), gid = 'lmrg' + (el.id || '');
  let s = `<defs><linearGradient id="${gid}" x1="0" x2="1" y1="0" y2="0">${rev.map(([u, c]) => `<stop offset="${u}" stop-color="${c}"/>`).join('')}</linearGradient></defs>`;
  s += `<rect x="${x(0)}" y="14" width="${x(Math.min(cap, xmax)) - x(0)}" height="7" rx="2" fill="url(#${gid})" stroke="${t.grid}" stroke-width="0.5"/>`;
  for (let u = 0; u <= xmax + 1e-9; u += 0.5) s += `<text x="${x(u)}" y="9" text-anchor="middle" class="tk">${u === 0 ? '0' : u.toFixed(1)}</text><line x1="${x(u)}" x2="${x(u)}" y1="${top - 4}" y2="${y}" stroke="${t.grid}" stroke-width="1"/>`;
  s += narrow ? `<text x="${W - 2}" y="9" text-anchor="end" class="tk">rad</text>` : `<text x="${labW - 10}" y="9" text-anchor="end" class="tk">angle (rad)</text>`;
  if (ref != null && ref <= xmax + 1e-9) s += `<line x1="${x(ref)}" x2="${x(ref)}" y1="${top - 6}" y2="${y + 3}" stroke="${t.ink2}" stroke-width="1.2" stroke-dasharray="3 3"/>` +
    `<text x="${x(ref)}" y="${y + 14}" text-anchor="end" class="tk">chance level alone ↑</text>`;
  for (const r of rows) {
    const lab = r.col ? `<tspan fill="${r.col}" font-weight="650">${lmEsc(r.lab)}</tspan>` : lmEsc(r.lab);
    s += narrow ? `<text x="${labW}" y="${r.y - 12}" class="lb">${lab}${r.col ? ': same place, ○ nearest' : ''}</text>` : `<text x="${labW - 10}" y="${r.y + 4}" text-anchor="end" class="lb">${lab}</text>`;
    let end = null, lo = null;
    if (r.span) { s += `<line x1="${x(r.span.lo)}" x2="${x(r.span.hi)}" y1="${r.y}" y2="${r.y}" stroke="${t.ink2}" stroke-width="5" stroke-linecap="round" opacity="0.32"/>` +
      `<line x1="${x(r.span.med)}" x2="${x(r.span.med)}" y1="${r.y - 6}" y2="${r.y + 6}" stroke="${t.ink}" stroke-width="2.4"/>`; end = r.span.hi; lo = r.span.lo; r.txt = r.span.med.toFixed(2); }
    else {
      const vals = [...r.pts, ...(r.ring != null ? [r.ring] : [])];
      if (r.ring != null) s += `<circle cx="${x(r.ring)}" cy="${r.y}" r="5" fill="none" stroke="${t.surface}" stroke-width="4"/><circle cx="${x(r.ring)}" cy="${r.y}" r="5" fill="none" stroke="${t.ink}" stroke-width="2"/>`;
      for (const u of r.pts) s += `<circle cx="${x(u)}" cy="${r.y}" r="4.3" fill="${r.col || t.ink}" stroke="${t.surface}" stroke-width="1"/>`;
      if (vals.length) { end = Math.max(...vals); lo = Math.min(...vals); r.txt = r.pts.map(u => u.toFixed(2)).join(', ') + (r.ring != null ? `${r.pts.length ? ' · ' : ''}○ ${r.ring.toFixed(2)}` : ''); }
      else s += `<text x="${x(0) + 4}" y="${r.y + 4}" class="tk">none</text>`;
    }
    if (end != null) { const xe = x(end) + 9, flip = xe + 6.5 * r.txt.length > W; s += `<text x="${flip ? x(lo) - 9 : xe}" y="${r.y + 4}" text-anchor="${flip ? 'end' : 'start'}" class="vl">${r.txt}</text>`; }
  }
  const who = F === V.sel ? '<b class="star">★</b>' : 'the reading under the pointer';
  const notes = rows.filter(r => r.note).map(r => r.note);
  box.innerHTML = `<div class="lmh">From ${who} to…</div><svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Angles from the chosen reading to its neighbours">${s}</svg>` +
    `<div class="note">Dots: one reading each (the other models: the reading at the same layer and position). Rings: that model's nearest reading. Bars: the range, median marked; positions as drawn, every second one.${notes.length ? ' Nearest: ' + lmEsc(notes.join('; ')) + '.' : ''}</div>`;
}

/* ----------------------------------------------------------------------- the map */

function lmPointCols(man, R, Ly, V, t, a, F, U) {   // colours of sheet a's points, in index order
  const {S, Tv} = R, lo = t.dark ? 0.45 : 0.32, hue = lmCol(man, t, a), dim = V.col !== 'sel' && (V.lines === 'col' || V.lines === 'row');
  const posScale = [[0, lmMix(t.surface, t.S[2], 0.25)], [1, lmMix(t.S[2], t.ink, 0.35)]], cap = lmFromCap(R, V), out = [];
  for (let p = a * R.nb; p < (a + 1) * R.nb; p++) {
    const l = R.li[p]; let c;
    if (V.col === 'sel' && U) c = lmShade(lmTh(R, Ly, U, F, p, V.cor), cap);
    else if (V.col === 'depth') c = lmMix(t.surface, t.S[6], 0.18 + 0.82 * l / (S - 1));
    else if (V.col === 'pos') c = lmRamp(posScale, Tv > 1 ? R.vi[p] / (Tv - 1) : 0);
    else c = lmMix(t.surface, hue, lo + (1 - lo) * l / (S - 1));
    out.push(dim ? lmMix(c, t.surface, t.dark ? 0.7 : 0.6) : c);   // opaque fade: scatter3d ignores per-point alpha
  }
  return out;
}
function lmDrawn(R, V) { return R.J.sheets.map((_, a) => a).filter(a => V.drawn[a]); }

function lmPanel(el, man, R, Ly, V) {
  const t = TH(), D = V.D, {S, Tv} = R, lay = Ly[lmVer(V)].lay[lmLayKey(V)], xyz = lay.xyz;
  const gd = el.querySelector('.lmplot'), narrow = window.innerWidth < 760, typ = D === 3 ? 'scatter3d' : 'scattergl';
  const X = p => xyz[D * p], Y = p => xyz[D * p + 1], Z = p => xyz[D * p + 2];
  if (gd.__lmD != null && gd.__lmD !== D) lmPurge(gd);   // 3-D and 2-D use different WebGL scenes
  gd.__lmD = D;
  const drawn = lmDrawn(R, V), F = lmFocus(R, V), U = lmU(R, V.geom, R.si[F]), tr = [];
  for (const a of drawn) {
    const hue = lmCol(man, t, a), sym = lmSheets(man).sym[a];
    for (const along of ['depth', 'pos']) {   // depth: one line per position; pos: one per layer
      const x = [], y = [], z = [], outer = along === 'depth' ? Tv : S, inner = along === 'depth' ? S : Tv;
      for (let o = 0; o < outer; o++) {
        for (let i = 0; i < inner; i++) { const p = along === 'depth' ? R.idx(a, i, o) : R.idx(a, o, i); x.push(X(p)); y.push(Y(p)); if (D === 3) z.push(Z(p)); }
        x.push(null); y.push(null); if (D === 3) z.push(null);
      }
      const alpha = along === 'depth' ? 0.5 : 0.3;
      const o = {type: typ, mode: 'lines', x, y, line: {color: lmMix(hue, t.surface, 1 - alpha), width: along === 'depth' ? 1.4 : 1}, hoverinfo: 'skip', connectgaps: false, visible: V.lines === 'sheet'};
      if (D === 3) o.z = z;
      tr.push(o);
    }
    const ids = []; for (let p = a * R.nb; p < (a + 1) * R.nb; p++) ids.push(p);
    const o = {type: typ, mode: 'markers', x: ids.map(X), y: ids.map(Y), customdata: ids,
      text: ids.map(p => lmPname(man, R, p) + (R.off[p] ? ' · off target' : '')), hovertemplate: '%{text}<extra></extra>',
      marker: {color: lmPointCols(man, R, Ly, V, t, a, F, U), size: D === 3 ? 3.4 : 6.5, symbol: ids.map(p => R.off[p] ? sym + '-open' : sym),
        line: D === 3 ? {width: 0} : {width: 0.5, color: lmMix(t.axis, t.surface, 0.3)}}};
    if (D === 3) o.z = ids.map(Z);
    tr.push(o);
  }
  gd.__base = tr.length; gd.__lmF = F;
  for (const o of lmOverlayTraces(man, R, Ly, V, t, xyz)) { o.type = typ; o.hoverinfo = 'skip'; tr.push(o); }
  const H = narrow ? 360 : Math.max(400, Math.min(540, Math.round(gd.clientWidth * 0.72)));
  const ax3 = {showticklabels: false, title: {text: ''}, showspikes: false, gridcolor: t.grid, zerolinecolor: t.grid, showbackground: false, linecolor: t.axis};
  const lyt = D === 3
    ? L({height: H, margin: {l: 0, r: 0, t: 0, b: 0}, uirevision: 'lm' + lmLayKey(V) + V.cor + V.geom + R.key,
      scene: {xaxis: ax3, yaxis: ax3, zaxis: ax3, aspectmode: 'data', camera: V.cam, dragmode: 'orbit'}})
    : L({height: H, margin: {l: 8, r: 8, t: 6, b: 8}, uirevision: 'lm' + lmLayKey(V) + V.cor + V.geom + R.key,
      xaxis: AX({showticklabels: false, ticks: '', title: {text: ''}, zeroline: false, showline: false, showgrid: false}),
      yaxis: AX({showticklabels: false, ticks: '', title: {text: ''}, zeroline: false, showline: false, showgrid: false, scaleanchor: 'x'}), dragmode: 'pan'});
  lyt.hoverlabel = {bgcolor: t.surface, bordercolor: t.axis, font: {color: t.ink, size: 12}};
  lyt.showlegend = false;
  Plotly.react(gd, tr, lyt, Object.assign({}, CONFIG, {displayModeBar: false, scrollZoom: D === 2 && !narrow}));
  const name = {mds: 'stress MDS', umap: 'UMAP', pca: 'PCA'}[lmLayKey(V).slice(0, -1)];
  el.querySelector('.lmfid').innerHTML = `${name}, ${D}-D. A picture loses some of the angles: this one keeps their order with Spearman ${lmF(lay.rho)} and ` +
    `${lmP(lay.nn)} of each reading's 10 nearest readings${V.cor ? ' (layout of the corrected angles)' : ''}. The grids above lose nothing.`;
  if (!gd.__lmBound) {
    gd.__lmBound = true;
    gd.on('plotly_click', ev => { const pt = ev.points && ev.points.find(q => q.customdata != null); if (pt) lmPin(el, man, pt.customdata); });
    // hover is handled on the next frame: a restyle inside Plotly's own render callback breaks the 3-D loop
    gd.on('plotly_hover', ev => { const pt = ev.points && ev.points.find(q => q.customdata != null); if (pt) lmHover(el, man, pt.customdata); });
    gd.on('plotly_unhover', () => lmHover(el, man, null));
    gd.on('plotly_relayout', ev => { const cam = ev && ev['scene.camera']; if (cam) el.__V.cam = cam; });
  }
}

/* overlay traces after the base traces (3 per drawn sheet): per drawn sheet the path through the reading in view; links to its
   10 nearest readings; their rings; the pinned reading; the reading under the pointer */
function lmOverlayTraces(man, R, Ly, V, t, xyz) {
  const D = V.D, at = p => D === 3 ? [xyz[3 * p], xyz[3 * p + 1], xyz[3 * p + 2]] : [xyz[2 * p], xyz[2 * p + 1]];
  const pack = (pts, extra) => { const o = {x: pts.map(q => q ? q[0] : null), y: pts.map(q => q ? q[1] : null)}; if (D === 3) o.z = pts.map(q => q ? q[2] : null); return Object.assign(o, extra || {}); };
  const F = lmFocus(R, V), U = lmU(R, V.geom, R.si[F]), out = [];
  for (const a of lmDrawn(R, V)) {
    const hue = lmCol(man, t, a), sym = lmSheets(man).sym[a];
    const ids = V.lines === 'row' ? Array.from({length: R.Tv}, (_, v) => R.idx(a, R.li[F], v)) : V.lines === 'col' ? Array.from({length: R.S}, (_, l) => R.idx(a, l, R.vi[F])) : [];
    out.push(pack(ids.map(at), {mode: 'lines+markers', line: {color: hue, width: D === 3 ? 5 : 2.4},
      marker: {color: hue, symbol: ids.map((_, i) => i === 0 ? 'square' : sym), size: ids.map((_, i) => i === 0 ? (D === 3 ? 7 : 10) : (D === 3 ? 2.5 : 4))}}));
  }
  const links = [], marks = [];
  if (U) for (const [, j] of lmNearAll(R, Ly, U, F, V.cor, LM_K)) { links.push(at(F), at(j), null); marks.push(at(j)); }
  out.push(pack(links, {mode: 'lines', line: {color: lmMix(t.ink2, t.surface, 0.35), width: D === 3 ? 2 : 1.2}}));
  out.push(pack(marks, {mode: 'markers', marker: {color: 'rgba(0,0,0,0)', size: D === 3 ? 6 : 11, symbol: 'circle-open', line: {color: t.ink, width: 1.6}}}));
  out.push(pack([at(V.sel)], {mode: 'markers', marker: {color: t.ink, size: D === 3 ? 9 : 17, symbol: D === 3 ? 'x' : 'star', line: {color: t.surface, width: D === 3 ? 0 : 1.5}}}));
  out.push(pack(V.hov != null && V.hov !== V.sel ? [at(V.hov)] : [], {mode: 'markers', marker: {color: 'rgba(0,0,0,0)', size: D === 3 ? 12 : 18, symbol: 'circle-open', line: {color: t.ink, width: 2.5}}}));
  return out;
}
function lmMapLight(el, man, R, Ly, V) {   // restyle the point colours (if they follow the focus) and the overlay traces
  const gd = el.querySelector('.lmplot'), t = TH();
  if (!gd.data || gd.__base == null || gd.__lmBusy) return;
  const xyz = Ly[lmVer(V)].lay[lmLayKey(V)].xyz, ov = lmOverlayTraces(man, R, Ly, V, t, xyz);
  if (gd.data.length !== gd.__base + ov.length) return;
  const F = lmFocus(R, V), drawn = lmDrawn(R, V);
  gd.__lmBusy = true;
  try {
    if (V.col === 'sel' && gd.__lmF !== F) { gd.__lmF = F; const U = lmU(R, V.geom, R.si[F]);
      Plotly.restyle(gd, {'marker.color': drawn.map(a => lmPointCols(man, R, Ly, V, t, a, F, U))}, drawn.map((_, i) => 3 * i + 2)); }
    const upd = {x: ov.map(o => o.x), y: ov.map(o => o.y), 'marker.symbol': ov.map(o => o.marker ? o.marker.symbol : undefined),
      'marker.size': ov.map(o => o.marker ? o.marker.size : undefined)};
    if (V.D === 3) upd.z = ov.map(o => o.z);
    Plotly.restyle(gd, upd, ov.map((_, i) => gd.__base + i));
  } finally { gd.__lmBusy = false; }
}

/* ----------------------------------------------------------------------- token strip */

function lmStrip(el, man, R, V) {
  const box = el.querySelector('.lmstrip'), J = R.J;
  el.querySelector('.lmstripwrap').hidden = !J.pieces;
  if (!J.pieces) return;
  if (box.dataset.key !== R.key) {
    box.dataset.key = R.key;
    el.querySelector('.lmstriplab').innerHTML = R.Tv < R.T ? 'The document<span class="hint">every second token is drawn</span>' : 'The document';
    box.innerHTML = Array.from({length: R.T}, (_, t) => {
      const v = R.vOf[t];
      return v >= 0 ? `<button type="button" class="tk" data-v="${v}" title="position ${t + 1}">${lmPiece(J.pieces[t])}</button>`
        : `<span class="tk skip" title="position ${t + 1} (not drawn)">${lmPiece(J.pieces[t])}</span>`;
    }).join('');
    box.querySelectorAll('button.tk').forEach(b => {
      const v = Number(b.dataset.v), at = () => { const W = el.__V; return R.idx(R.si[W.sel], R.li[W.sel], v); };
      b.onmouseenter = () => lmHover(el, man, at());
      b.onmouseleave = () => lmHover(el, man, null);
      b.onclick = () => lmPin(el, man, at());
    });
  }
  const A = V.hov != null ? V.hov : V.sel;
  box.querySelectorAll('button.tk').forEach(b => { const v = Number(b.dataset.v); b.classList.toggle('on', v === R.vi[V.sel]); b.classList.toggle('at', v === R.vi[A] && A !== V.sel); });
}

/* ----------------------------------------------------------------------- legend and the nearest readings */

function lmLegend(el, man, R, V) {
  const t = TH(), lo = t.dark ? 0.45 : 0.32, sw = (c, cls) => `<i class="sym ${cls}" style="--c:${c}"></i>`;
  const grad = (a, b) => `<i class="grad" style="background:linear-gradient(90deg, ${a}, ${b})"></i>`;
  let key = lmDrawn(R, V).map(a => `<span>${sw(lmCol(man, t, a), lmSymCls(man, a))} ${lmEsc(lmName(man, a))}</span>`).join('');
  if (V.col === 'sel') key += '<span>shaded as the grids are, by angle to the reading in view</span>';
  else if (V.col === 'sheet') key += `<span>${grad(lmMix(t.surface, t.ink2, lo), t.ink2)} embedding → last layer</span>`;
  else if (V.col === 'depth') key += `<span>layer 0 ${grad(lmMix(t.surface, t.S[6], 0.18), t.S[6])} ${R.S - 1}</span>`;
  else key += `<span>position ${R.pos[0] + 1} ${grad(lmMix(t.surface, t.S[2], 0.25), lmMix(t.S[2], t.ink, 0.35))} ${R.pos[R.Tv - 1] + 1}</span>`;
  if (V.lines === 'col' || V.lines === 'row') key += `<span><i class="ln" style="--c:${t.ink2}"></i> ${V.lines === 'col' ? 'the same position through depth, from the embedding' : 'the same layer along the text, from the first position'} (${sw(t.ink2, 's')})</span>`;
  key += `<span><b class="star">★</b> pinned · <i class="ringo"></i> its ${LM_K} nearest by true angle</span><span>${sw(t.ink2, 'c open')} off target</span>`;
  el.querySelector('.lmlegend').innerHTML = key;
}
function lmSelBox(el, man, R, Ly, V) {
  const box = el.querySelector('.lmsel'), F = lmFocus(R, V), U = lmU(R, V.geom, R.si[F]), cap = lmFromCap(R, V), t = TH();
  const who = F === V.sel ? '<b class="star">★</b>' : 'the reading under the pointer';
  box.innerHTML = `<div class="lmh">The ${LM_K} readings nearest to ${who} <span class="hint">· any model, off target left out</span></div>` +
    `<table><thead><tr><th></th><th>reading</th><th class="n">angle (rad)</th></tr></thead><tbody>` + lmNearAll(R, Ly, U, F, V.cor, LM_K).map(([a, j]) =>
      `<tr class="pick" data-p="${j}" tabindex="0" role="button"><td><i class="swc" style="background:${lmShade(a, cap)}"></i></td>` +
      `<td><i class="sym ${lmSymCls(man, R.si[j])}" style="--c:${lmCol(man, t, R.si[j])}"></i> ${lmPname(man, R, j)}</td><td class="n">${a.toFixed(3)}</td></tr>`).join('') + '</tbody></table>';
  box.querySelectorAll('tr.pick').forEach(tr => { const go = () => lmPin(el, man, Number(tr.dataset.p));
    tr.onclick = go; tr.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } }; });
}

/* ----------------------------------------------------------------------- two sheets in detail: nearest-layer maps */

function lmPairDraw(el, man, force) {
  const V = el.__V, R = lmRoster(V.roster), det = el.querySelector('.lmpair');
  if (!R || !det.open) return;
  const nm = lmPairName(R, V.A, V.B), P = lmHave(nm), near = el.querySelector('.lmnear');
  if (!P) {
    near.innerHTML = '<div class="hint">Loading the pair…</div>'; near.dataset.sig = '';
    lmGet(man, nm).then(() => { const W = el.__V, R_ = lmRoster(W.roster); if (R_ && lmPairName(R_, W.A, W.B) === nm) lmPairDraw(el, man, true); })
      .catch(e => { console.error(e); near.innerHTML = `<div class="hint">Could not load this pair: ${lmEsc(e.message)}</div>`; });
    return;
  }
  const sig = [R.key, V.geom, V.cor, V.A, V.B, TH().dark, window.innerWidth < 760].join('|');
  if (!force && near.dataset.sig === sig) return;
  near.dataset.sig = sig;
  lmNearMaps(el, man, R, P, V);
}
function lmNearShare(R, P, V, a, b) {   // (S, S) share of positions at which the nearest b-layer (same position) is l', per a-layer
  const G = P.geoms[V.geom][lmVer(V)], s = G[`${a}>${b}`], {S, T} = R;
  if (!s) return null;
  const ns = lmDec(s.near, S, T), h = [];
  for (let l = 0; l < S; l++) {
    const row = new Array(S).fill(0); let n = 0;
    for (let t = 0; t < T; t++) { const x = ns[l * T + t]; if (x >= 0) { row[x]++; n++; } }
    h.push(n ? row.map(c => c / n) : row.map(() => null));
  }
  return h;
}
function lmNearMaps(el, man, R, P, V) {
  const box = el.querySelector('.lmnear'), t = TH(), C = R.J.crit[V.geom][lmVer(V)], dirs = [[V.A, V.B], [V.B, V.A]];
  const ttl = ([a, b]) => `<span style="color:${lmCol(man, t, a)}">${lmEsc(lmName(man, a))}</span> layer → nearest <span style="color:${lmCol(man, t, b)}">${lmEsc(lmName(man, b))}</span> layer` +
    `<br><span class="muted">same position retrieved: ${lmP(C.k1[a][b])} (chance ${lmP(C.k1c[a][b])}) · depth order: tau ${lmF(C.k2[a][b])}</span>`;
  box.innerHTML = '<div class="hhead">For each layer of one model (up), the share of positions at which each layer of the other (across) holds its nearest reading, same position' +
    `${V.cor ? ', chance level subtracted' : ''}. A diagonal band: depth corresponds in order.</div>`;
  const wrap = document.createElement('div'); box.appendChild(wrap);
  const cells = gridCells(wrap, dirs.map(ttl), 2);
  dirs.forEach(([a, b], i) => {
    const h = lmNearShare(R, P, V, a, b), S = R.S, ax = [...Array(S).keys()];
    Plotly.react(cells[i], [{type: 'heatmap', z: h, x: ax, y: ax, zmin: 0, zmax: 1, colorscale: seq(), showscale: i === 1,
      colorbar: cbar('share of positions', {tickformat: '.0%'}), xgap: 1, ygap: 1,
      hovertemplate: `${lmEsc(lmName(man, a))} layer %{y}: nearest ${lmEsc(lmName(man, b))} layer %{x} at %{z:.0%} of positions<extra></extra>`},
    {type: 'scatter', mode: 'lines', x: [0, S - 1], y: [0, S - 1], line: {color: t.muted, dash: 'dot', width: 1}, hoverinfo: 'skip'}],
    L({height: 300, margin: {l: 48, r: 8, t: 6, b: 42}, xaxis: AX({title: {text: `${lmName(man, b)} layer`}, dtick: 4, constrain: 'domain'}),
      yaxis: AX({title: {text: `${lmName(man, a)} layer`}, dtick: 4, scaleanchor: 'x'})}), CONFIG);
  });
}

/* ----------------------------------------------------------------------- the page's figures */

function lmSheetCol(d, t, name) {   // colour of a sheet by its key, from the page's sheet table
  const a = d.sheets.indexOf(name); return a < 0 ? t.muted : lmCol(d, t, a);
}

FIG['lm-loss'] = (el, d, c) => {   // what the correction removes, per geometry
  const t = TH(), R = d.loss[c.roster], gs = d.order.filter(g => R[g]), y = gs.map(g => d.gname[g]);
  const cells = gridCells(el, ['Median similarity between two models at the same layer and position', 'What the correction changes in the answers'], 2);
  const E = gs.map(g => R[g].E), raw = gs.map(g => R[g].raw);
  Plotly.react(cells[0], [
    {type: 'bar', orientation: 'h', y, x: E, name: 'chance level (exact permutation mean)', marker: {color: lmMix(t.neutral, t.surface, 0.2)},
      hovertemplate: '%{y}: chance level %{x:.2f}<extra></extra>'},
    {type: 'bar', orientation: 'h', y, x: raw.map((r, i) => r == null || E[i] == null ? null : r - E[i]), base: E, name: 'above chance',
      marker: {color: seq()[Math.max(1, seq().length - 3)][1]}, customdata: raw, hovertemplate: '%{y}: measured %{customdata:.2f}<extra></extra>'}],
  L({height: 300, barmode: 'overlay', showlegend: true, legend: {orientation: 'h', x: 0, y: -0.22}, margin: {l: 150, r: 12, t: 8, b: 70},
    xaxis: AX({range: [0, 1], title: {text: 'similarity s (1 = identical)'}}), yaxis: AX({autorange: 'reversed', type: 'category'})}), CONFIG);
  Plotly.react(cells[1], [
    {type: 'scatter', mode: 'markers', y, x: gs.map(g => R[g].kept), name: 'each point\'s 10 nearest kept', marker: {size: 11, color: t.ink2, symbol: 'circle'},
      hovertemplate: '%{y}: %{x:.0%} of the 10 nearest kept<extra></extra>'},
    {type: 'scatter', mode: 'markers', y, x: gs.map(g => R[g].changed), name: 'nearest layer of the other model changes', marker: {size: 11, color: t.ink2, symbol: 'diamond-open', line: {width: 2, color: t.ink2}},
      hovertemplate: '%{y}: nearest layer changes for %{x:.0%} of readings<extra></extra>'}],
  L({height: 300, showlegend: true, legend: {orientation: 'h', x: 0, y: -0.22}, margin: {l: 150, r: 12, t: 8, b: 70},
    xaxis: AX({range: [-0.02, 1.02], tickformat: '.0%', title: {text: 'share'}}), yaxis: AX({autorange: 'reversed', type: 'category'})}), CONFIG);
};

FIG['lm-crit'] = (el, d, c) => {   // the three checks, every geometry, raw and corrected
  const t = TH(), R = d.crit[c.roster], gs = d.order.filter(g => R[g]);
  const K = [['k1', 'Same position (share of readings)', [-0.03, 1.05], '.0%'],
    ['k2', 'Depth in order (Kendall tau)', [-0.2, 1.05], '.1f'],
    ['k3', 'Repeatable (Spearman, two halves)', [-0.2, 1.05], '.1f']];
  const cells = gridCells(el, K.map(k => k[1]), 3);
  const yv = gs.map((_, i) => i);
  K.forEach(([k, , rng, fmt], ci) => {
    const tr = [], shapes = [];
    [['raw', -0.14, 'as measured', 'circle'], ['cor', 0.14, 'chance level subtracted', 'circle-open']].forEach(([ver, dy, name, sym]) => {
      const X = gs.map(g => R[g][ver] && R[g][ver][k]), lo = gs.map(g => R[g][ver] && R[g][ver][k + 'lo']), hi = gs.map(g => R[g][ver] && R[g][ver][k + 'hi']);
      const lx = [], ly = [];
      gs.forEach((g, i) => { if (lo[i] != null && hi[i] != null) { lx.push(lo[i], hi[i], null); ly.push(i + dy, i + dy, null); } });
      tr.push({type: 'scatter', mode: 'lines', x: lx, y: ly, line: {color: lmMix(t.ink2, t.surface, 0.55), width: 2}, hoverinfo: 'skip', showlegend: false});
      tr.push({type: 'scatter', mode: 'markers', x: X, y: yv.map(i => i + dy), name, showlegend: ci === 0, legendgroup: ver,
        marker: {size: 10, symbol: sym, color: t.ink, line: {width: 2, color: t.ink}}, text: gs.map(g => d.gname[g]),
        hovertemplate: `%{text}, ${name}: %{x:${fmt}}<extra></extra>`});
      const ch = gs.map(g => R[g][ver] && R[g][ver][k + 'c']), q = gs.map(g => R[g][ver] && R[g][ver][k + 'q']);
      if (ch.some(v => v != null)) tr.push({type: 'scatter', mode: 'markers', x: ch, y: yv.map(i => i + dy), name: 'chance', showlegend: ci === 0 && ver === 'raw', legendgroup: 'chance',
        marker: {size: 14, symbol: 'line-ns-open', color: t.muted, line: {width: 2, color: t.muted}}, hovertemplate: `chance %{x:${fmt}}<extra></extra>`});
      if (q.some(v => v != null)) tr.push({type: 'scatter', mode: 'markers', x: q, y: yv.map(i => i + dy), name: 'permutation 95th percentile', showlegend: ci === 0 && ver === 'raw', legendgroup: 'perm',
        marker: {size: 14, symbol: 'line-ns-open', color: t.S[7], line: {width: 2, color: t.S[7]}}, hovertemplate: `permutation 95th percentile %{x:${fmt}}<extra></extra>`});
    });
    if (k !== 'k1') shapes.push({type: 'line', x0: 0, x1: 0, y0: -0.5, y1: gs.length - 0.5, line: {color: t.axis, width: 1, dash: 'dot'}});
    Plotly.react(cells[ci], tr, L({height: 300, shapes, showlegend: false,
      margin: {l: ci === 0 || window.innerWidth < 760 ? 150 : 12, r: 10, t: 6, b: 36},
      xaxis: AX({range: rng, tickformat: fmt === '.0%' ? '.0%' : undefined}),
      yaxis: AX({tickvals: yv, ticktext: gs.map(g => d.gname[g]), showticklabels: ci === 0 || window.innerWidth < 760, autorange: 'reversed', zeroline: false, range: [gs.length - 0.5, -0.5]})}), CONFIG);
  });
  let lg = el.querySelector('.critlegend');
  if (!lg) { lg = document.createElement('div'); lg.className = 'critlegend'; lg.style.cssText = 'font: 12px var(--sans); color: var(--muted); margin: 4px 0 0 4px; display: flex; flex-wrap: wrap; gap: 4px 18px'; el.appendChild(lg); }
  const dot = f => `<svg width="12" height="12" style="vertical-align:-1px"><circle cx="6" cy="6" r="4" fill="${f ? t.ink : 'none'}" stroke="${t.ink}" stroke-width="2"/></svg>`;
  const tick = c2 => `<svg width="6" height="13" style="vertical-align:-2px"><line x1="3" y1="0" x2="3" y2="13" stroke="${c2}" stroke-width="2"/></svg>`;
  lg.innerHTML = `<span>${dot(true)} as measured (upper line of each row)</span><span>${dot(false)} chance level subtracted (lower line)</span>` +
    `<span>${tick(t.muted)} chance, first check</span><span>${tick(t.S[7])} 95th percentile under random relabelling</span><span>grey bar: lowest to highest pair of models</span>`;
};

FIG['lm-mamba'] = (el, d, c) => {   // Mamba read from its stream alone against stream and state
  const t = TH(), R = d.mamba[c.roster] && d.mamba[c.roster][c.geom] && d.mamba[c.roster][c.geom][c.ver];
  const cells = gridCells(el, ['Angle between Mamba\'s two readings at the same layer and position', 'Adding the state: change in angle from each transformer to its nearest Mamba reading'], 2);
  if (!R) { cells.forEach(cl => Plotly.react(cl, [], L({height: 300, annotations: [{text: 'not available', showarrow: false}]}), CONFIG)); return; }
  const ms = d.sheets.indexOf(d.mamba_sheet), S = R.self.length, xs = [...Array(S).keys()];
  Plotly.react(cells[0], [{type: 'scatter', mode: 'lines+markers', x: xs, y: R.self, line: {color: lmCol(d, t, ms), width: 2.2}, marker: {size: 6, symbol: 'square'},
    hovertemplate: 'layer %{x}: median %{y:.3f} rad<extra></extra>'}],
  L({height: 320, margin: {l: 58, r: 12, t: 8, b: 46}, xaxis: AX({title: {text: 'layer (0 = embedding)'}, dtick: 2}), yaxis: angAxis('angle (rad)')}), CONFIG);
  const tr = Object.entries(R.toward).map(([nm, v]) => ({type: 'scatter', mode: 'lines+markers', x: xs, y: v.diff_by_site, name: d.names[nm],
    line: {color: lmSheetCol(d, t, nm), width: 2}, marker: {size: 5, symbol: 'circle'}, hovertemplate: `${d.names[nm]} layer %{x}: %{y:+.3f} rad<extra></extra>`}));
  Plotly.react(cells[1], tr, L({height: 320, showlegend: true, legend: {orientation: 'h', x: 0, y: -0.25}, margin: {l: 58, r: 12, t: 8, b: 80},
    shapes: [{type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0, y1: 0, line: {color: t.axis, width: 1, dash: 'dot'}}],
    xaxis: AX({title: {text: 'transformer layer'}, dtick: 2}), yaxis: AX({title: {text: 'with state minus without (rad)'}, zeroline: false})}), CONFIG);
};

FIG['lm-steps'] = (el, d, c) => {   // depth step and token step by layer, every sheet
  const t = TH(), R = d.steps[c.roster] && d.steps[c.roster][c.geom] && d.steps[c.roster][c.geom][c.ver];
  const cells = gridCells(el, ['Depth step: to the next layer, same position', 'Token step: to the next position, same layer'], 2);
  if (!R) return;
  [['lay', 1], ['tok', 0]].forEach(([k, x0], ci) => {
    const tr = d.sheets.map((nm, a) => ({type: 'scatter', mode: 'lines+markers', x: R[k][a].map((_, l) => l + x0), y: R[k][a], name: d.names[nm],
      line: {color: lmCol(d, t, a), width: 2, dash: lmSheets(d).isS[a] ? 'dash' : 'solid'}, marker: {size: 5, symbol: lmSheets(d).sym[a]},
      hovertemplate: `${d.names[nm]} layer %{x}: median %{y:.3f} rad<extra></extra>`}));
    Plotly.react(cells[ci], tr, L({height: 320, showlegend: ci === 0, legend: {orientation: 'h', x: 0, y: -0.25}, margin: {l: 58, r: 12, t: 8, b: ci === 0 ? 90 : 46},
      xaxis: AX({title: {text: 'layer (0 = embedding)'}, dtick: 2}), yaxis: angAxis('median angle (rad)')}), CONFIG);
  });
};

FIG['lm-lg'] = (el, d, c) => {   // where the walk and the other geometries agree on pairs of readings
  const t = TH(), A = d.agree, gs = ['ea15', 'ea150', 'knn', 'cka', 'cka_raw'], sc = [t.S[5], t.S[6], t.S[7]];
  const cells = gridCells(el, ['Spearman with the walk (50 neighbours), by kind of pair', 'Share of each reading\'s 10 nearest in common with the walk'], 2);
  const tr = [];
  d.strata.forEach((s, i) => {
    const xs = [], ys = [], txt = [];
    for (const R of Object.values(A)) for (const g of gs) { const v = R[c.ver] && R[c.ver].sp[g] && R[c.ver].sp[g][i]; if (v == null) continue; xs.push(v); ys.push(d.gname[g]); txt.push(R.lab); }
    tr.push({type: 'scatter', mode: 'markers', x: xs, y: ys, name: s, marker: {color: sc[i], size: 9, opacity: 0.85}, text: txt, hovertemplate: `%{text}, ${s}: %{x:.2f}<extra>%{y}</extra>`});
  });
  const yax = AX({type: 'category', categoryorder: 'array', categoryarray: gs.map(g => d.gname[g]).reverse()});
  Plotly.react(cells[0], tr, L({height: 300, showlegend: true, legend: {orientation: 'h', x: 0, y: -0.25, font: {size: 11}}, margin: {l: 150, r: 10, t: 6, b: 80},
    xaxis: AX({range: [-0.1, 1.02], title: {text: 'Spearman'}}), yaxis: yax}), CONFIG);
  const xs = [], ys = [], txt = [];
  for (const R of Object.values(A)) for (const g of gs) { const v = R[c.ver] && R[c.ver].nn[g]; if (v == null) continue; xs.push(v); ys.push(d.gname[g]); txt.push(R.lab); }
  Plotly.react(cells[1], [{type: 'scatter', mode: 'markers', x: xs, y: ys, marker: {color: t.ink2, size: 9}, text: txt, hovertemplate: '%{text}: %{x:.0%}<extra>%{y}</extra>'}],
    L({height: 300, margin: {l: 150, r: 10, t: 6, b: 46}, xaxis: AX({range: [0, 1.02], tickformat: '.0%', title: {text: 'share in common'}}), yaxis: yax}), CONFIG);
};

FIG['lm-cov'] = (el, d) => {
  const t = TH(), keys = Object.keys(d.cov);
  const cells = gridCells(el, keys.map(k => d.cov[k].lab), Math.min(2, keys.length));
  keys.forEach((k, i) => {
    const R = d.cov[k], nets = Object.keys(R.cov);
    Plotly.react(cells[i], nets.map(n => ({type: 'scatter', mode: 'lines+markers', x: R.cov[n].map((_, j) => j + 1), y: R.cov[n], name: d.names[n],
      line: {color: lmSheetCol(d, t, n), width: 2}, marker: {size: 4}, text: R.pieces.map(p => `“${lmEsc(p)}”`),
      hovertemplate: `${d.names[n]}, position %{x} %{text}: pool holds %{y:.0%} of the probability<extra></extra>`})),
    L({height: 240, showlegend: i === 0, legend: {orientation: 'h', x: 0, y: 1.25}, margin: {l: 52, r: 8, t: 24, b: 40},
      xaxis: AX({title: {text: 'position'}}), yaxis: AX({range: [0, 1.02], tickformat: '.0%', title: {text: 'probability in pool'}})}), CONFIG);
  });
};

FIG['lm-mean'] = (el, d) => {   // steps of the probe mean, in units of the within-probe spread; the state sheet has none
  const t = TH(), keys = Object.keys(d.steps), S = lmSheets(d);
  const cells = gridCells(el, keys.map(k => d.steps[k].lab), Math.min(2, keys.length));
  keys.forEach((k, i) => {
    const M_ = d.steps[k].mean, tr = [];
    d.sheets.forEach((nm, a) => {
      if (S.isS[a] || !M_.lay[a]) return;
      const c = lmCol(d, t, a), n = d.names[nm];
      tr.push({type: 'scatter', mode: 'lines', x: M_.lay[a].map((_, l) => l + 1), y: M_.lay[a].map(r => lmMed(r)), name: n, legendgroup: n,
        line: {color: c, width: 2}, hovertemplate: `${n}, step to layer %{x}: median %{y:.2f}<extra>depth step</extra>`});
      tr.push({type: 'scatter', mode: 'lines', x: M_.tok[a].map((_, l) => l), y: M_.tok[a].map(r => lmMed(r)), name: n, legendgroup: n, showlegend: false,
        line: {color: c, width: 2, dash: 'dash'}, hovertemplate: `${n}, layer %{x}: median %{y:.2f}<extra>step along the text</extra>`});
    });
    Plotly.react(cells[i], tr, L({height: 300, showlegend: i === 0, legend: {orientation: 'h', x: 0, y: -0.3}, margin: {l: 52, r: 8, t: 10, b: i === 0 ? 90 : 40},
      xaxis: AX({title: {text: 'layer (0 = embedding)'}, dtick: 4}), yaxis: AX({rangemode: 'tozero', title: {text: 'mean change / spread'}})}), CONFIG);
  });
};
