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
const LM_K = 5;                                    // nearest points listed per model for a selection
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

/* ----------------------------------------------------------------------- the viewer */

function lmVer(V) { return V.cor ? 'cor' : 'raw'; }
function lmLayKey(V) { return (V.cor && V.lay === 'pca' ? 'mds' : V.lay) + V.D; }
function lmPname(man, R, p) {
  const t = R.pos[R.vi[p]], pc = R.J.pieces && R.J.pieces[t] != null ? ` “${lmPiece(R.J.pieces[t])}”` : '';
  return `${lmName(man, R.si[p])} · layer ${R.li[p]} · position ${t + 1}${pc}`;
}

FIG['lm-map'] = (el, man) => {
  let V = el.__V;
  if (!V) {
    const narrow = window.innerWidth < 760, pr = man.pair || [0, 1];
    V = el.__V = {roster: man.all.find(k => man.rosters[k]), geom: 'ea50', cor: false, A: pr[0], B: pr[1],
      drawn: man.sheets.map((_, a) => a === pr[0] || a === pr[1]), mode: 'row', l: 8, v: 0, lay: 'mds', D: narrow ? 2 : 3, col: 'sheet',
      sel: null, hov: null, play: null, u: null, peek: null, cam: lmCam(28, -60, 1.5)};
    lmBuild(el, man, V);
  }
  lmRender(el, man);
};

function lmBuild(el, man, V) {
  const seg = (k, opts) => `<span class="seg" role="group" data-k="${k}">` + opts.map(([v, lab]) => `<button type="button" data-v="${v}">${lab}</button>`).join('') + '</span>';
  const ctl = (lab, body) => `<span class="ctl"><label>${lab}</label>${body}</span>`;
  const ros = man.all.filter(k => man.rosters[k]).map(k => `<option value="${k}">${lmEsc(man.rosters[k].lab)}</option>`).join('');
  const sh = man.sheets.map((_, a) => `<option value="${a}">${lmEsc(lmName(man, a))}</option>`).join('');
  el.innerHTML = `<div class="lmwrap">
<div class="controls lmdata">${ctl('Text', `<select class="ros" aria-label="Text">${ros}</select>`)}
${ctl('Distance', seg('geom', [['ea50', 'walk'], ['cka', 'unit-length CKA'], ['cka_raw', 'raw-activation CKA']]))}
<label class="chk lmcor"><input type="checkbox" class="cor"> subtract the chance level</label></div>
<div class="lmsheets" role="group" aria-label="Models drawn"><span class="lab">Models drawn</span>${man.sheets.map((_, a) =>
    `<button type="button" class="sheet" data-a="${a}" aria-pressed="false"><i class="sym ${lmSymCls(man, a)}"></i>${lmEsc(lmName(man, a))}</button>`).join('')}</div>
<div class="lmstripwrap"><div class="lmstriplab"></div><div class="lmstrip" role="group" aria-label="Positions of the document"></div></div>
<div class="lmmode">${seg('mode', [['sheet', 'Whole sheets'], ['row', 'One layer along the document'], ['col', 'One position through depth']])}
<div class="lmsl lrow"><label>Layer <input type="range" class="ls" min="0" max="16" step="1"><output class="ol"></output></label></div>
<div class="lmsl lcol"><label>Position <input type="range" class="tp" min="0" max="0" step="1"><output class="ot"></output></label></div>
<button type="button" class="play" aria-pressed="false"><svg viewBox="0 0 16 16" aria-hidden="true"><path class="i-play" d="M4.5 2.8v10.4l8.8-5.2z"/><path class="i-pause" d="M4 3h2.8v10H4zM9.2 3H12v10H9.2z"/></svg><span></span></button></div>
<div class="lmpanel"><div class="lmplot"></div><div class="lmfid"></div></div>
<div class="lmlegend"></div>
<div class="controls lmpic">${ctl('Layout', seg('lay', LM_LAYOUTS))}${ctl('View', seg('D', [['3', '3-D'], ['2', '2-D']]))}
${ctl('Colour', '<select class="colsel" aria-label="Colour">' + LM_COLOURS.map(([v, l]) => `<option value="${v}">${l}</option>`).join('') + '</select>')}</div>
<div class="lmread" aria-live="polite"></div>
<div class="lmsel"></div>
<div class="lmpair"><div class="lmpairhead"><b>Two models in detail</b>${ctl('Model', `<select class="pa" aria-label="First model">${sh}</select>`)}
${ctl('against', `<select class="pb" aria-label="Second model">${sh}</select>`)}</div>
<div class="lmnear"></div><div class="lmheat"></div></div></div>`;
  const go = (light) => lmRender(el, man, light);
  el.querySelectorAll('.seg[data-k] button').forEach(b => {
    b.onclick = () => {
      const k = b.parentElement.dataset.k; let v = b.dataset.v;
      if (b.disabled) return;
      if (k === 'D') v = Number(v);
      if (V[k] === v) return;
      lmStop(el, V); V[k] = v; go();
    };
  });
  el.querySelector('.ros').onchange = e => { lmStop(el, V); V.roster = e.target.value; V.sel = null; V.hov = null; go(); };
  el.querySelector('.cor').onchange = e => { V.cor = e.target.checked; if (V.cor && V.lay === 'pca') V.lay = 'mds'; go(); };
  el.querySelectorAll('.lmsheets .sheet').forEach(b => {
    b.onclick = () => { const a = Number(b.dataset.a); V.drawn[a] = !V.drawn[a]; if (!V.drawn.some(x => x)) V.drawn[a] = true;
      if (V.sel != null && !V.drawn[R_sheet(V.sel)]) V.sel = null; lmStop(el, V); go(); };
  });
  const R_sheet = p => { const R = lmRoster(V.roster); return R ? R.si[p] : -1; };
  el.querySelector('.colsel').onchange = e => { V.col = e.target.value; go(); };
  const ls = el.querySelector('.ls'), tp = el.querySelector('.tp');
  ls.oninput = () => { lmStop(el, V); V.l = Number(ls.value); go(true); };
  tp.oninput = () => { lmStop(el, V); V.v = Number(tp.value); go(true); };
  el.querySelector('.play').onclick = () => { if (V.play) lmStop(el, V); else lmStart(el, man, V); };
  const pa = el.querySelector('.pa'), pb = el.querySelector('.pb');
  pa.onchange = () => { const a = Number(pa.value); if (a === V.B) V.B = V.A; V.A = a; go(); };
  pb.onchange = () => { const b = Number(pb.value); if (b === V.A) V.A = V.B; V.B = b; go(); };
}

function lmSync(el, man, V, R) {   // control states from V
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
  el.querySelector('.ros').value = V.roster;
  el.querySelector('.cor').checked = V.cor;
  el.querySelector('.colsel').value = V.col;
  el.querySelectorAll('.lmsheets .sheet').forEach(b => { const a = Number(b.dataset.a), on = V.drawn[a];
    b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); b.querySelector('i').style.setProperty('--c', lmCol(man, t, a)); });
  el.querySelector('.lrow').hidden = V.mode !== 'row';
  el.querySelector('.lcol').hidden = V.mode !== 'col';
  const pl = el.querySelector('.play');
  pl.hidden = V.mode === 'sheet';
  pl.querySelector('span').textContent = V.play ? 'Pause' : V.mode === 'row' ? 'Play along the document' : 'Play through depth';
  pl.classList.toggle('on', !!V.play); pl.setAttribute('aria-pressed', !!V.play);
  const ls = el.querySelector('.ls'), tp = el.querySelector('.tp');
  ls.value = V.l; el.querySelector('.ol').textContent = V.l;
  if (R) { tp.max = R.Tv - 1; tp.value = V.v; el.querySelector('.ot').textContent = `${R.pos[V.v] + 1} of ${R.T}`; }
  el.querySelector('.pa').value = V.A; el.querySelector('.pb').value = V.B;
}

function lmBlocks(R, V) {   // the angle blocks a selection needs (its sheet against every drawn sheet), or null while loading
  if (V.sel == null) return null;
  const a = R.si[V.sel], U = {};
  for (let b = 0; b < R.M; b++) if (V.drawn[b] || b === a) { const u = lmHave(lmBlockName(R, V.geom, a, b)); if (!u) return null; U[b] = u; }
  return U;
}

function lmRender(el, man, light) {   // light: only the overlays, grid marks and strip changed
  const V = el.__V, g = V.geom, key = V.roster;
  const R = lmRoster(key), layName = `${key}.${g}.lay.json`, Ly = lmHave(layName);
  lmSync(el, man, V, R);
  const gd = el.querySelector('.lmplot');
  if (!R || !Ly) {
    if (!gd.querySelector('.main-svg')) Plotly.newPlot(gd, [], L({height: 420, xaxis: {visible: false}, yaxis: {visible: false},
      annotations: [{text: 'Loading the readings…', showarrow: false, font: {size: 14, color: TH().muted}}]}), Object.assign({}, CONFIG, {displayModeBar: false}));
    Promise.all([lmGet(man, key + '.json'), lmGet(man, layName)]).then(() => { if (el.__V.roster === key && el.__V.geom === g) lmRender(el, man); })
      .catch(e => { console.error(e); Plotly.relayout(gd, {annotations: [{text: 'Could not load these readings: ' + lmEsc(e.message), showarrow: false}]}); });
    return;
  }
  if (V.v >= R.Tv) V.v = R.Tv - 1;
  if (V.l >= R.S) V.l = R.S - 1;
  const U = lmBlocks(R, V);
  if (V.sel != null && !U) {
    const a = R.si[V.sel], sel = V.sel, need = [];
    for (let b = 0; b < R.M; b++) if (V.drawn[b] || b === a) need.push(lmGet(man, lmBlockName(R, g, a, b), 'u8'));
    Promise.all(need).then(() => { const W = el.__V; if (W.sel === sel && W.geom === g && W.roster === key) lmRender(el, man); }).catch(e => console.error(e));
  }
  lmSync(el, man, V, R);
  lmStrip(el, man, R, V);
  const sig = [key, g, V.cor, V.lay, V.D, V.drawn.join(), V.col, V.sel, !!U, V.mode, TH().dark].join('|');
  if (!light || gd.dataset.sig !== sig) {
    gd.dataset.sig = sig;
    lmPanel(el, man, R, Ly, U, V);
    lmLegend(el, man, R, V);
    lmSelBox(el, man, R, Ly, U, V);
  } else lmOverlays(el, man, R, Ly, V);
  lmPair(el, man, R, V, !light);
  lmHeatMarks(el, R, V);
}

function lmPanel(el, man, R, Ly, U, V) {
  const t = TH(), D = V.D, {S, Tv} = R, lay = Ly[lmVer(V)].lay[lmLayKey(V)], xyz = lay.xyz;
  const gd = el.querySelector('.lmplot'), narrow = window.innerWidth < 760, dim = V.mode !== 'sheet' || V.sel != null;
  const typ = D === 3 ? 'scatter3d' : 'scattergl';
  const X = p => xyz[D * p], Y = p => xyz[D * p + 1], Z = p => xyz[D * p + 2];
  if (gd.__lmD != null && gd.__lmD !== D) lmPurge(gd);   // 3-D and 2-D use different WebGL scenes
  gd.__lmD = D;
  const drawn = R.J.sheets.map((_, a) => a).filter(a => V.drawn[a]);
  const tr = [], lo = t.dark ? 0.45 : 0.32;
  const posScale = [[0, lmMix(t.surface, t.S[2], 0.25)], [1, lmMix(t.S[2], t.ink, 0.35)]];
  const selOn = V.sel != null && U;
  for (const a of drawn) {
    const hue = lmCol(man, t, a), sym = lmSheets(man).sym[a];
    for (const along of ['depth', 'pos']) {   // depth: one line per position; pos: one per layer
      const x = [], y = [], z = [];
      const outer = along === 'depth' ? Tv : S, inner = along === 'depth' ? S : Tv;
      for (let o = 0; o < outer; o++) {
        for (let i = 0; i < inner; i++) { const p = along === 'depth' ? R.idx(a, i, o) : R.idx(a, o, i); x.push(X(p)); y.push(Y(p)); if (D === 3) z.push(Z(p)); }
        x.push(null); y.push(null); if (D === 3) z.push(null);
      }
      const alpha = dim ? (t.dark ? 0.22 : 0.18) : (along === 'depth' ? 0.7 : 0.45);
      const o = {type: typ, mode: 'lines', x, y, line: {color: lmMix(hue, t.surface, 1 - alpha), width: along === 'depth' ? 1.6 : 1.1}, hoverinfo: 'skip', connectgaps: false};
      if (D === 3) o.z = z;
      tr.push(o);
    }
    const ids = []; for (let p = a * R.nb; p < (a + 1) * R.nb; p++) ids.push(p);
    const col = ids.map(p => {
      const l = R.li[p];
      let c;
      if (selOn) c = p === V.sel ? t.ink : lmAngCol(lmAng(lmAff(R, Ly, U[a], V.sel, p, V.cor)));
      else if (V.col === 'depth') c = lmMix(t.surface, t.S[6], 0.18 + 0.82 * l / (S - 1));
      else if (V.col === 'pos') c = lmRamp(posScale, Tv > 1 ? R.vi[p] / (Tv - 1) : 0);
      else c = lmMix(t.surface, hue, lo + (1 - lo) * l / (S - 1));
      return (V.mode !== 'sheet' && !selOn) ? lmMix(c, t.surface, t.dark ? 0.7 : 0.6) : c;   // opaque fade: scatter3d ignores per-point alpha
    });
    const o = {type: typ, mode: 'markers', x: ids.map(X), y: ids.map(Y), customdata: ids,
      text: ids.map(p => lmPname(man, R, p) + (R.off[p] ? ' · off target' : '')), hovertemplate: '%{text}<extra></extra>',
      marker: {color: col, size: D === 3 ? (R.n > 1500 ? 3.4 : 5) : (R.n > 1500 ? 6 : 9), symbol: ids.map(p => R.off[p] ? sym + '-open' : sym), line: {width: 0}}};
    if (D === 3) o.z = ids.map(Z);
    tr.push(o);
  }
  gd.__base = tr.length;
  for (const o of lmOverlayTraces(man, R, Ly, V, t, xyz)) { o.type = typ; o.hoverinfo = 'skip'; tr.push(o); }
  const H = narrow ? 380 : Math.max(440, Math.min(580, Math.round(el.clientWidth * 0.5)));
  const ax3 = {showticklabels: false, title: {text: ''}, showspikes: false, gridcolor: t.grid, zerolinecolor: t.grid, showbackground: false, linecolor: t.axis};
  const lyt = D === 3
    ? L({height: H, margin: {l: 0, r: 0, t: 0, b: 0}, uirevision: 'lm' + lmLayKey(V) + V.cor,
      scene: {xaxis: ax3, yaxis: ax3, zaxis: ax3, aspectmode: 'data', camera: V.cam, dragmode: 'orbit'}})
    : L({height: H, margin: {l: 8, r: 8, t: 6, b: 8}, uirevision: 'lm' + lmLayKey(V) + V.cor,
      xaxis: AX({showticklabels: false, ticks: '', title: {text: ''}, zeroline: false, showline: false}),
      yaxis: AX({showticklabels: false, ticks: '', title: {text: ''}, zeroline: false, showline: false, scaleanchor: 'x'}), dragmode: 'pan'});
  lyt.hoverlabel = {bgcolor: t.surface, bordercolor: t.axis, font: {color: t.ink, size: 12}};
  Plotly.react(gd, tr, lyt, Object.assign({}, CONFIG, {displayModeBar: !narrow, scrollZoom: D === 2 && !narrow}));
  const part = Ly.raw.participation;
  el.querySelector('.lmfid').innerHTML = `Picture fidelity: distance ranks ${lmF(lay.rho)}, neighbours kept ${lmP(lay.nn)}` +
    (part != null ? ` · ${lmF(part, 1)} effective dimensions in the full space (raw)` : '') + (V.cor ? ' · layout of the corrected angles' : '');
  if (!gd.__lmBound) {
    gd.__lmBound = true;
    gd.on('plotly_click', ev => { const pt = ev.points && ev.points.find(q => q.customdata != null); if (!pt) return;
      const W = el.__V; W.sel = W.sel === pt.customdata ? null : pt.customdata; lmRender(el, man); });
    // Overlays are restyled on the next frame: a restyle inside Plotly's own render callback breaks the 3-D loop.
    const later = () => { cancelAnimationFrame(el.__lmRaf); el.__lmRaf = requestAnimationFrame(() => { const W = el.__V, R_ = lmRoster(W.roster), L_ = lmHave(`${W.roster}.${W.geom}.lay.json`);
      if (R_ && L_) { lmOverlays(el, man, R_, L_, W); lmHeatMarks(el, R_, W); } }); };
    gd.on('plotly_hover', ev => { const pt = ev.points && ev.points.find(q => q.customdata != null); if (!pt) return;
      const W = el.__V; if (W.hov && W.hov.from === gd && W.hov.pts[0] === pt.customdata) return;
      W.hov = {pts: [pt.customdata], cell: null, from: gd}; lmReadPoint(el, man, pt.customdata); later(); });
    gd.on('plotly_unhover', () => { const W = el.__V; if (W.hov && W.hov.from === gd) { W.hov = null; later(); } });
    gd.on('plotly_relayout', ev => { const cam = ev && ev['scene.camera']; if (cam) el.__V.cam = cam; });
  }
}

/* overlay traces after the base traces (3 per drawn sheet): per drawn sheet the chosen path, faint and whole, then its part played
   so far; then the playheads, links from a selection to its nearest points, their rings, the hover ring */
function lmPath(R, V, a) {
  if (V.mode === 'row') return {ids: Array.from({length: R.Tv}, (_, v) => R.idx(a, V.l, v)), head: V.play ? V.u : V.v};
  if (V.mode === 'col' || V.peek != null) {
    const v = V.mode === 'col' ? V.v : V.peek;
    return {ids: Array.from({length: R.S}, (_, l) => R.idx(a, l, v)), head: V.play ? V.u : null};
  }
  return null;
}
function lmOverlayTraces(man, R, Ly, V, t, xyz) {
  const D = V.D, at = p => D === 3 ? [xyz[3 * p], xyz[3 * p + 1], xyz[3 * p + 2]] : [xyz[2 * p], xyz[2 * p + 1]];
  const pack = (pts, extra) => { const o = {x: pts.map(q => q ? q[0] : null), y: pts.map(q => q ? q[1] : null)}; if (D === 3) o.z = pts.map(q => q ? q[2] : null); return Object.assign(o, extra || {}); };
  const lerp = (ids, u) => { const i = Math.max(0, Math.min(ids.length - 1, Math.floor(u))), j = Math.min(ids.length - 1, i + 1), f = u - i, A = at(ids[i]), B = at(ids[j]); return A.map((v, k) => v + (B[k] - v) * f); };
  const drawn = R.J.sheets.map((_, a) => a).filter(a => V.drawn[a]);
  const out = [], heads = [], hc = [], hs = [];
  for (const a of drawn) {
    const hue = lmCol(man, t, a), sym = lmSheets(man).sym[a], P = lmPath(R, V, a), ids = P ? P.ids : [];
    out.push(pack(ids.map(at), {mode: 'lines+markers', line: {color: lmMix(hue, hue, 0, 0.4), width: D === 3 ? 4 : 2.5},
      marker: {color: hue, symbol: 'square', size: ids.map((_, i) => i === 0 ? (D === 3 ? 8 : 12) : 0)}}));
    const pts = [];
    if (P) { const h = (V.play && P.head != null) ? P.head : ids.length - 1;
      for (let i = 0; i <= Math.floor(h); i++) pts.push(at(ids[i])); if (h % 1) pts.push(lerp(ids, h));
      if (P.head != null) { heads.push(lerp(ids, Math.min(P.head, ids.length - 1))); hc.push(hue); hs.push(sym); } }
    out.push(pack(pts, {mode: 'lines+markers', line: {color: hue, width: D === 3 ? 7 : 4}, marker: {color: hue, size: D === 3 ? 4 : 6, symbol: sym}}));
  }
  out.push(pack(heads, {mode: 'markers', marker: {color: hc, size: D === 3 ? 11 : 15, symbol: hs, line: {color: t.ink, width: 2}}}));
  const links = [], marks = [], mcol = [];
  const U = lmBlocks(R, V);
  if (V.sel != null && U) {
    const s = at(V.sel);
    for (const b of drawn) for (const [, j] of lmNearest(R, Ly, U[b], V.sel, b, V.cor)) { links.push(s, at(j), null); marks.push(at(j)); mcol.push(lmCol(man, t, b)); }
  }
  if (V.sel != null) { marks.push(at(V.sel)); mcol.push(t.ink); }
  out.push(pack(links, {mode: 'lines', line: {color: lmMix(t.ink2, t.ink2, 0, 0.6), width: 1.6}}));
  out.push(pack(marks, {mode: 'markers', marker: {color: 'rgba(0,0,0,0)', size: mcol.map((_, i) => i === mcol.length - 1 && V.sel != null ? (D === 3 ? 10 : 14) : (D === 3 ? 7 : 11)),
    symbol: mcol.map((_, i) => i === mcol.length - 1 && V.sel != null ? 'x' : 'circle-open'), line: {color: mcol, width: 2}}}));
  const hv = V.hov ? V.hov.pts.map(at) : [];
  out.push(pack(hv, {mode: 'markers', marker: {color: 'rgba(0,0,0,0)', size: D === 3 ? 12 : 18, symbol: 'circle-open', line: {color: t.ink, width: 2.5}}}));
  return out;
}
function lmOverlays(el, man, R, Ly, V) {   // restyle only the overlay traces
  const gd = el.querySelector('.lmplot'), t = TH();
  if (!gd.data || gd.__base == null || gd.__lmBusy) return;
  const ov = lmOverlayTraces(man, R, Ly, V, t, Ly[lmVer(V)].lay[lmLayKey(V)].xyz);
  if (gd.data.length !== gd.__base + ov.length) return;
  const upd = {x: ov.map(o => o.x), y: ov.map(o => o.y), 'marker.color': ov.map(o => o.marker ? o.marker.color : undefined),
    'marker.symbol': ov.map(o => o.marker ? o.marker.symbol : undefined), 'marker.size': ov.map(o => o.marker ? o.marker.size : undefined),
    'marker.line.color': ov.map(o => o.marker && o.marker.line ? o.marker.line.color : undefined)};
  if (V.D === 3) upd.z = ov.map(o => o.z);
  gd.__lmBusy = true;
  try { Plotly.restyle(gd, upd, ov.map((_, i) => gd.__base + i)); } finally { gd.__lmBusy = false; }
}

/* ----------------------------------------------------------------------- play */

function lmStart(el, man, V) {
  const R = lmRoster(V.roster), Ly = lmHave(`${V.roster}.${V.geom}.lay.json`); if (!R || !Ly || V.mode === 'sheet') return;
  const len = V.mode === 'row' ? R.Tv : R.S, dur = V.mode === 'row' ? Math.max(2500, Math.min(9000, R.Tv * 200)) : 6000;
  const still = lmStill(), t0 = performance.now();
  V.play = {t0}; V.u = 0;
  let last = 0;
  const step = now => {
    if (!V.play || V.play.t0 !== t0) return;
    let u = (now - t0) / dur * (len - 1);
    if (still) u = Math.floor(u);
    if (u >= len - 1) { V.u = len - 1; if (V.mode === 'row') V.v = len - 1; lmStop(el, V, true); lmRender(el, man, true); return; }
    if (now - last > (V.D === 3 ? 45 : 30)) {
      last = now; V.u = u; if (V.mode === 'row') V.v = Math.round(u);
      lmOverlays(el, man, R, Ly, V); lmHeatMarks(el, R, V); lmStripLit(el, R, V); lmSync(el, man, V, R);
    }
    V.play.raf = requestAnimationFrame(step);
  };
  lmSync(el, man, V, R);
  V.play.raf = requestAnimationFrame(step);
}
function lmStop(el, V, quiet) {
  if (!V.play) return;
  cancelAnimationFrame(V.play.raf); V.play = null; V.u = null;
  if (!quiet) { const b = el.querySelector('.play'); if (b) { b.classList.remove('on'); b.setAttribute('aria-pressed', 'false'); b.querySelector('span').textContent = V.mode === 'row' ? 'Play along the document' : 'Play through depth'; } }
}

/* ----------------------------------------------------------------------- token strip */

function lmStrip(el, man, R, V) {
  const box = el.querySelector('.lmstrip'), J = R.J;
  if (box.dataset.key !== R.key) {
    box.dataset.key = R.key;
    const every = R.Tv < R.T ? ' The map draws every second position (darker); the grids below use all.' : '';
    el.querySelector('.lmstriplab').innerHTML = (J.pieces ? `<b>${lmEsc(man.rosters[R.key].lab)}</b>: the document's first ${R.T} tokens. Point at or tap one to follow that position.`
      : `<b>${lmEsc(man.rosters[R.key].lab)}</b>: positions 1 to ${R.T}, each pooling ${J.N.toLocaleString('en')} documents. Point at or tap one.`) + every + (R.off.every(Boolean) ? ' <b>Every reading here is off target</b> (too many of the documents are identical up to these positions), so no check uses this set.' : '');
    box.innerHTML = Array.from({length: R.T}, (_, t) => {
      const lab = J.pieces ? lmPiece(J.pieces[t]) : t + 1, v = R.vOf[t];
      return v >= 0 ? `<button type="button" class="tk" data-v="${v}" title="position ${t + 1}">${lab}</button>` : `<span class="tk skip" title="position ${t + 1} (not drawn in the map)">${lab}</span>`;
    }).join('');
    box.querySelectorAll('button.tk').forEach(b => {
      const v = Number(b.dataset.v);
      b.onmouseenter = () => { const W = el.__V; if (W.play) return; if (W.mode === 'sheet') W.peek = v; else W.v = v; lmRender(el, man, true); };
      b.onmouseleave = () => { const W = el.__V; if (W.peek != null) { W.peek = null; lmRender(el, man, true); } };
      b.onclick = () => { const W = el.__V; lmStop(el, W); W.peek = null; W.v = v; if (W.mode === 'sheet') { W.mode = 'col'; lmRender(el, man); } else lmRender(el, man, true); };
    });
  }
  lmStripLit(el, R, V);
}
function lmStripLit(el, R, V) {
  const cur = V.mode === 'row' ? (V.play ? Math.round(V.u) : V.v) : V.mode === 'col' ? V.v : V.peek;
  el.querySelectorAll('.lmstrip button.tk').forEach(b => b.classList.toggle('on', Number(b.dataset.v) === cur));
}

/* ----------------------------------------------------------------------- legend and readouts */

function lmLegend(el, man, R, V) {
  const t = TH(), sw = (c, cls) => `<i class="sym ${cls}" style="--c:${c}"></i>`;
  const grad = (a, b) => `<i class="grad" style="background:linear-gradient(90deg, ${a}, ${b})"></i>`;
  const sq = seq(), rev = sq.map(([u, c]) => [1 - u, c]).reverse();
  const ramp = s => `<i class="grad" style="background:linear-gradient(90deg, ${s.map(([u, c]) => `${c} ${100 * u}%`).join(', ')})"></i>`;
  let key = `<span>${sw(t.ink2, 'c open')} off target</span>`;
  if (V.sel != null) key += `<span>angle to the clicked point${V.cor ? ', chance level subtracted' : ''}: 0 ${ramp(rev)} ≥ 1.57 rad</span>` +
    `<span>${sw(t.ink, 'x')} clicked point; rings: its ${LM_K} nearest in each model drawn, by true angle</span>`;
  else if (V.col === 'sheet') key += `<span>${grad(lmMix(t.surface, t.ink2, t.dark ? 0.45 : 0.32), t.ink2)} embedding → last layer</span>`;
  else if (V.col === 'depth') key += `<span>layer 0 ${grad(lmMix(t.surface, t.S[6], 0.18), t.S[6])} ${R.S - 1}</span>`;
  else key += `<span>position ${R.pos[0] + 1} ${grad(lmMix(t.surface, t.S[2], 0.25), lmMix(t.S[2], t.ink, 0.35))} ${R.pos[R.Tv - 1] + 1}</span>`;
  if (V.sel == null && V.col !== 'sheet') key += '<span class="hint">Points take this colouring; lines and paths keep the model colours.</span>';
  if (V.mode !== 'sheet') key += `<span>${sw(t.ink2, 's')} start of the highlighted path (${V.mode === 'row' ? 'first position' : 'the embedding'})</span>`;
  el.querySelector('.lmlegend').innerHTML = key;
}
function lmReadPoint(el, man, p) {
  const V = el.__V, R = lmRoster(V.roster); if (!R) return;
  el.querySelector('.lmread').innerHTML = lmPname(man, R, p) + (R.off[p] ? ' · off target (left out of every number)' : '');
}
function lmSelBox(el, man, R, Ly, U, V) {
  const box = el.querySelector('.lmsel');
  if (V.sel == null) { box.innerHTML = `<div class="hint">Click or tap a point to colour every point by its angle to it and list its ${LM_K} nearest points in each model drawn.</div>`; return; }
  const head = `<div class="sh"><b>${lmPname(man, R, V.sel)}</b>${R.off[V.sel] ? ' · off target' : ''}<button type="button" class="clr">Clear</button></div>`;
  if (!U) { box.innerHTML = head + '<div class="hint">Loading the angles…</div>'; }
  else {
    const drawn = R.J.sheets.map((_, a) => a).filter(a => V.drawn[a]), t = TH();
    box.innerHTML = head + '<div class="lists">' + drawn.map(b => `<table><caption><i class="sym ${lmSymCls(man, b)}" style="--c:${lmCol(man, t, b)}"></i> ${lmEsc(lmName(man, b))}</caption>
<thead><tr><th>#</th><th>layer</th><th>position</th><th class="n">angle (rad)</th></tr></thead><tbody>` + lmNearest(R, Ly, U[b], V.sel, b, V.cor).map(([a, j], r) => {
      const tt = R.pos[R.vi[j]], pc = R.J.pieces && R.J.pieces[tt] != null ? ` “${lmPiece(R.J.pieces[tt])}”` : '';
      return `<tr class="pick" data-p="${j}" tabindex="0" role="button"><td>${r + 1}</td><td>${R.li[j]}</td><td>${tt + 1}${pc}</td><td class="n">${a.toFixed(3)}</td></tr>`;
    }).join('') + '</tbody></table>').join('') + '</div>' +
      `<div class="note">Angles ${V.cor ? 'after subtracting the chance level' : 'as measured'}, ${LM_GNAME[V.geom]}; among the positions drawn in the map; off-target points left out.</div>`;
  }
  box.querySelector('.clr').onclick = () => { V.sel = null; lmRender(el, man); };
  box.querySelectorAll('tr.pick').forEach(tr => { const go = () => { V.sel = Number(tr.dataset.p); lmRender(el, man); };
    tr.onclick = go; tr.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } }; });
}

/* ----------------------------------------------------------------------- two sheets in detail: nearest-layer maps and step grids */

function lmPair(el, man, R, V, force) {
  const nm = lmPairName(R, V.A, V.B), P = lmHave(nm), near = el.querySelector('.lmnear'), heat = el.querySelector('.lmheat');
  if (!P) {
    near.innerHTML = '<div class="hint">Loading the pair…</div>'; heat.innerHTML = ''; near.dataset.sig = '';
    lmGet(man, nm).then(() => { const W = el.__V; if (lmPairName(R, W.A, W.B) === nm) lmRender(el, man, true); }).catch(e => { console.error(e); near.innerHTML = `<div class="hint">Could not load this pair: ${lmEsc(e.message)}</div>`; });
    return;
  }
  const sig = [R.key, V.geom, V.cor, V.A, V.B, TH().dark, window.innerWidth < 760].join('|');
  if (!force && near.dataset.sig === sig) return;
  near.dataset.sig = sig;
  lmNearMaps(el, man, R, P, V);
  lmHeat(el, man, R, P, V);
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
function lmHQ(V) { return [['lay', V.A, 'depth step'], ['lay', V.B, 'depth step'], ['tok', V.A, 'token step'], ['tok', V.B, 'token step'], ['cross', null, 'between the two']]; }
function lmHeatVal(R, P, V, q, m, l, t) {   // value at cell (l, t): the step into it, or the angle between the two models there
  const G = R.J.grids[V.geom][lmVer(V)];
  if (q === 'lay') return l > 0 ? G.layer_step[m][l - 1][t] : null;
  if (q === 'tok') return t > 0 ? G.token_step[m][l][t - 1] : null;
  return P.geoms[V.geom][lmVer(V)].cross[V.A < V.B ? l : l][t];
}
function lmHeatPts(R, V, q, m, l, t) {   // viewer points of a cell (only positions drawn in the map)
  const at = (a, l_, t_) => (R.vOf[t_] >= 0 ? [R.idx(a, l_, R.vOf[t_])] : []);
  if (q === 'lay') return [...(l > 0 ? at(m, l - 1, t) : []), ...at(m, l, t)];
  if (q === 'tok') return [...(t > 0 ? at(m, l, t - 1) : []), ...at(m, l, t)];
  return [...at(V.A, l, t), ...at(V.B, l, t)];
}
function lmHeat(el, man, R, P, V) {
  const box = el.querySelector('.lmheat'), t = TH(), {S, T} = R, sq = seq(), rev = sq.map(([u, c]) => [1 - u, c]).reverse(), HQ = lmHQ(V);
  const vals = [];
  for (const [q, m] of HQ) for (let l = 0; l < S; l++) for (let tt = 0; tt < T; tt++) { const v = lmHeatVal(R, P, V, q, m, l, tt); if (v != null && isFinite(v)) vals.push(v); }
  vals.sort((a, b) => a - b);
  const hmax = Math.min(LM_ANG, Math.max(0.1, Math.ceil((vals[Math.floor(0.99 * (vals.length - 1))] || LM_ANG) * 20) / 20));
  const perm = P.geoms[V.geom].raw.cross_perm, ref = !V.cor && perm ? lmMed(perm.flat()) : null;
  box.innerHTML = `<div class="hhead"><span>Angle between neighbouring readings, radians${V.cor ? ', chance level subtracted' : ''} (darker is closer): 0 ` +
    `<i class="grad" style="background:linear-gradient(90deg, ${rev.map(([u, c]) => `${c} ${100 * u}%`).join(', ')})"></i> ${hmax < LM_ANG - 0.01 ? '≥ ' + hmax.toFixed(2) : '1.57'}` +
    (ref != null ? ` · <span class="ref">the angle the chance level alone gives between the two models (median): ${ref.toFixed(2)}</span>` : '') +
    `</span><span class="muted">In each grid layer 0 is at the bottom, position 1 at the left. Hatched: off target. Outline: the chosen layer or position; red: the cell under the pointer.</span></div>` +
    '<div class="hrow">' + HQ.map(([q, m, lab], i) =>
      `<div class="hcell" data-i="${i}"><div class="ht">${m == null ? `<span style="color:${lmCol(man, t, V.A)}">${lmEsc(lmName(man, V.A))}</span> and <span style="color:${lmCol(man, t, V.B)}">${lmEsc(lmName(man, V.B))}</span>` :
        `<span style="color:${lmCol(man, t, m)}">${lmEsc(lmName(man, m))}</span>`} ${lab}</div>` +
      `<div class="hc"><canvas class="cv"></canvas><canvas class="mk"></canvas></div><div class="hx"><span>1</span><span>position</span><span>${T}</span></div></div>`).join('') + '</div>';
  const dpr = window.devicePixelRatio || 1;
  box.querySelectorAll('.hcell').forEach(cell => {
    const [q, m] = HQ[Number(cell.dataset.i)], hc = cell.querySelector('.hc'), cv = cell.querySelector('.cv'), mk = cell.querySelector('.mk');
    const W = Math.max(60, hc.clientWidth), H = Math.max(68, Math.min(136, S * 6));
    for (const c of [cv, mk]) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); c.style.width = W + 'px'; c.style.height = H + 'px'; }
    hc.style.height = H + 'px';
    const x = cv.getContext('2d'); x.scale(dpr, dpr);
    const cw = W / T, ch = H / S, offAt = (a, l, tt) => R.J.off_target[a][l][tt];
    for (let l = 0; l < S; l++) for (let tt = 0; tt < T; tt++) {
      const v = lmHeatVal(R, P, V, q, m, l, tt), x0 = tt * cw, y0 = (S - 1 - l) * ch;
      const off = m == null ? (offAt(V.A, l, tt) || offAt(V.B, l, tt)) : offAt(m, l, tt);
      x.fillStyle = v == null ? t.surface : lmRamp(sq, 1 - Math.min(v, hmax) / hmax);
      x.fillRect(x0, y0, Math.ceil(cw), Math.ceil(ch));
      if (off) { x.strokeStyle = lmMix(t.ink2, t.ink2, 0, 0.45); x.lineWidth = 1; x.beginPath(); x.moveTo(x0, y0 + ch); x.lineTo(x0 + cw, y0); x.stroke(); }
    }
    const pick = ev => { const r = mk.getBoundingClientRect(), tt = Math.floor((ev.clientX - r.left) / cw), l = S - 1 - Math.floor((ev.clientY - r.top) / ch);
      return tt < 0 || tt >= T || l < 0 || l >= S ? null : [l, tt]; };
    const hover = ev => { const c = pick(ev); if (!c) return; const [l, tt] = c, v = lmHeatVal(R, P, V, q, m, l, tt);
      V.hov = {pts: lmHeatPts(R, V, q, m, l, tt), cell: [l, tt]};
      let txt = q === 'cross' ? `${lmEsc(lmName(man, V.A))} against ${lmEsc(lmName(man, V.B))} at layer ${l}, position ${tt + 1}`
        : `${lmEsc(lmName(man, m))} ${q === 'lay' ? `depth step, layer ${l - 1} to ${l}, at position ${tt + 1}` : `token step, position ${tt} to ${tt + 1}, at layer ${l}`}`;
      txt += `: ${v == null ? 'n/a' : v.toFixed(3) + ' rad'}`;
      if (q === 'cross' && !V.cor && perm && perm[l][tt] != null) txt += `; chance level alone gives ${perm[l][tt].toFixed(2)} rad`;
      if (R.J.pieces) txt += ` · token “${lmPiece(R.J.pieces[tt])}”`;
      if (R.vOf[tt] < 0) txt += ' · not drawn in the map';
      el.querySelector('.lmread').innerHTML = txt;
      const L_ = lmHave(`${V.roster}.${V.geom}.lay.json`); if (L_) lmOverlays(el, man, R, L_, V); lmHeatMarks(el, R, V); };
    mk.onmousemove = hover; mk.onclick = hover;
    mk.onmouseleave = () => { V.hov = null; const L_ = lmHave(`${V.roster}.${V.geom}.lay.json`); if (L_) lmOverlays(el, man, R, L_, V); lmHeatMarks(el, R, V); };
  });
}
function lmHeatMarks(el, R, V) {   // the chosen path and the hovered cell on every grid
  if (!R) return;
  const t = TH(), {S, T} = R, dpr = window.devicePixelRatio || 1;
  let hc = V.hov && V.hov.cell;
  if (V.hov && !hc && V.hov.pts.length === 1) { const p = V.hov.pts[0]; hc = [R.li[p], R.pos[R.vi[p]]]; }
  el.querySelectorAll('.lmheat .hcell').forEach(cell => {
    const mk = cell.querySelector('.mk'), x = mk.getContext('2d');
    const W = mk.width / dpr, H = mk.height / dpr, cw = W / T, ch = H / S;
    x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, H);
    x.strokeStyle = t.ink; x.lineWidth = 1.5;
    if (V.mode === 'row') { x.strokeRect(0.75, (S - 1 - V.l) * ch + 0.75, W - 1.5, ch - 1.5);
      const u = V.play ? V.u : V.v, tt = R.pos[Math.floor(u)] + (u % 1) * (R.pos[Math.min(R.Tv - 1, Math.floor(u) + 1)] - R.pos[Math.floor(u)]);
      x.fillStyle = t.ink; x.fillRect(tt * cw + cw / 2 - 1.5, (S - 1 - V.l) * ch - 2, 3, ch + 4); }
    if (V.mode === 'col' || V.peek != null) { const tt = R.pos[V.mode === 'col' ? V.v : V.peek]; x.strokeRect(tt * cw + 0.75, 0.75, cw - 1.5, H - 1.5);
      if (V.play) { x.fillStyle = t.ink; x.fillRect(tt * cw - 2, (S - 1 - V.u) * ch + ch / 2 - 1.5, cw + 4, 3); } }
    if (hc) { x.strokeStyle = t.S[7]; x.lineWidth = 2; x.strokeRect(hc[1] * cw + 1, (S - 1 - hc[0]) * ch + 1, Math.max(3, cw - 2), Math.max(3, ch - 2)); }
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
