"""Stage 3 page: two language models read over depth and token position (SPEC_LM.md), with the sheet map viewer.

Called from build_site.main() as `lm_page.page(B)`, where B is the build_site module (its Page, put, NUM, table).
The roster files results/lm/<roster>.json and their angle matrices <roster>.<geometry>.u8 are copied to
docs/data/lm/ and fetched by site/static/lm.js one roster at a time; the page itself inlines only a small manifest
and the summaries its prose and small figures need.  Every number in the prose goes through B.put().
"""
import json
import shutil
import numpy as np

ROSTERS = ['tok-prose-a', 'tok-prose-b', 'tok-code-a', 'tok-code-b', 'doc-prose', 'doc-code']
FULL_T = 64
NETS = {'pythia-1b': 'Pythia-1B', 'olmo-1b': 'OLMo-1B'}
GEOM_NAME = {'ea15': 'walk, 15 neighbours', 'ea50': 'walk, 50 neighbours', 'ea150': 'walk, 150 neighbours',
             'cka': 'unit-length CKA', 'cka_raw': 'raw-activation CKA'}
STRATA = ['same site, other position', 'same position, other site', 'other model']
STRATUM_PLAIN = {'same site, other position': 'same layer, other position', 'same position, other site': 'same position, other layer',
                 'other model': 'one point from each model'}
VIEW_GEOMS = ['ea50', 'cka', 'cka_raw']   # the geometries with layouts and stored angle matrices
SPEC_LM = 'https://github.com/CharlesR-W/LayerSpace/blob/main/SPEC_LM.md'


def label(key):
    kind, typ, *doc = key.split('-')
    if kind == 'tok':
        return f"{typ}, document {'1' if doc[0] == 'a' else '2'}"
    return f'{typ} documents'


def load_all(res):
    out = {}
    for k in ROSTERS:
        f = res / 'lm' / f'{k}.json'
        if f.exists():
            out[k] = json.loads(f.read_text())
    return out


def copy_data(res, docs):
    """Publish the roster files for the viewer (the .u8 matrices are git-ignored in results/, the docs copy is the published one)."""
    dst = docs / 'data' / 'lm'
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted((res / 'lm').iterdir()):
        if f.suffix in ('.json', '.u8'):
            shutil.copy(f, dst / f.name)


def med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else None


def near_dist(J, geom):
    """Depth correspondence: for each site of one model, the share of positions whose nearest point of the other model
    (at the same position) sits at each site.  Off-target points are left out.  (2, S, S) per direction."""
    G, S, T, off = J['grids'][geom], J['S'], J['T'], np.array(J['off_target'])
    out = []
    for m in range(2):
        ns = np.array(G['near_site'][m])
        h = np.zeros((S, S))
        for l in range(S):
            ok = off[m][l] == 0
            for s in ns[l][ok]:
                h[l, s] += 1
            h[l] /= max(1, ok.sum())
        out.append(np.round(h, 3).tolist())
    return out


def page(B):
    """Build the Stage 3 page and publish its data; returns the Page."""
    put, N, esc = B.put, B.NUM, B.esc
    rs = load_all(B.RES)
    tok = [k for k in rs if rs[k]['kind'] == 'tok']
    doc = [k for k in rs if rs[k]['kind'] == 'doc']
    Ts = sorted({J['T'] for J in rs.values()})
    T = Ts[-1] if Ts else FULL_T
    full = len(rs) == len(ROSTERS) and Ts == [FULL_T]
    copy_data(B.RES, B.DOCS)
    B.LM_FULL = full   # read by the Experiments index card
    shutil.copy(B.STATIC / 'lm.js', B.DOCS / 'assets' / 'lm.js')

    # ------------------------------------------------------------------ numbers for the prose (primary walk, on-target points)
    S = 17
    put('lm.T', T, 'int')
    put('lm.S', S, 'int')
    put('lm.n', 2 * S * T, 'int')
    put('lm.nros', len(rs), 'int')
    put('lm.ntok', len(tok), 'int')
    put('lm.ndoc', len(doc), 'int')
    put('lm.N', 1024, 'int')
    have_tok = bool(tok)
    if have_tok:
        for m, nk in enumerate(('p', 'o')):
            s = [rs[k]['grids']['ea50']['summary'] for k in tok]
            put(f'lm.step.lay.{nk}', med([x['layer_step_median'][m] for x in s]), 'f2')
            put(f'lm.step.tok.{nk}', med([x['token_step_median'][m] for x in s]), 'f2')
            put(f'lm.ratio.{nk}', med([x['token_step_median'][m] / x['layer_step_median'][m] for x in s]), 'f1')
            put(f'lm.tau.{nk}', med([x['tau'][m] for x in s]), 'f2')
            put(f'lm.cos.{nk}', med([x['step_cos_median'][m] for x in s]), 'f2')
            put(f'lm.samepos.{nk}', med([x['same_pos_share'][m] for x in s]), 'pct')
            put(f'lm.offsite.{nk}', med([x['off_site'][m] for x in s]), 'f1')
            put(f'lm.chsite.{nk}', med([x['chance_site'][m] for x in s]), 'f1')
            L_ = np.median([x['layer_step_by_site'][m] for x in s], 0)   # step into layer l+1, median of the documents
            K_ = np.median([x['token_step_by_site'][m] for x in s], 0)   # token step at layer l
            small = [l for l in range(1, S) if K_[l] <= L_[l - 1]]       # layers where a token step is not the larger
            put(f'lm.early.{nk}', max(small) if small else 0, 'int')
            ahead = med([float(np.mean((np.array(rs[k]['grids']['ea50']['near_site'][m]) - np.arange(S)[:, None])[np.array(rs[k]['off_target'][m]) == 0]))
                         for k in tok])
            put(f'lm.ahead.{nk}', abs(ahead), 'f1')
            N[f'lm.ahead.{nk}.dir'] = 'earlier' if ahead < 0 else 'later'
        put('lm.cross', med([rs[k]['grids']['ea50']['summary']['cross_median'] for k in tok]), 'f2')
        put('lm.cross.ratio', med([rs[k]['grids']['ea50']['summary']['cross_ratio_median'] for k in tok]), 'f1')
        for g in ('cka_raw', 'cka', 'ea15', 'ea150'):
            for i, st in enumerate(STRATA):
                put(f'lm.sp.{g}.{i}', med([rs[k]['compare'][g]['spearman'][st] for k in tok]), 'f2')
            put(f'lm.nn.{g}', med([rs[k]['compare'][g]['nn_overlap_mean'] for k in tok]), 'pct')
        put('lm.site0', max(max(rs[k]['checks']['site0_max_angle']) for k in tok), 'f4')
        loc = [rs[k]['local'] for k in tok if 'local' in rs[k]]
        if loc:
            for q in ('top_fixed', 'rand_fixed', 'rand_rand', 'top_rand'):
                put(f'lm.loc.{q}', med([x['affinity'][q]['mean'] for x in loc]), 'f2')
            put('lm.loc.m', loc[0]['m'], 'int')
        put('lm.cov.lo', min(min(min(v['mass']) for v in rs[k]['coverage'].values()) for k in tok), 'pct')
        put('lm.cov.med', med([x for k in tok for v in rs[k]['coverage'].values() for x in v['mass']]), 'pct')
    if doc:
        for m, nk in enumerate(('p', 'o')):
            s = [rs[k]['grids']['ea50']['summary'] for k in doc]
            put(f'lm.d.step.lay.{nk}', med([x['layer_step_median'][m] for x in s]), 'f2')
            put(f'lm.d.step.tok.{nk}', med([x['token_step_median'][m] for x in s]), 'f2')
        put('lm.d.cross.ratio', med([rs[k]['grids']['ea50']['summary']['cross_ratio_median'] for k in doc]), 'f1')
        for g in ('cka_raw', 'cka'):
            for i, st in enumerate(STRATA):
                put(f'lm.d.sp.{g}.{i}', med([rs[k]['compare'][g]['spearman'][st] for k in doc]), 'f2')
    long = json.loads((B.RES / 'lm' / 'long_inputs.json').read_text()) if (B.RES / 'lm' / 'long_inputs.json').exists() else {}
    have_long = have_tok and all(k in long for k in tok)
    if have_long:
        o = [long[k]['olmo-1b']['mid'] for k in tok]
        put('lm.long.o.lo', min(o), 'pct')
        put('lm.long.o.hi', max(o), 'pct')
        put('lm.long.p.hi', max(long[k]['pythia-1b']['mid'] for k in tok), 'pct1')
        put('lm.long.even', long[tok[0]]['olmo-1b']['even'], 'pct1')
        if all(k in long for k in doc) and doc:
            put('lm.long.d.lo', min(long[k]['olmo-1b']['mid'] for k in doc), 'pct')
            put('lm.long.d.hi', max(long[k]['olmo-1b']['mid'] for k in doc), 'pct')
        by_type = {}
        for k in tok:
            by_type.setdefault(rs[k]['type'], set()).add(json.dumps(long[k]['olmo-1b']['piece']))
        N['lm.long.pieces'] = ' and '.join(f"{' or '.join(sorted(v))} in the {typ} documents" for typ, v in by_type.items())
        # the banding this makes under raw-activation CKA, on the first document: OLMo layers 2 to S-2 against each other and against Pythia
        k0 = tok[0]
        n0 = 2 * S * rs[k0]['T']
        th = np.zeros((n0, n0))
        th[np.triu_indices(n0, 1)] = np.frombuffer((B.RES / 'lm' / f'{k0}.cka_raw.u8').read_bytes(), np.uint8) / 255 * np.pi / 2
        th = (th + th.T).reshape(2, S, rs[k0]['T'], 2, S, rs[k0]['T'])
        tt = np.arange(rs[k0]['T'])
        inn = [th[1, a, tt, 1, b, tt] for a in range(2, S - 1) for b in range(2, S - 1) if a != b]
        out_ = [th[1, a, tt, 0, b, tt] for a in range(2, S - 1) for b in range(S)]
        put('lm.band.in', float(np.median(inn)), 'f2')
        put('lm.band.out', float(np.median(out_)), 'f2')
        N['lm.band.doc'] = label(k0)
    for nm in ('mds3', 'mds2', 'umap3'):
        put(f'lm.fid.{nm}', med([J['view']['ea50']['lay'][nm]['nn'] for J in rs.values()]), 'pct')
    for k in doc:
        put(f'lm.off.{k}', rs[k]['checks']['off_target_points'], 'int')

    # ------------------------------------------------------------------ data for the browser
    man = dict(base='../data/lm/', ver=B.BUILT, T=T, S=S, full=full, nets=[NETS[n] for n in NETS], geoms={g: GEOM_NAME[g] for g in VIEW_GEOMS},
               rosters={k: dict(lab=label(k), kind=J['kind'], type=J['type'], T=J['T'], n=2 * J['S'] * J['T'],
                                off=J['checks']['off_target_points'], geoms=[x['key'] for x in J['geoms']]) for k, J in rs.items()},
               all=ROSTERS)
    agree = {k: dict(lab=label(k), kind=J['kind'],
                     sp={g: [J['compare'][g]['spearman'][s] for s in STRATA] for g in J['compare']},
                     nn={g: J['compare'][g]['nn_overlap_mean'] for g in J['compare']}) for k, J in rs.items()}
    steps = {k: dict(lab=label(k), off=J['checks']['off_target_points'],
                     g={g: dict(lay=J['grids'][g]['summary']['layer_step_by_site'], tok=J['grids'][g]['summary']['token_step_by_site'],
                                cross=J['grids'][g]['summary']['cross_by_site'], ratio=J['grids'][g]['summary']['cross_ratio_by_site'])
                        for g in VIEW_GEOMS},
                     mean=J['mean_step']) for k, J in rs.items()}
    corr = {k: dict(lab=label(k), g={g: dict(h=near_dist(J, g), tau=J['grids'][g]['summary']['tau']) for g in VIEW_GEOMS}) for k, J in rs.items()}
    cov = {k: dict(lab=label(k), pieces=J['pieces'], cov={NETS[n]: v['mass'] for n, v in J['coverage'].items()},
                   rank={NETS[n]: v for n, v in J['doc_rank'].items()}) for k, J in rs.items() if J['kind'] == 'tok'}

    pg = B.Page('experiments/lm.html', 'LayerSpace: two language models over depth and position', 'experiments',
                'Pythia-1B and OLMo-1B read at every layer and every token position of a document, each reading a point in one space; '
                'the sheet map shows both axes at once, under the local walk and under CKA.')
    orig_render = pg.render
    pg.render = lambda: orig_render().replace('assets/figs.js" defer></script>',
                                              f'assets/figs.js" defer></script>\n<script src="{pg.pre}assets/lm.js" defer></script>', 1)

    def pending(text_full, text_pilot):
        """A headline that needs the full run: the full sentence when the data are complete, else a marked placeholder."""
        return text_full if full else f'<span class="pending-claim">{text_pilot}</span>'

    # ------------------------------------------------------------------ head
    pg.add(f'''<div class="kicker"><a href="index.html">Experiments</a> · Stage 3 · two language models · exploratory</div>
<h1>Does a language model change more from layer to layer, or from token to token?</h1>
<p class="lede">We read Pythia-1B and OLMo-1B at each of their {N['lm.S']} layers and at each of the first {N['lm.T']} token positions of a
document. Each reading becomes one point, so each model sweeps a sheet: depth runs one way, the document the other. We draw the two sheets in
one space and compare how far apart readings lie under the local walk and under CKA, which is global.</p>''')
    if not full:
        pg.add(f'''<div class="box warn"><div class="label">Pilot data</div>The full run ({len(ROSTERS)} documents and document sets at {FULL_T}
positions) has not landed. This page shows the pilot: {N['lm.nros']} rosters at {N['lm.T']} positions. Sentences in
<span class="pending-claim">marked boxes</span> are placeholders for the full run. Their numbers come from the pilot, and they may change.</div>''')

    # ------------------------------------------------------------------ setup diagram (HTML, so it reflows on phones)
    ex = rs.get('tok-prose-a') or (rs[tok[0]] if tok else None)
    pieces = (ex['pieces'] if ex else ['The', ' cat', ' sat', ' on'])[:6]
    cands = (ex['probe_sample'][:4] if ex and 'probe_sample' in ex else ['the', ' a', ' of', ' and'])
    vis = lambda s: esc(s).replace(' ', '<i class="sp">·</i>').replace('\n', '↵')
    tc = min(3, len(pieces) - 1)
    chips = ''.join(f'<span class="tk{" on" if i == tc else ""}">{vis(p)}</span>' for i, p in enumerate(pieces)) + '<span class="tk more">…</span>'
    prefix = ''.join(f'<span class="tk">{vis(p)}</span>' for p in pieces[:tc])

    def grid(col):
        cells, R, C = [], 17, 16
        for l in range(R):
            for t in range(C):
                on = (l == 8 and t == tc)
                cells.append(f'<rect x="{t * 9}" y="{(R - 1 - l) * 7}" width="8" height="6" rx="1" style="fill:{"var(--ink)" if on else col};'
                             f'opacity:{1 if on else 0.18 + 0.6 * l / 16:.2f}"/>')
        return f'<svg viewBox="0 0 144 119" class="lmgrid" aria-hidden="true">{"".join(cells)}</svg>'

    pg.add(f'''<div class="lmsetup" role="img" aria-label="Setup: one document enters both models; each model gives a grid of layers by positions; one cell of the grid is one point, made from 1,024 probe inputs">
<div class="st doc"><div class="sh">1 · One document</div><div class="tks">{chips}</div>
<div class="sn">The same {N['lm.T']} tokens enter both models (they share a tokenizer).</div></div>
<div class="arrow">→</div>
<div class="st grids"><div class="sh">2 · Each model gives a grid of readings</div>
<div class="gpair"><figure><div class="gl" style="color:var(--s1)">Pythia-1B</div>{grid('var(--s1)')}</figure>
<figure><div class="gl" style="color:var(--s2)">OLMo-1B</div>{grid('var(--s2)')}</figure></div>
<div class="sn">Up: {N['lm.S']} layers, from the embedding to the last block. Across: position in the document. One cell (dark) is one point.</div></div>
<div class="arrow">→</div>
<div class="st cell"><div class="sh">3 · What one cell is</div>
<div class="probe"><div class="pl">Candidate tokens: the true prefix, then each of {N['lm.N']} tokens in turn</div>
{''.join(f'<div class="row">{prefix}<span class="tk on">{vis(c)}</span></div>' for c in cands)}<div class="row more">… {N['lm.N']} inputs</div></div>
<div class="sn">The model's {N['lm.N']} activations at that layer and position make one point (Method: a walk on their similarity graph).
The second probe instead reads {N['lm.N']} different documents at the same position. Figures label a position by the document's own token there,
the one the candidates replace.</div></div></div>''')

    pg.add(r'''<div class="eq">$$z_{m,l,t} = \sqrt{P_{m,l,t} / N}\,, \qquad \theta = \arccos\,\langle z_{m,l,t},\, z_{m',l',t'}\rangle$$
<div class="where">A point is one reading: model \(m\), layer \(l\) (0 is the embedding), position \(t\). \(P_{m,l,t}\) is the walk on the
\(N = 1024\) probe inputs' activations there (<a href="../method.html">Method</a>), and \(\theta\), in radians, is the distance between two
readings. The walk links each probe input to about 50 of its most similar inputs at that reading and steps at random along those links;
two readings are close when their walks are alike. Only the arrangement of the probe inputs is seen: a shift shared by all of them is
invisible.</div></div>''')

    # ------------------------------------------------------------------ the sheet map
    pg.add('<h2 id="map">The two sheets</h2><p class="measure">Each model is a sheet of points with lines along depth and along the document. '
           'Pick one layer to follow it through the document, or one position to follow it through depth; switch the distance between the walk '
           'and CKA (with or without the activations\' lengths), or put the walk beside either.</p>')
    pg.figure('lm-map', 'Each reading of each model, in one space', (
        'A point is one reading (model, layer, position); Pythia-1B is blue circles, OLMo-1B orange diamonds, paler towards the embedding. Thin '
        'lines join a model\'s readings along depth (one per position) and along the document (one per layer). The picture is a layout of the '
        'true angles; its fidelity is printed under it (distance ranks: Spearman between picture distance and angle; neighbours kept: share of '
        'each point\'s 10 nearest points kept; effective dimensions: the participation ratio of the readings\' table of affinities, a count of the '
        'directions they spread over). Hollow points are off target: more than 5% of their probe inputs are exact duplicates, so they are left '
        'out of every number. The small grids below the map give the angle in radians between neighbouring readings, each geometry on its own '
        'colour scale; point at a cell to ring its readings in the map. Click a point to draw its 10 nearest points by true angle.'), man, numbered=True)
    pg.parts[-1] = pg.parts[-1].replace('<figure class="fig"', '<figure class="fig wide lmfig"', 1)

    # ------------------------------------------------------------------ findings
    s_ok = have_tok
    doc_steps = (f" Document probe (median of the {N['lm.ndoc']} document sets): layer step {N['lm.d.step.lay.p']} and {N['lm.d.step.lay.o']} rad, token step {N['lm.d.step.tok.p']} and "
                 f"{N['lm.d.step.tok.o']} rad; there a token step also changes which text each of the {N['lm.N']} documents has been read to." if doc else '')
    doc_lg = (f" Under the document probe the neighbour graph matters more: unit-length CKA against the walk {N['lm.d.sp.cka.0']}, "
              f"{N['lm.d.sp.cka.1']} and {N['lm.d.sp.cka.2']}." if doc else '')
    doc_raw = (f" Document probe: raw-activation CKA against the walk {N['lm.d.sp.cka_raw.0']}, {N['lm.d.sp.cka_raw.1']} and "
               f"{N['lm.d.sp.cka_raw.2']}" + (f"; the longest input holds {N['lm.long.d.lo']} to {N['lm.long.d.hi']} there." if 'lm.long.d.lo' in N else '.')
               if doc else '')
    early = (f" The first layers are the exception: up to layer {N['lm.early.p']} in Pythia-1B and layer {N['lm.early.o']} in OLMo-1B, a layer "
             "step is the larger." if have_tok else '')
    ahead = (f" Pythia-1B's nearest OLMo-1B reading sits a mean {N['lm.ahead.p']} layers {N['lm.ahead.p.dir']} than its own layer; OLMo-1B's "
             f"nearest Pythia-1B reading {N['lm.ahead.o']} layers {N['lm.ahead.o.dir']}." if have_tok else '')
    raw_why = (f"<p>Raw-activation CKA agrees far less ({N['lm.sp.cka_raw.0']}, {N['lm.sp.cka_raw.1']}, {N['lm.sp.cka_raw.2']}). In OLMo-1B one "
               f"input dominates it: in layers 2 to {S - 2}, a single candidate token holds a median {N['lm.long.o.lo']} to {N['lm.long.o.hi']} of the "
               f"summed squared activation length, depending on the document (Pythia-1B: at most {N['lm.long.p.hi']}). Where that share is high, "
               f"raw-activation CKA compares little but that one input.</p>"
               if 'lm.long.o.lo' in N else
               f"<p>Keeping the activations' lengths changes much more: raw-activation CKA agrees with the walk {N['lm.sp.cka_raw.0']}, "
               f"{N['lm.sp.cka_raw.1']} and {N['lm.sp.cka_raw.2']}.</p>")
    pg.add('<h2 id="findings">What the readings say so far</h2>')
    if s_ok:
        pg.add(f'''<div class="findings">
<div class="finding"><div class="label">Depth against position</div><p>{pending(
f"One token step moves a reading about {N['lm.ratio.p']} times as far as one layer step in Pythia-1B and {N['lm.ratio.o']} times in OLMo-1B.{early}",
f"In the pilot, one token step moved a reading about {N['lm.ratio.p']} times as far as one layer step (Pythia-1B; OLMo-1B {N['lm.ratio.o']}). "
"Whether this holds over 64 positions is open.")}</p>
<p class="small">Median angles, walk: layer step {N['lm.step.lay.p']} and {N['lm.step.lay.o']} rad, token step {N['lm.step.tok.p']} and
{N['lm.step.tok.o']} rad (Pythia-1B, OLMo-1B), candidate-token probe, median of {N['lm.ntok']} documents. Median cosine between the two
steps' directions: {N['lm.cos.p']} and {N['lm.cos.o']} (0 is perpendicular).{doc_steps}</p></div>
<div class="finding"><div class="label">Between the models</div><p>{pending(
f"The two models' readings at the same layer and position lie {N['lm.cross.ratio']} adjacent-layer steps apart (median {N['lm.cross']} rad).",
f"In the pilot, the two models' readings at the same layer and position lay about {N['lm.cross.ratio']} adjacent-layer steps apart "
f"(median {N['lm.cross']} rad).")}</p>
<p class="small">Kendall tau between a layer and the layer of its nearest reading in the other model, same position: {N['lm.tau.p']}
(Pythia-1B to OLMo-1B) and {N['lm.tau.o']} (back); 1 means depth corresponds in order.{ahead} No untrained model was run, so we cannot say how
much of this agreement training produced.</p></div>
<div class="finding"><div class="label">Local against global</div><p>{pending(
f"Dropping the walk's neighbour graph changes the order of distances little: unit-length CKA ranks pairs of readings nearly as the walk does "
f"(Spearman {N['lm.sp.cka.0']} along the document, {N['lm.sp.cka.1']} through depth, {N['lm.sp.cka.2']} across the models). It changes more "
f"of the nearest readings: {N['lm.nn.cka']} of each reading's 10 nearest are shared with the walk, against {N['lm.nn.ea15']} when the walk only "
f"changes scale to 15 neighbours.{doc_lg}",
f"In the pilot, unit-length CKA ranks pairs of readings nearly as the walk does (Spearman {N['lm.sp.cka.0']}, {N['lm.sp.cka.1']}, "
f"{N['lm.sp.cka.2']}); raw-activation CKA agrees less ({N['lm.sp.cka_raw.0']}, {N['lm.sp.cka_raw.1']}, {N['lm.sp.cka_raw.2']}).")}</p>
{raw_why if full else ''}
<p class="small">Unit-length CKA keeps the walk's table of cosines between probe inputs and drops only its neighbour graph, so it isolates
local against global. Raw-activation CKA shares {N['lm.nn.cka_raw']} of the 10 nearest readings with the walk. Candidate-token probe, median
of {N['lm.ntok']} documents.{doc_raw}</p></div>
</div>''')

    # ------------------------------------------------------------------ steps by layer
    pg.figure('lm-steps', 'How far one step moves a reading, layer by layer', (
        'For each layer, the median angle (radians) of one layer step (solid: to the next layer, same position) and one token step (dashed: to '
        'the next position, same layer), over positions; one line per model. Under CKA the same steps are drawn on the same axis. '
        'Off-target readings are left out.'), dict(steps=steps, nets=list(NETS.values())),
        ctls=[dict(name='roster', label='Document', kind='select', options=[(k, label(k)) for k in rs]),
              dict(name='geom', label='Distance', options=[('ea50', 'walk'), ('cka', 'unit-length CKA'), ('cka_raw', 'raw-activation CKA')])])

    # ------------------------------------------------------------------ local against global
    pg.add(f'''<h2 id="local-global">Local against global: the walk and CKA</h2>
<p class="measure">Both start from the same table of how alike the {N['lm.N']} probe inputs are at one reading. The walk keeps only each input's
nearest inputs and compares readings by where short steps lead (local). CKA compares the whole table at once, so the largest-scale arrangement
dominates it (global). Raw-activation CKA also keeps the activations' lengths, which unit-length CKA and the walk drop.</p>''')
    pg.figure('lm-lg', 'Where the walk and CKA agree on the distance between two readings', (
        'Left: each dot is one sampled pair of readings, at its angle under the walk (across) and under the chosen geometry (up), split by kind '
        'of pair; the number is their Spearman rank correlation. Right: for each geometry, Spearman with the walk for each kind of pair (one dot '
        'per document; hollow: document probe) and the share of each reading\'s 10 nearest readings the two have in common. Walks with 15 and '
        '150 neighbours are the reference for how much a mere change of scale moves the answer.'),
        dict(agree=agree, strata=[STRATUM_PLAIN[s] for s in STRATA], keys=STRATA, names=GEOM_NAME),
        ctls=[dict(name='roster', label='Document', kind='select', options=[(k, label(k)) for k in rs if rs[k]['scatter']['theta'][STRATA[2]]['ea50']]
                   or [(k, label(k)) for k in rs]),
              dict(name='geom', label='Up', options=[('cka', 'unit-length CKA'), ('cka_raw', 'raw-activation CKA'), ('ea15', 'walk, 15'), ('ea150', 'walk, 150')])])
    if have_long:
        pg.figure('lm-long', "In OLMo-1B one probe input carries most of the activation length", (
            f"For each layer, the share of the summed squared length of the {N['lm.N']} centred activations that the single longest one holds "
            f"(median over positions); an even spread would give {N['lm.long.even']}. Raw-activation CKA weights each input by this length; the "
            f"walk and unit-length CKA divide it out. Where one input holds most of it, raw-activation CKA sees that input alone, and such "
            f"readings look the same as each other and unrelated to the rest: in {N['lm.band.doc']}, the median raw-activation angle between two "
            f"OLMo-1B readings in layers 2 to {S - 2} at one position is {N['lm.band.in']} rad, and between one of them and a Pythia-1B reading "
            f"{N['lm.band.out']} rad. These are the flat bands in the raw-activation panels above. The candidate most often the longest "
            f"is {esc(N['lm.long.pieces'])}."),
            dict(long={k: long[k] for k in rs if k in long}, keys=list(NETS), nets=list(NETS.values())),
            ctls=[dict(name='roster', label='Document', kind='select', options=[(k, label(k)) for k in rs if k in long])])

    # ------------------------------------------------------------------ depth correspondence
    pg.figure('lm-corr', 'Which layer of the other model is nearest', (
        'For each layer of one model (up), the share of positions at which each layer of the other model (across) holds the nearest reading at '
        'the same position. A diagonal band means depth corresponds in order; tau is Kendall\'s rank correlation of that map with depth, '
        'averaged over positions.'), dict(corr=corr, nets=list(NETS.values())),
        ctls=[dict(name='roster', label='Document', kind='select', options=[(k, label(k)) for k in rs]),
              dict(name='geom', label='Distance', options=[('ea50', 'walk'), ('cka', 'unit-length CKA'), ('cka_raw', 'raw-activation CKA')])])

    # ------------------------------------------------------------------ what this does not show
    loc_li = (f'''
<li>The candidate tokens are one fixed pool per document. Re-reading each position with the {N['lm.loc.m']} candidates the models rank
highest there gives angles that correlate {N['lm.loc.top_fixed']} with the fixed pool's, against {N['lm.loc.rand_fixed']} for a random
subset of the same size, so the answer depends somewhat on which candidates are used.</li>''' if 'lm.loc.m' in N else '')
    pg.add(f'''<h2>What this page does not show</h2><ul class="measure">
<li>It compares the arrangement of probe inputs, not the hidden state itself: a shift shared by all {N['lm.N']} inputs is invisible (the
last fold on this page charts how large that part is).</li>
<li>Two documents per type and one sample of documents per type: differences between prose and code are descriptive, with no test.</li>
<li>The pictures are layouts of the angles and lose most of the neighbourhoods: the 3-D stress layout keeps a median {N['lm.fid.mds3']} of
each reading's 10 nearest readings, UMAP {N['lm.fid.umap3']}. Every number on this page comes from the angles themselves, and clicking a point
lists its true nearest readings.</li>
<li>One trained checkpoint per model and no untrained model: the page cannot separate what training produced from what the architecture and
tokenizer give.</li>{loc_li}</ul>''')

    # ------------------------------------------------------------------ disclosures
    if have_tok:
        pg.add(f'''<details class="measure fine"><summary>The embedding layer reads every position alike (control): largest angle between its positions
{N['lm.site0']} rad</summary><p>Under the candidate-token probe, layer 0 (the embedding) sees only the candidate token, not the prefix, so its
readings at all positions must coincide. They do: the largest angle between them is {N['lm.site0']} rad for every document, and these
readings are drawn as one point and counted once in every nearest-point search.</p></details>''')
        loc_txt = (f'''<p>Position-specific check: at each position, the {N['lm.loc.m']} pool candidates the models rank highest there, against random
{N['lm.loc.m']}-candidate subsets. Spearman of the angles between readings at one position: top subset against the fixed probe
{N['lm.loc.top_fixed']}, random subset against the fixed probe {N['lm.loc.rand_fixed']}, two random subsets {N['lm.loc.rand_rand']}, top
against random {N['lm.loc.top_rand']}.</p>''' if 'lm.loc.m' in N else '')
        pg.add(f'''<details class="measure fine"><summary>The candidate pool covers a median {N['lm.cov.med']} of the models' next-token probability
(lowest {N['lm.cov.lo']})</summary><p>The {N['lm.N']} candidate tokens are fixed per document: its own tokens plus the tokens the models rank
highest at any position of the document (ranked by the better of the two models), each counted once. The chart gives, per position, the probability mass the pool holds under each model.</p>{loc_txt}
<div class="fig" data-fig="lm-cov"><div class="plot" role="img" aria-label="Probability mass of the candidate pool per position"></div></div></details>''')
        pg.data['lm-cov'] = dict(cov=cov)
    if doc:
        pg.add(f'''<details class="measure fine"><summary>The document probe is off target at early positions and at the embedding</summary><p>Many documents share
their first tokens, so at small positions the {N['lm.N']} inputs contain exact duplicates and the walk cannot be built to its set neighbourhood
size. The embedding layer sees only the token at the position, and common tokens repeat across documents, so it is off target at every position.
Readings with more than 5% duplicate inputs are drawn hollow and left out of every summary: {', '.join(f"{N[f'lm.off.{k}']} of {rs[k]['S'] * rs[k]['T'] * 2} in {label(k)}" for k in doc)}.</p></details>''')

    rows = []
    for k, J in rs.items():
        for g in VIEW_GEOMS:
            s = J['grids'][g]['summary']
            f = lambda v: '' if v is None else f'{v:.2f}'
            rows.append([label(k), GEOM_NAME[g], *[f(s['tau'][m]) for m in range(2)], *[f(s['same_site_share'][m]) for m in range(2)],
                         *[f(s['off_site'][m]) + ' / ' + f(s['chance_site'][m]) for m in range(2)]])
    pg.add('<details class="fine"><summary>Depth correspondence, every document set and distance</summary>'
           + B.table(['Documents', 'Distance', 'tau P→O', 'tau O→P', 'same layer P→O', 'same layer O→P',
                      'offset P→O (chance)', 'offset O→P (chance)'], rows, num_cols=(2, 3, 4, 5, 6, 7))
           + '<p class="measure">P is Pythia-1B, O is OLMo-1B. tau: Kendall rank correlation between a layer and the layer of its nearest reading in the other model at the same position, '
             'averaged over positions. Same layer: share of readings whose nearest reading in the other model is at the same layer. Layer offset: '
             'mean distance in layers to the 10 nearest readings of the other model, any position, against a uniform draw.</p></details>')
    pg.add('<details class="measure fine"><summary>The part centring removes: steps of the mean activation</summary><p>For each reading, the '
           'change in the mean activation over the probe inputs, divided by their spread, for one layer step and one token step. This is the '
           'motion the angles above cannot see. Solid lines: depth step; dashed: token step; blue Pythia-1B, orange OLMo-1B.</p><div class="fig" data-fig="lm-mean"><div class="plot" role="img" '
           'aria-label="Mean-activation steps by layer and position"></div></div></details>')
    pg.data['lm-mean'] = dict(steps={k: dict(lab=v['lab'], mean=v['mean']) for k, v in steps.items()}, nets=list(NETS.values()))
    pg.add(f'''<details class="measure fine"><summary>Method details and source</summary><p>Construction as in the image stages
(<a href="../method.html">Method</a>), with layers replaced by readings. Probe: {N['lm.N']} inputs per reading; walks at 15, 50 (primary) and 150
neighbours; unit-length and raw-activation CKA as global baselines. Full protocol, decisions and costs:
<a href="{SPEC_LM}">SPEC_LM.md</a>. The data files this page draws from are in <a href="../data/lm/">data/lm</a>.</p></details>''')
    return pg
