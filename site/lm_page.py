"""Stage 3b page: five language models (Mamba read twice) over depth and token position (SPEC_LM2.md), viewer first.

Called from build_site.main() as `lm_page.page(B)`, where B is the build_site module (its Page, put, NUM, table, esc).
Inputs: the outputs of analyse_lm.py, one set per roster, in results/lm/ (or $LAYERSPACE_LM_RES):
  <roster>.json, <roster>.<g>.lay.json, <roster>.<g>.<a>~<b>.u8, <roster>.<a>~<b>.json, and the run's setup.json (tokenizers,
  document acceptance).  Files without the six-sheet format (Stage 3's) are skipped.  Everything a roster needs is copied to
  docs/data/lm/ and fetched by site/static/lm.js one roster at a time; the page inlines a small manifest and the summaries its
  prose and small figures need.  Every number in the prose goes through B.put().
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np

ROSTERS = ['tok-prose-a', 'tok-prose-b', 'tok-code-a', 'tok-code-b', 'doc-prose', 'doc-code']
FULL_T = 64
NAMES = {'pythia-1b': 'Pythia-1B', 'olmo-1b': 'OLMo-1B', 'gemma-1b': 'Gemma-3-1B', 'qwen-1.7b': 'Qwen3-1.7B',
         'mamba-1.4b': 'Mamba-1.4B', 'mamba-1.4b-state': 'Mamba-1.4B with state'}
GEOMS = ['ea15', 'ea50', 'ea150', 'knn', 'cka', 'cka_raw']
GNAME = {'ea15': 'walk, 15 neighbours', 'ea50': 'walk, 50 neighbours', 'ea150': 'walk, 150 neighbours',
         'knn': 'shared nearest neighbours', 'cka': 'unit-length CKA', 'cka_raw': 'raw-activation CKA'}
VIEW = ['ea50', 'cka', 'cka_raw']
STRATA = ['same sheet and site, other position', 'same sheet and position, other site', 'other model']
STRATA_PLAIN = ['same model and layer, other position', 'same model and position, other layer', 'two different models']
VER = [('raw', 'as measured'), ('cor', 'chance subtracted')]
REPO = 'https://github.com/CharlesR-W/LayerSpace/blob/main/'
GROGER = 'https://arxiv.org/abs/2602.14486'


def label(key):
    kind, typ, *doc = key.split('-')
    if kind == 'tok':
        return f"{typ}, document {'1' if doc[0] == 'a' else '2'}"
    return f'{typ} documents'


def lm_res(B):
    return Path(os.environ.get('LAYERSPACE_LM_RES') or B.RES / 'lm')


def load_all(res):
    out = {}
    for k in ROSTERS:
        f = res / f'{k}.json'
        if f.exists():
            J = json.loads(f.read_text())
            if 'crit' in J and len(J.get('sheets', [])) > 2:
                out[k] = J
            else:
                print(f'lm_page: skipping {f} (not the six-sheet format of analyse_lm.py)')
    return out


def copy_data(res, docs, keys):
    dst = docs / 'data' / 'lm'
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for k in keys:
        for f in sorted(res.glob(f'{k}.*')):
            if f.suffix in ('.json', '.u8'):
                shutil.copy(f, dst / f.name)
                n += f.stat().st_size
    print(f'lm_page: copied {n / 1e6:.1f} MB of viewer data to {dst}')


def ok(x):
    return x is not None and isinstance(x, (int, float)) and np.isfinite(x)


def med(xs):
    xs = [float(x) for x in xs if ok(x)]
    return float(np.median(xs)) if xs else None


def dig(J, *path):
    for p in path:
        if J is None:
            return None
        J = J[p] if isinstance(J, list) or p in J else None
    return J


def spread(mat, pairs):
    v = [mat[a][b] for a, b in pairs if mat and ok(mat[a][b])]
    return (min(v), max(v)) if v else (None, None)


def page(B):
    """Build the Stage 3b page and publish its data; returns the Page."""
    put, N, esc = B.put, B.NUM, B.esc
    res = lm_res(B)
    rs = load_all(res)
    if not rs:
        raise SystemExit(f'lm_page: no six-sheet roster outputs in {res}')
    J0 = next(iter(rs.values()))
    sheets, S, Nn = J0['sheets'], J0['S'], J0['N']
    M = len(sheets)
    indep, state = J0['indep'], J0['state']
    tok = [k for k in rs if rs[k]['kind'] == 'tok']
    elig = [k for k in rs if rs[k]['checks']['eligible_points'] > 0]   # rosters whose checks have any eligible reading
    Ts = sorted({J['T'] for J in rs.values()})
    T = Ts[-1]
    full = len(rs) == len(ROSTERS) and Ts == [FULL_T]
    copy_data(res, B.DOCS, list(rs))
    B.LM_FULL = full
    shutil.copy(B.STATIC / 'lm.js', B.DOCS / 'assets' / 'lm.js')
    setup = {}
    for f in [res / 'setup.json', *sorted(res.glob('*/setup.json'))]:
        if f.exists():
            setup = json.loads(f.read_text())
            break
    run_id = J0['run'].split('-', 3)[-1] if J0['run'].startswith('lm-') else J0['run']
    for k in rs:
        run_id = rs[k]['run'][len(f'lm-{k}-'):] if rs[k]['run'].startswith(f'lm-{k}-') else run_id
    runf = B.ROOT / 'runs' / f'{run_id}.json'
    run = json.loads(runf.read_text()) if runf.exists() else {}
    names = {s: NAMES.get(s, s) for s in sheets}
    pairs_o = [(a, b) for a in indep for b in indep if a != b]
    pairs_u = [(a, b) for a in indep for b in indep if a < b]
    main = elig or list(rs)

    def pending(text_full, text_pilot):
        return text_full if full else f'<span class="pending-claim">{text_pilot}</span>'

    def mk(key, vals, kind='f2', fn=med):
        v = fn(vals)
        if v is None:
            N[key] = 'n/a'
            return None
        put(key, v, kind)
        return v

    # ------------------------------------------------------------------ numbers for the prose
    put('lm.T', T, 'int')
    put('lm.S', S, 'int')
    put('lm.N', Nn, 'int')
    put('lm.nros', len(rs), 'int')
    put('lm.Tv', len(J0['view_pos']), 'int')
    put('lm.nviewpts', M * S * len(J0['view_pos']), 'int')
    put('lm.npts', M * S * T, 'int')
    put('lm.nelig', len(main), 'int')
    for g in GEOMS:
        mk(f'lm.E.{g}', [rs[k]['removed'][g]['E_median'] for k in main])
        mk(f'lm.raw.{g}', [rs[k]['removed'][g]['raw_median'] for k in main])
        mk(f'lm.kept.{g}', [rs[k]['removed'][g]['knn_kept'] for k in main], 'pct')
        mk(f'lm.chg.{g}', [rs[k]['removed'][g]['near_site_changed_indep'] for k in main], 'pct')
        mk(f'lm.clip.{g}', [rs[k]['removed'][g]['clipped_share'] for k in main], 'pct1')
        for ver, _ in VER:
            I = lambda k: rs[k]['crit'][g][ver]['indep']
            mk(f'lm.k1.{g}.{ver}', [I(k)['k1'] for k in main], 'pct')
            mk(f'lm.k1q.{g}.{ver}', [dig(I(k), 'null', 'k1', 'q') for k in main], 'pct')
            mk(f'lm.k1s.{g}.{ver}', [dig(I(k), 'null', 'k1', 'obs') for k in main], 'pct')
            mk(f'lm.k2.{g}.{ver}', [I(k)['k2'] for k in main])
            mk(f'lm.k2q.{g}.{ver}', [dig(I(k), 'null', 'k2', 'q') for k in main])
            mk(f'lm.k3.{g}.{ver}', [I(k)['k3'] for k in main])
    mk('lm.k1c', [rs[k]['crit']['ea50']['raw']['indep']['k1c'] for k in main], 'pct1')
    nJ = sorted({dig(rs[k], 'nullcheck', 'ea50', 'J') for k in main} - {None})
    nK = sorted({dig(rs[k], 'nullcheck', 'ea50', 'mc', 'K') for k in main} - {None})
    N['lm.nullJ'] = ' or '.join(str(x) for x in nJ) or 'n/a'
    N['lm.nullK'] = ' or '.join(str(x) for x in nK) or 'n/a'
    WORD = {2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six'}
    N['lm.nindep'] = WORD.get(len(indep), str(len(indep)))

    # ranges over probes for the headline (chance level subtracted), and how the walk compares with unit-length CKA
    docs_ = [k for k in main if k not in tok]
    toks_ = [k for k in main if k in tok]
    lo = lambda xs: min([float(x) for x in xs if ok(x)], default=None)
    hi = lambda xs: max([float(x) for x in xs if ok(x)], default=None)
    cv = lambda g, kk, k, ver='cor': rs[k]['crit'][g][ver]['indep'][kk]
    for g in ('ea50', 'cka', 'knn', 'cka_raw'):
        for fn, tag in ((lo, 'lo'), (hi, 'hi')):
            mk(f'lm.k1t.{g}.{tag}', [cv(g, 'k1', k) for k in toks_], 'pct', fn)
            mk(f'lm.k2.{g}.{tag}', [cv(g, 'k2', k) for k in main], 'f2', fn)
            mk(f'lm.k3.{g}.{tag}', [cv(g, 'k3', k) for k in main], 'f2', fn)
    mk('lm.k1d.lo', [cv(g, 'k1', k) for k in docs_ for g in ('ea50', 'cka', 'knn')], 'pct', lo)
    mk('lm.k1d.rawlo', [cv('cka_raw', 'k1', k) for k in docs_], 'pct', lo)
    put('lm.ntok', len(toks_), 'int')
    put('lm.ndoc', len(docs_), 'int')
    put('lm.n1', sum(cv('ea50', 'k1', k) > cv('cka', 'k1', k) for k in toks_), 'int')
    put('lm.n2', sum(cv('ea50', 'k2', k) > cv('cka', 'k2', k) for k in main), 'int')
    put('lm.n3', sum(cv('ea50', 'k3', k) > cv('cka', 'k3', k) for k in main), 'int')
    mk('lm.knngap', [abs(cv('knn', kk, k) - cv('ea50', kk, k)) for k in main for kk in ('k1', 'k2')], 'f2', hi)
    mk('lm.cormove', [abs(cv(g, kk, k) - cv(g, kk, k, 'raw')) for k in main for kk in ('k1', 'k2') for g in ('ea50', 'cka')], 'f3', hi)
    mk('lm.cormove3', [abs(cv(g, 'k3', k) - cv(g, 'k3', k, 'raw')) for k in main for g in ('ea50', 'cka')], 'f2', hi)

    # where a CKA does as well as or better than the 50-neighbour walk (per roster, per check, after the correction)
    better = []
    for crit, kk in (('same position', 'k1'), ('depth order', 'k2'), ('repeatability', 'k3')):
        for g in ('cka', 'cka_raw', 'knn'):
            w = [k for k in main if ok(rs[k]['crit'][g]['cor']['indep'][kk]) and ok(rs[k]['crit']['ea50']['cor']['indep'][kk])
                 and rs[k]['crit'][g]['cor']['indep'][kk] >= rs[k]['crit']['ea50']['cor']['indep'][kk]]
            if w:
                better.append(f"{GNAME[g]} on {crit} ({', '.join(label(k) for k in w)})")
    N['lm.better'] = '; '.join(better) if better else 'nowhere'

    # Mamba with and without its state (walk, as measured and corrected)
    tw = [t for t in sheets[:indep[-1]] if t != 'mamba-1.4b']
    for ver, _ in VER:
        mk(f'lm.mself.{ver}', [rs[k]['mamba']['ea50'][ver]['self_median'] for k in main], 'f2')
        mk(f'lm.mdiff.{ver}', [rs[k]['mamba']['ea50'][ver]['toward'][t]['diff_median'] for k in main for t in tw], 'f3')
        mk(f'lm.mcloser.{ver}', [rs[k]['mamba']['ea50'][ver]['toward'][t]['closer_share'] for k in main for t in tw], 'pct')
        mk(f'lm.mk1s.{ver}', [rs[k]['mamba']['ea50'][ver]['toward'][t]['k1_stream'] for k in main for t in tw], 'pct')
        mk(f'lm.mk1t.{ver}', [rs[k]['mamba']['ea50'][ver]['toward'][t]['k1_state'] for k in main for t in tw], 'pct')
    mt = lambda k, t: rs[k]['mamba']['ea50']['raw']['toward'][t]['closer_share']
    put('lm.mcases', len(main) * len(tw), 'int')
    mk('lm.mdiff.lo', [rs[k]['mamba']['ea50']['raw']['toward'][t]['diff_median'] for k in main for t in tw], 'f3', lo)
    mk('lm.mdiff.hi', [rs[k]['mamba']['ea50']['raw']['toward'][t]['diff_median'] for k in main for t in tw], 'f3', hi)
    put('lm.mfew', sum(mt(k, t) < 0.5 for k in main for t in tw), 'int')
    N['lm.mper'] = ', '.join(f"{names[t]} {100 * min(mt(k, t) for k in main):.0f}% to {100 * max(mt(k, t) for k in main):.0f}%" for t in tw)
    for fn, tag in ((lo, 'lo'), (hi, 'hi')):
        mk(f'lm.mself.tok.{tag}', [rs[k]['mamba']['ea50']['raw']['self_median'] for k in toks_], 'f2', fn)
        mk(f'lm.mself.doc.{tag}', [rs[k]['mamba']['ea50']['raw']['self_median'] for k in docs_], 'f2', fn)
    se = [v for k in rs for v in (rs[k].get('state_energy') or {}).values()]
    mk('lm.senergy', [x for a in se for row in a for x in row], 'f3')

    # null check (Monte Carlo against the exact permutation mean)
    nc_rows, worst = [], None
    for k in rs:
        for g in GEOMS:
            mc = dig(rs[k], 'nullcheck', g, 'mc')
            if not mc:
                continue
            nc_rows.append((k, g, mc))
            if g == 'cka_raw' and (worst is None or mc['max_gap_se'] > worst[1]['max_gap_se']):
                worst = (k, mc)
    if worst:
        w = worst[1]['worst']
        put('lm.nc.gap', worst[1]['max_gap_se'], 'int')
        N['lm.nc.mc'] = f"{w['mc_mean']:.1e}"
        N['lm.nc.exact'] = f"{w['exact']:.1e}"
        N['lm.nc.sheet'] = names[sheets[w['i']['sheet']]]
        N['lm.nc.sites'] = f"{w['i']['site']} and {w['j']['site']}"
        N['lm.nc.roster'] = label(worst[0])
    mk('lm.nc.medgap', [mc['median_gap_se'] for _, g, mc in nc_rows if g != 'cka_raw'], 'f1')
    mk('lm.nc.tau', [mc['tau_minus_exact']['median'] for _, _, mc in nc_rows], 'f3')

    # tokenizers, coverage, documents
    if setup:
        put('lm.tk.ref', setup['reference_strings'], 'int')
        put('lm.tk.shared', setup['shared_candidates'], 'int')
        for s, v in setup['present'].items():
            put(f'lm.tk.{s}', v, 'int')
        for typ, d in setup.get('documents', {}).items():
            put(f'lm.acc.{typ}.scanned', d['scanned'], 'int')
            put(f'lm.acc.{typ}.accepted', d['accepted'], 'int')
            put(f'lm.acc.{typ}.shared', d['tokens_that_are_shared_candidates'], 'pct')
    nat = {s: med([x for k in tok for x in rs[k]['units'][s]['checks']['natural_tokenization_share']]) for s in J0['units']}
    for s, v in nat.items():
        if v is not None:
            put(f'lm.nat.{s}', v, 'pct')
    mk('lm.nat.min', [x for k in tok for s in J0['units'] for x in rs[k]['units'][s]['checks']['natural_tokenization_share']], 'pct', min)
    mk('lm.cov.med', [x for k in tok for v in rs[k]['coverage'].values() for x in v['mass']], 'pct')
    mk('lm.cov.lo', [x for k in tok for v in rs[k]['coverage'].values() for x in v['mass']], 'pct', min)
    for k in rs:
        put(f'lm.off.{k}', rs[k]['checks']['off_target_points'], 'int')
    fid = {}
    for k in rs:
        f = res / f'{k}.ea50.lay.json'
        if f.exists():
            for nm, d in json.loads(f.read_text())['raw']['lay'].items():
                fid.setdefault(nm, []).append(d['nn'])
    for nm in ('mds3', 'umap3'):
        mk(f'lm.fid.{nm}', fid.get(nm, []), 'pct')

    # ------------------------------------------------------------------ data for the browser
    Tv = {k: len(J['view_pos']) for k, J in rs.items()}
    SH = dict(sheets=sheets, names=names, state=state, indep=indep)
    man = dict(base='../data/lm/', ver=B.BUILT, S=S, N=Nn, **SH, models=J0['models'], geoms={g: GNAME[g] for g in VIEW},
               rosters={k: dict(lab=label(k), kind=J['kind'], type=J['type'], T=J['T'], Tv=Tv[k], pos=J['view_pos'],
                                off=J['checks']['off_target_points']) for k, J in rs.items()},
               all=ROSTERS, pair=[0, sheets.index('qwen-1.7b') if 'qwen-1.7b' in sheets else 1])
    loss = {k: {g: dict(E=J['removed'][g]['E_median'], raw=J['removed'][g]['raw_median'], kept=J['removed'][g]['knn_kept'],
                        changed=J['removed'][g]['near_site_changed_indep']) for g in GEOMS} for k, J in rs.items()}
    crit = {}
    for k, J in rs.items():
        crit[k] = {}
        for g in GEOMS:
            crit[k][g] = {}
            for ver, _ in VER:
                C = J['crit'][g][ver]
                I = C['indep']
                k1lo, k1hi = spread(C['k1'], pairs_o)
                k2lo, k2hi = spread(C['k2'], pairs_o)
                k3lo, k3hi = spread(C['k3'], pairs_u)
                # the first check is drawn on the footing of its shuffled reference: the same subsample of positions,
                # so the number of candidate positions (and chance) is the same for the dot and for the red tick
                k1, k1c = I['k1'], I['k1c']
                if ok(dig(I, 'null', 'k1', 'obs')):
                    k1, k1c = I['null']['k1']['obs'], I['null']['k1']['chance']
                    k1lo, k1hi = spread(dig(C, 'null', 'k1', 'obs'), pairs_o)
                crit[k][g][ver] = dict(k1=k1, k1lo=k1lo, k1hi=k1hi, k1c=k1c, k1q=dig(I, 'null', 'k1', 'q'), k1full=I['k1'],
                                       k2=I['k2'], k2lo=k2lo, k2hi=k2hi, k2q=dig(I, 'null', 'k2', 'q'),
                                       k3=I['k3'], k3lo=k3lo, k3hi=k3hi)
    mamba = {k: {g: J['mamba'][g] for g in GEOMS} for k, J in rs.items()}
    steps = {k: {g: {ver: dict(lay=J['summary'][g][ver]['layer_step_by_site'], tok=J['summary'][g][ver]['token_step_by_site'])
                     for ver, _ in VER} for g in GEOMS} for k, J in rs.items()}
    agree = {k: dict(lab=label(k), **{ver: dict(sp={g: [J['compare'][g][ver]['spearman'][s] for s in STRATA] for g in J['compare']},
                                                nn={g: J['compare'][g][ver]['nn_overlap'] for g in J['compare']}) for ver, _ in VER})
             for k, J in rs.items()}
    cov = {k: dict(lab=label(k), pieces=J['pieces'], cov={n: v['mass'] for n, v in J['coverage'].items()}) for k, J in rs.items()
           if J['kind'] == 'tok' and J.get('pieces')}
    ctl_ros = dict(name='roster', label='Text', kind='select', options=[(k, label(k)) for k in main] + [(k, label(k)) for k in rs if k not in main])
    ctl_ver = dict(name='ver', label='Similarity', options=[(v, lab) for v, lab in VER])
    ctl_geom = dict(name='geom', label='Distance', options=[('ea50', 'walk'), ('cka', 'unit-length CKA'), ('cka_raw', 'raw-activation CKA'),
                                                            ('knn', 'shared neighbours')])

    pg = B.Page('experiments/lm.html', 'LayerSpace: five language models over depth and position', 'lm',
                'Pythia-1B, OLMo-1B, Gemma-3-1B, Qwen3-1.7B and Mamba-1.4B read at every layer and every token position of a document; '
                'each reading is a point in one space, compared under a local walk and under CKA, with and without the chance level.')
    orig_render = pg.render
    pg.render = lambda: orig_render().replace('assets/figs.js" defer></script>',
                                              f'assets/figs.js" defer></script>\n<script src="{pg.pre}assets/lm.js" defer></script>', 1)

    def sw(a):
        """CSS colour of sheet a, as lm.js draws it."""
        base = [s for s in sheets if s not in {sheets[x[1]] for x in state}]
        st = {x[1]: x[0] for x in state}
        if a in st:
            return f'color-mix(in srgb, var(--s{base.index(sheets[st[a]]) + 1}) 58%, var(--ink))'
        return f'var(--s{base.index(sheets[a]) + 1})'

    # ------------------------------------------------------------------ head
    run_bits = [f'run <code>{esc(run_id)}</code>']
    if run.get('launched'):
        run_bits.append(f"launched {esc(run['launched'])} on {esc(run.get('gpu', 'GPU'))}")
    spend = run.get('spend') or run.get('cost_usd') or run.get('cost')
    run_bits.append(f'spend ${float(spend):.2f}' if spend is not None else '<span class="pending-claim">spend: to be filled from the run manifest</span>')
    status = run.get('status')
    run_bits.append(f'status: {esc(status)}' if status else '<span class="pending-claim">status: to be filled from the run manifest</span>')
    pg.add(f'''<div class="kicker">Viewer · language models · exploratory</div>
<h1>Five language models, every layer and every token, in one space</h1>
<p class="lede">We read {', '.join(names[s] for s in sheets[:indep[-1] + 1])} at each of {N['lm.S']} layers and the first {N['lm.T']}
token positions of the same text. Each reading is one point, so each model sweeps a sheet: depth runs one way, the text the other.
Mamba is read twice, from its residual stream alone and with its recurrent state added. Two readings are compared by how they arrange
the same {N['lm.N']} probe inputs: the walk asks which inputs are near neighbours (local structure), CKA compares the whole table of
similarities (global structure). The page asks which recovers what we know must match (the same position in the text, depth in order),
once the similarity that chance alone produces is subtracted.</p>
<p class="small measure">{' · '.join(run_bits)}</p>''')
    FOUND = len(pg.parts)   # the summary box is filled in once the numbers below exist
    pg.add('')
    if not full:
        pg.add(f'''<div class="box warn"><div class="label">Pilot data</div>The full run ({len(ROSTERS)} texts and text sets at {FULL_T}
positions) has not landed. This build shows the pilot: {N['lm.nros']} rosters at {N['lm.T']} positions. Sentences in
<span class="pending-claim">marked boxes</span> are placeholders for the full run; their numbers come from the pilot and may change.</div>''')

    # ------------------------------------------------------------------ the viewer, first
    pg.add('<h2 id="map">Every reading of every model, in one space</h2>')
    pg.figure('lm-map', 'The sheets, under the walk or CKA, with or without the chance level', (
        'A point is one reading: model, layer, position. Each model has one colour and one marker (circles: transformers; square: Mamba\'s '
        'stream; diamond, darker: Mamba with its state), paler towards the embedding; hollow points are off target (more than 5% of their '
        'probe inputs are exact duplicates) and are left out of every number. Thin lines join a model\'s readings along depth and along the '
        'text. The map draws every second position of a long text; the grids below it use all. The picture is a layout of the true angles, and its fidelity '
        'is printed under it. "Subtract the chance level" switches every angle, list, grid and layout to the corrected similarity; PCA is then '
        'unavailable, because the corrected table is no longer one of inner products. Click a point to colour the rest by their angle to it '
        'and list its nearest readings in each model drawn. Below: two models in detail, chosen with the two menus: for each layer, where '
        'the other model\'s nearest reading sits, and the angle of each step through depth and along the text.'), man)
    pg.parts[-1] = pg.parts[-1].replace('<figure class="fig"', '<figure class="fig wide lmfig"', 1)

    # ------------------------------------------------------------------ what one point is
    ex = rs.get('tok-prose-a') or (rs[tok[0]] if tok else None)
    pieces = (ex['pieces'] if ex else ['The', ' cat', ' sat', ' on'])[:6]
    cands = (ex['probe_sample'][:4] if ex and ex.get('probe_sample') else ['the', ' a', ' of', ' and'])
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

    gfigs = ''.join(f'<figure><div class="gl" style="color:{sw(a)}">{esc(names[s])}</div>{grid(sw(a))}</figure>' for a, s in enumerate(sheets))
    pg.add(f'''<h2 id="setup">What one point is</h2>
<div class="lmsetup" role="img" aria-label="Setup: one text enters five models; each gives a grid of layers by positions; one cell is one point, made from {N['lm.N']} probe inputs">
<div class="st doc"><div class="sh">1 · One text</div><div class="tks">{chips}</div>
<div class="sn">The same text enters every model, each through its own tokenizer; positions are counted in Pythia's tokens.</div></div>
<div class="arrow">→</div>
<div class="st grids"><div class="sh">2 · Each model gives a grid of readings</div>
<div class="gpair six">{gfigs}</div>
<div class="sn">Up: {N['lm.S']} layers, from the embedding to the last block. Across: position. One cell (dark) is one point.</div></div>
<div class="arrow">→</div>
<div class="st cell"><div class="sh">3 · What one cell is</div>
<div class="probe"><div class="pl">The true text up to the position, then each of {N['lm.N']} candidate tokens in turn</div>
{''.join(f'<div class="row">{prefix}<span class="tk on">{vis(c)}</span></div>' for c in cands)}<div class="row more">… {N['lm.N']} inputs</div></div>
<div class="sn">The model's {N['lm.N']} activations at that layer and position make one point. The document probe instead reads {N['lm.N']}
different documents at the same position.</div></div></div>''')
    pg.add(r'''<div class="eq">$$s = \langle z_{m,l,t},\, z_{m',l',t'}\rangle\,, \qquad \theta = \arccos s$$
<div class="where">A point is one reading: model \(m\), layer \(l\) (0 is the embedding), position \(t\). For the walk, \(z\) is the square
root of a random walk among the probe inputs, each input linked to about 50 of its most similar inputs (15 and 150 as checks); two readings
are close when their walks are alike, which is local structure (<a href="../method.html">Method</a>). For CKA, \(z\) is the normalised table
of all inner products between the probe inputs, which the large-scale arrangement dominates: global structure. Unit-length CKA first scales
each activation to length 1, as the walk does; raw-activation CKA keeps the lengths. "Shared neighbours" is the share of each input's 15
nearest inputs that two readings have in common. All are inner products of unit vectors, so each gives an angle \(\theta\) in radians.</div></div>''')

    # ------------------------------------------------------------------ the correction
    pg.add(f'''<h2 id="chance">Part of every similarity is chance, and the walk carries the most of it</h2>
<p class="measure">Two readings that share nothing still have a positive similarity: shuffle which probe input is which in one of them and
\\(s\\) does not fall to 0. We take this correction from Groger, Wen and Brbic (<a href="{GROGER}">2026</a>), who show that such scores are
positive even for unrelated representations and that a maximum over many layers inflates them further, and use the variant built on the
exact mean over all relabellings (their Appendix E.3) rather than a 95th percentile:</p>''')
    pg.add(r'''<div class="eq">$$E = \frac{s^{\mathrm{off}}\, s'^{\,\mathrm{off}}}{n(n-1)} + \frac{s^{\mathrm{diag}}\, s'^{\,\mathrm{diag}}}{n}\,, \qquad
\tilde s = \max\!\left(\frac{s - E}{1 - E},\; 0\right)$$
<div class="where">\(E\) is the mean of \(s\) when the \(n = 1024\) probe inputs of one reading are relabelled at random, in closed form:
\(s^{\mathrm{diag}}\) is the sum of the diagonal of a reading's table \(z\) (how much a walk stays put) and \(s^{\mathrm{off}}\) the sum of
the rest. \(\tilde s\) is the similarity above chance, scaled back to a maximum of 1; the corrected angle is \(\arccos \tilde s\). The nearest
reading is ranked before the clip at 0.</div></div>''')
    pg.add(f'''<p class="measure">Taking the median over the {N['lm.nelig']} probes, the chance level is {N['lm.E.ea50']} for the 50-neighbour walk, {N['lm.E.ea150']} at 150 neighbours,
against {N['lm.E.cka']} for unit-length CKA and {N['lm.E.cka_raw']} for raw-activation CKA. Subtracting it changes which layer of the other
model is nearest, at the same position, for {N['lm.chg.ea50']} of readings under the walk and {N['lm.chg.cka_raw']} under raw-activation CKA;
for shared neighbours, where the chance level is one constant, it changes none.</p>''')
    pg.figure('lm-loss', 'What the chance level takes from each measure', (
        'Left: median similarity between readings of two different models at the same layer and position (bar end), split into the chance '
        'level \\(E\\) (grey) and the part above it (blue). Right: for each measure, the share of each reading\'s 10 nearest readings that '
        'stay among the 10 nearest after the correction (dots), and the share of readings whose nearest layer in another model, same '
        'position, changes (open diamonds). Readings off target are left out; Mamba\'s state sheet is left out of the pairs.'),
        dict(loss=loss, order=GEOMS, gname=GNAME), ctls=[ctl_ros])

    # ------------------------------------------------------------------ the main figure
    knn_less = all(cv('knn', 'k3', k) < cv('ea50', 'k3', k) for k in main)
    raw_last = all(cv('cka_raw', kk, k) <= min(cv(g, kk, k) for g in ('ea50', 'cka', 'knn')) for k in main for kk in ('k1', 'k2', 'k3'))
    lead = ('The walk is ahead of unit-length CKA on the first two checks in every probe where they can differ, and level with it on the third.'
            if N['lm.n1'] == N['lm.ntok'] and N['lm.n2'] == N['lm.nelig'] else
            f"The walk is ahead of unit-length CKA on same position in {N['lm.n1']} of {N['lm.ntok']} texts and on depth order in "
            f"{N['lm.n2']} of {N['lm.nelig']} probes.")
    lead_box = ('Matched across models, the walk finds the same position in the text and the order of depth better than unit-length CKA '
                'in every probe where the two can differ, and is as repeatable.'
                if N['lm.n1'] == N['lm.ntok'] and N['lm.n2'] == N['lm.nelig'] else lead)
    pc = lambda g, kk, k: (f"{100 * cv(g, kk, k):.0f}%" if kk == 'k1' else f"{cv(g, kk, k):.2f}")
    rows = [[label(k)] + [pc(g, kk, k) for kk in ('k1', 'k2', 'k3') for g in ('ea50', 'cka', 'knn')] for k in main]
    detail = pending(B.table(['Text', 'same position: walk', 'CKA', 'shared', 'depth order: walk', 'CKA', 'shared',
                              'repeatable: walk', 'CKA', 'shared'], rows, num_cols=tuple(range(1, 10))) +
        f'''<p class="small measure">Chance level subtracted; "CKA" is unit-length CKA, "shared" is shared nearest neighbours. Same position is searched over
all {N['lm.T']} positions here; the figure below searches {N['lm.nullJ']} (the positions the relabelled runs cover), so its dots sit higher. On the
document sets every measure but raw-activation CKA finds the position almost always, so that check cannot separate them there. The
correction moves the first two scores of the walk and CKA by at most {N['lm.cormove']}, and their repeatability by up to {N['lm.cormove3']}.</p>''', '')
    head = pending(
        f"{lead} Simply counting shared neighbours scores within {N['lm.knngap']} of the walk on the first two"
        + (' but repeats less well' if knn_less else '') + ('; raw-activation CKA is last on all three.' if raw_last else '.'),
        f"Pilot: corrected, the walk retrieves the same position for {N['lm.k1.ea50.cor']} of readings, orders depth at tau "
        f"{N['lm.k2.ea50.cor']}, and repeats at {N['lm.k3.ea50.cor']}. As well or better than the walk: {N['lm.better']}.")
    pg.add(f'''<h2 id="checks">Three checks with known answers, for every measure</h2>
<p class="measure">No ground truth says which similarity is right, so we fixed three checks before the run whose answers we know, and
score every measure on them, as measured and with the chance level subtracted. Only the {N['lm.nindep']} independent models count (Mamba is counted once, by its residual stream; its
two readings are not independent of each other).</p>
<p class="measure claim">{head}</p>
{detail}''')
    pg.add(r'''<div class="eq">$$K_1 = \frac{1}{|Q|}\sum_{(m,l,t)\in Q} \mathbf 1\!\left[\,t^\star = t\,\right],\quad
(l^\star, t^\star) = \arg\max_{l',t'} \tilde s\big(z_{m,l,t},\, z_{m',l',t'}\big)$$
$$K_2 = \operatorname*{mean}_t\; \tau_b\big(l,\; l^\star_t(l)\big),\quad l^\star_t(l) = \arg\max_{l'} \tilde s\big(z_{m,l,t},\, z_{m',l',t}\big)
\qquad K_3 = \rho\big(\theta^{(1)},\, \theta^{(2)}\big)$$
<div class="where">\(K_1\), same position: both models have read the same text up to position \(t\), so the nearest reading anywhere in the
other model \(m'\) should be at position \(t\); chance is one over the number of positions. \(Q\) holds every reading above the embedding
that is on target. \(K_2\), depth in order: Kendall's \(\tau_b\) between a layer and the layer of its nearest reading in the other model at
the same position (1: depth corresponds in order; 0: no order). \(K_3\), repeatable: the probe inputs are split into two random halves, the
measure rebuilt on each half, and \(\rho\) is the Spearman correlation between the two halves' angles over pairs of readings; a measure that
changes with the probe sample is measuring the sample. Without the tilde, the same statistics as measured.</div></div>''')
    pg.figure('lm-crit', 'Which measure recovers what must match', (
        'One row per measure. Each dot is the mean over ordered pairs '
        f'of the {N["lm.nindep"]} independent models (unordered pairs for the third check). '
        'Red ticks: the 95th percentile of the same statistic when the probe inputs of one model are '
        f'relabelled at random ({N["lm.nullK"]} relabellings), which is what a measure scores on unrelated readings. The relabelled runs use '
        f'{N["lm.nullJ"]} positions spread evenly over the text, so the first check is drawn on those positions for the dots too: the '
        'nearest reading is searched among those positions only. Readings off target, and the embedding layer, are left out.'),
        dict(crit=crit, order=GEOMS, gname=GNAME), ctls=[ctl_ros])
    pg.parts[-1] = pg.parts[-1].replace('<figure class="fig"', '<figure class="fig wide"', 1)

    # ------------------------------------------------------------------ Mamba
    mhead = pending(
        f"Adding the state moves Mamba's readings (a median {N['lm.mself.tok.lo']} to {N['lm.mself.tok.hi']} rad on the texts, "
        f"{N['lm.mself.doc.lo']} to {N['lm.mself.doc.hi']} rad on the document sets), but mostly not towards the transformers: in "
        f"{N['lm.mfew']} of {N['lm.mcases']} pairings of a transformer and a probe, the nearest Mamba reading is closer with the state at "
        f"fewer than half of readings (share closer, lowest to highest probe: {N['lm.mper']}), and the median change in that angle, "
        f"which the right panel plots by layer, is {N['lm.mdiff.lo']} to {N['lm.mdiff.hi']} rad. The state is weighted up to the stream's "
        f"energy, far above its raw size, so this is the state at equal weight.",
        f"Pilot: adding Mamba's state moves its readings a median {N['lm.mself.raw']} rad; with it, a transformer's nearest Mamba reading "
        f"is closer at {N['lm.mcloser.raw']} of readings (median change {N['lm.mdiff.raw']} rad).")
    pg.add(f'''<h2 id="mamba">Mamba with and without its state</h2>
<p class="measure">Mamba carries the past in a recurrent state as well as in its residual stream. We read it from the stream alone, and from
the stream with the state appended (each part scaled to equal energy: before scaling the state's squared length is a median {N['lm.senergy']} times the
stream's). If the state holds what the transformers keep in their stream, adding it should bring Mamba's readings closer to theirs.</p>
<p class="measure claim">{mhead}</p>''')
    pg.figure('lm-mamba', 'What the state adds', (
        'Left: median angle between Mamba\'s two readings (stream alone, stream with state) at the same layer and position, per layer. Right: '
        'for each transformer reading, the angle to its nearest Mamba reading at the same position with the state, minus without it; median '
        'per layer of the transformer, one line per transformer. Below 0: the state brings Mamba closer.'),
        dict(mamba=mamba, mamba_sheet='mamba-1.4b', **SH), ctls=[ctl_ros, ctl_geom, ctl_ver])

    if full:
        pg.parts[FOUND] = f'''<div class="box result"><div class="label">What we found</div><ul>
<li><a href="#checks">Local structure recovers more.</a> {lead_box}</li>
<li><a href="#chance">The chance correction matters little here.</a> Chance is {N['lm.E.ea50']} of the walk's similarity and
{N['lm.E.cka']} of CKA's, but subtracting it moves those two scores by at most {N['lm.cormove']}.</li>
<li><a href="#mamba">Mamba's state does not bring it closer to the transformers.</a> With the state added, the nearest Mamba reading is
closer at fewer than half of readings in {N['lm.mfew']} of {N['lm.mcases']} pairings of a transformer and a probe.</li></ul></div>'''
    # ------------------------------------------------------------------ what this does not show
    pg.add(f'''<h2>What this page does not show</h2><ul class="measure">
<li>It compares how the probe inputs are arranged, not the activations themselves: a shift shared by all {N['lm.N']} inputs is invisible
(a fold below charts how large that part is).</li>
<li>Two texts per type and one sample of documents per type: differences between prose and code are descriptive, with no test.</li>
<li>One trained checkpoint per model and no untrained model: the page cannot separate what training produced from what the architecture and
tokenizer give.</li>
<li>The pictures are layouts and lose most neighbourhoods (the 3-D stress layout keeps a median {N['lm.fid.mds3']} of each reading's 10
nearest readings); every number comes from the angles themselves.</li></ul>''')

    # ------------------------------------------------------------------ folded details
    def rename(r):
        for k, v in names.items():
            r = r.replace(k, v)
        return r
    tvline = ('' if len(J0['view_pos']) == T else
              f"<li>The map draws every second position ({N['lm.Tv']} of {N['lm.T']}) to keep the files small; every number uses all positions.</li>")
    if setup:
        acc = ''.join(f"<li>{esc(typ)}: {N[f'lm.acc.{typ}.accepted']} accepted of {N[f'lm.acc.{typ}.scanned']} scanned; rejected: "
                      + ', '.join(f'{esc(rename(r))} {v:,}' for r, v in d['rejected'].items())
                      + f"; {N[f'lm.acc.{typ}.shared']} of their tokens are shared candidates.</li>"
                      for typ, d in setup.get('documents', {}).items())
        pg.add(f'''<details class="measure fine"><summary>Five tokenizers: the shared candidates, and which models share Pythia's vocabulary</summary>
<p>Positions are counted in Pythia's tokens; each model reads the same text through its own tokenizer. A candidate token is used only if its
string is a single token in all five tokenizers: {N['lm.tk.shared']} of Pythia's {N['lm.tk.ref']} strings
qualify (Gemma-3-1B holds {N['lm.tk.gemma-1b']} of them, Qwen3-1.7B {N['lm.tk.qwen-1.7b']}). OLMo-1B and Mamba-1.4B hold nearly every
Pythia string ({N['lm.tk.olmo-1b']} and {N['lm.tk.mamba-1.4b']} of {N['lm.tk.ref']}) but some token ids differ, so they do not share
Pythia's tokenizer as such and are re-tokenized like Gemma and Qwen. The models are {', '.join(f'{esc(names[s])} (<code>{esc(r)}</code>)' for s, r in J0['models'].items())}.</p>
<p>Document probe: documents were read in order until {N['lm.N']} were accepted per type; the reasons for rejection are as the run
recorded them.</p><ul>{acc}</ul></details>''')
    nat_txt = ', '.join(f"{esc(names[s])} {N[f'lm.nat.{s}']}" for s in nat if f'lm.nat.{s}' in N)
    mk('lm.nat.medmin', list(nat.values()), 'pct', min)
    pg.add(f'''<details class="measure fine"><summary>Forced against natural tokenization: in every model a median {N['lm.nat.medmin']} or more of inputs are split as the model would split them</summary>
<p>Each input is the text up to the position, tokenized by the model, followed by the candidate as one token. Its own tokenizer would
sometimes split the joined text differently. Median share of inputs whose token sequence is the model's own split of that text, over
positions and texts: {nat_txt}; lowest at any position {N['lm.nat.min']}.</p></details>''')
    if cov:
        pg.add(f'''<details class="fine"><summary>The candidates hold a median {N['lm.cov.med']} of each model's next-token probability (lowest {N['lm.cov.lo']})</summary>
<p class="measure">The {N['lm.N']} candidates are fixed per text: its own tokens, then the shared tokens the five models rank highest at any of its positions.
The chart gives, per position, the probability each model puts on the pool.</p>
<div class="fig" data-fig="lm-cov"><div class="plot" role="img" aria-label="Probability mass of the candidate pool per position"></div></div></details>''')
        pg.data['lm-cov'] = dict(cov=cov, **SH)
    offs = ', '.join(f"{N[f'lm.off.{k}']} of {M * rs[k]['S'] * rs[k]['T']} in {label(k)}" for k in rs)
    pg.add(f'''<details class="measure fine"><summary>Off-target readings are left out: {offs}</summary><p>A reading is off target when more than 5%
of its {N['lm.N']} probe inputs are exact duplicates, so its walk cannot be built at the set neighbourhood size. In the document probe many
documents share their first tokens, so early positions are off target; the embedding layer is left out of every check by construction.</p></details>''')

    # null check
    if nc_rows:
        rows = [[label(k), GNAME[g], f"{mc['median_gap_se']:.1f}", f"{mc['max_gap_se']:,.0f}", f"{100 * mc['share_gap_over_5se']:.1f}%",
                 f"{mc['tau_minus_exact']['median']:.4f}", f"{mc['tau_minus_exact']['q95']:.4f}"] for k, g, mc in nc_rows]
        worst_txt = (f"<p>One exception is large and instructive. Under raw-activation CKA, for {N['lm.nc.sheet']} layers {N['lm.nc.sites']} in "
                     f"{N['lm.nc.roster']}, the mean over 200 relabellings is {N['lm.nc.mc']} while the exact mean is {N['lm.nc.exact']}, "
                     f"{N['lm.nc.gap']} standard errors apart. There one probe input holds most of the activation length, so only the few "
                     f"relabellings that move that input matter, and 200 random ones rarely draw them. The exact mean does not depend on "
                     f"sampling, which is why the correction uses it.</p>" if worst else '')
        alloff = [label(k) for k in rs if rs[k]['checks']['eligible_points'] == 0]
        offnote = (f"<p>Every reading in {', '.join(alloff)} is off target, so the larger gaps there for the walk concern readings no check uses.</p>"
                   if alloff else '')
        pg.add(f'''<details class="fine"><summary>Checking the exact chance level against 200 random relabellings</summary><div class="measure">
<p>On a subsample of readings (every model and layer, 8 positions), the probe inputs of one reading were relabelled 200 times. The Monte
Carlo mean should match the exact \\(E\\) above: the median gap is {N['lm.nc.medgap']} standard errors outside raw-activation CKA. The 95th
percentile the paper uses sits a median {N['lm.nc.tau']} above \\(E\\), so the two variants differ little where the mean is well sampled.</p>
{worst_txt}{offnote}</div>{B.table(['Text', 'Measure', 'median gap (SE)', 'largest gap (SE)', 'gaps over 5 SE', '95th pct minus E, median', '95th pct minus E, 95th pct'],
                     rows, num_cols=(2, 3, 4, 5, 6))}</details>''')

    # earlier figures, now for six sheets
    pg.add('<details class="fine"><summary>Steps through depth and along the text, per model</summary>')
    pg.figure('lm-steps', 'How far one step moves a reading, layer by layer', (
        'For each layer, the median angle (radians) of one step to the next layer at the same position (left) and to the next position at '
        'the same layer (right), over positions; one line per model, Mamba with its state dashed. Off-target readings are left out.'),
        dict(steps=steps, **SH), ctls=[ctl_ros, ctl_geom, ctl_ver], numbered=False)
    pg.add('</details>')
    pg.add('<details class="fine"><summary>Where the other measures agree with the 50-neighbour walk</summary>')
    pg.figure('lm-lg', 'Agreement with the walk, by kind of pair', (
        'Left: Spearman correlation between each measure\'s angles and the walk\'s, for three kinds of pairs of readings; one dot per text. '
        'Right: share of each reading\'s 10 nearest readings in common with the walk. Walks with 15 and 150 neighbours show how much a change '
        'of scale alone moves the answer.'), dict(agree=agree, strata=STRATA_PLAIN, gname=GNAME), ctls=[ctl_ver], numbered=False)
    pg.add('</details>')
    pg.add('<details class="fine"><summary>The part the angles cannot see: steps of the mean activation</summary><p class="measure">For each reading, '
           'the change in the mean activation over the probe inputs, divided by their spread, for one step through depth (solid) and one '
           'along the text (dashed); median over positions, one colour per model.</p><div class="fig" data-fig="lm-mean"><div class="plot" '
           'role="img" aria-label="Mean-activation steps by layer"></div></div></details>')
    pg.data['lm-mean'] = dict(steps={k: dict(lab=label(k), mean=J['mean_step']) for k, J in rs.items()}, **SH)

    pg.add(f'''<details class="measure fine"><summary>Choices made in the analysis, and departures from the plan</summary><ul>
<li>Mamba counts once among the independent models, by its stream alone; its state reading is compared only with its stream.</li>
<li>The first check's chance level counts the positions that can be answers (on target, above the embedding), per query.</li>
<li>When every nearest layer is the same layer, Kendall's tau is set to 0 (no order) rather than left undefined; this happens often under
relabelling.</li>
<li>Corrected layouts use stress MDS and UMAP of the corrected angles; PCA is not offered for them.</li>
{tvline}</ul>
<p>Plan, criteria (fixed before the run) and revisions: <a href="{REPO}SPEC_LM2.md">SPEC_LM2.md</a>. Data files: <a href="../data/lm/">data/lm</a>.</p></details>''')
    return pg
