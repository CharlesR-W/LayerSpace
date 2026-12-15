"""Build the LayerSpace results site into docs/ (GitHub Pages serves main:/docs).

    uv run python site/build_site.py

Reads results/*.json, SPEC.md (spend line) and data/pre_manifest.json; writes docs/index.html, docs/method.html,
docs/experiments/{index,stage1,stage2,embedding}.html and docs/assets/{site.css,figs.js}. Every number quoted in prose is
formatted here from the result files (see NUM); site/numbers.json records them for site/verify_site.py.
Figures draw in the browser with Plotly from the numbers embedded in each page.
"""
from __future__ import annotations

import html
import json
import os
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from layerspace import measure  # noqa: E402  (definitions of pair types and Spearman strata; read only)

RES, DOCS, STATIC = ROOT / 'results', ROOT / 'docs', Path(__file__).resolve().parent / 'static'
if os.environ.get('LAYERSPACE_DOCS'):   # scratch builds (e.g. from pilot data) go elsewhere and leave docs/ and site/numbers.json alone
    DOCS = Path(os.environ['LAYERSPACE_DOCS'])
NUMBERS = DOCS.parent / 'numbers.json' if os.environ.get('LAYERSPACE_DOCS') else Path(__file__).parent / 'numbers.json'
REPO = 'https://github.com/CharlesR-W/LayerSpace'
SPEC_URL = REPO + '/blob/main/SPEC.md'
REVIEWS_URL = REPO + '/blob/main/reviews/README.md'
COHERENT = 'https://github.com/CharlesR-W/CoherentModes'
DEPTHEMB = 'https://charlesr-w.github.io/DepthEmbedding/'
PLOTLY = 'https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.0/plotly.min.js'
MATHJAX = 'https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js'
FONTS = ('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&'
         'family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap')

NUM: dict[str, str] = {}      # every number that appears in prose, by key


def load(name):
    return json.loads((RES / f'{name}.json').read_text())


def r(x, nd=3):
    """Round nested numbers for embedding; NaN/inf become null."""
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        return [r(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: r(v, nd) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else round(float(x), nd)
    if isinstance(x, np.integer):
        return int(x)
    return x


def put(key, value, kind='f2'):
    """Format a number for prose and record it."""
    if kind == 'pct':
        s = f'{100 * value:.0f}%'
    elif kind == 'pct1':
        s = f'{100 * value:.1f}%'
    elif kind == 'int':
        s = f'{int(round(value)):,}'
    elif kind.startswith('f'):
        s = f'{value:.{int(kind[1:])}f}'
    else:
        raise ValueError(kind)
    NUM[key] = s
    return s


def esc(s):
    return html.escape(str(s), quote=True)


# ====================================================================== page furniture

def controls_html(ctls):
    out = []
    for c in ctls:
        vals = [v for v, _ in c['options']]
        attrs = (f'class="ctl" data-ctl="{c["name"]}" data-values=\'{esc(json.dumps(vals))}\' '
                 f'data-default="{esc(c.get("default", vals[0]))}"')
        if c.get('kind', 'radio') == 'radio':
            body = '<span class="seg" role="group">' + ''.join(
                f'<button type="button" data-v="{esc(v)}">{esc(lab)}</button>' for v, lab in c['options']) + '</span>'
        else:
            body = '<select>' + ''.join(f'<option value="{esc(v)}">{esc(lab)}</option>' for v, lab in c['options']) + '</select>'
        out.append(f'<span {attrs}><label>{esc(c["label"])}</label>{body}</span>')
    return '<div class="controls">' + ''.join(out) + '</div>'


class Page:
    def __init__(self, path, title, active, description):
        self.path, self.title, self.active, self.description = path, title, active, description
        self.parts: list[str] = []
        self.data: dict[str, object] = {}
        self.nfig = 0

    @property
    def pre(self):
        return '../' * (len(Path(self.path).parts) - 1)

    def add(self, s):
        self.parts.append(s)

    def figure(self, fid, title, caption, data, subtitle='', ctls=None, hoverline=False, legendline=False, numbered=True):
        self.nfig += numbered
        self.data[fid] = data
        num = f'<span class="fnum">Figure {self.nfig}.</span>' if numbered else ''
        sub = f'<p class="fsub">{subtitle}</p>' if subtitle else ''
        ctl = controls_html(ctls) if ctls else ''
        hl = '<div class="fsub hoverline" aria-live="polite">Point at a cell to name the two layers.</div>' if hoverline else ''
        lg = '<div class="fsub legendline"></div>' if legendline else ''
        self.add(f'<figure class="fig" id="fig-{fid}" data-fig="{fid}"><div class="ftitle">{num}{title}</div>{sub}{ctl}{lg}'
                 f'<div class="plot" role="img" aria-label="{esc(re.sub("<[^>]+>", "", title))}"></div>{hl}'
                 f'<figcaption>{caption}</figcaption></figure>')

    def render(self):
        pre = self.pre
        nav = ''.join(f'<a href="{pre}{href}"{" class=active" if key == self.active else ""}>{lab}</a>'
                      for key, href, lab in (('overview', 'index.html', 'Overview'), ('method', 'method.html', 'Method'),
                                             ('map', 'experiments/embedding.html', 'Viewer (Image models)'),
                                             ('lm', 'experiments/lm.html', 'Viewer (LLMs)'),
                                             ('experiments', 'experiments/index.html', 'Experiments')))
        data = ''.join('<script type="application/json" id="data-' + k + '">'
                       + json.dumps(v, separators=(',', ':'), allow_nan=False).replace('</', '<\\/') + '</script>\n' for k, v in self.data.items())
        plot = f'<script src="{PLOTLY}" defer></script>\n<script src="{pre}assets/figs.js" defer></script>' if self.data else ''
        return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(self.title)}</title><meta name="description" content="{esc(self.description)}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{FONTS}"><link rel="stylesheet" href="{pre}assets/site.css">
<script>window.MathJax = {{tex: {{inlineMath: [['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']]}},
  options: {{skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']}}, chtml: {{scale: 0.97}}}};</script>
<script src="{MATHJAX}" async></script>
{plot}
</head><body>
<header class="topbar"><div class="in"><a class="brand" href="{pre}index.html">Layer<span>Space</span></a><nav>{nav}</nav>
<a class="ext" href="{REPO}">GitHub repository</a></div></header>
<main>
{chr(10).join(self.parts)}
</main>
<footer>LayerSpace, built {esc(BUILT)} from <code>results/*.json</code> by <code>site/build_site.py</code>. Figures draw in the browser (Plotly) from the
numbers embedded in each page; mathematics by MathJax. Code, specification and data: <a href="{REPO}">{REPO.replace('https://', '')}</a>.</footer>
{data}</body></html>
'''

    def write(self):
        out = DOCS / self.path
        out.parent.mkdir(parents=True, exist_ok=True)
        text = self.render()
        out.write_text(text, encoding='utf-8')
        print(f'wrote {out} ({len(text.encode()) / 1e6:.2f} MB, {len(self.data)} figures)')


def table(header, rows, num_cols=(), group_rows=()):
    th = ''.join(f'<th{" class=num" if i in num_cols else ""}>{h}</th>' for i, h in enumerate(header))
    body = []
    for k, row in enumerate(rows):
        if k in group_rows:
            body.append(f'<tr class="group"><td colspan="{len(header)}">{row[0]}</td></tr>')
            continue
        body.append('<tr>' + ''.join(f'<td{" class=num" if i in num_cols else ""}>{c}</td>' for i, c in enumerate(row)) + '</tr>')
    return f'<div class="tablewrap"><table class="doc"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def roster_strip(cells):
    out = []
    for k, v, s, chips in cells:
        ch = '<div class="chips">' + ''.join(f'<span class="chip">{esc(c)}</span>' for c in chips) + '</div>' if chips else ''
        out.append(f'<div class="cell"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div>{ch}</div>')
    return '<div class="roster" aria-label="roster">' + ''.join(out) + '</div>'


def spec_section(title):
    """Text of one '## ' section of SPEC.md."""
    text = (ROOT / 'SPEC.md').read_text()
    m = re.search(r'^## ' + re.escape(title) + r'.*?$(.*?)(?=^## |\Z)', text, flags=re.M | re.S)
    return m.group(1).strip()


def md_inline(s):
    s = esc(s)
    s = re.sub(r'`([^`]+)`', r'<code>\1</code>', s)
    s = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', s)
    return s.replace('P^2', 'P²').replace('P^t', 'Pᵗ')


def spec_bullets(title):
    """The '- **Name (date).** text' bullets of a SPEC.md section, as (name, html)."""
    body = spec_section(title)
    items = re.split(r'^- ', body, flags=re.M)[1:]
    out = []
    for it in items:
        it = ' '.join(x.strip() for x in it.strip().splitlines())
        m = re.match(r'\*\*(.+?)\*\*\s*(.*)', it)
        out.append((m.group(1), md_inline(m.group(2))) if m else ('', md_inline(it)))
    return out


def recipe_rows():
    body = spec_section('Networks and pair types')
    rows = []
    for line in body.splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if line.startswith('|') and len(cells) == 3 and not set(cells[0]) <= set('-') and cells[0] != 'Recipe':
            rows.append([md_inline(c) for c in cells])
    assert len(rows) == 9, rows   # spec table rows; some rows cover two recipes
    return rows


def decisions_rows():
    body = spec_section('Decisions made on the owner')
    rows = []
    for line in body.splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) == 2 and not set(cells[0]) <= set('-') and cells[0] != 'Decision':
            rows.append([md_inline(cells[0]), md_inline(cells[1])])
    return rows


# ====================================================================== Stage 1 data

S1 = load('c10-23')
NETS, SITES = S1['nets'], S1['sites']
S = len(SITES)
NN = len(NETS)
SITE_LAB = ['stem'] + [f'b{i}' for i in range(1, 10)] + ['pool', 'last']
KIND = {'rand': 'random labels', 'ae10': 'autoencoder', 'ae64': 'autoencoder', 'init': 'untrained'}
RECIPES = S1['recipes']
P1 = S1['primary']
V1 = S1['variants']
SUM1 = V1['primary']['summary']
TYPES = [t for t in measure.PAIR_TYPES if t in SUM1]
TH1 = np.array(P1['theta'])
AFF1 = np.array(P1['affinity'])
REF1 = np.array(V1['primary']['ref_perm'])
CLS1 = np.array(V1['primary']['ref_class'])
ADJ1 = np.array(P1['adjacent'])
HALVES = [load(f'c10-23-half{h}') for h in ('0a', '0b', '1a', '1b', '2a', '2b')]


def kind_of(net):
    return KIND.get(measure.recipe(net), 'classifier')


def depth_rates(pairs):
    """Exact and within-one depth identification by pair type, trunk and head queries, from the per-pair maps."""
    out = {}
    for t in TYPES:
        ps = [p for p in pairs if p['type'] == t]
        near = np.concatenate([np.array([p['near_ab'] for p in ps]), np.array([p['near_ba'] for p in ps])])
        ex, w1 = near == np.arange(S), np.abs(near - np.arange(S)) <= 1
        out[t] = dict(exact=(ex[:, :10].mean(), ex[:, 10:].mean()), w1=(w1[:, :10].mean(), w1[:, 10:].mean()),
                      all_exact=ex.mean(), all_w1=w1.mean(), n=len(ps))
    return out


def recipe_rates(rid, nets):
    hit, elig = np.array(rid['hit'], bool), np.array(rid['eligible'], bool)
    rec = np.repeat([measure.recipe(x) for x in nets], S)
    site = np.tile(np.arange(S), len(nets))
    recs = sorted(set(rec[elig]))
    return recs, {q: [float(hit[elig & (rec == q) & part].mean()) for q in recs] for q, part in
                  (('trunk', site < 10), ('head', site >= 10))}


def shuffled_by_recipe(rid, nets, draws=1000, seed=0):
    """The spec's shuffled-twin reference (winners fixed, uniform perfect matchings of twin-eligible networks),
    computed per query recipe and trunk/head from the stored winners; same generator and draw count as measure.py."""
    n = len(nets)
    net_of = np.repeat(np.arange(n), S)
    win_net = net_of[np.array(rid['winner_layer'])]
    tw = np.array([nets.index(measure.twin(x, nets)) if measure.twin(x, nets) else -1 for x in nets])
    elig = tw[net_of] >= 0
    en = np.flatnonzero(tw >= 0)
    rng = np.random.default_rng(seed)
    acc = np.zeros(len(net_of))
    for _ in range(draws):
        p = rng.permutation(en)
        m = np.full(n, -1)
        m[p[0::2]], m[p[1::2]] = p[1::2], p[0::2]
        acc += win_net == m[net_of]
    acc /= draws
    rec = np.repeat([measure.recipe(x) for x in nets], S)
    site = np.tile(np.arange(S), n)
    recs = sorted(set(rec[elig]))
    return {q: [float(acc[elig & (rec == x) & part].mean()) for x in recs] for q, part in (('trunk', site < 10), ('head', site >= 10))}


def stage1():
    pg = Page('experiments/stage1.html', 'LayerSpace: Stage 1, 23 ResNet-20s', 'experiments',
              'Stage 1 of LayerSpace: 23 ResNet-20s on a CIFAR-10 probe, every layer as one unit vector built from its walk.')
    iu = np.triu_indices(NN * S, 1)
    net_of, site_of = np.repeat(np.arange(NN), S), np.tile(np.arange(S), NN)
    A_, B_ = iu
    E = AFF1 - REF1
    same_net = net_of[A_] == net_of[B_]
    dsite = np.abs(site_of[A_] - site_of[B_])
    cat = {'same site, different networks': ~same_net & (dsite == 0), 'same network, adjacent sites': same_net & (dsite == 1),
           'same network, sites two or more apart': same_net & (dsite >= 2), 'different site, different networks': ~same_net & (dsite > 0)}
    ex = {k: float(E[iu][m].mean()) for k, m in cat.items()}
    put('s1.ex.same', ex['same site, different networks'])
    put('s1.ex.adj', ex['same network, adjacent sites'])
    put('s1.ex.far', ex['same network, sites two or more apart'])
    put('s1.ex.diff', ex['different site, different networks'])
    put('s1.ex.max', float(E[iu].max()))
    put('s1.ex.min', float(E[iu].min()), 'f4')
    put('s1.nlayers', NN * S, 'int')

    # ---- figure 2 payload: closeness per pair type
    types2 = []
    for t in TYPES:
        ps = [p for p in P1['pairs'] if p['type'] == t]
        inv = sorted({NETS.index(p['a']) for p in ps} | {NETS.index(p['b']) for p in ps})
        perm = [float(np.arccos(np.mean([REF1[NETS.index(p['a']) * S + l, NETS.index(p['b']) * S + l] for p in ps]))) for l in range(S)]
        cls = [float(np.arccos(np.clip(np.mean([CLS1[NETS.index(p['a']) * S + l, NETS.index(p['b']) * S + l] for p in ps]), -1, 1))) for l in range(S)]
        types2.append(dict(name=t, n=len(ps), band_lo=r(ADJ1[inv].min(0)), band_hi=r(ADJ1[inv].max(0)), perm=r(perm), cls=r(cls),
                           pairs=[dict(a=p['a'], b=p['b'], angle=r(p['same_site']), ratio=r(p['ratio']), init=p['same_init']) for p in ps]))
    tw = SUM1['trained twin']['ratio_median']
    put('s1.tw.lo', min(tw[1:10]))
    put('s1.tw.hi', max(tw[1:10]))
    put('s1.tw.stem', tw[0])
    put('s1.tw.pool', tw[10])
    put('s1.tw.last', tw[11])
    sd = SUM1['same data, other trainer']['ratio_median']
    put('s1.sd.lo', min(sd[1:10]))
    put('s1.sd.hi', max(sd[1:10]))
    put('s1.sd.last', sd[11])
    oc = SUM1['other classifier recipe']['ratio_median']
    put('s1.oc.lo', min(oc[1:10]))
    put('s1.oc.hi', max(oc[1:10]))
    tu = SUM1['trained vs untrained']['ratio_median']
    put('s1.tu.lo', min(tu))
    put('s1.tu.hi', max(tu))
    ut = SUM1['untrained twin']['ratio_median']
    put('s1.ut.lo', min(ut))
    put('s1.ut.hi', max(ut))
    twr = np.array([p['ratio'] for p in P1['pairs'] if p['type'] == 'trained twin'], float)
    put('s1.tw.below1', float((twr[:, 1:10] < 1).mean()), 'pct')
    put('s1.tw.below15', float((twr[:, 1:10] < 1.5).mean()), 'pct')
    ocr = np.array([p['ratio'] for p in P1['pairs'] if p['type'] == 'other classifier recipe'], float)
    put('s1.oc.below1', float((ocr[:, 1:10] < 1).mean()), 'pct')
    init_pairs = [p for p in P1['pairs'] if p['type'] == 'trained vs untrained']
    si = np.median([p['same_site'] for p in init_pairs if p['same_init']], 0)
    so = np.median([p['same_site'] for p in init_pairs if not p['same_init']], 0)
    put('s1.init.same.stem', si[0])
    put('s1.init.other.stem', so[0])
    put('s1.init.maxdiff', float(np.abs(si - so).max()))
    put('s1.n.init.same', sum(p['same_init'] for p in init_pairs), 'int')
    perm_all = np.arccos(REF1[iu][~same_net & (dsite == 0)])
    put('s1.perm.lo', float(perm_all.min()))
    put('s1.perm.hi', float(perm_all.max()))

    # ---- figure 3 payload: nearest-site maps by pair type
    types3 = []
    for t in TYPES:
        ps = [p for p in P1['pairs'] if p['type'] == t]
        near = np.concatenate([np.array([p['near_ab'] for p in ps]), np.array([p['near_ba'] for p in ps])])
        ang = np.concatenate([np.array([p['near_angle_ab'] for p in ps]), np.array([p['near_angle_ba'] for p in ps])])
        share = np.zeros((S, S))
        for row in near:
            share[np.arange(S), row] += 1
        share /= len(near)
        types3.append(dict(name=t, n=len(ps), share=r(share), med=r(np.median(ang, 0))))
    ut_pair = [p for p in P1['pairs'] if p['type'] == 'untrained twin'][0]
    put('s1.ut.maxnear', max(max(ut_pair['near_ab']), max(ut_pair['near_ba'])), 'int')

    # ---- figure 4 payload: identification bars with half-probe dots
    full = depth_rates(P1['pairs'])
    halves = [depth_rates(h['primary']['pairs']) for h in HALVES]
    depth = dict(types=TYPES, n_pairs=[full[t]['n'] for t in TYPES],
                 n_q=dict(trunk=[2 * full[t]['n'] * 10 for t in TYPES], head=[2 * full[t]['n'] * 2 for t in TYPES]),
                 trunk={k: r([full[t][k][0] for t in TYPES]) for k in ('exact', 'w1')},
                 head={k: r([full[t][k][1] for t in TYPES]) for k in ('exact', 'w1')},
                 halves=dict(trunk={k: [r([h[t][k][0] for h in halves]) for t in TYPES] for k in ('exact', 'w1')},
                             head={k: [r([h[t][k][1] for h in halves]) for t in TYPES] for k in ('exact', 'w1')}),
                 chance=dict(exact=dict(trunk=1 / 12, head=1 / 12), w1=dict(trunk=29 / 120, head=5 / 24)))
    recs, rr = recipe_rates(P1['recipe_id'], NETS)
    shuf = shuffled_by_recipe(P1['recipe_id'], NETS)
    hr = [recipe_rates(h['primary']['recipe_id'], h['nets'])[1] for h in HALVES]
    rid = V1['primary']['recipe_id']
    recipe = dict(recipes=recs, trunk=r(rr['trunk']), head=r(rr['head']), shuf_trunk=r(shuf['trunk'], 4), shuf_head=r(shuf['head'], 4),
                  halves=dict(trunk=[r([h['trunk'][i] for h in hr]) for i in range(len(recs))], head=[r([h['head'][i] for h in hr]) for i in range(len(recs))]),
                  uniform=rid['uniform'], n_q=dict(trunk=20, head=4))
    put('s1.d.tw', SUM1['trained twin']['depth_exact'], 'pct')
    put('s1.d.tw.w1', SUM1['trained twin']['depth_within1'], 'pct')
    put('s1.d.sd', SUM1['same data, other trainer']['depth_exact'], 'pct')
    put('s1.d.oc', SUM1['other classifier recipe']['depth_exact'], 'pct')
    put('s1.d.oc.w1', SUM1['other classifier recipe']['depth_within1'], 'pct')
    put('s1.d.tu', SUM1['trained vs untrained']['depth_exact'], 'pct')
    put('s1.d.ac', SUM1['autoencoder vs classifier']['depth_exact'], 'pct')
    put('s1.d.aa', SUM1['autoencoder, other width']['depth_exact'], 'pct')
    put('s1.d.rl', SUM1['random labels']['depth_exact'], 'pct')
    put('s1.d.ut', SUM1['untrained twin']['depth_exact'], 'pct')
    put('s1.chance', 1 / 12, 'pct1')
    put('s1.r.rate', rid['rate'], 'pct')
    put('s1.r.trunk', rid['rate_trunk'], 'pct')
    put('s1.r.head', rid['rate_head'], 'pct')
    put('s1.r.unif', rid['uniform'], 'pct1')
    put('s1.r.shufq', rid['shuffled_q'][1], 'pct')
    put('s1.r.nq', rid['n_queries'], 'int')
    br = rid['by_recipe']
    hi_recs = sorted([k for k, v in br.items() if v >= 0.85])
    NUM['s1.r.hirecs'] = ', '.join(hi_recs)
    put('s1.r.c10', br['c10'], 'pct')
    put('s1.r.c10x', br['c10x'], 'pct')
    put('s1.r.init', br['init'], 'pct')
    hd = np.array([[h['variants']['primary']['recipe_id']['rate'] for h in HALVES]])
    put('s1.half.r.lo', float(hd.min()), 'pct')
    put('s1.half.r.hi', float(hd.max()), 'pct')
    htw = [h['variants']['primary']['summary']['trained twin']['depth_exact'] for h in HALVES]
    put('s1.half.d.lo', min(htw), 'pct')
    put('s1.half.d.hi', max(htw), 'pct')

    # ---- figure 5 payload: head to head
    order = [('primary', 'primary (ea100, one step)', 'variant'), ('perp-30', 'perp-30', 'variant'), ('perp-300', 'perp-300', 'variant'),
             ('knn-1', 'knn-1', 'variant'), ('knn-2', 'knn-2 (two steps)', 'variant'), ('knn-8', 'knn-8 (eight steps)', 'variant'),
             ('two-step', 'two-step (P²)', 'variant'), ('bures', 'Bures angle on P²', 'variant'),
             ('baseline: CKA', 'baseline: CKA', 'baseline'), ('baseline: neighbour overlap', 'baseline: neighbour overlap', 'baseline'),
             ('baseline: Procrustes', 'baseline: Procrustes', 'baseline'),
             ('bures (rank 256)', 'Bures, rank 256', 'rank-256 comparison'), ('baseline: Procrustes (rank 256)', 'baseline: Procrustes, rank 256', 'rank-256 comparison')]
    rows5 = []
    for key, label, grp in order:
        v = V1[key]
        twm = v['summary']['trained twin']['ratio_median']
        rows5.append(dict(key=key, label=label, group=grp, ratio_trunk=float(np.median(twm[:10])), ratio_head=float(np.median(twm[10:])),
                          d_twin=v['summary']['trained twin']['depth_exact'], d_other=v['summary']['other classifier recipe']['depth_exact'],
                          r_trunk=v['recipe_id']['rate_trunk'], r_head=v['recipe_id']['rate_head'],
                          agree_depth=v['winner_agreement']['depth'], agree_recipe=v['winner_agreement']['recipe'], ties=v['ties']))
    h2h = dict(rows=r(rows5), groups=[1, 8, 11], uniform=rid['uniform'])
    for key, nick in (('knn-1', 'knn1'), ('baseline: CKA', 'cka'), ('baseline: Procrustes', 'proc'), ('baseline: neighbour overlap', 'ov'), ('knn-8', 'knn8'), ('bures', 'bures')):
        put(f's1.h.{nick}.dtw', V1[key]['summary']['trained twin']['depth_exact'], 'pct')
        put(f's1.h.{nick}.r', V1[key]['recipe_id']['rate'], 'pct')
        put(f's1.h.{nick}.ad', V1[key]['winner_agreement']['depth'], 'pct')
    for x in rows5:
        if x['key'] in ('primary', 'knn-1'):
            nick = 'prim' if x['key'] == 'primary' else 'knn1'
            put(f's1.h.{nick}.rt', x['ratio_trunk'])
            put(f's1.h.{nick}.rh', x['ratio_head'])
    rk = {k: V1[k] for k in ('bures (rank 256)', 'baseline: Procrustes (rank 256)')}
    for k, nick in (('bures (rank 256)', 'b'), ('baseline: Procrustes (rank 256)', 'p')):
        put(f's1.rk.{nick}.med', rk[k]['vs_exact']['median_abs'])
        put(f's1.rk.{nick}.max', rk[k]['vs_exact']['max_abs'])
        put(f's1.rk.{nick}.bound', rk[k]['vs_exact']['median_bound'])
        put(f's1.rk.{nick}.share', float(np.median(rk[k]['retained_share'])))
    names = S1['spearman']['names']
    sp = {s: np.array(m) for s, m in S1['spearman']['strata'].items()}
    ip = names.index('primary')
    for key, nick in (('baseline: CKA', 'cka'), ('baseline: neighbour overlap', 'ov'), ('baseline: Procrustes', 'proc'), ('knn-8', 'knn8'),
                      ('two-step', 'two'), ('bures', 'bures'), ('perp-30', 'p30'), ('perp-300', 'p300'), ('knn-1', 'knn1'),
                      ('bures (rank 256)', 'bures256'), ('baseline: Procrustes (rank 256)', 'proc256')):
        put(f's1.sp.{nick}', sp['all'][ip, names.index(key)], 'f3')
    put('s1.sp.proc256.vs.exact', sp['all'][names.index('baseline: Procrustes'), names.index('baseline: Procrustes (rank 256)')], 'f3')
    put('s1.sp.bures256.vs.exact', sp['all'][names.index('bures'), names.index('bures (rank 256)')], 'f3')
    put('s1.sp.cka.ov', sp['all'][names.index('baseline: CKA'), names.index('baseline: neighbour overlap')], 'f3')
    put('s1.sp.proc.cka', sp['all'][names.index('baseline: Procrustes'), names.index('baseline: CKA')], 'f3')
    perm = [names.index(key) for key, _, _ in order]
    short = {'primary': 'primary', 'baseline: CKA': 'CKA (b)', 'baseline: neighbour overlap': 'overlap (b)', 'baseline: Procrustes': 'Procrustes (b)',
             'bures (rank 256)': 'Bures r256', 'baseline: Procrustes (rank 256)': 'Procr. (b) r256', 'bures': 'Bures', 'two-step': 'two-step'}
    spear = dict(names=[label for _, label, _ in order], short=[short.get(key, key) for key, _, _ in order],
                 strata={k: r(sp[s_][np.ix_(perm, perm)]) for k, s_ in (('all', 'all'), ('cross', 'cross-network'), ('same', 'cross-network, same site'))})

    # ---- figure 7: path pictures
    mds = np.array(P1['mds']['xy'])[:, :2]
    J = S1['joint']
    jc = np.zeros((NN * S, 2))
    jc[J['kept']] = np.array(J['coords'])[:, :2]
    site_names = [SITE_LAB[:11] + ['code' if n.startswith('ae') else 'logits'] for n in NETS]
    path = dict(nets=NETS, group=RECIPES, kind=[kind_of(n) for n in NETS], chains=[list(range(i * S, (i + 1) * S)) for i in range(NN)],
                siteNames=site_names, mds=r(mds, 4), mds_share=P1['mds']['retained_2d'], joint=r(jc, 4), lams=r(J['eigenvalues'][1:3], 4))
    put('s1.mds2', P1['mds']['retained_2d'], 'pct')
    put('s1.mds3', P1['mds']['retained_3d'], 'pct')

    # ---- figure 8: joint readout
    eig = J['eigenvalues']
    gaps = [eig[k] - eig[k + 1] for k in range(1, len(eig) - 1)]
    put('s1.j.maxgap', max(gaps[:8]), 'f4')
    put('s1.j.gap1', eig[1] - eig[2], 'f4')
    put('s1.j.gap8', eig[8] - eig[9], 'f4')
    NUM['s1.j.block'] = f"{J['blocks'][0]['modes'][0]} to {J['blocks'][0]['modes'][1]}"
    put('s1.j.l1', eig[1], 'f3')
    put('s1.j.l8', eig[8], 'f3')
    modes = np.array(J['modes'])
    mm = np.full((NN * S, 8), np.nan)
    mm[J['kept']] = modes
    joint = dict(eig=r(eig, 4), sites=SITE_LAB, nets=NETS, modes=[r(mm[:, k].reshape(NN, S), 3) for k in range(8)])
    pm = J['per_mode']
    put('s1.j.m1.rec', pm[0]['recipe_eta2'])
    put('s1.j.m2.site', pm[1]['site_eta2'])
    put('s1.j.m2.rho', pm[1]['abs_spearman_site'])
    lo = J['leave_one_recipe_out']
    prefix_rows = []
    for i, c in enumerate(J['cumulative']):
        k = c['k']
        lom = [x['prefixes'][i]['overlap'] for x in lo.values() if x['prefixes'][i]['overlap'] is not None]
        low = [x['prefixes'][i]['worst'] for x in lo.values() if x['prefixes'][i]['worst'] is not None]
        unres = sum(1 for x in lo.values() if x['prefixes'][i]['overlap'] is None or min(x['prefixes'][i]['gap_after'], x['prefixes'][i]['gap_after_full']) < 1e-8)
        un, kn = J['uncentred']['overlap_with_main'][i], J['knn5']['overlap_with_main'][i]
        prefix_rows.append([f'1 to {k}' if k > 1 else '1', f"{c['gap_after']:.4f}", f"{c['site_energy']:.2f}", f"{c['recipe_energy']:.2f}",
                            f"{min(lom):.2f} / {min(low):.2f}", str(unres), f"{un['overlap']:.2f} / {un['worst']:.2f} (gap {un['gap_after']:.4f})",
                            f"{kn['overlap']:.2f} / {kn['worst']:.2f} (gap {kn['gap_after']:.1e})"])
    put('s1.lo.k2', min(x['prefixes'][1]['overlap'] for x in lo.values()))
    put('s1.lo.k8', min(x['prefixes'][4]['overlap'] for x in lo.values()))
    put('s1.lo.k8w', min(x['prefixes'][4]['worst'] for x in lo.values()))
    NUM['s1.lo.k8wrecs'] = ', '.join(sorted(k for k, x in lo.items() if x['prefixes'][4]['worst'] < 0.2))
    put('s1.kn.k2', J['knn5']['overlap_with_main'][1]['overlap'])
    put('s1.kn.k8', J['knn5']['overlap_with_main'][4]['overlap'])
    put('s1.un.k2', J['uncentred']['overlap_with_main'][1]['overlap'])
    blk_res = sum(1 for x in lo.values() if x['blocks'][0]['overlap'] is not None)
    put('s1.lo.blockres', blk_res, 'int')
    b0 = J['blocks'][0]
    put('s1.j.b.site', b0['site_energy'])
    put('s1.j.b.rec', b0['recipe_energy'])

    # ---- figure 9: neighbour composition
    nb = P1['neighbours']
    order9 = ['own network', 'trained twin', 'same data, other trainer', 'other classifier recipe', 'random labels',
              'autoencoder, other width', 'autoencoder vs classifier', 'trained vs untrained', 'untrained twin']
    neigh = dict(sites=SITE_LAB, cats=[dict(name=k, obs=r(nb['by_type'][k]['observed']), exp=r(nb['by_type'][k]['expected'], 4)) for k in order9])
    put('s1.nb.own.stem', nb['by_type']['own network']['observed'][0], 'pct')
    put('s1.nb.own.b9', nb['by_type']['own network']['observed'][9], 'pct')
    put('s1.nb.own.exp', nb['by_type']['own network']['expected'][0], 'pct')
    tw_obs = nb['by_type']['trained twin']['observed']
    put('s1.nb.tw.lo', min(tw_obs), 'pct')
    put('s1.nb.tw.hi', max(tw_obs), 'pct')
    put('s1.nb.tw.exp', nb['by_type']['trained twin']['expected'][0], 'pct')
    put('s1.nb.tu.exp', nb['by_type']['trained vs untrained']['expected'][0], 'pct')
    put('s1.nb.ac.exp', nb['by_type']['autoencoder vs classifier']['expected'][0], 'pct')
    put('s1.nb.oc.stem', nb['by_type']['other classifier recipe']['observed'][0], 'pct')
    put('s1.nb.oc.last', nb['by_type']['other classifier recipe']['observed'][11], 'pct')
    put('s1.nb.oc.exp', nb['by_type']['other classifier recipe']['expected'][0], 'pct')

    # ---- figure 10: probe sensitivity
    probes = ['c10', 'c100', 'svhn', 'in32']
    R18 = {p: load(f'{p}-18') for p in probes}
    T18 = {p: np.array(R18[p]['primary']['theta']) for p in probes}
    t18 = [t for t in TYPES if t in R18['c10']['variants']['primary']['summary']]
    sp18 = {}
    for stratum, key in (('all', 'all'), ('cross', 'cross-network'), ('same', 'cross-network, same site')):
        M = np.eye(4)
        for i in range(4):
            for j in range(i + 1, 4):
                M[i, j] = M[j, i] = measure.spearman_strata(T18[probes[i]], T18[probes[j]], 18, S)[key]
        sp18[stratum] = r(M, 4)
    probe = dict(probes=probes, sites=SITE_LAB, ratio={p: r(R18[p]['variants']['primary']['summary']['trained twin']['ratio_median']) for p in probes},
                 depth=dict(types=t18, n=[R18['c10']['variants']['primary']['summary'][t]['n_pairs'] for t in t18],
                            vals={p: r([R18[p]['variants']['primary']['summary'][t]['depth_exact'] for t in t18]) for p in probes}),
                 recipe={p: R18[p]['variants']['primary']['recipe_id']['rate'] for p in probes},
                 recipe_shuf={p: R18[p]['variants']['primary']['recipe_id']['shuffled_mean'] for p in probes},
                 recipe_uniform=R18['c10']['variants']['primary']['recipe_id']['uniform'], recipe_nq=R18['c10']['variants']['primary']['recipe_id']['n_queries'],
                 spear=sp18)
    allsp = [sp18['all'][i][j] for i in range(4) for j in range(i + 1, 4)]
    put('s1.pr.sp.lo', min(allsp), 'f3')
    put('s1.pr.sp.hi', max(allsp), 'f3')
    put('s1.pr.sp.c10c100', sp18['all'][0][1], 'f3')
    put('s1.pr.sp.svhnmin', min(sp18['all'][2][j] for j in range(4) if j != 2), 'f3')
    for p in probes:
        put(f's1.pr.{p}.dtw', R18[p]['variants']['primary']['summary']['trained twin']['depth_exact'], 'pct')
        put(f's1.pr.{p}.r', R18[p]['variants']['primary']['recipe_id']['rate'], 'pct')
    put('s1.pr.unif', probe['recipe_uniform'], 'pct1')
    put('s1.pr.svhn.last', R18['svhn']['variants']['primary']['summary']['trained twin']['ratio_median'][11])
    NUM['s1.pr.blocks.svhn'] = ', '.join(f"{b['modes'][0]}–{b['modes'][1]}" for b in R18['svhn']['joint']['blocks'])

    walks = S1['walks']['ea100']
    put('s1.perp.lo', walks['perplexity_min'], 'f0')
    put('s1.perp.med', walks['perplexity_median'], 'f0')
    put('s1.perp.hi', walks['perplexity_max'], 'f0')

    # ================================================================== page text
    N = NUM
    pg.add(f'''<div class="kicker"><a href="index.html">Experiments</a> · Stage 1</div>
<h1>Stage 1: 23 ResNet-20s on one CIFAR-10 probe</h1>
<p class="lede">Every layer of 23 separately trained ResNet-20s becomes one unit vector. Twins trained from different seeds sit about one
site step apart through the trunk; depth can be read off between trained classifiers, weakly between the two autoencoder widths, and
only near chance for autoencoder against classifier and for any network against an untrained one; the local-walk angles rank layer pairs almost exactly like CKA and neighbour overlap.</p>
<div class="pills"><span class="pill done">finished 2026-12-03</span><span class="pill">run c10-23-20261203-053910</span><span class="pill">no failed units</span><span class="pill">descriptive, no significance tests</span></div>''')
    pg.add(roster_strip([
        ('Networks', '23 ResNet-20s', '11 twin pairs (10 trained, 1 untrained) and one network with shuffled labels',
         ['c10 ×2', 'c10x ×2', 'c100 ×2', 'c100c ×2', 'svhn ×2', 'anim ×2', 'veh ×2', 'in32 ×2', 'rand ×1', 'ae10 ×2', 'ae64 ×2', 'init ×2']),
        ('Sites per network', '12', 'trunk: stem, b1 to b9; head: pool, last (logits, or the code for autoencoders)', None),
        ('Layers', N['s1.nlayers'], '23 networks × 12 sites; 37,950 layer pairs', None),
        ('Probe', 'c10', '2,000 CIFAR-10 images in one fixed order, shared by every network', None),
        ('Walk', 'ea100', f"perplexity-100 rule; final walk perplexity {N['s1.perp.lo']} to {N['s1.perp.hi']} (median {N['s1.perp.med']})", None)]))
    pg.add('<details open class="measure"><summary>Recipes on the roster (from the specification)</summary>' + table(['Recipe', 'Networks', 'What it is'], recipe_rows()) + '</details>')
    pg.add(f'''<div class="box result"><div class="label">What this stage found</div>
<ul class="tight">
<li><b>Twins are about one step apart in the trunk.</b> For the 10 trained twin pairs the median same-site angle is {N['s1.tw.lo']} to {N['s1.tw.hi']}
times the networks' own adjacent site step at b1 to b9, {N['s1.tw.pool']} at pool and {N['s1.tw.last']} at the logits. Same-data networks from another
trainer behave the same way ({N['s1.sd.lo']} to {N['s1.sd.hi']}); networks trained on other tasks sit {N['s1.oc.lo']} to {N['s1.oc.hi']} steps apart.</li>
<li><b>Depth is identifiable between trained classifiers, weakly between the two autoencoder widths, and not otherwise.</b> The nearest layer of a
twin is at the same site for {N['s1.d.tw']} of queries ({N['s1.d.tw.w1']} within one; chance {N['s1.chance']}), across other classifier recipes for
{N['s1.d.oc']}. Autoencoders of the two widths reach {N['s1.d.aa']}; against untrained networks it is {N['s1.d.tu']}, autoencoder against classifier
{N['s1.d.ac']}, and between the two untrained twins {N['s1.d.ut']}, almost all of it at the stem.</li>
<li><b>The local walk agrees with the Gram-level baselines.</b> Spearman correlation of all layer-pair angles with the primary: neighbour overlap
{N['s1.sp.ov']}, CKA {N['s1.sp.cka']}, exact Procrustes {N['s1.sp.proc']}. Depth and recipe identification rates move by a few points between them.</li>
<li><b>Two things did not work.</b> Rank-256 truncation of the fidelities is not a usable shortcut, and the joint readout over layers has no
eigengap to speak of (largest gap {N['s1.j.maxgap']} among the first eight modes) and changes when its meta-kernel is swapped for kNN-5.</li>
</ul></div>''')
    pg.add('<h2 id="figures">Figures</h2><p class="measure">The ten figures fixed in the specification before the run, in its order. Angles are in radians; '
           'every reference and chance level is computed from the actual lists of the panel it is drawn on.</p>'
           '<ol class="toc">' + ''.join(f'<li><a href="#fig-{i}">{t}</a></li>' for i, t in [
               ('s1-excess', 'Affinity matrix of all 276 layers'), ('s1-close', 'Same-site closeness by pair type'), ('s1-nearest', 'Nearest site by pair type'),
               ('s1-ident', 'Depth and recipe identification'), ('s1-h2h', 'Head-to-head: variants and baselines'), ('s1-spear', 'Spearman between variants'),
               ('s1-path', 'Path pictures (2-D aids)'), ('s1-joint', 'Joint readout over layers'), ('s1-neigh', 'Neighbour composition by site'),
               ('s1-probe', 'Probe sensitivity, 18-network roster')]) + '</ol>')

    pg.figure('s1-excess', 'Affinity of every pair of layers, as excess over the permutation reference · 23 ResNet-20s × 12 sites · c10 probe',
              f'''Each cell is one pair of layers: the affinity \\(a = \\langle z_A, z_B\\rangle\\) minus the exact permutation reference, so 0 means "no more
alike than after shuffling one layer's image labels" and stronger blue means more alike. <b>On average, layers at the same site of different networks are more alike
than layers at different sites of different networks (mean excess {N['s1.ex.same']} against {N['s1.ex.diff']}), and less alike than adjacent sites of one
network ({N['s1.ex.adj']}) or even sites two or more apart in one network ({N['s1.ex.far']}).</b> In the site order the diagonal blocks are the same-site
comparisons; switching to network order shows each network's own 12 × 12 block, which is the brightest structure in the matrix. Range of the
excess: {N['s1.ex.min']} to {N['s1.ex.max']}.''', dict(nets=NETS, sites=SITE_LAB, z=r(E, 3), zmax=round(float(E[iu].max()), 3)),
              ctls=[dict(name='order', label='Order', options=[('site', 'site, then network'), ('network', 'network, then site')])], hoverline=True)

    pg.figure('s1-close', 'Same-site angle for every pair of networks, by pair type · 12 sites · c10 probe',
              f'''One thin line per pair of networks: the angle between their layers at the same site. The shaded band is the range of the adjacent-step
yardstick of the networks in that panel (a network's angle to its own neighbouring sites); dashed and dotted lines are the permutation and
within-class references (arccos of the panel's mean reference affinity). <b>Trained twins and same-data pairs run along the top of the
adjacent-step band from b1 to b9 (at those sites {N['s1.tw.below1']} of twin values are below one step and {N['s1.tw.below15']} below one and a half)
and rise above it at the head; the other types sit above the band at almost every site ({N['s1.oc.below1']} of other-recipe values below one step).</b> Pairs of a trained network and the untrained network with the verified same initial trunk (violet, {N['s1.n.init.same']} pairs)
are no closer than other trained-untrained pairs (median difference at most {N['s1.init.maxdiff']} rad at any site). The "ratio" view divides each
angle by the mean of the two networks' adjacent steps; the dashed line is one step.''', dict(sites=SITE_LAB, types=types2),
              ctls=[dict(name='y', label='Show', options=[('angle', 'angle (rad)'), ('ratio', 'ratio to adjacent step')])])

    pg.figure('s1-nearest', 'Where the nearest layer of the other network sits, by pair type · query site × nearest site · c10 probe',
              f'''For each layer (query site, rows) the nearest of the other network's 12 layers is found, in both directions and for every pair of the
type (the panel title gives the number of pairs; each pair contributes two queries per row); each row shows where those nearest layers sit,
as a share of the row's queries. The bars beside each map give the median nearest angle
per query site. <b>Trained twins and same-data pairs sit on the diagonal; other classifier recipes keep it to about half of their queries
through b7 and lose it from b8 on; a trained network against an untrained one, and an autoencoder against a classifier, collapse onto a few
columns.</b> The two untrained twins map every layer to the
other's first {int(N['s1.ut.maxnear']) + 1} sites (stem to b{N['s1.ut.maxnear']}), so deep untrained layers resemble early ones.''',
              dict(sites=SITE_LAB, types=types3))

    pg.figure('s1-ident', 'Depth identification by pair type and recipe identification by query recipe · trunk and head queries · c10 probe',
              f'''Left: share of queries whose nearest layer in the other network is at the same site (or within one). Right: for each query layer whose
network has a twin, whether its nearest layer outside its own network belongs to the twin. Black ticks are the references for each bar: chance
1/12 (exact), 29/120 and 5/24 (within one, trunk and head), and for recipe identification the shuffled-twin reference (winners fixed, 1,000 random
twin matchings); the dotted orange line is uniform choice, 12/264. Open dots are the six half-probe runs. <b>Depth is identified for trained twins
({N['s1.d.tw']}) and same-data pairs ({N['s1.d.sd']}), partly across other classifier recipes ({N['s1.d.oc']}), and at chance for every pair type with an
untrained network ({N['s1.d.tu']}) and for autoencoder against classifier ({N['s1.d.ac']}).</b> Recipe identification is {N['s1.r.rate']} overall against
{N['s1.r.unif']} uniform; it is high for {N['s1.r.hirecs']}, low for c10 and c10x ({N['s1.r.c10']} and {N['s1.r.c10x']}: their nearest outside layer is
usually the other trainer's network on the same data) and {N['s1.r.init']} for the untrained networks. A high rate reads as recipe identification;
it shows that twins are told apart from other networks, which is the opposite of all networks coinciding. The half-probe values lie within
{N['s1.half.d.lo']} to {N['s1.half.d.hi']} (twin depth) and {N['s1.half.r.lo']} to {N['s1.half.r.hi']} (recipe) of these.''',
              dict(depth=depth, recipe=recipe), ctls=[dict(name='depth', label='Depth', options=[('exact', 'exact site'), ('within', 'within one site')])])

    rk_rows = []
    for k, label in (('bures (rank 256)', 'Bures angle on P², rank 256'), ('baseline: Procrustes (rank 256)', 'baseline: Procrustes, rank 256')):
        x = V1[k]['vs_exact']
        rk_rows.append([label, f"{np.median(V1[k]['retained_share']):.2f}", f"{x['median_abs']:.3f}", f"{x['max_abs']:.3f}", f"{x['median_bound']:.3f}", str(x['bound_violations'])])
    h2h_table = table(['Variant or baseline', 'Twin ratio, trunk', 'Twin ratio, head', 'Depth id, twins', 'Depth id, other recipe', 'Recipe id, trunk',
                       'Recipe id, head', 'Agreement, depth', 'Agreement, recipe', 'Ties'],
                      [[x['label'] + (' <span class="badge base">baseline</span>' if x['group'] == 'baseline' else ''), f"{x['ratio_trunk']:.2f}", f"{x['ratio_head']:.2f}",
                        f"{100 * x['d_twin']:.0f}%", f"{100 * x['d_other']:.0f}%", f"{100 * x['r_trunk']:.0f}%", f"{100 * x['r_head']:.0f}%",
                        f"{100 * x['agree_depth']:.0f}%", f"{100 * x['agree_recipe']:.0f}%", str(x['ties'])] for x in rows5], num_cols=set(range(1, 10)))
    pg.figure('s1-h2h', 'Head-to-head: the same readouts under every variant and baseline · 23 ResNet-20s · c10 probe',
              f'''Each row is one whole pipeline (walk rule, object, comparison); baselines compare Grams directly and are labelled. Panels: the trained-twin
closeness ratio (median over sites of the per-site median over the 10 pairs; trunk = stem to b9, head = pool and last); exact depth
identification for twins and for other classifier recipes; recipe identification; and the share of retrieval decisions with the same winner as
the primary. <b>Every pipeline gives nearly the same answers: twin depth identification ranges from {min(x['d_twin'] for x in rows5) * 100:.0f}%
to {max(x['d_twin'] for x in rows5) * 100:.0f}% and recipe identification on trunk queries from {min(x['r_trunk'] for x in rows5) * 100:.0f}% to
{max(x['r_trunk'] for x in rows5) * 100:.0f}%, so the local walk identifies depth and recipe about as reliably as CKA and Procrustes on the Grams.</b>
The one-step kNN walk (knn-1) identifies twin depth slightly more often than the primary ({N['s1.h.knn1.dtw']} against {N['s1.d.tw']}), and on the
closeness reading its trained-twin ratio is a little lower ({N['s1.h.knn1.rt']} against {N['s1.h.prim.rt']} on trunk sites, {N['s1.h.knn1.rh']} against
{N['s1.h.prim.rh']} at the head): the opposite of the specification's hypothesis that knn-1 separates same-site layers less clearly. Diffusing the sparse walk to eight steps (knn-8) changes the most
individual winners ({N['s1.h.knn8.ad']} agreement on depth). The rank-256 rows are truncated fidelities, shown only as a comparison with the exact
ones in the table below.''', h2h)
    pg.add(f'''<details><summary>Table view of figure {pg.nfig}, and the rank-256 truncations against the exact fidelities</summary>{h2h_table}
<p class="measure">Rank-256 truncation keeps the 256 largest eigenvalues of each state. It keeps only part of the trace, so the truncated angle can be far from
the exact one, and the guaranteed bound on that error is too wide to certify any retrieval decision:</p>
{table(['Truncated fidelity', 'Median retained share', 'Median |error| (rad)', 'Max |error| (rad)', 'Median error bound (rad)', 'Bound violations'], rk_rows, num_cols={1, 2, 3, 4, 5})}
<p class="measure">Spearman between each truncated matrix and its exact counterpart over all layer pairs: {N['s1.sp.bures256.vs.exact']} (Bures) and
{N['s1.sp.proc256.vs.exact']} (Procrustes). Every fidelity in the run was therefore computed exactly; the full layer-by-layer matrices of the
variants are not stored in the result files, so the per-pair scatter of truncated against exact angles cannot be drawn here.</p></details>''')

    pg.figure('s1-spear', 'Spearman correlation of layer-pair angles between every two pipelines · 37,950 layer pairs · c10 probe',
              f'''Each cell is the Spearman rank correlation between two pipelines' angles over the strict upper triangle of the 276 × 276 matrix, in the
chosen stratum (all pairs; pairs from different networks; pairs from different networks at the same site); "(b)" marks a baseline. <b>The picture barely depends on
neighbourhood size (perp-30 {N['s1.sp.p30']}, perp-300 {N['s1.sp.p300']}) or on sparse against dense walks (knn-1 {N['s1.sp.knn1']}); it moves more with
two steps (two-step {N['s1.sp.two']}), with the Bures angle ({N['s1.sp.bures']}) and most with eight sparse steps (knn-8 {N['s1.sp.knn8']}).</b> Among the
baselines, neighbour overlap ({N['s1.sp.ov']}) and CKA ({N['s1.sp.cka']}) rank layer pairs almost like the primary; exact Procrustes differs most
({N['s1.sp.proc']}), and differs from CKA by as much ({N['s1.sp.proc.cka']}).''', spear,
              ctls=[dict(name='stratum', label='Stratum', options=[('all', 'all pairs'), ('cross', 'different networks'), ('same', 'different networks, same site')])])

    pg.figure('s1-path', 'Path pictures: every layer in two dimensions, one polyline per network, stem to last · c10 probe',
              f'''Left: classical multidimensional scaling (MDS) of the chord distances \\(\\sqrt{{2 - 2a}}\\) between all 276 layers, keeping
{N['s1.mds2']} of the squared distance (three dimensions keep {N['s1.mds3']}). Right: the first two diffusion coordinates of the joint readout
(figure 8). Both are aids only: <b>with two thirds of the squared distance missing, nearness on the page does not imply nearness in the space,
and every statement on this page is made from full-space angles.</b> What the pictures do show matches figure 2: classifiers start together at the
stem and fan out with depth, autoencoders and untrained networks take their own routes. Pick a recipe to highlight its two seeds. The
<a href="embedding.html">layer map</a> draws the same layers in 3-D with four layouts, each scored against the full-space angles.''', path,
              ctls=[dict(name='highlight', label='Highlight', kind='select', options=[('none', 'no highlight')] + [(x, x) for x in dict.fromkeys(RECIPES)])])

    blk_table = table(['Modes (non-constant)', 'Gap after', 'Site energy', 'Recipe energy', 'Leave one recipe out: smallest mean / smallest min cos²',
                       'Recipes unresolved', 'Uncentred: mean / min cos²', 'kNN-5 meta-kernel: mean / min cos²'],
                      [['<b>Block rule of the specification</b>'] + [''] * 7,
                       [f"{b0['modes'][0]} to {b0['modes'][1]} (one block)", f"{N['s1.j.gap8']}", f"{b0['site_energy']:.2f}", f"{b0['recipe_energy']:.2f}",
                        f"whole-block overlap resolved for {blk_res} of 12 recipes", '', '', ''],
                       ['<b>Fixed-rank prefixes (post hoc, labelled; not resolved blocks)</b>'] + [''] * 7] + prefix_rows,
                      num_cols={1, 2, 3}, group_rows={0, 2})
    pg.figure('s1-joint', 'Joint readout: the affinity matrix treated as data, walk over layers, lazy-walk spectrum · secondary, roster-dependent',
              f'''The 276 × 276 affinity matrix is centred, normalised to a cosine, turned into an <code>ea10</code> walk over layers, and the lazy walk
\\((I + P)/2\\) is diagonalised. Left: eigenvalues (mode 0 is the constant) and the gap to the next one, against the specification's block
threshold of 0.02. Right: one mode's value on every (network, site). <b>The spectrum has no clear gaps: eigenvalues fall from {N['s1.j.l1']} to
{N['s1.j.l8']} over the first eight modes and the largest gap among them is {N['s1.j.maxgap']}, so the block rule returns modes {N['s1.j.block']} as one
block.</b> Mode 1 is a recipe axis (recipe explains {N['s1.j.m1.rec']} of its variance) and mode 2 a depth axis (site explains {N['s1.j.m2.site']};
|Spearman| with site index {N['s1.j.m2.rho']}). Leaving out one recipe keeps the first two modes (overlap at least {N['s1.lo.k2']}) and the first
eight on average (at least {N['s1.lo.k8']}), though for {N['s1.lo.k8wrecs']} one direction of the eight is lost (smallest squared cosine down to
{N['s1.lo.k8w']}). Swapping the meta-kernel for kNN-5 changes the readout (overlap {N['s1.kn.k2']} at two modes, {N['s1.kn.k8']} at eight).''',
              joint, ctls=[dict(name='mode', label='Mode', options=[(k, str(k)) for k in range(1, 9)])])
    pg.add(f'<details open><summary>Table of quantity 6 with its sensitivity columns</summary>{blk_table}'
           '<p class="measure">Site and recipe energies are the share of the subspace lying in the span of the centred site (12) or recipe (12) indicators; each is '
           'marginal and they do not add. Overlap columns give the mean and the smallest squared cosine of the principal angles with the full-roster '
           'subspace of the same rank, on the common layers. A comparison is unresolved when a gap after mode k is below 1e-8 or a restricted basis loses rank. '
           'The fixed-rank rows were added after the spectrum was seen (a recorded deviation); a prefix that cuts a block can change by an exchange of '
           'modes k and k + 1.</p></details>')

    pg.figure('s1-neigh', 'Neighbour composition by site: the 5 nearest layers of each layer, by relation to the query · c10 probe',
              f'''For each layer, its 5 nearest layers (itself excluded) are sorted by the relation of their network to the query's; each panel shows the
observed share by query site (blue) against that category's share of all 275 candidates (dashed, uniform mixing). <b>Neighbours come from the
layer's own network ({N['s1.nb.own.stem']} at the stem rising to {N['s1.nb.own.b9']} at b9, against {N['s1.nb.own.exp']} expected) and from its twin
({N['s1.nb.tw.lo']} to {N['s1.nb.tw.hi']}, against {N['s1.nb.tw.exp']}); from b2 on, a trained layer's neighbours are never in an untrained network
and a classifier's never in an autoencoder (or the reverse), although these relations make up {N['s1.nb.tu.exp']} and {N['s1.nb.ac.exp']} of the candidates.</b> Other classifier recipes supply
{N['s1.nb.oc.stem']} of neighbours at the stem and {N['s1.nb.oc.last']} at the last site ({N['s1.nb.oc.exp']} expected): networks trained on
different tasks share their early layers and part ways with depth.''', neigh)

    pg.figure('s1-probe', 'Probe sensitivity: the same readouts on four probes · 18 networks present on all four · 216 layers each',
              f'''The 18 networks embedded on all four probes (no autoencoders, no <code>c10x-s1</code>), each probe a different set of 2,000 images: CIFAR-10,
CIFAR-100, SVHN, ImageNet at 32 px. Rates on this roster are not comparable with the 23-network headline. Bottom right: Spearman between
probes of the layer-by-layer angle matrices, which compares relations between named layers (the layer vectors themselves live on different
images and are not comparable entry by entry). <b>The picture holds on CIFAR-100 and ImageNet-32 and weakens on SVHN:</b> twin depth
identification is {N['s1.pr.c10.dtw']}, {N['s1.pr.c100.dtw']}, {N['s1.pr.svhn.dtw']} and {N['s1.pr.in32.dtw']} on c10, c100, svhn and in32, recipe
identification {N['s1.pr.c10.r']}, {N['s1.pr.c100.r']}, {N['s1.pr.svhn.r']} and {N['s1.pr.in32.r']} (uniform {N['s1.pr.unif']}). Between-probe Spearman is
{N['s1.pr.sp.lo']} to {N['s1.pr.sp.hi']}, lowest for every pair involving SVHN (at most {N['s1.pr.sp.svhnmin']}).''', probe,
              ctls=[dict(name='stratum', label='Spearman stratum', options=[('all', 'all pairs'), ('cross', 'different networks'), ('same', 'different networks, same site')])])

    stage_tail(pg, 1)
    return pg


# ====================================================================== Stage 2

def stage2():
    D = load('s2-inval')
    C10 = load('s2-c10up')
    CH = load('s2-checks')
    JN = load('s2-joint')
    MAN = json.loads((ROOT / 'data' / 'pre_manifest.json').read_text())['networks']
    pv = D['variants']['primary']
    nets, sizes, sites = D['nets'], D['sizes'], D['sites']
    attrs = dict(zip(nets, D['attrs']))
    off = np.r_[0, np.cumsum(sizes)]
    TH2 = np.array(pv['theta'], float)
    pg = Page('experiments/stage2.html', 'LayerSpace: Stage 2, 23 vision networks', 'experiments',
              'Stage 2 of LayerSpace: 23 vision networks at 224 px (21 pretrained, two untrained controls) on an ImageNet-validation probe.')
    N = NUM

    # ---- figure 1
    EX = np.array(pv['excess'], float)
    readout = [i for i, x in enumerate(D['layers']) if x['readout']]
    put('s2.ex.min', float(np.nanmin(EX)), 'f3')
    put('s2.ex.max', float(np.nanmax(EX)), 'f3')
    layer_net = np.repeat(np.arange(len(nets)), sizes)
    fam = np.array([attrs[n]['family'] for n in nets])
    iu = np.triu_indices(len(layer_net), 1)
    same_net = layer_net[iu[0]] == layer_net[iu[1]]
    same_fam = fam[layer_net[iu[0]]] == fam[layer_net[iu[1]]]
    put('s2.ex.own', float(EX[iu][same_net].mean()))
    put('s2.ex.fam', float(EX[iu][~same_net & same_fam].mean()))
    put('s2.ex.other', float(EX[iu][~same_fam].mean()))
    init_layers = np.isin(layer_net, [nets.index('r50-init'), nets.index('vitb-init')])
    put('s2.ex.init', float(EX[iu][~same_net & (init_layers[iu[0]] | init_layers[iu[1]])].mean()))

    # ---- figure 2: 23 x 23 matrices
    mn = pv['matrix_nets']
    M = {k: np.array(v, float) for k, v in pv['matrices'].items()}
    famo = [attrs[n]['family'] for n in mn]
    edges = [i for i in range(1, len(mn)) if famo[i] != famo[i - 1]]
    labels = {'path': 'Symmetric mean nearest-site angle', 'one_way': 'Directed mean nearest-site angle (A → B)', 'tau_b': 'Directed Kendall τ-b (A → B)',
              'share_hit': "Directed share of B's sites hit", 'first_half': 'Early queries, any target depth', 'second_half': 'Late queries, any target depth',
              'endpoint': 'Endpoint angle (pool or out)'}
    netmats = dict(nets=mn, groupEdges=edges, mats={k: r(M[k]) for k in labels},
                   kinds={'path': 'angle', 'one_way': 'angle', 'tau_b': 'tau', 'share_hit': 'share', 'first_half': 'angle', 'second_half': 'angle', 'endpoint': 'angle'},
                   ranges={k: ([-1, 1] if k == 'tau_b' else [0, 1] if k == 'share_hit' else [0.25, 1.35]) for k in labels},
                   units={k: ('τ-b' if k == 'tau_b' else 'share' if k == 'share_hit' else 'angle (rad)') for k in labels},
                   directed={k: k in ('one_way', 'tau_b', 'share_hit') for k in labels})
    P = M['path']
    nearest = {}
    for i, n in enumerate(mn):
        row = P[i].copy()
        row[i] = np.inf
        nearest[n] = mn[int(np.nanargmin(row))]
    trained = [n for n in mn if attrs[n]['signal'] != 'none']
    same_sig = sum(attrs[nearest[n]]['signal'] == attrs[n]['signal'] for n in trained)
    same_arch = sum(MAN[nearest[n]]['arch'] == MAN[n]['arch'] for n in trained)
    same_fam_n = sum(attrs[nearest[n]]['family'] == attrs[n]['family'] for n in trained)
    put('s2.nn.n', len(trained), 'int')
    put('s2.nn.sig', same_sig, 'int')
    put('s2.nn.arch', same_arch, 'int')
    put('s2.nn.fam', same_fam_n, 'int')
    odd = [n for n in trained if attrs[nearest[n]]['signal'] != attrs[n]['signal']]
    NUM['s2.nn.odd'] = ', '.join(f'<code>{n}</code> (nearest <code>{nearest[n]}</code>)' for n in odd)
    ti = [mn.index(n) for n in trained]
    sub = P[np.ix_(ti, ti)]
    put('s2.tt.max', float(np.nanmax(sub[~np.eye(len(ti), dtype=bool)])))
    put('s2.tt.min', float(np.nanmin(sub[~np.eye(len(ti), dtype=bool)])))
    ii = [mn.index(n) for n in mn if attrs[n]['signal'] == 'none']
    init_min = min(float(np.nanmin(np.where(np.eye(len(mn), dtype=bool)[i], np.inf, P[i]))) for i in ii)
    put('s2.init.min', init_min)
    o = ~np.eye(len(ti), dtype=bool)
    F, L_ = M['first_half'][np.ix_(ti, ti)][o], M['second_half'][np.ix_(ti, ti)][o]
    put('s2.early', float(np.median(F)))
    put('s2.late', float(np.median(L_)))
    put('s2.late.lt', float((L_ < F).mean()), 'pct')
    Tm = M['tau_b'][np.ix_(ti, ti)][o]
    put('s2.tau.med', float(np.nanmedian(Tm)))
    put('s2.share.med', float(np.nanmedian(M['share_hit'][np.ix_(ti, ti)][o])), 'pct')
    put('s2.end.med', float(np.nanmedian(M['endpoint'][np.ix_(ti, ti)][o])))
    put('s2.path.med', float(np.nanmedian(P[np.ix_(ti, ti)][o])))
    vi = mn.index('vitb-init')
    undefined = int(np.isnan(M['tau_b'][vi]).sum() - 1)
    put('s2.tau.undef', undefined, 'int')
    pairs_r = [(mn[i], mn[j]) for i in range(len(mn)) for j in range(len(mn)) if i != j and M['tau_b'][i, j] < 0]
    put('s2.tau.neg', len(pairs_r), 'int')
    assert all(attrs[a]['signal'] == 'none' or attrs[b]['signal'] == 'none' for a, b in pairs_r)
    und = [(mn[i], mn[j]) for i in range(len(mn)) for j in range(len(mn)) if i != j and np.isnan(M['tau_b'][i, j])]
    assert all(attrs[a]['signal'] == 'none' or attrs[b]['signal'] == 'none' for a, b in und)
    put('s2.tau.und', len(und), 'int')

    # ---- figure 3: nine fixed pairs
    fixed = [('r50-sup-tv1', 'r50-dino'), ('vitb-sup-deit', 'vitb-dino'), ('vitb-sup-deit', 'vitb-mae'), ('r50-sup-tv1', 'vitb-sup-deit'),
             ('r50-sup-tv1', 'cnxt-t-sup'), ('vitb-dino', 'vitb-dinov2'), ('r18-sup-tv1', 'r101-sup-tv1'), ('vits-dinov2', 'vitl-dinov2'), ('r50-sup-tv1', 'r50-init')]
    pairs3 = []
    for a, b in fixed:
        ia, ib = nets.index(a), nets.index(b)
        blk = TH2[off[ia]:off[ia + 1], off[ib]:off[ib + 1]]
        pairs3.append(dict(a=a, b=b, sa=sites[ia], sb=sites[ib], theta=r(blk), ab=blk.argmin(1).tolist(), ba=blk.argmin(0).tolist()))
    mp = pv['maps']
    for a, b in fixed:
        put(f's2.m.{a}>{b}.ang', mp[f'{a}>{b}']['mean_angle'])
        put(f's2.m.{b}>{a}.ang', mp[f'{b}>{a}']['mean_angle'])
        put(f's2.m.{a}>{b}.tau', mp[f'{a}>{b}']['tau_b'])
        put(f's2.m.{b}>{a}.tau', mp[f'{b}>{a}']['tau_b'])
        put(f's2.m.{a}>{b}.share', mp[f'{a}>{b}']['share_hit'], 'pct')
        put(f's2.m.{b}>{a}.share', mp[f'{b}>{a}']['share_hit'], 'pct')

    # ---- figure 4: same-site closeness per family
    fams = []
    for label, f in pv['families'].items():
        members = f['members']
        adj = np.array([f['adjacent'][m] for m in members])
        perm = [float(np.arccos(np.mean([math.cos(p['ref_perm_angle'][l]) for p in f['pairs']]))) for l in range(len(f['sites']))]
        cls = [float(np.arccos(np.mean([math.cos(p['ref_class_angle'][l]) for p in f['pairs']]))) for l in range(len(f['sites']))]
        fams.append(dict(name=label, sites=f['sites'], members=members, band_lo=r(adj.min(0)), band_hi=r(adj.max(0)), perm=r(perm), cls=r(cls),
                         pairs=[dict(a=p['a'], b=p['b'], type=p['type'], angle=r(p['same_site']), ratio=r(p['ratio'])) for p in f['pairs']],
                         by_type=f['by_type']))
    bt = {f['name']: f['by_type'] for f in fams}
    put('s2.f.r50.lab', bt['ResNet-50']['both labels']['median_ratio'])
    put('s2.f.r50.lf', bt['ResNet-50']['both label-free (ImageNet-1k)']['median_ratio'])
    put('s2.f.r50.mix', bt['ResNet-50']['labels vs label-free (ImageNet-1k)']['median_ratio'])
    put('s2.f.r50.init', bt['ResNet-50']['untrained involved']['median_ratio'])
    put('s2.f.vitb.lab', bt['ViT-B/16']['both labels']['median_ratio'])
    put('s2.f.vitb.mix', bt['ViT-B/16']['labels vs label-free (ImageNet-1k)']['median_ratio'])
    put('s2.f.vitb.lf', bt['ViT-B/16']['both label-free (ImageNet-1k)']['median_ratio'])
    put('s2.f.vitb.other', bt['ViT-B/16']['other data involved']['median_ratio'])
    put('s2.f.vitb.init', bt['ViT-B/16']['untrained involved']['median_ratio'])
    put('s2.f.vits.mix', bt['ViT-S/16']['labels vs label-free (ImageNet-1k)']['median_ratio'])
    lre = D['inputs']['label_recipe_expectation']
    put('s2.lre.r50.stem', lre['ResNet-50']['same_site']['site_margin'][0])
    nfail = sum(1 for x in lre['ResNet-50']['same_site']['site_margin'] if x <= 0)
    put('s2.lre.r50.nfail', nfail, 'int')

    # ---- figure 5: neighbour composition
    nb = pv['neighbours']
    neigh = dict(bins=['0–0.2', '0.2–0.4', '0.4–0.6', '0.6–0.8', '0.8–1'], qcount=nb['query_counts'],
                 cats=[dict(name=k, obs=r(nb['observed_share'][k]), cand=r(nb['candidate_share'][k], 4)) for k in nb['observed_share']],
                 distinct=nb['distinct_networks']['bin_counts'], distinct_mean=r(nb['distinct_networks']['bin_mean']))
    sf = nb['observed_share']['same family']
    put('s2.nb.fam.lo', min(sf), 'pct')
    put('s2.nb.fam.hi', max(sf), 'pct')
    cf = nb['candidate_share']['same family']
    put('s2.nb.fam.cand.lo', min(cf), 'pct')
    put('s2.nb.fam.cand.hi', max(cf), 'pct')
    oc = nb['observed_share']['other architecture class']
    put('s2.nb.oc.max4', max(oc[:4]), 'pct1')
    put('s2.nb.oc.last', oc[4], 'pct')
    put('s2.nb.oc.cand', float(np.mean(nb['candidate_share']['other architecture class'])), 'pct')
    dm = nb['distinct_networks']['bin_mean']
    put('s2.nb.dist.lo', min(dm))
    put('s2.nb.dist.hi', max(dm))

    # ---- figure 6: site density
    dens = pv['density']
    iu23 = np.triu_indices(len(mn), 1)
    offd = ~np.eye(len(mn), dtype=bool)
    Pab = np.array(dens['all_blocks']['matrices']['path'], float)
    P8 = np.array(dens['eight_blocks']['matrices']['path'], float)
    Tab = np.array(dens['all_blocks']['matrices']['tau_b'], float)
    T8 = np.array(dens['eight_blocks']['matrices']['tau_b'], float)
    labs_u = [f'{mn[i]} / {mn[j]}' for i, j in zip(*iu23)]
    labs_d = [f'{mn[i]} → {mn[j]}' for i in range(len(mn)) for j in range(len(mn)) if i != j]
    density = dict(path=dict(all=r(P[iu23]), blocks=r(Pab[iu23]), eight=r(P8[iu23])),
                   tau=dict(all=r(M['tau_b'][offd]), blocks=r(Tab[offd]), eight=r(T8[offd])), labels=dict(path=labs_u, tau=labs_d))
    put('s2.dn.sp.blocks', spearmanr(P[iu23], Pab[iu23]).statistic, 'f3')
    put('s2.dn.sp.eight', spearmanr(P[iu23], P8[iu23]).statistic, 'f3')
    put('s2.dn.sp.be', spearmanr(Pab[iu23], P8[iu23]).statistic, 'f3')
    put('s2.dn.tau.all', float(np.nanmedian(M['tau_b'][np.ix_(ti, ti)][o])))
    put('s2.dn.tau.blocks', float(np.nanmedian(Tab[np.ix_(ti, ti)][o])))
    put('s2.dn.tau.eight', float(np.nanmedian(T8[np.ix_(ti, ti)][o])))
    put('s2.dn.path.all', float(np.nanmedian(P[np.ix_(ti, ti)][o])))
    put('s2.dn.path.eight', float(np.nanmedian(P8[np.ix_(ti, ti)][o])))
    sfam = {k: float(np.mean([x for x in dens[k]['neighbours']['observed_share']['same family'] if x is not None])) for k in ('all_blocks', 'eight_blocks')}
    put('s2.dn.fam.blocks', sfam['all_blocks'], 'pct')
    put('s2.dn.fam.eight', sfam['eight_blocks'], 'pct')
    put('s2.dn.fam.all', float(np.mean(sf)), 'pct')

    # ---- figure 7: head to head
    vnames = ['primary', 'baseline: CKA', 'baseline: neighbour overlap', 'baseline: Procrustes']
    paths = {k: np.array(D['variants'][k]['matrices']['path'], float) for k in vnames}
    for k in vnames:
        assert D['variants'][k]['matrix_nets'] == mn
    H = np.eye(4)
    for i in range(4):
        for j in range(i + 1, 4):
            H[i, j] = H[j, i] = spearmanr(paths[vnames[i]][iu23], paths[vnames[j]][iu23]).statistic
    h2rows = []
    for k in vnames:
        v = D['variants'][k]
        Pk = paths[k]
        nk = {}
        for i, n in enumerate(mn):
            row = Pk[i].copy()
            row[i] = np.inf
            nk[n] = mn[int(np.nanargmin(row))]
        agree = np.mean([nk[n] == nearest[n] for n in mn])
        Tk = np.array(v['matrices']['tau_b'], float)[np.ix_(ti, ti)][o]
        sp_ = v.get('spearman_vs_primary', {'all': 1.0, 'cross-network': 1.0, 'cross-family': 1.0})
        fb = v['families']
        h2rows.append([k + (' <span class="badge base">baseline</span>' if 'baseline' in k else ''), f"{sp_['all']:.3f}", f"{sp_['cross-network']:.3f}", f"{sp_['cross-family']:.3f}",
                       f"{v.get('path_spearman_vs_primary', 1.0):.3f}", f"{np.nanmedian(Tk):.2f}", f"{100 * agree:.0f}%",
                       f"{fb['ResNet-50']['by_type']['both labels']['median_ratio']:.2f}", f"{fb['ResNet-50']['by_type']['untrained involved']['median_ratio']:.2f}",
                       f"{fb['ViT-B/16']['by_type']['untrained involved']['median_ratio']:.2f}"])
        if k != 'primary':
            nick = {'baseline: CKA': 'cka', 'baseline: neighbour overlap': 'ov', 'baseline: Procrustes': 'proc'}[k]
            put(f's2.sp.{nick}', sp_['all'], 'f3')
            put(f's2.sp.{nick}.path', v['path_spearman_vs_primary'], 'f3')
            put(f's2.nn.agree.{nick}', agree, 'pct')
    put('s2.h.proc.cka', H[3, 1], 'f3')
    h2h = dict(names=['primary', 'baseline: CKA', 'baseline: neighbour overlap', 'baseline: Procrustes'], path=r(H, 4))

    # ---- figure 8: rule and probe checks
    rc, pc = CH['rule_check'], CH['probe_check']
    assert rc['stored']['matrix_nets'] == rc['pooled']['matrix_nets']
    Rs, Rp = (np.array(rc[k]['matrices']['path'], float) for k in ('stored', 'pooled'))
    rmn = rc['stored']['matrix_nets']
    iur = np.triu_indices(len(rmn), 1)
    Pc = np.array(C10['variants']['primary']['matrices']['path'], float)
    assert C10['variants']['primary']['matrix_nets'] == mn
    mae = rc['example_maps']
    ra, rb = rc['example_pair']
    checks = dict(rule=dict(x=r(Rs[iur]), y=r(Rp[iur]), lab=[f'{rmn[i]} / {rmn[j]}' for i, j in zip(*iur)], rho=rc['path_spearman']),
                  probe=dict(x=r(P[iu23]), y=r(Pc[iu23]), lab=labs_u, rho=pc['path_spearman']),
                  mae=dict(a=ra, b=rb, sa=rc['sites'][rc['nets'].index(ra)], sb=rc['sites'][rc['nets'].index(rb)],
                           stored=dict(index=mae['stored']['index'], angle=r(mae['stored']['angle'])), pooled=dict(index=mae['pooled']['index'], angle=r(mae['pooled']['angle']))))
    put('s2.rule.path', rc['path_spearman'])
    put('s2.probe.path', pc['path_spearman'])
    put('s2.rule.all', rc['layer_spearman']['all'], 'f3')
    put('s2.probe.all', pc['layer_spearman']['all'], 'f3')
    put('s2.rule.n', rc['n_layers'], 'int')
    put('s2.mae.st.ang', mae['stored']['mean_angle'])
    put('s2.mae.po.ang', mae['pooled']['mean_angle'])
    put('s2.mae.st.share', mae['stored']['share_hit'], 'pct')
    put('s2.mae.po.share', mae['pooled']['share_hit'], 'pct')
    put('s2.mae.st.tau', mae['stored']['tau_b'])
    put('s2.mae.po.tau', mae['pooled']['tau_b'])
    nn_rule = {}
    for Mx, key in ((Rs, 'stored'), (Rp, 'pooled')):
        for i, n in enumerate(rmn):
            row = Mx[i].copy()
            row[i] = np.inf
            nn_rule.setdefault(n, {})[key] = rmn[int(np.nanargmin(row))]
    put('s2.rule.nnsame', sum(x['stored'] == x['pooled'] for x in nn_rule.values()), 'int')
    rarch = [attrs[n]['arch'] for n in rmn]
    shift = {}
    for i, j in zip(*iur):
        shift.setdefault('-'.join(sorted((rarch[i], rarch[j]))), []).append(Rp[i, j] - Rs[i, j])
    put('s2.rule.cv', -float(np.median(shift['convnet-vit'])))
    put('s2.rule.vv', -float(np.median(shift['vit-vit'])))
    put('s2.rule.cc', -float(np.median(shift['convnet-convnet'])))
    nn_probe = 0
    for i, n in enumerate(mn):
        row = Pc[i].copy()
        row[i] = np.inf
        nn_probe += mn[int(np.nanargmin(row))] == nearest[n]
    put('s2.probe.nnsame', nn_probe, 'int')
    gap_pooled = load('s2-pooled')['gap']
    put('s2.gap.pooled', gap_pooled['n_flagged'], 'int')
    put('s2.gap.inval', D['gap']['n_flagged'], 'int')
    put('s2.gap.c10up', C10['gap']['n_flagged'], 'int')

    # ---- figure 9: one space with Stage 1
    sl = JN['stage1_link']
    pre = [n for n in nets if n in JN['nets'][len(measure.NETS23):]]   # table order
    recs = list(sl['by_recipe'])
    tab = {q: {p: {d_: dict(mean=sl['by_recipe'][q][p]['mean'][key], seeds=[v[key] for v in sl['by_recipe'][q][p]['seeds'].values()])
                   for d_, key in (('to', 'to_pretrained'), ('from', 'from_pretrained'))} for p in pre} for q in recs}
    j_sites = dict(zip(JN['nets'], JN['sites']))
    examples = []
    for k, e in sl['examples'].items():
        a, b = k.split('>')
        examples.append(dict(a=a, b=b, sa=j_sites[a], sb=j_sites[b], index=e['index'], angle=r(e['angle'])))
    link = dict(recipes=recs, pre=pre, table=r(tab), examples=examples)
    conv = [p for p in pre if attrs[p]['arch'] == 'convnet' and attrs[p]['signal'] != 'none']
    vits = [p for p in pre if attrs[p]['arch'] == 'vit' and attrs[p]['signal'] != 'none']
    clsr = [q for q in recs if q in ('c10', 'c10x', 'c100', 'c100c', 'svhn', 'anim', 'veh', 'in32')]
    cv = [tab[q][p]['to']['mean'] for q in clsr for p in conv]
    vv = [tab[q][p]['to']['mean'] for q in clsr for p in vits]
    put('s2.l.conv.lo', min(cv))
    put('s2.l.conv.hi', max(cv))
    put('s2.l.vit.lo', min(vv))
    put('s2.l.vit.hi', max(vv))
    best = {q: min(pre, key=lambda p: tab[q][p]['to']['mean']) for q in recs}
    put('s2.l.ae.best', tab['ae10'][best['ae10']]['to']['mean'])
    NUM['s2.l.ae.bestnet'] = best['ae10']
    put('s2.l.init.best', tab['init'][best['init']]['to']['mean'])
    NUM['s2.l.init.bestnet'] = best['init']
    put('s2.l.in32.best', tab['in32'][best['in32']]['to']['mean'])
    NUM['s2.l.in32.bestnet'] = best['in32']
    put('s2.l.c10.r50', tab['c10']['r50-sup-tv1']['to']['mean'])
    put('s2.l.c10.deit', tab['c10']['vitb-sup-deit']['to']['mean'])

    # ---- figure 10: path picture
    mds = np.array(pv['mds']['xy'])[:, :2]
    path = dict(nets=nets, signal=[attrs[n]['signal'] for n in nets], chains=[list(range(off[i], off[i + 1])) for i in range(len(nets))],
                siteNames=sites, mds=r(mds, 4), mds_share=pv['mds']['retained_2d'])
    put('s2.mds2', pv['mds']['retained_2d'], 'pct')
    put('s2.mds3', pv['mds']['retained_3d'], 'pct')

    # ================================================================== page text
    roster_chips = [f'{n}' for n in nets]
    pg.add(f'''<div class="kicker"><a href="index.html">Experiments</a> · Stage 2</div>
<h1>Stage 2: 23 vision networks at 224 px (21 pretrained, two untrained controls)</h1>
<p class="lede">ResNets, ConvNeXts and ViTs trained with labels, self-supervision or image-text pairs, each embedded on 2,000 ImageNet validation
images and placed in one space. A network's nearest network shares its architecture type and almost always its training signal; untrained
networks are far from everything; the site rule moves the network-level picture more than the probe does.</p>
<div class="pills"><span class="pill done">finished 2026-12-03</span><span class="pill">run s2-inval-20261203-064914</span><span class="pill">no failed units</span>
<span class="pill">comparisons between published pipelines, not isolated objectives</span></div>''')
    pg.add(roster_strip([
        ('Networks', '23 vision networks', '21 pretrained, two untrained controls; no seed twins; families ResNet-50 (7), ViT-B/16 (7), ViT-S/16 (2), seven others', roster_chips),
        ('Sites per network', '10 to 39', 'head-free sites as stored: flattened activations for convnets, class token for ViTs; 399 layers', None),
        ('Probe', 'inval', '40 ImageNet-1k validation classes × 50 images; checks on c10up (Stage 1 images at 224 px)', None),
        ('Walk', 'ea100', 'the Stage 1 construction, unchanged', None)]))
    pg.add(f'''<div class="box result"><div class="label">What this stage found</div>
<ul class="tight">
<li><b>Nearest networks share architecture type and training signal.</b> For {N['s2.nn.arch']} of the {N['s2.nn.n']} trained networks the nearest
network (symmetric mean nearest-site angle) has the same architecture type (ResNet, ConvNeXt or ViT), and for {N['s2.nn.sig']} it has the same
training signal; the exception is {N['s2.nn.odd']}. Only {N['s2.nn.fam']} share the manifest family: the nearest is often the same pipeline at
another size (ResNet-50 and ResNet-101 from torchvision, DINO ViT-B and ViT-S).</li>
<li><b>Untrained networks are far from everything.</b> Their nearest network is at least {N['s2.init.min']} rad away; every pair of trained networks is
within {N['s2.tt.max']} rad.</li>
<li><b>Depth order is kept, density is not.</b> Nearest-site maps preserve order (median Kendall τ-b {N['s2.tau.med']} between trained networks)
but hit only {N['s2.share.med']} of the target's sites at the median. Late layers of different networks are closer than early ones (median
{N['s2.late']} against {N['s2.early']} rad).</li>
<li><b>Baselines agree, Procrustes least.</b> Spearman of the 399 × 399 angles with neighbour overlap {N['s2.sp.ov']}, CKA {N['s2.sp.cka']},
exact Procrustes {N['s2.sp.proc']}.</li>
<li><b>The site rule matters more than the probe.</b> Spearman of the 23 × 23 network-level matrix: {N['s2.probe.path']} between the two probes,
{N['s2.rule.path']} between the class-token and the mean-patch rule. Reading ViTs at the mean patch token brings convnet–ViT pairs
{N['s2.rule.cv']} rad nearer at the median.</li>
</ul></div>''')
    pg.add('<h2 id="figures">Figures</h2><p class="measure">The ten figures fixed in the Stage 2 protocol, in its order. Angles in radians. A network\'s '
           'sites are indexed from 0; fractional depth is index ÷ (sites − 1).</p><ol class="toc">' + ''.join(f'<li><a href="#fig-{i}">{t}</a></li>' for i, t in [
               ('s2-excess', 'Affinity matrix of all 399 layers'), ('s2-net', 'Network-level matrices (23 × 23)'), ('s2-pairs', 'Depth-by-depth maps for nine fixed pairs'),
               ('s2-close', 'Same-site closeness within a family'), ('s2-neigh', 'Neighbour composition by depth'), ('s2-density', 'Site-density check'),
               ('s2-h2h', 'Head-to-head with the baselines'), ('s2-checks', 'Site-rule and probe checks'), ('s2-link', 'One space with Stage 1'),
               ('s2-path', 'Path picture (2-D aid)')]) + '</ol>')

    pg.figure('s2-excess', 'Affinity of every pair of layers, as excess over the permutation reference · 23 vision networks, 399 layers · inval probe',
              f'''Networks in the table order of the specification (ResNet-50s, ViT-B/16s, ViT-S/16s, then the others), each block a network's sites from
stem to readout; orange triangles mark readout sites (<code>pool</code> for ResNets and ConvNeXts, <code>out</code> for ViTs and ConvNeXts).
Stronger blue means more alike. <b>Every pair of layers is more alike than after shuffling labels (excess {N['s2.ex.min']} to {N['s2.ex.max']}); the
strongest structure is within a network (mean excess {N['s2.ex.own']}), then within a family ({N['s2.ex.fam']}), then across families
({N['s2.ex.other']}); rows and columns of the two untrained networks are the weakest ({N['s2.ex.init']}).</b>''',
              dict(nets=nets, sizes=sizes, sites=sites, z=r(EX), zmax=round(float(np.nanmax(EX)), 3), readout=readout), hoverline=True)

    pg.figure('s2-net', 'Network-level summaries of the nearest-site maps · 23 × 23 · inval probe',
              f'''Each nearest-site map takes every layer of network A (the query) to its nearest layer in B. The matrices summarise the maps; rows are
queries for the directed ones, lines separate the manifest's families, and colours are fixed per readout (angles 0.25 to 1.35 rad, stronger
blue = nearer; τ-b −1 to 1; share 0 to 1). <b>Pairs of the same family and training signal are nearest (smallest {N['s2.tt.min']} rad, median
over trained pairs {N['s2.path.med']}); the untrained rows and columns are the farthest ({N['s2.init.min']} rad or more).</b> Order is kept along the
maps between trained networks (median τ-b {N['s2.tau.med']}); the {N['s2.tau.neg']} negative values and the {N['s2.tau.und']} undefined ones (maps whose
queries all land on one site, shown blank) all involve an untrained network. Early and late: queries in the second half of
a network are nearer to the other network than queries in the first half for {N['s2.late.lt']} of trained pairs. Endpoints (pool or out) are
nearer still (median {N['s2.end.med']} rad).''', netmats,
              ctls=[dict(name='matrix', label='Matrix', kind='select', options=list(labels.items()))])

    pg.figure('s2-pairs', 'Depth-by-depth angles for nine pairs fixed in advance, with both nearest paths · inval probe',
              f'''Each map shows the angle between every site of the first network (rows) and every site of the second (columns), on one colour range
(0 to π/2 rad, stronger blue = nearer). Orange dots: for each row, the nearest column; black crosses: for each column, the nearest row.
<b>Within a family the paths run near the diagonal (ResNet-50 with labels against DINO: mean nearest angle {N['s2.m.r50-sup-tv1>r50-dino.ang']},
τ-b {N['s2.m.r50-sup-tv1>r50-dino.tau']}); across architectures they stay in order and bunch onto a few sites (ResNet-50 against DeiT ViT-B: the
ViT's 13 sites hit {N['s2.m.vitb-sup-deit>r50-sup-tv1.share']} of the ResNet's); against the untrained ResNet-50 every site maps to its first
three sites (mean {N['s2.m.r50-sup-tv1>r50-init.ang']} rad).</b> The nearest-site map preserves depth order between ResNet-18 and ResNet-101
(τ-b {N['s2.m.r18-sup-tv1>r101-sup-tv1.tau']} from 18 to 101) and between DINOv2 ViT-S and ViT-L (τ-b {N['s2.m.vits-dinov2>vitl-dinov2.tau']}). MAE's late class-token layers map back to early
DeiT layers (τ-b {N['s2.m.vitb-mae>vitb-sup-deit.tau']}); figure 8 shows that this changes under the mean-patch rule.''', dict(pairs=pairs3))

    pg.figure('s2-close', 'Same-site angle within a family, one line per pair, with that family\'s references · inval probe',
              f'''Only families whose members share a site list have a same-site comparison. One line per pair, coloured by pair type; the shaded band is
the family's adjacent-step range and the dashed and dotted lines the permutation and within-class references. <b>Median ratio to the adjacent
step, ResNet-50: both labels {N['s2.f.r50.lab']}, both label-free {N['s2.f.r50.lf']}, labels against label-free {N['s2.f.r50.mix']}, untrained
involved {N['s2.f.r50.init']}. ViT-B/16: both labels {N['s2.f.vitb.lab']}, labels against label-free {N['s2.f.vitb.mix']}, both label-free
{N['s2.f.vitb.lf']}, other data {N['s2.f.vitb.other']}, untrained involved {N['s2.f.vitb.init']}.</b> The expectation that label-recipe pairs are closer
than any pair with the untrained network holds at every ViT-B/16 site and, for ResNet-50, at every site except the stem (margin
{N['s2.lre.r50.stem']} rad). ViT-S/16 has one pair (ratio {N['s2.f.vits.mix']}) and no references of its own.''', dict(families=fams),
              ctls=[dict(name='y', label='Show', options=[('angle', 'angle (rad)'), ('ratio', 'ratio to adjacent step')])], legendline=True)

    pg.figure('s2-neigh', 'Neighbour composition by fractional depth: the 5 nearest layers outside the query\'s own network · inval probe',
              f'''Left: of each layer's 5 nearest layers in other networks, the share from the same family, from another family of the same architecture
class (convnet or ViT), and from the other class, by the query's fractional depth; black ticks are each category's share of the candidates.
Right: how many distinct networks the five come from. <b>Same-family neighbours are over-represented ({N['s2.nb.fam.lo']} to {N['s2.nb.fam.hi']}
against {N['s2.nb.fam.cand.lo']} to {N['s2.nb.fam.cand.hi']} of candidates) and the other architecture class is nearly absent until the last bin
(at most {N['s2.nb.oc.max4']} before it, {N['s2.nb.oc.last']} in it, against {N['s2.nb.oc.cand']} of candidates).</b> The five neighbours come
from {N['s2.nb.dist.lo']} to {N['s2.nb.dist.hi']} distinct networks on average, most at the shallowest depths and fewest at
fractional depth 0.6 to 0.8.''', neigh)

    pg.figure('s2-density', 'Site-density check: network-level readouts on all sites, all block outputs, and 8 block outputs per network · inval probe',
              f'''Networks have 10 to 39 sites, which changes how near a nearest site can be and the adjacent-step yardstick. The readouts were recomputed
on all block outputs (stems and readouts removed) and on 8 evenly spaced block outputs per network, with adjacent steps recomputed on each
chain. <b>The ranking of network pairs is stable across the tested site lists (Spearman of the symmetric matrices {N['s2.dn.sp.blocks']} for all sites
against all blocks, {N['s2.dn.sp.eight']} against 8 blocks, {N['s2.dn.sp.be']} for all blocks against 8 blocks; median τ-b {N['s2.dn.tau.all']},
{N['s2.dn.tau.blocks']} and {N['s2.dn.tau.eight']}), while absolute angles and neighbour composition shift: the median angle between trained networks
goes from {N['s2.dn.path.all']} to {N['s2.dn.path.eight']} rad on 8 sites, and the same-family share of neighbours is {N['s2.dn.fam.all']},
{N['s2.dn.fam.blocks']} and {N['s2.dn.fam.eight']} on the three site lists.</b> Larger angles on 8 sites are expected when fewer candidates are available.''', density)

    pg.figure('s2-h2h', 'Head-to-head: Spearman between the primary and the baselines on the network-level matrix · 23 × 23 · inval probe',
              f'''Each cell is the Spearman correlation between two pipelines' symmetric mean nearest-site matrices (253 network pairs). The table gives the
layer-level comparison (399 × 399 angles, against the primary only: the result files keep the baselines' network-level matrices and maps, not
their full layer matrices) and the other quantities. <b>Neighbour overlap and CKA order network pairs almost exactly like the primary
({N['s2.sp.ov.path']}, {N['s2.sp.cka.path']}); exact Procrustes differs most ({N['s2.sp.proc.path']}; layer level {N['s2.sp.proc']}).</b> All four agree on
each network's nearest network for most networks (Procrustes {N['s2.nn.agree.proc']}).''', h2h)
    pg.add('<details open><summary>Head-to-head table</summary>' + table(
        ['Pipeline', 'Spearman, all layer pairs', 'cross-network', 'cross-family', 'Spearman, 23 × 23', 'Median τ-b (trained)', 'Same nearest network',
         'ResNet-50 ratio, both labels', 'ResNet-50 ratio, untrained', 'ViT-B/16 ratio, untrained'], h2rows, num_cols=set(range(1, 10))) +
        '<p class="measure">Spearman columns compare each baseline with the primary. "Same nearest network" is the share of the 23 networks whose nearest network '
        'under that pipeline matches the primary\'s. Ratios are median same-site angles over the adjacent step, as in figure 4.</p></details>')

    pg.figure('s2-checks', 'Site-rule check (class token against mean patch token) and probe check (inval against c10up)',
              f'''Left: each point is a pair of networks, its symmetric mean nearest-site angle under the headline (x) against a check (y). The rule check
uses the pooled rule (channel means for convnets, mean patch token for ViTs) on the {N['s2.rule.n']} sites common to both rules (pool removed);
the probe check reruns everything on the Stage 1 CIFAR-10 images upsampled to 224 px. <b>The probe barely moves the network-level picture
(Spearman {N['s2.probe.path']}; layer level {N['s2.probe.all']}; {N['s2.probe.nnsame']} of 23 nearest networks unchanged); the site rule moves it more
(Spearman {N['s2.rule.path']}; layer level {N['s2.rule.all']}; {N['s2.rule.nnsame']} of 23 unchanged).</b> The rule mostly moves convnet–ViT pairs: under
the pooled rule they are {N['s2.rule.cv']} rad nearer at the median, ViT pairs {N['s2.rule.vv']} and convnet pairs {N['s2.rule.cc']}, so part of the gap
between architecture classes depends on the site rule. The pooled rule changes both views (channel means for convnets, the mean patch token for
ViTs), so the shift cannot be assigned to the ViT side alone. Right: the map from DeiT to MAE. MAE's class token
receives no direct loss in pretraining; with its mean patch token instead, the map sits nearer (mean angle {N['s2.mae.po.ang']} against
{N['s2.mae.st.ang']} rad), hits more of MAE's sites ({N['s2.mae.po.share']} against {N['s2.mae.st.share']}) and keeps order (τ-b {N['s2.mae.po.tau']} against
{N['s2.mae.st.tau']}). A site is flagged by the 15-NN boundary-gap check when any probe image's 15th and 16th nearest neighbours are within 1e-9 in
cosine (so its 15-neighbour set is not well defined); the filtered sensitivity repeats the nearest-site readouts with flagged sites removed. There are
{N['s2.gap.inval']} flagged sites on inval and {N['s2.gap.c10up']} on c10up, so the filtered
sensitivity equals the headline; {N['s2.gap.pooled']} sites are flagged under the pooled rule, one image each.''', checks)

    pg.figure('s2-link', 'One space with Stage 1: the 23 ResNet-20s on c10 against the 23 Stage 2 networks on c10up · labelled as mixing architecture, resolution, preprocessing and training',
              f'''The ResNet-20s (sites stem to pool) and the Stage 2 networks were embedded on the same CIFAR-10 images, at 32 px and at 224 px. The
matrix gives the directed mean nearest-site angle, averaged over the two seeds of each ResNet-20 recipe (hover for each seed). Below: the three
example maps fixed in advance, each marker a ResNet-20 site placed at its nearest pretrained site and coloured by the angle. <b>ResNet-20
classifiers are nearer to the pretrained convnets ({N['s2.l.conv.lo']} to {N['s2.l.conv.hi']} rad) than to the trained ViTs ({N['s2.l.vit.lo']} to
{N['s2.l.vit.hi']}); autoencoders are nearest to <code>{N['s2.l.ae.bestnet']}</code> ({N['s2.l.ae.best']}) and the untrained ResNet-20s to
<code>{N['s2.l.init.bestnet']}</code> ({N['s2.l.init.best']}).</b> The maps keep order: the ResNet-20's trunk walks up the pretrained network
(c10-s0 to ResNet-50: mean {N['s2.l.c10.r50']} rad; to DeiT: {N['s2.l.c10.deit']}).''', link,
              ctls=[dict(name='dir', label='Direction', options=[('to', 'ResNet-20 → pretrained'), ('from', 'pretrained → ResNet-20')])])

    pg.figure('s2-path', 'Path picture: all 399 layers by classical MDS, one polyline per network · an aid only · inval probe',
              f'''Classical MDS of the chord distances between all 399 layers; the two axes keep {N['s2.mds2']} of the squared distance (three keep
{N['s2.mds3']}). <b>Most of the geometry is off the page, so this picture is an aid; every reading above is made from full-space angles.</b>
Colour is the training signal; the open circle marks each network's first site. Pick a network to highlight it. The
<a href="embedding.html">layer map</a> draws the same layers in 3-D with four layouts, each scored against the full-space angles.''', path,
              ctls=[dict(name='highlight', label='Highlight', kind='select', options=[('none', 'no highlight')] + [(n, n) for n in nets])])

    stage_tail(pg, 2)
    return pg


# ====================================================================== shared tail: decisions, deviations

def stage_tail(pg, stage):
    N = NUM
    rows = decisions_rows()
    pg.add('<h2 id="decisions">Decisions made on the owner\'s behalf</h2><p class="measure">From the specification. Each was taken before the run; '
           'the right column is what was not done.</p>' + table(['Decision', 'Alternative'], rows))
    if stage == 2:
        pg.add(table(['Stage 2 protocol choice', 'Check run alongside'], [
            ['Site rule as stored: flattened activations for convnets, class token for ViTs', 'Pooled rule (channel means, mean patch token) on the common sites, figure 8'],
            ['All stored sites, 10 to 39 per network', 'All block outputs, and 8 block outputs per network, figure 6'],
            ['Endpoint looked up by name (<code>pool</code> or <code>out</code>)', 'Marked unavailable where a sensitivity analysis lacks it'],
            ['ImageNet-domain probe <code>inval</code> as the headline', 'The Stage 1 CIFAR-10 images at 224 px (<code>c10up</code>), figure 8'],
            ['Exact Procrustes on <code>inval</code> only; no Bures or kernel variants', 'Adding one needs a named comparison and a new cost projection']]))
    devs = spec_bullets('Deviations from the spec above')
    keep = {1: ('Joint readout statistics', 'Self-affinity tolerance', 'How the Stage 1 headline fidelities were run', 'Spend'),
            2: ('Self-affinity tolerance', 'Spend')}[stage]
    items = ''.join(f'<li><b>{esc(n)}</b> {t}</li>' for n, t in devs if n.startswith(keep))
    pg.add(f'''<h2 id="deviations">Deviations from the specification</h2>
<div class="box warn"><div class="label">Spend</div><p>Modal billed <b>${N['spend']}</b> for the pilot and both stages together, against about
${N['proj']} projected (${N['proj1']} for Stage 1, ${N['proj2']} for Stage 2): the projections counted GPU seconds only. Details in the last item below.</p></div>
<p class="measure">The deviations recorded in the specification that bear on this stage, as written there:</p><ul class="measure">{items}</ul>''')
    pg.add(f'''<h2 id="provenance">Where the numbers come from</h2><p class="measure">Result files in <a href="{REPO}/tree/main/results"><code>results/</code></a>
({'<code>c10-23.json</code>, the six <code>c10-23-half*.json</code>, and <code>c10-18</code>, <code>c100-18</code>, <code>svhn-18</code>, <code>in32-18</code>' if stage == 1 else
'<code>s2-inval.json</code>, <code>s2-c10up.json</code>, <code>s2-pooled.json</code>, <code>s2-joint.json</code>, <code>s2-checks.json</code>'}),
computed by <code>{'analyse.py' if stage == 1 else 'analyse2.py'}</code> from runs fetched with <code>modal_run.py fetch</code>. Derived numbers on this
page (per-type rates, references drawn per bar, Spearman between probes or pipelines) are computed by <code>site/build_site.py</code> from those
files. The review record of the protocol is in <a href="{REVIEWS_URL}">reviews/README.md</a>.</p>''')


# ====================================================================== overview, method, experiments index

def schematic():
    """Two networks, one site each, their walks on the probe images, and the angle between the two layer vectors."""
    def chain(y, label, hi):
        parts = [f'<text x="150" y="{y - 24}" font-size="13" font-weight="650" style="fill:var(--ink)">{label}</text>']
        names = ['stem', 'b1', 'b2', 'b3', '…', 'pool', 'out']
        for k, nm in enumerate(names):
            x = 150 + k * 46
            on = k == hi
            parts.append(f'<rect x="{x}" y="{y - 14}" width="38" height="28" rx="6" style="fill:{"var(--s1)" if on else "var(--soft)"};stroke:var(--axis)"/>'
                         f'<text x="{x + 19}" y="{y + 4}" font-size="11" text-anchor="middle" style="fill:{"#fff" if on else "var(--ink-2)"}">{nm}</text>')
            if k < len(names) - 1:
                parts.append(f'<line x1="{x + 38}" y1="{y}" x2="{x + 46}" y2="{y}" style="stroke:var(--axis)"/>')
        return ''.join(parts)

    pts = [(0, 0), (16, -10), (22, 10), (6, 18), (-14, 8), (52, -4), (66, 10), (58, 24), (44, 16)]
    edges_a = [(0, 1), (0, 2), (1, 2), (0, 4), (3, 4), (2, 3), (5, 6), (6, 7), (7, 8), (5, 8), (2, 8)]
    edges_b = [(0, 1), (0, 4), (1, 2), (2, 3), (3, 4), (0, 3), (5, 6), (6, 7), (7, 8), (5, 8), (6, 8)]

    def graph(cx, cy, edges):
        q = [(cx + 1.3 * x, cy + 1.3 * y) for x, y in pts]
        s = ''.join(f'<line x1="{q[a][0]:.1f}" y1="{q[a][1]:.1f}" x2="{q[b][0]:.1f}" y2="{q[b][1]:.1f}" style="stroke:var(--s1);stroke-width:1.6;opacity:.75"/>' for a, b in edges)
        return s + ''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6" style="fill:var(--surface);stroke:var(--ink-2);stroke-width:1.3"/>' for x, y in q)

    def fo(x, y, w, h, tex, size=15):
        return (f'<foreignObject x="{x}" y="{y}" width="{w}" height="{h}"><div xmlns="http://www.w3.org/1999/xhtml" class="fo" '
                f'style="font-size:{size}px">{tex}</div></foreignObject>')

    ang_a, ang_b = math.radians(52), math.radians(28)
    ox, oy, R = 830, 232, 120
    ax_, ay_ = ox + R * math.cos(ang_a), oy - R * math.sin(ang_a)
    bx_, by_ = ox + R * math.cos(ang_b), oy - R * math.sin(ang_b)
    arc = f'M {ox + 44 * math.cos(ang_b):.1f} {oy - 44 * math.sin(ang_b):.1f} A 44 44 0 0 0 {ox + 44 * math.cos(ang_a):.1f} {oy - 44 * math.sin(ang_a):.1f}'
    svg = f'''<svg viewBox="0 0 1000 290" role="img" aria-label="Two networks, one site each, their walks on the probe images, and the angle between the two layer vectors">
<defs><marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" style="fill:var(--ink-2)"/></marker>
<marker id="ahb" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" style="fill:var(--s1)"/></marker>
<marker id="aho" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" style="fill:var(--s2)"/></marker></defs>
<g>{''.join(f'<rect x="{18 + k * 7}" y="{112 + k * 7}" width="54" height="54" rx="5" style="fill:var(--soft);stroke:var(--axis)"/>' for k in range(3))}
<text x="58" y="208" font-size="12" text-anchor="middle">2,000 probe</text><text x="58" y="223" font-size="12" text-anchor="middle">images, shared</text>
<path d="M 100 140 C 125 140, 125 76, 145 76" style="fill:none;stroke:var(--ink-2)" marker-end="url(#ah)"/>
<path d="M 100 160 C 125 160, 125 206, 145 206" style="fill:none;stroke:var(--ink-2)" marker-end="url(#ah)"/></g>
{chain(76, 'network A', 3)}{chain(206, 'network B', 2)}
<path d="M 307 90 C 330 120, 440 92, 486 92" style="fill:none;stroke:var(--s1);stroke-width:1.4" marker-end="url(#ahb)"/>
<path d="M 261 192 C 280 150, 440 158, 486 186" style="fill:none;stroke:var(--s1);stroke-width:1.4" marker-end="url(#ahb)"/>
<text x="398" y="142" font-size="11.5" text-anchor="middle">the site's Gram matrix → its walk</text>
{graph(520, 86, edges_a)}{graph(520, 192, edges_b)}
{fo(628, 62, 150, 48, r'walk \(P^{A}\)')}{fo(628, 168, 150, 48, r'walk \(P^{B}\)')}
<text x="560" y="250" font-size="11.5" text-anchor="middle">each image steps to its near neighbours</text>
<path d="M 690 92 C 740 92, 760 120, {ax_ - 6:.0f} {ay_ + 6:.0f}" style="fill:none;stroke:var(--ink-2);stroke-dasharray:3 3"/>
<path d="M 690 196 C 740 196, 770 170, {bx_ - 8:.0f} {by_ + 6:.0f}" style="fill:none;stroke:var(--ink-2);stroke-dasharray:3 3"/>
<path d="M {ox} {oy - R} A {R} {R} 0 0 1 {ox + R} {oy}" style="fill:none;stroke:var(--axis);stroke-dasharray:4 4"/>
<line x1="{ox}" y1="{oy}" x2="{ax_:.1f}" y2="{ay_:.1f}" style="stroke:var(--s1);stroke-width:2.4" marker-end="url(#ahb)"/>
<line x1="{ox}" y1="{oy}" x2="{bx_:.1f}" y2="{by_:.1f}" style="stroke:var(--s2);stroke-width:2.4" marker-end="url(#aho)"/>
<path d="{arc}" style="fill:none;stroke:var(--ink-2);stroke-width:1.3"/>
<circle cx="{ox}" cy="{oy}" r="3" style="fill:var(--ink-2)"/>
{fo(ax_ - 20, ay_ - 40, 120, 34, r'\(z_A\)', 16)}{fo(bx_ + 8, by_ - 24, 120, 34, r'\(z_B\)', 16)}
{fo(ox + 46, oy - 50, 60, 30, r'\(\theta\)', 16)}
{fo(700, 252, 300, 34, r'unit vectors \(z = \sqrt{P/N}\)', 14)}
</svg>'''
    return (f'<figure class="schem">{svg}<figcaption>Each network is run on the same probe images and handled alone. At a site, the walk records '
            'which probe images the layer places near which; the walk becomes a unit vector, and two layers are compared by the angle between their '
            'vectors.</figcaption></figure>')


def overview():
    N = NUM
    pg = Page('index.html', 'LayerSpace', 'overview',
              'LayerSpace places every layer of many neural networks in one inner-product space, built from each layer\'s neighbourhood walk on shared probe images.')
    pg.add(f'''<div class="kicker">Research notebook · two experiments, both finished</div>
<h1>One space for the layers of many networks</h1>
<p class="lede">Each layer of each network becomes a single unit vector, built from how that layer groups 2,000 shared probe images.
All layers of all networks then sit in one inner-product space, where we can ask whether separately trained networks pass through the
same places, and at which depths.</p>
<p class="measure"><a class="cta" href="experiments/embedding.html">Open the layer map →</a> every layer of all 46 networks as a point in 3-D, with
each picture scored against the full-space angles.</p>''')
    pg.add(f'''<h2>The question</h2><div class="prose"><p>Two networks trained separately on the same kind of data often end up representing
it in similar ways. To say where, and at which depth, every layer of every network needs a coordinate in one common space. LayerSpace
builds that space from each layer's local neighbourhood structure: which probe images a layer places near which. Each network is
handled on its own; nothing is aligned, fitted or trained across networks, and only the probe images are shared. Two questions follow:
whether layers of separately trained networks at the same depth are close, measured against how far one network moves in a single site
step, and whether this local view ranks layers differently from Gram-level comparisons such as CKA and Procrustes.</p></div>''')
    pg.add('<h2>The construction</h2>' + schematic())
    pg.add(r'''<ol class="steps measure">
<li><b>Layer.</b> A (network, site) pair. Run the 2,000 probe images through the network, centre the activations at the site and scale each
image's activation to unit length; their dot products form the Gram matrix \(C\) of cosines.</li>
<li><b>Walk.</b> From \(C\), build a 2,000 × 2,000 matrix \(P\) of step probabilities in which each image steps mostly to its nearest images
(perplexity 100 per row, then made symmetric with every row and column summing to 1 and a zero diagonal).</li>
<li><b>Layer vector.</b> \(P/N\) is the probability of picking an image uniformly and taking one step, so \(z = \sqrt{P/N}\), taken entry by
entry, is a unit vector. It is built from that layer alone.</li>
<li><b>Compare.</b> The inner product of two layer vectors is their affinity; the angle between them is the distance used everywhere.</li></ol>''')
    pg.add(r'''<div class="eq">$$\theta(A,B) \;=\; \arccos\,\langle z_A, z_B\rangle \;=\; \arccos \sum_{i,j=1}^{N} \frac{\sqrt{P^{A}_{ij}\,P^{B}_{ij}}}{N}$$
<div class="where">where \(P^{A}\) and \(P^{B}\) are the walks of layers \(A\) and \(B\) on the same ordered probe of \(N = 2000\) images. \(\theta = 0\)
for identical walks and \(\pi/2\) for walks with no step in common. Readings use two yardsticks: the network's own <i>adjacent step</i> (its angle
from one site to the next) and the <i>permutation reference</i> (the mean affinity after relabelling one layer's images at random).</div></div>''')
    pg.add(f'''<h2>Experiments</h2>''' + table(['Experiment', 'Question', 'Readout', 'Status'], [
        ['<a href="experiments/stage1.html">Stage 1</a>: 23 ResNet-20s, CIFAR-10 probe',
         'Do seed twins and networks trained on other tasks, other trainers, random labels or reconstruction pass through the same places at the same depth?',
         'Same-site angle against the adjacent step; nearest site; depth and twin retrieval; nine variants and three baselines', '<span class="status">finished</span>'],
        ['<a href="experiments/stage2.html">Stage 2</a>: 23 vision networks (21 pretrained, two untrained controls), ImageNet probe',
         'Do networks of different architecture, size and training pipeline pass near each other, at which depths and in the same order?',
         'Nearest-site maps between every two networks; 23 × 23 summaries; site-rule, probe and density checks; link to Stage 1', '<span class="status">finished</span>'],
        ['<a href="experiments/embedding.html">Viewer (Image models)</a>: both stages, and all 46 networks together',
         'Where do the layers sit relative to one another, drawn in 2-D or 3-D, and how far can each picture be trusted?',
         'PCA, stress MDS, UMAP and diffusion-map layouts, each scored against full-space angles; true nearest layers on click', '<span class="status">viewer</span>']]))
    pg.add(f'''<h2>Main findings</h2><div class="findings">
<div class="finding"><div class="tag">Stage 1</div><h3>Twins sit about one site step apart in the trunk</h3><p>For ten pairs of ResNet-20s trained from two
seeds, the same-site angle is {N['s1.tw.lo']} to {N['s1.tw.hi']} times the networks' own adjacent step at b1 to b9, and {N['s1.tw.pool']} and {N['s1.tw.last']}
at pool and logits. Networks trained on other tasks sit {N['s1.oc.lo']} to {N['s1.oc.hi']} steps apart.</p></div>
<div class="finding"><div class="tag">Stage 1</div><h3>Depth is readable mainly between trained classifiers</h3><p>A twin's nearest layer is at the same site
for {N['s1.d.tw']} of queries (chance {N['s1.chance']}), {N['s1.d.oc']} across other classifier recipes. Against untrained networks it is {N['s1.d.tu']},
autoencoder against classifier {N['s1.d.ac']}, and between two untrained networks {N['s1.d.ut']}.</p></div>
<div class="finding"><div class="tag">Both stages</div><h3>The local walk ranks layer pairs like CKA</h3><p>Spearman of all layer-pair angles with the primary,
Stage 1 / Stage 2: neighbour overlap {N['s1.sp.ov']} / {N['s2.sp.ov']}, CKA {N['s1.sp.cka']} / {N['s2.sp.cka']}. Exact Procrustes is the comparison that
differs most: {N['s1.sp.proc']} / {N['s2.sp.proc']}.</p></div>
<div class="finding"><div class="tag">Stage 2</div><h3>Nearest networks share architecture and training signal</h3><p>Of {N['s2.nn.n']} trained networks,
{N['s2.nn.arch']} have a nearest network of the same architecture type and {N['s2.nn.sig']} one with the same training signal. Untrained networks are at
least {N['s2.init.min']} rad from every network; trained pairs are all within {N['s2.tt.max']}.</p></div>
<div class="finding"><div class="tag">Stage 2</div><h3>The site rule matters more than the probe</h3><p>The site rule is how a site's activations
become one vector per image: all activations flattened, a ViT's class token, or the mean over channels or patch tokens. Spearman of the 23 × 23 network-level matrix:
{N['s2.probe.path']} between the ImageNet and CIFAR-10 probes, {N['s2.rule.path']} between the class-token and mean-patch rules. With mean patch tokens,
convnet–ViT pairs sit {N['s2.rule.cv']} rad nearer at the median.</p></div>
<div class="finding"><div class="tag">Did not work</div><h3>Shortcuts and pictures</h3><p>Rank-256 truncated fidelities miss the exact angles by
{N['s1.rk.b.med']} rad (Bures) and {N['s1.rk.p.med']} rad (Procrustes) at the median. Two-dimensional MDS keeps {N['s1.mds2']} / {N['s2.mds2']} of the squared
distance, so path pictures are aids only. The joint readout over layers has no eigengap and changes under a kNN-5 meta-kernel.</p></div>
</div>''')
    ov = load('c10-23')['variants']['primary']['summary']
    pg.figure('ov-twin', 'Same-site angle in units of the adjacent step, median over pairs · Stage 1, 23 ResNet-20s · c10 probe',
              f'''Below the dashed line, two networks at a site are nearer to each other than one network is to its own neighbouring sites. Trained
twins hover at one step through the trunk and rise at the head; other classifier recipes sit higher; a trained network against an
untrained one is {N['s1.tu.lo']} to {N['s1.tu.hi']} steps away. Details in <a href="experiments/stage1.html#fig-s1-close">Stage 1, figure 2</a>.''',
              dict(sites=SITE_LAB, lines=[dict(name=f"trained twins ({ov['trained twin']['n_pairs']} pairs)", y=r(ov['trained twin']['ratio_median'])),
                                          dict(name=f"other classifier recipe ({ov['other classifier recipe']['n_pairs']} pairs)", y=r(ov['other classifier recipe']['ratio_median'])),
                                          dict(name=f"trained vs untrained ({ov['trained vs untrained']['n_pairs']} pairs)", y=r(ov['trained vs untrained']['ratio_median']))]),
              numbered=False)
    pg.add(f'''<h2>Cost and record</h2><div class="prose"><p>Everything ran on Modal on 2026-12-03 and cost <b>${N['spend']}</b> for the pilot and both
stages, against about ${N['proj']} projected; the projection counted GPU time only (details under Deviations on each experiment page). The
protocol was fixed in a <a href="{SPEC_URL}">specification</a> before each run and reviewed by a model of another family in five rounds
(three for Stage 1, two for Stage 2); every material objection was taken. The <a href="{REVIEWS_URL}">review record</a> lists them.</p></div>
<h2>Related</h2><ul class="measure">
<li><a href="{COHERENT}">CoherentModes</a>: the walk construction that LayerSpace turns into one vector per layer.</li>
<li><a href="{DEPTHEMB}">DepthEmbedding</a>: embeds images through the depth of a network; LayerSpace reads its stored Gram matrices and runs no
forward passes of its own.</li>
<li><a href="{SPEC_URL}">SPEC.md</a>: every definition, the frozen figure lists, decisions and deviations. <a href="{REPO}">Repository</a>: code, tests and
result files.</li></ul>''')
    return pg


def method():
    pg = Page('method.html', 'LayerSpace: method', 'method', 'The objects LayerSpace measures, why each choice was made, and what is and is not claimed.')
    pg.add(r'''<div class="kicker">Method</div><h1>What is measured, and why</h1>
<p class="lede">One construction, applied to each layer alone, then compared pairwise. Every definition below is the specification's;
<a href="''' + SPEC_URL + r'''">SPEC.md</a> has the full text.</p>
<h2>Objects</h2>
<div class="prose">
<h3>Layer</h3><p>A (network, site) pair. Its data is the Gram matrix \(C\) of centred, row-normalised activations on an ordered probe of
\(N = 2000\) images: \(C_{ij}\) is the cosine between images \(i\) and \(j\) at that site.</p>
<h3>Walk</h3><p>The symmetric, doubly stochastic matrix \(P\) with zero diagonal built from \(C\) by the per-point perplexity rule <code>ea100</code>:
each image's row is calibrated to perplexity 100, averaged with its transpose, then scaled by symmetric Sinkhorn iterations until every row and
column sums to 1. The final walk's perplexity differs from the target and is reported.</p>
<h3>Layer vector</h3>$$z = \sqrt{P/N}\ \text{(entrywise)} \in \mathbb{R}^{N^2}, \qquad \|z\| = 1 .$$<p>\(P/N\) is the joint distribution of a
uniformly chosen probe image and one step of its walk, so \(z\) has unit length. It is built from that layer alone, so adding a network changes
nothing already embedded.</p>
<h3>Affinity and angle</h3>$$a(A,B) = \langle z_A, z_B\rangle = \frac{1}{N}\sum_{i,j}\sqrt{P^A_{ij} P^B_{ij}} \in [0,1], \qquad \theta = \arccos a .$$
<p>The affinity is the Bhattacharyya coefficient of the two pair distributions, and \(\theta\) is half their Fisher–Rao distance in the simplex of pair
distributions. The affinity matrix over layers is positive semidefinite, so all layers sit in one inner-product space. The chord
\(\sqrt{2 - 2a}\) is used only for the 2-D pictures.</p>
<h3>Permutation reference</h3><p>The mean affinity when one layer's probe images are relabelled by a uniform random permutation. It has an exact
formula, from the sums of \(\sqrt{P_{ij}}\) off and on the diagonal, and is a reference level, not a bound. Results are shown as an excess
over it, or drawn on angle axes as the arccos of the mean affinity.</p>
<h3>Within-class reference</h3><p>The mean affinity when images are relabelled by a random permutation within each class (labels used only after
construction). Also exact. It keeps each walk's class-block weight profile, so it is the agreement retained after within-class relabelling.</p>
<h3>Adjacent-step yardstick</h3><p>For site \(l\) of a network, the mean of its own angles to sites \(l-1\) and \(l+1\) (one step at the ends). "The
same place" is read against it: a same-site angle below the two networks' average adjacent step means the networks are nearer to each other
than they are, on average, to their own neighbouring sites.</p>
<h3>Readouts</h3><ul>
<li><b>Closeness</b>: the same-site angle between two networks, and its ratio to the mean of their adjacent steps.</li>
<li><b>Nearest site</b>: for each layer of A, the nearest of B's layers and its site; <b>depth identification</b> is whether that site is the same (or
within one). It shows depth is identifiable; it does not show that networks are close.</li>
<li><b>Recipe identification</b> (Stage 1): whether a layer's nearest layer outside its own network is in its seed twin.</li>
<li><b>Network-level summaries</b> (Stage 2): mean nearest-site angle in each direction and symmetrised, Kendall τ-b of the map (order), share of
the target's sites hit, early and late halves, and the endpoint angle.</li>
<li><b>Joint readout</b> (secondary): a walk between layers instead of between images. The layer vectors are centred on the mean layer vector of the
roster, their cosines are computed from the affinity matrix, and a new perplexity walk (<code>ea10</code>) is built over layers from those cosines; its
leading eigenvectors give coordinates for every layer. Because the centring uses the roster mean, adding or removing a network changes every
layer's coordinates.</li></ul>
</div>''')
    pg.add('<h2>Variants and baselines (Stage 1)</h2><p class="measure">Each is a whole pipeline; the grid isolates one ingredient at a time. The three '
           'baselines compare Gram matrices directly and are labelled as baselines wherever they appear.</p>' + table(
        ['Name', 'Walk rule', 'Object', 'Comparison', 'Isolates'], [
            ['primary', 'ea100', '\\(P\\)', 'square root', ''],
            ['perp-30, perp-300', 'ea30, ea300', '\\(P\\)', 'square root', 'neighbourhood size'],
            ['knn-1', 'knn15', '\\(P\\)', 'square root', 'union-kNN weighting against perplexity weighting'],
            ['knn-2, knn-8', 'knn15', '\\(P^2\\), \\(P^8\\)', 'square root', 'diffusing the sparse walk'],
            ['two-step', 'ea100', '\\(P^2\\)', 'square root', 'one step against two'],
            ['Bures', 'ea100', '\\(P^2\\)', 'Bures angle (root fidelity of \\(P^2/\\mathrm{tr}\\,P^2\\))', 'square root against Bures on the same object'],
            ['baseline: CKA <span class="badge base">baseline</span>', 'none', 'doubly centred \\(C\\)', 'arccos of linear CKA', ''],
            ['baseline: Procrustes <span class="badge base">baseline</span>', 'none', '\\(G = HCH\\)', 'arccos of the root fidelity of \\(G/\\mathrm{tr}\\,G\\)', 'the path-space metric of Lange et al. on the Grams'],
            ['baseline: neighbour overlap <span class="badge base">baseline</span>', 'none', 'directed 15 nearest by \\(C\\)', 'arccos of the overlap of neighbour sets', '']]))
    pg.add('<h2>Why these choices</h2><p class="measure">The owner fixed the walk kernel (perplexity-based, on the dot product), the square-root '
           'inner product as the main one with Bures as a check, one shared probe per modality, and building every network separately. The rest was '
           'decided on the owner\'s behalf, as recorded in the specification:</p>' + table(['Decision', 'Alternative'], decisions_rows()))
    pg.add(f'''<h2>What is and is not claimed</h2><div class="prose"><ul>
<li>Claims are descriptive and about these probes, these networks and these sites. There are no significance tests; site-level and pair-level
numbers reuse the same networks and are not independent. The 11 Stage 1 twin pairs are 11 different recipes, not replicates.</li>
<li>Depth and recipe identification show that depth or a twin can be told apart; closeness is read only from angles against the adjacent step
and the references.</li>
<li>Nothing is trained on top of the networks, no labels or tasks define the kernel, and no depth alignment is applied. Labels and metadata are
used only to read results.</li>
<li>Stage 2 compares published training pipelines; differences between them are not isolated effects of their objectives.</li>
<li>Two-dimensional pictures are aids; every stated separation is backed by full-space angles. The joint readout is secondary and roster-dependent;
no primary number uses it.</li>
<li>Split-half runs measure stability under halving this probe; they are not error bars for the full-probe numbers.</li></ul></div>
<h2>Review record</h2><div class="prose"><p>The Stage 1 specification went through three rounds of review by one GPT-6.2 Astra agent told the owner's
fixed commitments and not steered: 18, then 8, then 1 material objection, all taken. Among them: the permutation level is a mean with an exact
formula, not a bound; identification rates measure identifiability, not closeness; chance levels and pair types were corrected; and the exact
Procrustes baseline had to be costed. The Stage 2 protocol had two rounds (9, then 1 material objection, all taken), which added the order
readouts (τ-b, share of sites hit), the site-density check and the endpoint-by-name rule. Two choices the reviewer flagged as the owner's are
still open: what separation counts as "the same place", and whether a jointly built meta-level map is acceptable as a secondary readout. Full
record: <a href="{REVIEWS_URL}">reviews/README.md</a>.</p></div>''')
    return pg


def experiments_index(extra=''):
    N = NUM
    pg = Page('experiments/index.html', 'LayerSpace: experiments', 'experiments', 'The two LayerSpace experiments: 23 ResNet-20s, and 23 vision networks (21 pretrained, two untrained controls).')
    pg.add(f'''<div class="kicker">Experiments</div><h1>Experiments</h1><p class="lede">Two experiments, run on 2026-12-03 with the protocol fixed in advance,
and a viewer of all their layers. Each experiment page has every figure of its frozen figure list, the decisions taken on the owner's behalf, and the
recorded deviations. A later experiment (2026-12-14) splits the layer angle by probe input and asks what an input's share tracks.</p>
<div class="cards">
<a class="card span" href="embedding.html"><div class="kicker">Viewer · both stages</div><h3>The layer map: every layer as a point</h3>
<p>All 276 Stage 1 layers, all 399 Stage 2 layers, or all 675 together, in 2-D or 3-D by PCA, stress MDS, UMAP or the diffusion map, one line per
network. Each picture shows its own fidelity to the full-space angles, and clicking a layer draws its true nearest layers.</p>
<span class="go">Open the layer map →</span></a>
<a class="card" href="stage1.html"><div class="kicker">Stage 1 · finished</div><h3>23 ResNet-20s on a CIFAR-10 probe</h3>
<p>Seed twins, eight tasks, random labels, autoencoders and untrained networks at one fixed architecture; 276 layers; nine variants of the construction
and three Gram-level baselines.</p><p><b>Result.</b> Trained twins sit about one adjacent site step apart through the trunk; depth is identified for
{N['s1.d.tw']} of twin queries and at chance against untrained networks; the local walk ranks layer pairs like CKA (Spearman {N['s1.sp.cka']}).</p>
<span class="go">Open Stage 1 →</span></a>
<a class="card" href="stage2.html"><div class="kicker">Stage 2 · finished</div><h3>23 vision networks (21 pretrained, two untrained controls) on an ImageNet probe</h3>
<p>ResNets, ConvNeXts and ViTs trained with labels, DINO, SwAV, VICReg, MAE, DINOv2/v3 or CLIP, and two untrained controls; 399 layers at 224 px.</p>
<p><b>Result.</b> Each trained network's nearest network shares its architecture type ({N['s2.nn.arch']} of {N['s2.nn.n']}) and almost always its training
signal; untrained networks are far from all; the site rule moves the picture more than the probe.</p><span class="go">Open Stage 2 →</span></a>
{extra}</div>
<p class="measure">The language-model work (documents read by language models, over layers and token positions) has its own tab:
<a href="lm.html">Viewer (LLMs)</a>.</p>''')
    return pg


# ====================================================================== layer map (embedding viewer)

EMBED_SHORT = {'s1-c10': 'Stage 1 · CIFAR-10', 's2-inval': 'Stage 2 · ImageNet', 's2-c10up': 'Stage 2 · CIFAR-10 at 224 px', 'joint': 'Joint · 46 networks'}
EMBED_LAYOUTS = [('mds', 'stress MDS'), ('umap', 'UMAP'), ('pca', 'PCA'), ('dmap', 'diffusion map')]
# the geometries a layer map can be drawn in, local to global: key -> (button label, name in text)
EMBED_GEOMS = {'ea30': ('walk, 30', 'walk (30 neighbours)'), 'ea100': ('walk, 100', 'walk (100 neighbours)'),
               'ea300': ('walk, 300', 'walk (300 neighbours)'), 'cka': ('unit-length CKA', 'unit-length CKA'),
               'cka_raw': ('raw-activation CKA', 'raw-activation CKA')}
_SVG ='<svg viewBox="0 0 16 16" aria-hidden="true">{}</svg>'
_STROKE = 'fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"'
# the view bar under the layer map: two groups (playback; view options), none of which changes a score
EMBED_VIEWBAR = (
    '<div class="embview">'
    '<div class="vgrp playback" role="group" aria-label="Walk through depth">'
    '<button type="button" class="play" aria-pressed="false" title="Reveal every network from its first site to its readout">'
    + _SVG.format('<path class="i-play" d="M4.5 2.8v10.4l8.8-5.2z"/><path class="i-pause" d="M4 3h2.8v10H4zM9.2 3H12v10H9.2z"/>')
    + '<span>Walk through depth</span></button>'
    '<input type="range" min="0" max="100" step="1" value="100" aria-label="Show sites up to this relative depth">'
    '<output class="dval">all sites</output></div>'
    '<div class="vgrp viewopts" role="group" aria-label="View options">'
    '<label class="chk"><input type="checkbox" class="hideun"> Hide untrained <span class="unn"></span></label>'
    '<button type="button" class="rot" aria-pressed="false" title="Turn the 3-D view slowly; any press on the figure stops it">'
    + _SVG.format(f'<path d="M13.3 8.6A5.4 5.4 0 1 1 11.6 3.9M12.2 1.6v2.9H9.3" {_STROKE}/>') + '<span>Rotate</span></button>'
    '<button type="button" class="expand" aria-pressed="false" title="Show the figure on the whole screen">'
    + _SVG.format(f'<path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10" {_STROKE}/>') + '<span>Expand</span></button>'
    '</div></div>')


def embed_geom(G):
    """The fields of a roster that depend on the geometry (layouts, principal components, true nearest layers)."""
    return dict(layouts={k: dict(xyz=r(v['xyz'], 3), rho=v['spearman'], nn=v['nn_overlap'], per=v['nn_per_layer']) for k, v in G['layouts'].items()},
                pca=dict(coords=r(G['pca']['coords'], 4), share=G['pca']['share'], part=G['pca']['participation'],
                         rho10=G['pca']['spearman10'], nn10=G['pca']['nn_overlap10'], subsets=G['pca']['subsets']),
                nb=[x['idx'] for x in G['neighbours']], nbt=[r(x['theta'], 3) for x in G['neighbours']])


def embed_compare(R):
    """Each geometry against the primary walk: stored rank correlations, 10-nearest overlaps and a sample of layer pairs."""
    C = R['compare']
    assert C['strata'] == ['all pairs', 'same network', 'other network'], C['strata']
    S = C['scatter']
    return dict(primary=C['primary'], rho={k: v['spearman'] for k, v in C['geoms'].items()}, nn={k: v['nn_overlap'] for k, v in C['geoms'].items()},
                per={k: v['nn_per_layer'] for k, v in C['geoms'].items()},
                pairs=dict(i=S['i'], j=S['j'], same=[int(bool(x)) for x in S['same_net']], th={k: r(v, 3) for k, v in S['theta'].items()}))


def embed_payload(E):
    """The viewer's data: one compact record per roster, from results/embed.json (rounded for the page).  The primary
    geometry's fields sit at the top level of a roster (as before geometries were added); `geoms` lists every geometry
    local to global and carries the fields of the others."""
    # Angle of the mean permutation affinity over distinct pairs. Only walks have this reference.
    refs = {}
    s1 = load('c10-23')['variants']
    for key, variant in [('ea30', 'perp-30'), ('ea100', 'primary'), ('ea300', 'perp-300')]:
        refs['s1-c10', key] = math.acos(s1[variant]['ref_perm_mean'])
    for key in ('s2-inval', 's2-c10up'):
        a = np.cos(load(key)['variants']['primary']['ref_perm_angle'])
        refs[key, 'ea100'] = math.acos(a[np.triu_indices(len(a), 1)].mean())
    dest = DOCS / 'data' / 'embed'
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for R in E['rosters']:
        nets = [x['net'] for x in R['nets']]
        prim = [G for G in R['geoms'] if G['primary']]
        assert len(prim) == 1 and prim[0]['key'] == R['compare']['primary'], R['key']
        geoms = [dict(key=G['key'], btn=EMBED_GEOMS[G['key']][0], name=EMBED_GEOMS[G['key']][1], family=G['family'], primary=bool(G['primary']),
                      **({} if G['primary'] else embed_geom(G))) for G in R['geoms']]
        for g in geoms:
            g['reference'] = refs.get((R['key'], g['key']))
            for suffix in ('u8', 'nearest.u8'):
                file = f"{R['key']}.{g['key']}.{suffix}"
                shutil.copyfile(RES / 'embed' / file, dest / file)
        out.append(dict(geoms=geoms, cmp=embed_compare(R),
            key=R['key'], title=R['title'], short=EMBED_SHORT[R['key']], n=R['n_layers'],
            nets=[dict(net=x['net'], family=x['family'], arch=x['arch'], signal=x['signal'], recipe=x['recipe'], stage=x['stage'],
                       n=sum(1 for l in R['layers'] if l['net'] == x['net'])) for x in R['nets']],
            ni=[nets.index(l['net']) for l in R['layers']], site=[l['site'] for l in R['layers']], idx=[l['index'] for l in R['layers']],
            depth=[round(l['depth'], 3) for l in R['layers']], readout=[int(bool(l['readout'])) for l in R['layers']], **embed_geom(R)))
    return dict(k=E['k_nn'], rosters=out)


def embedding():
    N = NUM
    E = load('embed')
    assert E['k_nn'] == E['n_neighbours'] == 10, 'the viewer expects the 10 true nearest layers of every layer'
    ro = {R['key']: R for R in E['rosters']}
    inv = ro['s2-inval']
    lay = inv['layouts']
    for k in ('pca', 'mds', 'umap', 'dmap'):
        for d in (2, 3):
            put(f'emb.{k}{d}.rho', lay[f'{k}{d}']['spearman'], 'f2')
            put(f'emb.{k}{d}.nn', lay[f'{k}{d}']['nn_overlap'], 'pct')
    put('emb.pca10.rho', inv['pca']['spearman10'], 'f2')
    put('emb.pca10.nn', inv['pca']['nn_overlap10'], 'pct')
    put('emb.pca3.share', sum(inv['pca']['share'][:3]), 'pct')
    shares3 = [sum(R['pca']['share'][:3]) for R in E['rosters']]
    put('emb.share3.lo', min(shares3), 'pct')
    put('emb.share3.hi', max(shares3), 'pct')
    parts = [R['pca']['participation'] for R in E['rosters']]
    put('emb.part.lo', min(parts), 'f0')
    put('emb.part.hi', max(parts), 'f0')
    put('emb.nn.max', max(v['nn_overlap'] for R in E['rosters'] for v in R['layouts'].values()), 'pct')
    nn10 = [R['pca']['nn_overlap10'] for R in E['rosters']]
    put('emb.nn10.lo', min(nn10), 'pct')
    put('emb.nn10.hi', max(nn10), 'pct')
    # the prose says stress MDS is best for distances and UMAP for neighbourhoods, in every roster and at both dimensions
    kinds = ('pca', 'mds', 'umap', 'dmap')
    for R in E['rosters']:
        for d in (2, 3):
            assert max(kinds, key=lambda k: R['layouts'][f'{k}{d}']['spearman']) == 'mds', (R['key'], d)
            assert max(kinds, key=lambda k: R['layouts'][f'{k}{d}']['nn_overlap']) == 'umap', (R['key'], d)
    # PCA axes read against layer attributes (exact: PCA coordinates are orthogonal projections of the centred layer vectors)
    P = np.array(inv['pca']['coords'])
    depth = np.array([l['depth'] for l in inv['layers']])
    arch_of = {x['net']: x['arch'] for x in inv['nets']}
    vit = np.array([arch_of[l['net']] == 'vit' for l in inv['layers']], float)
    put('emb.pc1.depth', abs(spearmanr(P[:, 0], depth)[0]), 'f2')
    put('emb.pc2.vit', abs(spearmanr(P[:, 1], vit)[0]), 'f2')
    rd = inv['readings']
    put('emb.arch.obs', rd['same_arch']['observed'], 'pct')
    put('emb.arch.cand', rd['same_arch']['candidates'], 'pct')
    put('emb.arch.t1', rd['same_arch']['by_third'][0], 'pct')
    put('emb.arch.t2', rd['same_arch']['by_third'][1], 'pct')
    put('emb.arch.t3', rd['same_arch']['by_third'][2], 'pct')
    put('emb.depth.obs', rd['depth_gap']['observed'], 'f2')
    put('emb.depth.chance', rd['depth_gap']['chance'], 'f2')
    put('emb.depth1.obs', ro['s1-c10']['readings']['depth_gap']['observed'], 'f2')
    put('emb.depth1.chance', ro['s1-c10']['readings']['depth_gap']['chance'], 'f2')
    put('emb.own.un', rd['own_net_share']['untrained'], 'pct')
    put('emb.own.tr', rd['own_net_share']['trained'], 'pct')
    put('emb.out.un', rd['nearest_outside_median']['untrained'], 'f2')
    put('emb.out.tr', rd['nearest_outside_median']['trained'], 'f2')
    put('emb.ntr', rd['n_trained'], 'int')
    put('emb.nun', rd['n_untrained'], 'int')
    put('emb.npairs', inv['n_layers'] * (inv['n_layers'] - 1) / 2, 'int')
    n_tr_nets = sum(x['signal'] != 'none' for x in inv['nets'])
    # local against global: each geometry set against the primary walk, over every roster (all vision networks)
    cka_rho = [R['compare']['geoms'][k]['spearman'][0] for R in E['rosters'] for k in ('cka', 'cka_raw')]
    cka_nn = [R['compare']['geoms'][k]['nn_overlap'] for R in E['rosters'] for k in ('cka', 'cka_raw')]
    walk_alt = [v for R in E['rosters'] for k, v in R['compare']['geoms'].items() if k.startswith('ea')]
    assert walk_alt and all({'cka', 'cka_raw'} <= set(R['compare']['geoms']) for R in E['rosters'])
    put('emb.cka.rho.lo', min(cka_rho), 'f2')
    put('emb.cka.rho.hi', max(cka_rho), 'f2')
    put('emb.cka.nn.lo', min(cka_nn), 'pct')
    put('emb.cka.nn.hi', max(cka_nn), 'pct')
    put('emb.cka.swap.lo', 1 - max(cka_nn), 'pct')
    put('emb.cka.swap.hi', 1 - min(cka_nn), 'pct')
    put('emb.walk.rho.lo', min(v['spearman'][0] for v in walk_alt), 'f3')
    put('emb.walk.nn.lo', min(v['nn_overlap'] for v in walk_alt), 'pct')
    put('emb.walk.nn.hi', max(v['nn_overlap'] for v in walk_alt), 'pct')
    walk_k = ' or '.join(sorted({k[2:] for R in E['rosters'] for k in R['compare']['geoms'] if k.startswith('ea')}, key=int))
    walk_ro = ', '.join(EMBED_SHORT[R['key']] for R in E['rosters'] if any(k.startswith('ea') for k in R['compare']['geoms']))
    assert E['rosters'][0]['compare']['primary'] == 'ea100'

    pg = Page('experiments/embedding.html', 'LayerSpace: layer map', 'map',
              'Every layer of every LayerSpace network as a point in 2-D or 3-D, by PCA, stress MDS, UMAP or a diffusion map, each scored against the full-space angles.')
    pg.add('''<div class="kicker">Viewer · Stage 1, Stage 2 and both together</div><h1>The layer map</h1>
<p class="lede">Every layer sees the same images. Layers that group those images in similar ways have a smaller angle between them.</p>''')

    gorder = [k for k in EMBED_GEOMS if any(G['key'] == k for R in E['rosters'] for G in R['geoms'])]
    top = controls_html([
        dict(name='roster', label='Networks', kind='select', default='s2-inval', options=[(R['key'], EMBED_SHORT[R['key']]) for R in E['rosters']]),
        dict(name='geom', label='Distance', default=inv['compare']['primary'], options=[(k, EMBED_GEOMS[k][0]) for k in gorder])])
    ctl1 = controls_html([
        dict(name='layout', label='Layout', default='mds', options=EMBED_LAYOUTS),
        dict(name='dims', label='View', default='2', options=[('2', '2-D'), ('3', '3-D')]),
        dict(name='colour', label='Map colour', kind='select', default='angle', options=[('angle', 'angle to chosen layer'),
            ('depth', 'relative depth'), ('arch', 'convnet or ViT'), ('signal', 'training signal'), ('family', 'architecture family'),
            ('trust', 'neighbours kept (trust)'), ('shared', 'nearest layers shared by the two geometries')])])
    ctl3 = controls_html([
        dict(name='cmp', label='Compare with', default='cka_raw', options=[(k, EMBED_GEOMS[k][0]) for k in gorder if k != 'ea100']),
        dict(name='panels', label='Panels', default='one', options=[('one', 'one map'), ('two', 'side by side')])]).replace('class="controls"', 'class="controls geobar"', 1)
    pcs =[(str(k), f'PC {k}') for k in range(1, 11)]
    ctl2 = controls_html([dict(name='pcx', label='PCA axes: x', kind='select', default='1', options=pcs),
                          dict(name='pcy', label='y', kind='select', default='2', options=pcs),
                          dict(name='pcz', label='z', kind='select', default='3', options=pcs)]).replace('class="controls"', 'class="controls pcbar"', 1)
    pg.nfig += 1
    pg.data['embed'] = embed_payload(E)
    pg.add(f'''<figure class="fig wide" id="fig-embed" data-fig="embed"><div class="ftitle"><span class="fnum">Figure {pg.nfig}.</span>Pick a layer. Every other layer is shaded by its true angle to it.</div>
{top}
<div class="embwrap">
<div class="embstrips">
<div class="embheading">The networks, drawn <span class="embcount"></span></div>
<div class="embscale"></div>
<div class="embrows"></div>
<div class="embaxis">first site → readout <span class="embkey"><b>★</b> pinned layer &nbsp; <i class="ringo"></i> nearest layer in each other network</span></div>
</div>
<div class="embmain"><div class="embheading">The same layers as a map</div>
<div class="embpanels"><div class="embpane"><div class="embptitle"></div>
<div class="plot embplot" role="img" aria-label="One point per layer, one path per network"></div><div class="embscore"></div></div>
<div class="embpane p2" hidden><div class="embptitle"></div><div class="embplot embplot2" role="img" aria-label="The same layers drawn from the compared geometry"></div><div class="embscore"></div></div></div>
</div></div>
<div class="embreading"><button type="button" aria-label="Previous site">‹</button><output></output><button type="button" class="embconfirm" hidden>Pin</button><button type="button" aria-label="Next site">›</button></div>
<figcaption>Each cell and map point is one layer, with stronger blue for smaller angles. ★ is the pinned layer; ○ marks the layer nearest to it in each other network. Each line on the map follows one network through depth.</figcaption>
<details class="embchecks"><summary>Picture options and checks</summary>
{ctl1}{ctl3}{ctl2}{EMBED_VIEWBAR}
<div class="emblegend"></div><p class="fsub embsub"></p>
<aside class="embside"><div class="embfid"></div><div class="embscree"></div><div class="embsel"></div><div class="embcmp"></div></aside>
<p class="fsub">The walk number counts image neighbours. Where available, the scale marks the angle of the mean affinity after shuffling image identities. Shading and the angle display use rounded angles. The dots and nearest layers use the original measurements.</p>
</details></figure>''')
    pg.add(r'''<div class="eq">$$z_A = \sqrt{P_A / N}\,, \qquad \theta(A,B) = \arccos\,\langle z_A, z_B\rangle$$
<div class="where">A point stands for a layer \(A\), one (network, site) pair, and its unit vector \(z_A\), built from the layer's walk \(P_A\) on
\(N = 2000\) shared probe images (<a href="../method.html">Method</a>). The angle \(\theta\) between two layer vectors, in radians, is the true
distance: every fidelity number on this page compares a picture against it.</div></div>''')

    rows_lg, groups_lg = [], []
    for R in E['rosters']:
        groups_lg.append(len(rows_lg))
        rows_lg.append([f"{EMBED_SHORT[R['key']]} ({R['n_layers']} layers)"])
        for G in R['geoms']:
            if G['primary']:
                continue
            v = R['compare']['geoms'][G['key']]
            rows_lg.append([EMBED_GEOMS[G['key']][1], *[f'{x:.3f}' for x in v['spearman']], f"{100 * v['nn_overlap']:.0f}%"])
    pg.add(f'''<h2 id="local-global">Local against global: CKA agrees with the walk on which layers are far apart, less on which are nearest</h2>
<p class="measure"><b>Over all four rosters, CKA orders layer pairs almost as the walk does (Spearman {N['emb.cka.rho.lo']} to
{N['emb.cka.rho.hi']} over all layer pairs) but replaces {N['emb.cka.swap.lo']} to {N['emb.cka.swap.hi']} of each layer's 10 nearest layers.</b>
For scale, the walk itself with {walk_k} neighbours instead of 100 keeps {N['emb.walk.nn.lo']} to {N['emb.walk.nn.hi']} of them
({walk_ro}).</p>
<p class="measure">Both start from the same table: how similar each pair of probe images is inside one layer. The walk keeps only each
image's 100 or so nearest images and compares layers by where those short steps lead, which is local structure. CKA compares the whole table at
once, and its sum over all image pairs is dominated by the large-scale arrangement, which groups of images lie far apart: global structure.
The same comparison for five language models, over layers and token positions, is in the <a href="lm.html">viewer for language models</a>.</p>''')
    pg.add(r'''<div class="eq">$$\mathrm{CKA}(A,B) = \frac{\langle \tilde K_A, \tilde K_B\rangle}{\|\tilde K_A\|\,\|\tilde K_B\|}\,, \qquad
\theta_{\mathrm{CKA}}(A,B) = \arccos\,\mathrm{CKA}(A,B)$$
<div class="where">\(\tilde K_A = H K_A H\) is layer \(A\)'s Gram matrix over the \(N\) probe images, centred (\(H\) the centring matrix), and the
inner product sums over all \(N^2\) entries. <i>Raw-activation CKA</i> is the usual linear CKA of the centred activations; <i>unit-length
CKA</i> first scales each image's centred activation to length 1, so its Gram is the cosine table the walk is built from, without the
neighbour graph.</div></div>''')
    pg.add('<p class="measure"><button type="button" class="sbs-go">Show the walk and raw-activation CKA side by side</button> The scatter under '
           "<i>Picture options and checks</i> shows each sampled pair’s angle in both geometries.</p>"
           + '<details class="measure fine"><summary>Each roster and geometry against the walk (100 neighbours)</summary>'
           + table(['Geometry', 'Spearman, all pairs', 'same network', 'other network', '10 nearest shared'], rows_lg, num_cols=(1, 2, 3, 4),
                   group_rows=tuple(groups_lg))
           + '<p>Spearman: rank correlation of the layer-pair angles with the walk with 100 neighbours, over all layer pairs, pairs within one '
             "network, and pairs between networks. 10 nearest shared: the share of each layer's 10 nearest layers that the two geometries have "
             'in common, averaged over layers.</p></details>')

    pg.add(f'''<h2>Four ways to draw the same space</h2><p class="measure">All four layouts start from the same full-space angles. The numbers are for
the Stage 2 ImageNet roster in 3-D, with 2-D in brackets. <i>Distance ranks</i> is the Spearman correlation between distance in the picture and
true angle over all {N['emb.npairs']} layer pairs; <i>neighbours kept</i> is the share of each layer's 10 nearest layers by true angle that are
also among its 10 nearest in the picture, averaged over layers.</p>''' + table(
        ['Layout', 'What it does', 'Distance ranks', 'Neighbours kept', 'Read it for'], [
            ['<b>PCA</b> (principal components)', 'Projects the layer vectors, centred on their mean, onto their leading principal axes. Linear and '
             'exact: a point is the true vector seen along those axes, so distances in the picture can only shrink. Identical to classical MDS of the '
             'chord distances.', f"{N['emb.pca3.rho']} ({N['emb.pca2.rho']})", f"{N['emb.pca3.nn']} ({N['emb.pca2.nn']})",
             'the axes themselves, and how much of the variance a view holds'],
            ['<b>Stress MDS</b> (SMACOF)', 'Moves the points to match all pairwise angles as closely as it can in the least-squares sense, starting from PCA.',
             f"{N['emb.mds3.rho']} ({N['emb.mds2.rho']})", f"{N['emb.mds3.nn']} ({N['emb.mds2.nn']})", 'which groups are far apart (best for overall distances)'],
            ['<b>UMAP</b>', "Keeps each layer's 15 nearest layers together and lets long distances go.",
             f"{N['emb.umap3.rho']} ({N['emb.umap2.rho']})", f"{N['emb.umap3.nn']} ({N['emb.umap2.nn']})",
             'who sits next to whom (best for neighbourhoods); the gaps between clusters mean little'],
            ['<b>Diffusion map</b> (the joint readout)', "The project's construction applied to layers instead of images: a walk between layers "
             '(perplexity 10), whose leading eigenvectors give the coordinates.',
             f"{N['emb.dmap3.rho']} ({N['emb.dmap2.rho']})", f"{N['emb.dmap3.nn']} ({N['emb.dmap2.nn']})", 'the walk over layers itself, not fidelity']],
        num_cols=(2, 3)).replace('class="tablewrap"', 'class="tablewrap wide-t"', 1))
    pg.add(f'''<p class="measure">PCA with all 10 stored components, which no screen can show, reaches {N['emb.pca10.rho']} and {N['emb.pca10.nn']}.
The first three components hold {N['emb.pca3.share']} of the variance ({N['emb.share3.lo']} to {N['emb.share3.hi']} across the four rosters); the
participation ratio of the spectrum, an effective number of dimensions, is {N['emb.part.lo']} to {N['emb.part.hi']}.</p>''')

    fid = [dict(key=R['key'], short=EMBED_SHORT[R['key']], n=R['n_layers'],
                pts={k: [R['layouts'][k]['spearman'], R['layouts'][k]['nn_overlap']] for k in R['layouts']},
                pca10=[R['pca']['spearman10'], R['pca']['nn_overlap10']]) for R in E['rosters']]
    pg.figure('embed-fid', 'What each picture keeps: distance ranks against neighbourhoods · all four rosters',
              f'''Each marker is one layout (open: 2-D, filled: 3-D, joined by a line), and the star is PCA with all 10 components, which no screen
can show. Further right keeps overall distances better and higher keeps nearest layers better: <b>of the drawable pictures, stress MDS is furthest
right and UMAP highest in every roster, in 2-D and in 3-D, and none keeps more than {N['emb.nn.max']} of each layer's 10 nearest layers</b> (10 principal components
keep {N['emb.nn10.lo']} to {N['emb.nn10.hi']}).''', dict(rosters=fid), legendline=True)

    pg.add(f'''<h2>What the map shows, checked in the full space</h2><p class="measure">Each reading below can be seen in the viewer, and each is
stated from the full-space angles of the Stage 2 ImageNet roster ({N['emb.ntr']} layers of {n_tr_nets} trained networks, {N['emb.nun']} layers of
two untrained ones), not from a picture. "In other networks" means among all layers of the other 22 networks.</p><div class="findings">
<div class="finding"><div class="tag">Architecture</div><h3>Convnets and ViTs take separate routes</h3><p>Of a trained layer's 10 nearest layers in
other networks, {N['emb.arch.obs']} are of its own architecture class (convnet or ViT), against {N['emb.arch.cand']} of the candidates:
{N['emb.arch.t1']} and {N['emb.arch.t2']} in the first and second thirds of depth, {N['emb.arch.t3']} in the last third. Colour by <i>convnet or
ViT</i> to see it.</p></div>
<div class="finding"><div class="tag">Depth</div><h3>Paths run side by side in depth</h3><p>A layer's 10 nearest layers in other networks are
{N['emb.depth.obs']} away in relative depth on average (0 = first site, 1 = output), against {N['emb.depth.chance']} for a random layer of another
network; {N['emb.depth1.obs']} against {N['emb.depth1.chance']} for the Stage 1 ResNet-20s. In PCA, axis 1 follows depth (Spearman
{N['emb.pc1.depth']} between a layer's PC 1 coordinate and its relative depth) and axis 2 separates ViTs from convnets ({N['emb.pc2.vit']}).</p></div>
<div class="finding"><div class="tag">Untrained</div><h3>Untrained networks keep to themselves</h3><p>{N['emb.own.un']} of an untrained layer's
10 nearest layers are in its own network, against {N['emb.own.tr']} for a trained layer. Its nearest layer in any other network is {N['emb.out.un']}
rad away at the median, against {N['emb.out.tr']} rad for a trained layer.</p></div></div>''')

    pg.add(r'''<h2>Relation to earlier work</h2><div class="prose"><p><a href="https://arxiv.org/abs/2110.14739">Williams, Kunz, Kornblith and
Linderman (NeurIPS 2021)</a> define distances between neural representations that obey the triangle inequality and then treat each representation
as a point. In mouse recordings from the Allen Brain Observatory (Neuropixels), each of 48 brain regions is a point, and the cortical layers of one
area, such as layers 2/3, 4, 5 and 6a of primary visual cortex, count as separate regions. They embed the distances approximately in a
20-dimensional Euclidean space by stress MDS (SMACOF) and draw the regions by PCA of that embedding; the regions group by anatomy. They also show
that MDS straight to two dimensions distorts the distances badly. <a href="https://arxiv.org/abs/2206.10999">Lange, Kwok, Matelsky, Wang, Rolnick
and Kording (2022)</a> treat the layers of one network as a path through such a space (angular CKA), drawn by MDS to 15 dimensions followed by PCA,
and compare the paths of ResNets and VGGs trained on CIFAR-10.</p>
<p>Both start from a table of distances, so they need an approximate Euclidean embedding before PCA. Here the layer vectors \(z\) are unit vectors
in one inner-product space and the affinity matrix is their Gram matrix, so PCA of the centred vectors is computed exactly from it (it is classical
MDS of the chords \(\sqrt{2 - 2a}\)). There is no embedding step: a PCA point is the true vector seen along two or three directions, and a picture
loses only the directions it leaves out, which the fidelity numbers measure. Angular CKA, the arccos of CKA, is also an angle between unit vectors
(normalised, centred Gram matrices), so the same exact route is open to it. The stress-MDS view here is the kind of low-dimensional embedding that
Williams et al. caution against; its scores show what it gives up.</p></div>''')

    pg.add(f'''<details class="measure fine"><summary>How the pictures were made</summary><ul>
<li>All layouts are computed from each roster's stored affinity matrix alone, by <code>analyse_embed.py</code>; no forward passes or walks.</li>
<li><b>PCA</b>: eigenvectors of \\(HaH\\), with \\(a\\) the affinity matrix and \\(H\\) the centring matrix; coordinates are the eigenvectors times the
square roots of their eigenvalues (chord units). 10 components are stored; the PCA axes selector draws any two or three of them, and the fidelity
numbers shown are computed for that choice.</li>
<li><b>Stress MDS</b>: scikit-learn SMACOF on the angle matrix, one start from the PCA coordinates, up to 1,000 iterations.</li>
<li><b>UMAP</b>: on the angle matrix as a precomputed distance, 15 neighbours, minimum distance 0.3, fixed seed.</li>
<li><b>Diffusion map</b>: the joint readout of the specification (quantity 6): cosines of the centred layer vectors, a lazy perplexity-10 walk over
layers, and its first non-constant eigenvectors times their eigenvalues.</li>
<li>Each non-PCA layout is rotated onto the PCA axes (orthogonal Procrustes, no scaling), and every picture is scaled to unit root-mean-square
radius. Neither step changes a fidelity number.</li>
<li>Fidelity: the Spearman correlation between Euclidean distance in the picture and full-space angle over all layer pairs, and the mean share of
each layer's 10 nearest layers by angle that are among its 10 nearest in the picture. The <i>trust</i> colouring shows each layer's own share.</li>
<li>The joint roster uses CIFAR-10 probe images for all 46 networks (32 px for Stage 1, upsampled to 224 px for Stage 2), so it differs from the
Stage 2 ImageNet roster in probe as well as in networks.</li></ul></details>
<p class="measure fine">Source: <a href="{REPO}/blob/main/results/embed.json"><code>results/embed.json</code></a>, written by
<code>analyse_embed.py</code> from the stored affinity matrices of the runs on the Stage 1 and Stage 2 pages.</p>''')
    return pg


# ====================================================================== main

BUILT = ''


def main():
    global BUILT
    import datetime
    BUILT = datetime.date.today().isoformat()
    spec = (ROOT / 'SPEC.md').read_text()
    m = re.search(r'gives \$(\d+\.\d\d) for the app', spec)
    NUM['spend'] = m.group(1)
    readme = (ROOT / 'README.md').read_text()
    NUM['proj'] = re.search(r'Projected about \$(\d+)', readme).group(1)
    proj = re.search(r'The projections above \(\$(\d+) to \$(\d+) for Stage 1, \$(\d+) for\s+Stage 2\)', spec)
    NUM['proj1'], NUM['proj2'] = f'{proj.group(1)} to {proj.group(2)}', proj.group(3)
    if DOCS.exists():
        shutil.rmtree(DOCS)
    (DOCS / 'assets').mkdir(parents=True)
    for f in ('site.css', 'figs.js'):
        shutil.copy(STATIC / f, DOCS / 'assets' / f)
    (DOCS / '.nojekyll').write_text('')
    import lm_page   # Stage 3 page and its viewer data (site/lm_page.py); gets this module so NUM is shared
    import pointwise_page
    pt, pt_card = pointwise_page.build(sys.modules[__name__])
    pages = [stage1(), stage2(), embedding(), lm_page.page(sys.modules[__name__]), pt]
    pages = [overview(), method(), experiments_index(pt_card)] + pages
    for p in pages:
        p.write()
    NUMBERS.write_text(json.dumps(NUM, indent=1, ensure_ascii=False) + '\n')
    text = ''.join(p.render() for p in pages)
    bad = [s for s in ('—',) if s in text]
    if bad:
        raise SystemExit(f'em-dash found in output: {bad}')


if __name__ == '__main__':
    main()
