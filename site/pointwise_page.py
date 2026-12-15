"""The per-input readings page (experiments/pointwise.html): built from results/pointwise-*.json by build_site.main().

`build(B)` takes the build_site module so that numbers go through its `put` and the page uses its furniture.
Headline numbers come from probe B (confirmation) when results/pointwise-lm-b.json exists, otherwise from probe A.
"""
import math

import numpy as np

SHOWN = [('walk', 'walk angle (this construction)', 0), ('pnka_raw', 'PNKA', 1), ('proc', 'Procrustes, held out', 2), ('ov15', '15-nearest-neighbour overlap', 3)]


def site_ticks(n):
    """Tick labels for a GPT-NeoX model with n sites: embedding, after each block, and the next-token distribution."""
    nb = n - 2
    return ['emb'] + [str(k) for k in range(1, nb)] + [f'{nb}*', 'out']


def mmm(vals):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return (None, None, None) if not v else (float(np.mean(v)), float(min(v)), float(max(v)))


def by_site(rows_per_unit, get):
    """rows_per_unit: list (units) of list (sites); returns mean, lo, hi lists over units at each site."""
    out = [mmm([get(u[k]) for u in rows_per_unit]) for k in range(len(rows_per_unit[0]))]
    return [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]


def lm_summary(A, PH):
    """The numbers the prose quotes, from one probe's result files."""
    pairs = list(A['l1'])
    L1 = [A['l1'][p] for p in pairs]
    mid, n = A['midpoint'], len(L1[0])
    out, last = n - 1, n - 2
    S = dict(n=A['n'], mid=mid, nsites=n, pairs=len(pairs))
    for s in ('walk', 'pnka_raw', 'proc', 'ov15'):
        m, lo, hi = by_site(L1, lambda row: (row.get(s) or {}).get('rho_js'))
        S[f'rho.{s}'] = (m, lo, hi)
        S[f'hits.{s}'] = by_site(L1, lambda row: (row.get(s) or {}).get('hits_js'))[0]
        S[f'part.{s}'] = by_site(L1, lambda row: (row.get(s) or {}).get('partial_js'))[0]
        S[f'dd.{s}'] = by_site([d['rows'] for d in A['double_difference']], lambda row: row.get(s))
    S['shuf.max'] = max(abs(row[s]['rho_js_shuffled']) for u in L1 for row in u for s in ('walk', 'pnka_raw') if row.get(s))
    S['mism.mid'] = float(np.mean([u[mid]['walk']['rho_js_mismatched'] for u in L1 if u[mid]['walk'].get('rho_js_mismatched') is not None]))
    S['dd.maxabs.inner'] = max(abs(d['rows'][k][s]) for d in A['double_difference'] for k in range(last) for s, _, _ in SHOWN
                               if d['rows'][k].get(s) is not None)
    S['budget'] = A['n'] // 10
    S['ph'] = {q: ([row['walk'][q]['mean'] for row in PH['rows']], [row['walk'][q]['min'] for row in PH['rows']],
                   [row['walk'][q]['max'] for row in PH['rows']]) for q in ('rho_loss', 'partial_loss_entropy', 'rho_entropy', 'rho_multiplicity')}
    S['ph.pnka'] = [row['pnka_raw']['rho_loss']['mean'] for row in PH['rows']]
    seeds = [m for m in A['l4'] if m.startswith('160m-s')]
    rules = [A['l4'][m]['rules']['ea100'] for m in seeds]
    S['r2'] = by_site(rules, lambda row: row['r2'])
    S['r2.perm'] = by_site(rules, lambda row: row['r2_perm'])
    init = [A['l4'][m]['rules']['ea100'] for m in A['l4'] if 'init' in m]
    S['r2.init'] = by_site(init, lambda row: row['r2']) if init else None
    S['ent.p2'] = float(np.mean([A['l4'][m]['entropy']['pearson2'] for m in seeds]))
    S['r2.best'] = {size: max(row['r2'] for m in A['l4'] if m.startswith(size + '-s') for row in A['l4'][m]['rules']['ea100'][:-1])
                    for size in ('70m', '160m', '410m') if any(m.startswith(size + '-s') for m in A['l4'])}
    S['loss'] = {m: A['models'][m]['info']['mean_loss'] for m in A['models']}
    return S


def overlap_svg():
    """Illustration with made-up numbers: one token's step distributions in two networks and their overlap."""
    pa = [.30, .25, .15, .10, .08, .06, .04, .02]
    pb = [.05, .28, .20, .02, .20, .05, .15, .05]
    ov = [math.sqrt(a * b) for a, b in zip(pa, pb)]
    b = sum(ov)
    W, x0, bw, gap, H = 760, 250, 34, 12, 54
    rows = [('Network A: where one step from token i lands', pa, 'var(--s1)'), ('Network B: the same token, same candidates', pb, 'var(--s2)'),
            ('Overlap of the two, term by term: √(A × B)', ov, 'var(--s3)')]
    parts = [f'<svg viewBox="0 0 {W} 292" role="img" aria-label="Illustration of the per-input overlap" style="width:100%;max-width:{W}px;height:auto;font-family:var(--sans)">']
    for k, (lab, p, col) in enumerate(rows):
        base = 78 + k * 78
        parts.append(f'<text x="{x0 - 16}" y="{base - 22}" font-size="13" text-anchor="end" style="fill:var(--ink)">{lab.split(": ")[0]}</text>'
                     f'<text x="{x0 - 16}" y="{base - 6}" font-size="11.5" text-anchor="end" style="fill:var(--ink-2)">{lab.split(": ")[1]}</text>'
                     f'<line x1="{x0 - 6}" y1="{base}" x2="{x0 + 8 * (bw + gap)}" y2="{base}" style="stroke:var(--axis)"/>')
        for j, v in enumerate(p):
            h = v / .30 * H
            x = x0 + j * (bw + gap)
            parts.append(f'<rect x="{x}" y="{base - h:.1f}" width="{bw}" height="{h:.1f}" rx="2" style="fill:{col}"/>'
                         f'<text x="{x + bw / 2}" y="{base - h - 4:.1f}" font-size="10.5" text-anchor="middle" style="fill:var(--ink-2)">{v:.2f}</text>')
    xe = x0 + 8 * (bw + gap) + 14
    parts.append(f'<text x="{x0 + 4 * (bw + gap) - gap / 2}" y="262" font-size="11.5" text-anchor="middle" style="fill:var(--ink-2)">eight other probe tokens '
                 f'(in the experiment: 3,999)</text>')
    parts.append(f'<text x="{xe}" y="206" font-size="13" style="fill:var(--ink)">sum = b = {b:.2f}</text>'
                 f'<text x="{xe}" y="224" font-size="13" style="fill:var(--ink)">angle = arccos b</text>'
                 f'<text x="{xe}" y="242" font-size="13" font-weight="650" style="fill:var(--ink)">= {math.degrees(math.acos(b)):.0f}°</text>')
    parts.append(f'<text x="{W - 6}" y="286" font-size="11" text-anchor="end" style="fill:var(--ink-2)">illustration, made-up numbers</text></svg>')
    return ''.join(parts)


def build(B):
    put, load, r, Page, table, RES = B.put, B.load, B.r, B.Page, B.table, B.RES
    have_b = (RES / 'pointwise-lm-b.json').exists() and (RES / 'pointwise-lm-posthoc-b.json').exists()
    have_ft = (RES / 'pointwise-lm-ft.json').exists()
    SA = lm_summary(load('pointwise-lm-a'), load('pointwise-lm-posthoc-a'))
    SB = lm_summary(load('pointwise-lm-b'), load('pointwise-lm-posthoc-b')) if have_b else None
    S, tag = (SB, 'B') if have_b else (SA, 'A')
    V, VD = load('pointwise-vision'), load('pointwise-vision-dd')
    mid, n = S['mid'], S['nsites']
    out, last = n - 1, n - 2
    xt = site_ticks(n)
    xlab = 'layer'
    ticks = (f'Horizontal axis, here and below: emb = the embedding; 1 to {last} = the residual stream after that block ({last}* is taken after the '
             'final layer norm); out = the next-token distribution itself.')

    # ---------------------------------------------------------------- numbers
    N = {}

    def P(key, value, kind='f2'):
        N[key] = put('pt.' + key, value, kind)
        return N[key]

    P('n', S['n'], 'int'); P('budget', S['budget'], 'int'); P('chance', S['budget'] / 10, 'int'); P('pairs', S['pairs'], 'int')
    P('mid', mid, 'int'); P('last', last, 'int')
    for s in ('walk', 'pnka_raw', 'proc'):
        P(f'rho.mid.{s}', S[f'rho.{s}'][0][mid]); P(f'hits.mid.{s}', S[f'hits.{s}'][mid], 'f0')
        P(f'part.last.{s}', S[f'part.{s}'][last])
        P(f'dd.last.{s}', S[f'dd.{s}'][0][last])
    for s in ('walk', 'pnka_raw'):
        P(f'rho.out.{s}', S[f'rho.{s}'][0][out]); P(f'hits.out.{s}', S[f'hits.{s}'][out], 'f0'); P(f'dd.out.{s}', S[f'dd.{s}'][0][out])
    P('dd.mid.proc', S['dd.proc'][0][mid]); P('dd.mid.walk', S['dd.walk'][0][mid])
    hw = [h for h in S['hits.walk'][:last]]
    P('hits.walk.lo', min(hw), 'f0'); P('hits.walk.hi', max(hw), 'f0')
    P('rho.mid.lo', S['rho.walk'][1][mid]); P('rho.mid.hi', S['rho.walk'][2][mid])
    P('dd.inner', S['dd.maxabs.inner']); P('shuf', S['shuf.max']); P('mism.mid', S['mism.mid'])
    ph = S['ph']
    late = max(range(1, last + 1), key=lambda k: -ph['rho_loss'][0][k])
    P('late', late, 'int'); P('loss.late', ph['rho_loss'][0][late]); P('loss.emb', ph['rho_loss'][0][0])
    P('loss.pnka.late', S['ph.pnka'][late])
    P('pl.lo', min(ph['partial_loss_entropy'][0][:last + 1])); P('pl.hi', max(ph['partial_loss_entropy'][0][:last + 1]))
    P('ent.lo', min(ph['rho_entropy'][0][:last + 1])); P('ent.hi', max(ph['rho_entropy'][0][:last + 1]))
    P('mult.emb', ph['rho_multiplicity'][0][0]); P('mult.3', ph['rho_multiplicity'][0][3]); P('mult.9', ph['rho_multiplicity'][0][9])
    r2 = S['r2'][0]
    kbest = max(range(last + 1), key=lambda k: r2[k])
    P('r2.emb', r2[0]); P('r2.best', r2[kbest]); P('r2.bestk', kbest, 'int'); P('r2.perm', float(np.mean(S['r2.perm'][0][:last + 1])))
    P('ent.p2', S['ent.p2'])
    for size, v in S['r2.best'].items():
        P(f'r2.{size}', v)
    if S['r2.init']:
        P('r2.init', max(S['r2.init'][0][:last + 1]))
    dd = VD['double_difference']
    for m in ('ea100', 'ea30', 'knn15', 'knn100', 'cka'):
        P(f'v.dd.{m}', dd[m]['mean']); P(f'v.pos.{m}', dd[m]['share_positive'], 'pct'); P(f'v.raw.{m}', VD['raw'][m]['mean'])
    pc = VD['paired_vs_ea100']['cka']
    P('v.pair.share', pc['share_walk_larger'], 'pct'); P('v.pair.diff', pc['mean_diff']); P('v.pair.lo', pc['loo_net_min']); P('v.pair.hi', pc['loo_net_max'])
    P('v.contrasts', VD['n_contrasts'], 'int'); P('v.pairs', VD['n_pairs'], 'int'); P('v.nets', len(VD['nets']), 'int'); P('v.n', V['n_images'], 'int')
    c10 = V['stage1']['pairs'][0]
    assert (c10['a'], c10['b']) == ('c10-s0', 'c10-s1')
    P('v.c10.loss', c10['L2']['by_measure']['ea100']['spearman'][-1]); P('v.c10.js', c10['L1']['ea100']['spearman'][-1])
    P('v.c10.part', c10['L1']['ea100']['partial_entropy'][-1])

    # ---------------------------------------------------------------- figures
    def ser(name, col, trip, **kw):
        return dict(name=name, col=col, y=r(trip[0]), lo=r(trip[1]), hi=r(trip[2]), **kw)

    main = dict(height=380, panels=[
        dict(title='Raw: does the per-token score rise with how differently the two seeds predict?', xt=xt, xlab=xlab,
             ylab='rank correlation with prediction difference', yrange=[-0.5, 0.65],
             series=[ser(lab, col, S[f'rho.{s}']) for s, lab, col in SHOWN], hlines=[dict(y=0)]),
        dict(title='Pair-specific part only (double difference over four seeds)', xt=xt, xlab=xlab,
             ylab='rank correlation of the double differences', yrange=[-0.5, 0.65],
             series=[ser(lab, col, S[f'dd.{s}']) for s, lab, col in SHOWN], hlines=[dict(y=0, text='no pair-specific signal', at=0.3)])])
    tracks = dict(height=360, legendEach=True, panels=[
        dict(title="With the loss of a third seed on the token", xt=xt, xlab=xlab, ylab='rank correlation with the walk angle', yrange=[-1, 0.35],
             series=[ser('loss', 1, ph['rho_loss']), ser('loss, at equal prediction entropy', 2, ph['partial_loss_entropy'], dash='dash')],
             hlines=[dict(y=0)]),
        dict(title='With two properties of the token alone', xt=xt, xlab=xlab, ylab='rank correlation with the walk angle', yrange=[-1, 0.35],
             series=[ser('prediction entropy (mean of the two seeds)', 4, ph['rho_entropy']),
                     ser('copies of the same token in the probe', 6, ph['rho_multiplicity'])], hlines=[dict(y=0)])])
    smooth_series = [ser("average loss of the token's neighbours", 0, S['r2']),
                     ser('same, neighbours assigned at random', 6, S['r2.perm'], dash='dot')]
    if S['r2.init']:
        smooth_series.append(ser('same, untrained network', 7, S['r2.init'], dash='dash'))
    smooth = dict(height=360, panels=[dict(title='Share of the variance of per-token loss explained', xt=xt, xlab=xlab, ylab='R² (leave-one-out)',
                                           yrange=[-0.12, 0.45], series=smooth_series,
                                           hlines=[dict(y=0), dict(y=round(S['ent.p2'], 3), text="the model's own prediction entropy (squared correlation)", at=0.2, dash='dot')])])
    vm = [('ea100', 'walk'), ('ea30', 'walk, tighter neighbourhoods'), ('knn15', '15-NN overlap'), ('knn100', '100-NN overlap'), ('cka', 'pointwise CKA')]
    vision = dict(height=340, nolegend=True, panels=[dict(
        title=f'Pair-specific signal at the last layer of {N["v.nets"]} ImageNet classifiers', xt=[lab for _, lab in vm], xlab='per-image measure', tickangle=-20,
        ylab='rank correlation of the double differences', yrange=[-0.12, 0.35],
        series=[dict(name='mean, 5th to 95th percentile of the contrasts', col=0, eb=True, y=r([dd[m]['mean'] for m, _ in vm]),
                     lo=r([dd[m]['q05'] for m, _ in vm]), hi=r([dd[m]['q95'] for m, _ in vm]))], hlines=[dict(y=0, text='no pair-specific signal', at=2.6)])])

    # ---------------------------------------------------------------- page
    pg = Page('experiments/pointwise.html', 'LayerSpace: reading a layer angle one input at a time', 'experiments',
              'Does the per-input share of the angle between two layers mark the inputs on which two networks behave differently? Mostly not.')
    def fig(fid, data, title, caption):
        pg.figure(fid, title, caption, data)

    status = ('Numbers are from the confirmation probe (B); the exploratory probe (A) is tabulated at the end.' if have_b else
              'Numbers are from the exploratory probe (A). The confirmation probe (B), a disjoint set of documents with the analysis unchanged, is queued on Modal; '
              'treat every number here as provisional until it lands.')
    pg.add(f'''<div class="kicker">Experiment · per-input readings · 2026-12-14</div>
<h1>Split by input, a layer angle does not say where two networks behave differently</h1>
<p class="lede">LayerSpace compares two layers by how each arranges one shared set of inputs (the probe): which inputs it places near which. The angle between
two layers is an average over those inputs. If an input's share of the angle marked the inputs on which the two networks predict differently, or the ones they
get wrong, the comparison would double as a tool for finding them. In four training seeds of a 160M-parameter language model it does not:
below the last block the share follows properties of the token, not of the pair of networks. At the last layer of ImageNet classifiers a small pair-specific
signal exists, and the walk carries more of it than pointwise CKA or neighbour overlap.</p>
<div class="box note"><div class="label">Status</div><p>{status} The protocol was fixed and reviewed before any number was computed; three later additions are
marked "added afterwards".</p></div>

<h2>1. The layer angle is an average of per-input overlaps</h2>
<figure class="fig"><div class="ftitle"><span class="fnum">Illustration.</span> One token's share of the angle between two layers</div>
<div class="plot-static">{overlap_svg()}</div>
<figcaption>Each network turns the probe into a random walk: from token <i>i</i>, one step lands on token <i>j</i> with a probability that is high when the
network represents the two alike. The token's overlap <i>b</i> is 1 when the two networks give it the same neighbours with the same weights, and 0 when they
share none.</figcaption></figure>
<div class="eq">$$\\cos\\theta(A,B)=\\frac1N\\sum_{{i=1}}^{{N}} b_i,\\qquad b_i=\\sum_{{j}}\\sqrt{{P^A_{{ij}}\\,P^B_{{ij}}}},\\qquad \\varphi_i=\\arccos b_i$$
<div class="where">\\(P^A\\), \\(P^B\\): the two layers' walks on the same \\(N\\) probe inputs; \\(\\theta\\): the layer angle used on the rest of this site;
\\(\\varphi_i\\): the per-input angle studied here. Nothing is fitted.</div></div>

<h2>2. Below the last block, the per-token angle does not find the tokens on which two seeds predict differently</h2>''')
    fig('pt-main', main, f'Per-token score against per-token prediction difference, by layer, for {N["pairs"]} pairs of language-model seeds',
              f'''One line per score; the point is the mean over the {N["pairs"]} pairs of four Pythia-160M seeds (left) or over the three ways of pairing them up (right), the band is
the range. Probe: {N["n"]} token positions from the Pile validation set, one per document. Prediction difference: the Jensen-Shannon divergence between the two
seeds' next-token distributions at that token. PNKA and held-out Procrustes are existing per-input comparisons and neighbour overlap is the simplest one (definitions under "What was run"); every score is
signed so that larger means "the two seeds represent this token more differently". {ticks} <b>Left:</b> below block {N["last"]}
the correlation is negative: tokens the two seeds represent more differently are the ones they predict <i>more</i> alike. <b>Right:</b> once everything that
belongs to the token rather than to the pair is cancelled, nothing is left until block {N["last"]}; the largest value at any earlier layer, for any score, is
{N["dd.inner"]}. The last column compares the next-token distributions themselves, so its agreement with the prediction difference is by construction.''')
    pg.add(f'''<p class="measure">The double difference, with the four seeds called A, B, C and D:</p>
<div class="eq">$$D_i=\\varphi_i(A,B)+\\varphi_i(C,D)-\\varphi_i(A,C)-\\varphi_i(B,D)$$
<div class="where">The right panel correlates \\(D_i\\) with the same combination of prediction differences, over tokens. Anything that depends only on the token
(how common it is, how predictable) or on one network enters with a plus and a minus and cancels; what remains is specific to which two networks are compared.</div></div>
<div class="box result"><div class="label">The test fixed in advance</div><p>At block {N["mid"]}, the middle of the network, take the {N["budget"]} tokens with the
largest per-token score and count how many are among the {N["budget"]} tokens with the largest prediction difference. Chance is {N["chance"]}. The walk angle
finds {N["hits.mid.walk"]}, PNKA {N["hits.mid.pnka_raw"]}, held-out Procrustes {N["hits.mid.proc"]}. Scored on the next-token distributions instead, the walk
angle finds {N["hits.out.walk"]} and PNKA {N["hits.out.pnka_raw"]}. No pass mark was set in advance; the comparison is with chance and between scores.
Counts a little off chance are not evidence of a pair-specific signal: over the layers below the last block the walk angle's count runs from
{N["hits.walk.lo"]} to {N["hits.walk.hi"]}, on both sides of chance, and the pair-specific part in Figure 1 at block {N["mid"]} is
{N["dd.mid.walk"]} for the walk angle and {N["dd.mid.proc"]} for held-out Procrustes.</p></div>
<p class="measure">Two references show what the left panel would look like with nothing there: shuffling the prediction differences over tokens gives
correlations within {N["shuf"]} of zero, and replacing them by the prediction difference of the <i>other</i> two seeds gives {N["mism.mid"]} at block
{N["mid"]}, the same as the pair's own ({N["rho.mid.walk"]}; range over pairs {N["rho.mid.lo"]} to {N["rho.mid.hi"]}). The second is the point: the left panel's
signal does not belong to the pair.</p>

<h2>3. What the per-token angle follows instead: how crowded the token's neighbourhood is, then how confident the prediction is</h2>''')
    fig('pt-tracks', tracks, 'What the walk angle between two seeds correlates with, by layer (added afterwards)',
              f'''Mean and range over the {N["pairs"]} seed pairs. <b>Left:</b> tokens that a third seed finds harder have <i>smaller</i> angles (orange), but the relation
vanishes among tokens of equal prediction entropy (green, dashed: partial rank correlation between {N["pl.lo"]} and {N["pl.hi"]} at every layer). <b>Right:</b>
in the first blocks the angle is set by how many copies of the same token the probe holds ({N["mult.emb"]} at the embedding, {N["mult.3"]} after block 3,
{N["mult.9"]} after block 9); later it follows prediction entropy ({N["ent.lo"]} to {N["ent.hi"]}). Both are properties of the token that any pair of seeds
shares, which is why the double difference in Figure 1 removes them. These quantities were chosen after seeing Figure 1, so read them as description.''')
    pg.add(f'''<p class="measure">The likely mechanism, not tested here: a token with many near-identical neighbours (a comma among {N["n"]} positions, or a position where the
next token is nearly certain) has many equally good neighbours, and which of them each seed happens to favour is arbitrary, so overlap is low for reasons
unrelated to behaviour.</p>

<h2>4. A token's neighbours do predict its loss, but less well than the model's own uncertainty</h2>''')
    init_txt = f' and in an untrained network (at most {N["r2.init"]})' if 'r2.init' in N else ''
    sizes_txt = ', '.join(f'{N[f"r2.{s}"]} for the {s.upper()} model' for s in ('70m', '410m') if f'r2.{s}' in N)
    fig('pt-smooth', smooth, 'Predicting a token\'s loss from the losses of its neighbours in one layer of the same network',
              f'''For each token, the prediction is the average loss of the other tokens weighted by the walk's step probabilities from it; the token's own loss is never
used. Mean and range over the four seeds. The share of variance explained rises from {N["r2.emb"]} at the embedding to {N["r2.best"]} after block
{N["r2.bestk"]}, against about {N["r2.perm"]} with neighbours assigned at random{init_txt}. The dotted line is what the model's own output already gives: the
squared correlation of loss with its prediction entropy, {N["ent.p2"]}. Best layer of the other sizes: {sizes_txt}.''')
    pg.add(f'''<p class="measure">So loss is a fairly smooth function on the walk graph of the later layers, and a different seed's walk predicts it as well as the network's own.
That is a property a tool could use (for example, to spread a label measured on a few tokens to the rest), but for loss itself the model's stated
uncertainty is the stronger and cheaper predictor.</p>

<h2>5. At the last layer of image classifiers there is a small pair-specific signal, and the walk carries the most of it</h2>''')
    fig('pt-vision', vision, f'The double difference of Figure 1, at the last layer before the classifier of {N["v.nets"]} supervised ImageNet networks (added afterwards)',
              f'''One marker per way of scoring an image; {N["v.contrasts"]} contrasts (every set of four networks, paired up three ways), {N["v.n"]} probe images,
prediction difference as before. "Tighter neighbourhoods" is the walk calibrated to about 30 effective neighbours instead of 100; the overlaps are the share of an image's 15 or 100 nearest neighbours that two layers have in common. The walk gives {N["v.dd.ea100"]} on average and is positive in {N["v.pos.ea100"]} of contrasts; pointwise CKA gives
{N["v.dd.cka"]} ({N["v.pos.cka"]} positive) and 15-nearest-neighbour overlap {N["v.dd.knn15"]}. Without the double difference the same correlations are
{N["v.raw.ea100"]}, {N["v.raw.cka"]} and {N["v.raw.knn15"]}: most of the raw signal is "hard images are represented differently by everyone". The contrasts
share networks, so the bars (5th to 95th percentile of the contrasts) describe spread, not a confidence interval. Compared on the same contrasts, the walk's
value is the larger of the two in {N["v.pair.share"]} of them against pointwise CKA, by {N["v.pair.diff"]} on average, and by {N["v.pair.lo"]} to
{N["v.pair.hi"]} when any one of the {N["v.nets"]} networks is left out.''')
    pg.add(f'''<p class="measure">This agrees with the language models: a per-input signal specific to the pair shows up only next to the output. In two ResNet-20s trained on
CIFAR-10 from different seeds, the per-image walk angle at the logits correlates {N["v.c10.js"]} with the prediction difference and {N["v.c10.loss"]} with a
third network's loss, but only {N["v.c10.part"]} with the prediction difference among images of equal prediction entropy. <b>The sign differs between the two settings:</b> in image classifiers
uncertain inputs have <i>larger</i> angles, in the language model <i>smaller</i> ones (Figure 2), so "angle marks hard inputs" is not a rule that transfers.</p>''')
    if have_ft:
        ft_section(B, pg, P, N, xt, fig)
    else:
        pg.add('''<h2>6. Known-answer test: queued</h2><p class="measure">A fine-tuning test with a known answer is queued on Modal: fine-tune one seed on a single
source of the Pile (GitHub, PubMed abstracts or StackExchange) and ask whether the per-token angle between the model and its fine-tuned copy picks out the probe
tokens from that source. It has not run, so nothing is claimed from it.</p>''')
    pg.add(f'''<div class="box"><div class="label">Interpretation</div>
<p><b>What does not work.</b> Using a token's share of the layer angle to find where two networks differ in behaviour, at any layer below the last block. PNKA,
held-out Procrustes and neighbour overlap fail the same test in these models, so the failure is not particular to this construction.</p>
<p><b>How far this reaches.</b> One language-model family at one size for the main test (four seeds, {N["n"]} tokens), ten image classifiers for Figure 4,
and one fine-tuning comparison on one seed (Figure 5). The fine-tunes did not improve the model, so finding where a network got <i>better</i> is untested.</p>
<p><b>What does work, without the walk.</b> Between a model and a fine-tuned copy of it, per-token differences in the inner layers point at the copy's training data. A plain cosine of activation vectors does this best; the walk angle is not needed, and across seeds, where it would be, nothing works as predicted.</p>
<p><b>What the measurements leave open.</b> The walk as a graph on which functions of the input (loss, a probe label) are smooth, and pair-specific
comparison near the output, where the walk did better than the pointwise alternatives on image classifiers. Whether either beats a simpler tool on a task
someone already cares about is not shown here.</p></div>

<details class="fine"><summary>What was run</summary>
<p><b>Networks.</b> Pythia language models released with several training seeds (PolyPythias): four seeds of the 160M model, two each of the 70M and 410M
models, and two untrained 160M networks. Mean loss on the probe: {min(v for k, v in S['loss'].items() if k.startswith('160m-s')):.2f} to
{max(v for k, v in S['loss'].items() if k.startswith('160m-s')):.2f} nats per token for the 160M seeds. Image models: the ten supervised ImageNet networks and the
CIFAR-10 ResNet-20s of the two earlier experiments.</p>
<p><b>Probe.</b> {N["n"]} token positions, one per document of the Pile validation set, each seen with its preceding context. The exploratory probe (A) and
the confirmation probe (B) use disjoint documents.</p>
<p><b>Layers.</b> The residual stream after the embedding and after each block (the last one after the final layer norm), and the square root of the
next-token distribution as a final "layer". Walks are built as on the Method page, calibrated to about 100 effective neighbours per token.</p>
<p><b>Scores compared.</b> The walk angle \\(\\varphi_i\\); PNKA (Kolling et al., 2023): the cosine between the token's rows of the two layers'
centred similarity matrices; held-out Procrustes: rotate one layer onto the other with a rotation fitted on other tokens, then the cosine between the
token's two vectors; and the share of the token's 15 nearest neighbours that the two layers have in common. The last three are negated so that larger means
more different.</p>
<p><b>Fixed in advance</b> (and reviewed by a second model before any number existed): the scores, the middle block as the headline layer, the
{N["budget"]}-token budget, the double difference, the shuffled and mismatched references, and two probes. <b>Added afterwards:</b> Figure 2, the image-model
double difference in Figure 4, and the fine-tuning test.</p>
<p><b>Related work.</b> PNKA (Kolling, Speicher, Nanda, Toneva and Gummadi, 2023) proposed a per-input representational similarity and reported that inputs
with low scores are more often misclassified; this page applies their kind of question to the walk and adds the double difference.</p></details>''')
    if have_b:
        pg.add(replication_table(table, SA, SB))
    card = (f'''<a class="card" href="pointwise.html"><div class="kicker">Per-input readings · probe {tag}</div><h3>Does an input's share of the layer angle mark where two networks differ?</h3>
<p>The angle between two layers is an average over probe inputs. Four seeds of a 160M language model on {N["n"]} tokens, ten ImageNet classifiers on
{N["v.n"]} images, against PNKA, Procrustes and neighbour overlap.</p><p><b>Result.</b> Not below the last block: with token-level effects cancelled the
correlation with prediction difference is at most {N["dd.inner"]}. At the last layer of ImageNet classifiers it is {N["v.dd.ea100"]} for the walk and
{N["v.dd.cka"]} for pointwise CKA.</p><span class="go">Open the per-input readings →</span></a>''')
    return pg, card


def replication_table(table, SA, SB):
    mid, n = SA['mid'], SA['nsites']
    out, last = n - 1, n - 2
    rows = []
    for lab, get in ((f'Walk angle vs prediction difference, block {mid} (rank correlation)', lambda S: S['rho.walk'][0][mid]),
                     (f'Walk angle hits in the token budget, block {mid}', lambda S: S['hits.walk'][mid]),
                     ('Largest double-difference correlation below the last block, any score', lambda S: S['dd.maxabs.inner']),
                     (f'Double difference, walk, block {last}', lambda S: S['dd.walk'][0][last]),
                     ('Double difference, walk, next-token distribution', lambda S: S['dd.walk'][0][out]),
                     ('Walk angle vs third-seed loss at equal entropy, largest magnitude', lambda S: max(abs(v) for v in S['ph']['partial_loss_entropy'][0][:last + 1])),
                     ("Loss explained by neighbours' loss, best layer (R²)", lambda S: max(S['r2'][0][:last + 1]))):
        rows.append([lab, f'{get(SA):.2f}', f'{get(SB):.2f}'])
    return ('<details class="fine" open><summary>The two probes side by side</summary>'
            + table(['Quantity', 'Probe A (exploratory)', 'Probe B (confirmation)'], rows, num_cols=(1, 2)) + '</details>')


def ft_valid(e):
    """The rule in SPEC_POINTWISE.md: loss on the fine-tune's own subset falls, and by more than on the other tokens."""
    g = e['loss_gain']
    return g['on'] > 0 and g['on'] > g['off']


def ft_pick(FT):
    """Contrasts by learning rate, and the first whose two fine-tunes both pass ft_valid (None if none does)."""
    cs = sorted(FT['contrast'], key=lambda c: FT['finetunes'][c['plus']]['spec']['lr'])
    ok = [c for c in cs if ft_valid(FT['finetunes'][c['plus']]) and ft_valid(FT['finetunes'][c['minus']])]
    return cs, (ok[0] if ok else None)


FT_SHOWN = [('walk', 'walk angle', 0), ('pnka_raw', 'PNKA', 1), ('proc', 'Procrustes', 2), ('ov15', '15-NN overlap', 3), ('actcos', 'activation cosine', 7)]


def ft_data(B, FT, c, xt):
    """Figure data for the fine-tuning test, from one contrast of results/pointwise-lm-ft.json."""
    f1, f2 = FT['finetunes'][c['plus']], FT['finetunes'][c['minus']]
    panels = []
    for key, title, scores in (('direct', 'Each fine-tuned copy against the model it started from', FT_SHOWN),
                               ('via_ref', 'Each fine-tuned copy against a different seed, never fine-tuned', FT_SHOWN[:4])):
        panels.append(dict(title=title, xt=xt, xlab='layer', ylab='share of token pairs ordered correctly (AUC)', yrange=[0.1, 1.02],
                           series=[dict(name=lab, col=col, y=B.r([row.get(s) for row in c[key]]), **(dict(dash='dash') if s == 'actcos' else {})) for s, lab, col in scores],
                           hlines=[dict(y=0.5, **(dict(text='chance', at=0.2) if key == 'direct' else {})),
                                   dict(y=round(c['js_auc'], 3), text='same test, scoring a token by how much the predictions changed', at=0.36, dash='dot')]))
    return dict(height=400, legendEach=True, panels=panels)


def ft_section(B, pg, P, N, xt, fig):
    FT = B.load('pointwise-lm-ft')
    cs, ok = ft_pick(FT)
    c = ok or cs[0]
    f1, f2 = FT['finetunes'][c['plus']], FT['finetunes'][c['minus']]
    n = len(c['direct'])
    blocks = range(1, n - 1)                       # residual-stream sites after a block; not the embedding, not the output

    def best(cc, key, s):
        return max(cc[key][k][s] for k in blocks)

    P('ft.n1', f1['members'], 'int'); P('ft.n2', f2['members'], 'int'); P('ft.steps', f1['spec']['steps'], 'int')
    for tag, f in (('1', f1), ('2', f2)):
        P(f'ft.rise.on.{tag}', -f['loss_gain']['on']); P(f'ft.rise.off.{tag}', -f['loss_gain']['off'])
    P('ft.js', c['js_auc'])
    for s, _, _ in FT_SHOWN:
        P(f'ft.best.{s}', best(c, 'direct', s))
    via = [c['via_ref'][k][s] for k in blocks for s, _, _ in SHOWN]
    P('ft.via.lo', min(via)); P('ft.via.hi', max(via))
    P('ft.via.walk.lo', min(c['via_ref'][k]['walk'] for k in blocks)); P('ft.via.walk.hi', max(c['via_ref'][k]['walk'] for k in blocks))
    others = [x for x in cs if x is not c]
    more = ''
    if others:
        o = others[0]
        P('ft.o.walk', best(o, 'direct', 'walk')); P('ft.o.actcos', best(o, 'direct', 'actcos')); P('ft.o.js', o['js_auc'])
        more = (f' At three times the learning rate the picture is the same: {N["ft.o.walk"]} for the walk angle, {N["ft.o.actcos"]} for the cosine, '
                f'{N["ft.o.js"]} for the change in predictions.')
    viamore = ''
    if others:
        P('ft.o.via.walk.lo', min(others[0]['via_ref'][k]['walk'] for k in blocks))
        viamore = f'; {N["ft.o.via.walk.lo"]} at three times the learning rate'
    first = ''
    if (B.RES / 'pointwise-lm-ft-first.json').exists():
        F0 = B.load('pointwise-lm-ft-first')
        e0 = F0['finetunes'][F0['contrast'][0]['plus']]
        P('ft.first.on', -e0['loss_gain']['on']); P('ft.first.off', -e0['loss_gain']['off'])
        first = (f' A first attempt at ten times this learning rate with no warmup damaged the model on its first step '
                 f'(loss up {N["ft.first.on"]} nats on its own tokens, {N["ft.first.off"]} on the rest) and is not used.')
    s1, s2 = 'GitHub code', 'PubMed abstracts'
    assert (f1['spec']['subset'], f2['spec']['subset']) == ('Github', 'PubMed Abstracts')
    valid = ok is not None
    pg.add(f"""<h2>6. A fine-tuned copy differs from its base most on tokens from its training data; a plain cosine shows this best, and across seeds no score does</h2>
<p class="measure">A case with a known answer and a shared starting point. Take one seed and continue training it for {N["ft.steps"]} small steps on {s1};
separately, do the same on {s2}. For each probe token, score how differently the base model and each copy represent it, and subtract one copy's score
from the other's. If the scores localise what fine-tuning touched, the difference should be positive on the probe's {N["ft.n1"]} {s1} tokens and negative on
its {N["ft.n2"]} {s2} tokens (Figure 5).</p>
<div class="box"><div class="label">Not the test that was planned</div><p>The plan was to find the tokens on which fine-tuning <i>improved</i> the model, and
the rule written down before the run was that a fine-tune counts only if loss falls on its own source. {"It did." if valid else "It did not."} The models were
already trained on this data, and {N["ft.steps"]} small-batch steps made them slightly worse: loss rose {N["ft.rise.on.1"]} nats on the {s1} copy's own tokens
({N["ft.rise.off.1"]} on the rest) and {N["ft.rise.on.2"]} on the {s2} copy's ({N["ft.rise.off.2"]} on the rest).{first} What follows is therefore a
description of where two copies with known training data differ, not a test of finding improvements.</p></div>""")
    fig('pt-ft', ft_data(B, FT, c, xt),
        f'Telling {s1} tokens from {s2} tokens by which fine-tuned copy represents them more differently, by layer (added afterwards)',
        f"""Vertical axis: over all pairs of one {s1} token and one {s2} token, the share in which the {s1} token has the larger value of
score(reference, {s1} copy) minus score(reference, {s2} copy); 1 is perfect, 0.5 is chance. <b>Left:</b> the reference is the model both copies started from,
so the layers share coordinates and a token's two activation vectors can be compared directly by their cosine. Best layer: {N["ft.best.actcos"]} for that cosine,
{N["ft.best.proc"]} for Procrustes, {N["ft.best.walk"]} for the walk angle, {N["ft.best.pnka_raw"]} for PNKA.{more} <b>Right:</b> the reference is a different
seed, where a direct cosine is not available and a coordinate-free score is needed: no score is consistently above chance (the highest value at any layer is
{N["ft.via.hi"]}), and the walk angle is reversed in the middle blocks (down to {N["ft.via.walk.lo"]}{viamore}). That direction was not predicted and is not explained here. Dotted line: the same test with a token scored by how far each copy's next-token distribution moved from the base model's, {N["ft.js"]}, which is
<i>below</i> chance: each copy's predictions moved less on its own source than elsewhere, while its inner layers moved more. One seed, one pair of sources.""")
    pg.add(f"""<p class="measure">So per-token comparison of representations is informative when the two networks share coordinates, and there the simplest
score does best; the walk angle is close behind ({N["ft.best.walk"]} against {N["ft.best.actcos"]}) but adds nothing. Across seeds, the case the walk exists
for, no score points at the training data reliably.</p>""")
