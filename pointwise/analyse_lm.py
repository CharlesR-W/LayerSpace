"""Per-token readings of the affinity on language models: fetched run -> results/pointwise-lm-<tag>.json.

    uv run python pointwise/analyse_lm.py data/pointwise/<run> --out results/pointwise-lm-a.json

Implements the fixed analyses of SPEC_POINTWISE.md (L1-L4, L6 at the midpoint blocks).  Every score is oriented as a
dissimilarity.  Nothing here selects a site, a pair or a score after seeing results: the headline site is the
midpoint block, the headline pair list is every 160m seed pair.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

SCORES = ['walk', 'walk30', 'ov15', 'ov100', 'pnka_c', 'pnka_raw', 'proc', 'conc']
LABEL = dict(walk='walk (ea100)', walk30='walk (ea30)', ov15='15-NN overlap', ov100='100-NN overlap',
             pnka_c='PNKA, centred cosine Gram', pnka_raw='PNKA', proc='Procrustes cosine (held out)',
             conc='concentration only')


def rk(x):
    return rankdata(x)


def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    a, b = rk(x[ok]), rk(y[ok])
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else None


def partial_spearman(x, y, Z):
    """Spearman of x and y after regressing the ranks of the columns of Z out of both ranks."""
    ok = np.isfinite(x) & np.isfinite(y)
    R = np.column_stack([np.ones(ok.sum())] + [rk(z[ok]) for z in Z])
    a, b = rk(x[ok]), rk(y[ok])
    a = a - R @ np.linalg.lstsq(R, a, rcond=None)[0]
    b = b - R @ np.linalg.lstsq(R, b, rcond=None)[0]
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else None


def top_hits(score, target, k):
    """How many of the k points with the largest target are among the k with the largest score (ties by index)."""
    ok = np.isfinite(score)
    s = np.where(ok, score, -np.inf)
    a = set(np.argsort(-s, kind='stable')[:k].tolist())
    b = set(np.argsort(-target, kind='stable')[:k].tolist())
    return len(a & b)


def r2(pred, y):
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def pearson2(pred, y):
    return float(np.corrcoef(pred, y)[0, 1] ** 2)


class Run:
    def __init__(self, root):
        self.root = Path(root)
        self.cfg = json.loads((self.root / 'cfg.json').read_text())
        self.probe = np.load(self.root / 'probe.npz')
        self.pj = json.loads((self.root / 'probe.json').read_text())
        self.n = int(self.cfg['n'])
        self.names = [m['name'] for m in self.cfg['models']]
        self.tok = {m: np.load(self.root / 'acts' / m / 'token.npz') for m in self.names}
        self.info = {m: json.loads((self.root / 'acts' / m / 'info.json').read_text()) for m in self.names}
        self.stats = {m: json.loads((self.root / 'walks' / m / 'stats.json').read_text()) for m in self.names}
        self.smooth = {m: {r: np.load(self.root / 'walks' / m / f'smooth_{r}.npz') for r in self.cfg['rules']}
                       for m in self.names}
        self._pairs = {}
        self.logcount = np.log(self.probe['counts'][self.probe['cur']].astype(float))

    def pair(self, a, b):
        """npz of (a, b) in the stored order; `flip` says whether site axes must be swapped."""
        if (a, b) not in self._pairs:
            f = self.root / 'pairs' / f'{a}__{b}.npz'
            if f.exists():
                self._pairs[a, b] = (np.load(f), False)
            else:
                self._pairs[a, b] = (np.load(self.root / 'pairs' / f'{b}__{a}.npz'), True)
        return self._pairs[a, b]

    def sites(self, m):
        return self.stats[m]['n_sites']            # residual sites + out

    def scores(self, a, b, l, m=None):
        """Dissimilarity scores (dict of (N,)) between site l of a and site m of b (default the same index)."""
        m = l if m is None else m
        z, flip = self.pair(a, b)
        ix = (m, l) if flip else (l, m)
        clip = lambda v: np.clip(v.astype(np.float64), 0, 1)
        out = dict(walk=np.arccos(clip(z['b_ea100'][ix])), walk30=np.arccos(clip(z['b_ea30'][ix])),
                   ov15=1 - z['ov15'][ix].astype(float), ov100=1 - z['ov100'][ix].astype(float),
                   pnka_c=1 - z['pnka_c'][ix].astype(float), pnka_raw=1 - z['pnka_raw'][ix].astype(float))
        out['proc'] = 1 - z['proc'][ix].astype(float) if 'proc' in z.files else np.full(self.n, np.nan)
        sa = self.smooth[a]['ea100']['rowsqrt'][l].astype(float)
        sb = self.smooth[b]['ea100']['rowsqrt'][m].astype(float)
        out['conc'] = np.arccos(np.clip(sa * sb / (self.n - 1), 0, 1))
        return out

    def js(self, a, b):
        return self.pair(a, b)[0]['js'].astype(float)

    def loss(self, m):
        return self.tok[m]['loss'].astype(float)

    def entropy(self, m):
        return self.tok[m]['entropy'].astype(float)


def l1_pair(run, a, b, others, rng, sites=None):
    """L1 for one pair: per site and score, Spearman with J, partials, hits in the top decile; controls."""
    n, k = run.n, run.n // 10
    J = run.js(a, b)
    Hm = (run.entropy(a) + run.entropy(b)) / 2
    dl = np.abs(run.loss(a) - run.loss(b))
    Jmis = run.js(*others) if others else None
    Jshuf = J[rng.permutation(n)]
    S = min(run.sites(a), run.sites(b))
    rows = []
    for l in (range(S) if sites is None else sites):
        sc = run.scores(a, b, l)
        row = dict(site=l)
        for s in SCORES:
            x = sc[s]
            if not np.isfinite(x).any():
                continue
            e = dict(rho_js=spearman(x, J), rho_dloss=spearman(x, dl),
                     partial_js=partial_spearman(x, J, [Hm, run.logcount]),
                     hits_js=top_hits(x, J, k), rho_js_shuffled=spearman(x, Jshuf))
            if s != 'conc':
                e['partial_js_conc'] = partial_spearman(x, J, [sc['conc']])
            if Jmis is not None:
                e['rho_js_mismatched'] = spearman(x, Jmis)
            row[s] = e
        row['mean_angle'] = float(np.arccos(np.clip(np.cos(sc['walk']).mean(), 0, 1)))
        rows.append(row)
    return rows


def double_difference(run, seeds, sites):
    """Spearman of the contrast x_AB + x_CD - x_AC - x_BD of each score with that of J, three pairings."""
    A, B, C, D = seeds
    out = []
    for (p1, p2), (q1, q2) in [(((A, B), (C, D)), ((A, C), (B, D))), (((A, B), (C, D)), ((A, D), (B, C))),
                               (((A, C), (B, D)), ((A, D), (B, C)))]:
        cj = run.js(*p1) + run.js(*p2) - run.js(*q1) - run.js(*q2)
        rows = []
        for l in sites:
            sc = [run.scores(*p, l) for p in (p1, p2, q1, q2)]
            rows.append(dict(site=l, **{s: spearman(sc[0][s] + sc[1][s] - sc[2][s] - sc[3][s], cj) for s in SCORES}))
        out.append(dict(plus=[list(p1), list(p2)], minus=[list(q1), list(q2)], rows=rows))
    return out


def quintiles(x):
    q = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
    return np.searchsorted(q, x, side='right')


def l2_pair(run, a, b, c):
    """Disagreement of (a, b) against the loss of a third network c."""
    lc, k = run.loss(c), run.n // 10
    q = quintiles(lc)
    S = run.sites(a)
    za, _ = run.pair(a, a)
    rows = []
    for l in range(S):
        sc = run.scores(a, b, l)
        row = dict(site=l, rho={s: spearman(sc[s], lc) for s in SCORES},
                   hits={s: top_hits(sc[s], lc, k) for s in SCORES if np.isfinite(sc[s]).any()},
                   angle_by_quintile=[float(sc['walk'][q == j].mean()) for j in range(5)])
        steps = []
        for l2 in (l - 1, l + 1):
            if 0 <= l2 < S - 1 and l < S - 1:          # adjacent residual sites of a (the out site has no step)
                steps.append(np.arccos(np.clip(za['b_ea100'][l, l2].astype(float), 0, 1)))
        row['step_by_quintile'] = [float(np.mean([s[q == j].mean() for s in steps])) for j in range(5)] if steps else None
        rows.append(row)
    return dict(third=c, quintile_edges=np.quantile(lc, [0.2, 0.4, 0.6, 0.8]).tolist(), rows=rows)


def l3_model(run, a, other):
    """Motion within a: step to the next site and distance to the out site, against loss."""
    z, _ = run.pair(a, a)
    S = run.sites(a)
    la, lo = run.loss(a), run.loss(other)
    q = quintiles(lo)
    rows = []
    for l in range(S - 1):
        f = np.arccos(np.clip(z['b_ea100'][l, S - 1].astype(float), 0, 1))
        row = dict(site=l, rho_out_own=spearman(f, la), rho_out_other=spearman(f, lo),
                   out_by_quintile=[float(f[q == j].mean()) for j in range(5)])
        if l < S - 2:
            m = np.arccos(np.clip(z['b_ea100'][l, l + 1].astype(float), 0, 1))
            row.update(rho_step_own=spearman(m, la), rho_step_other=spearman(m, lo),
                       step_by_quintile=[float(m[q == j].mean()) for j in range(5)])
        rows.append(row)
    return dict(other=other, rows=rows)


def l4_model(run, a):
    """Loss as a function on the walk: leave-one-out neighbour averages per site, with references."""
    la, H = run.loss(a), run.entropy(a)
    cur = run.probe['cur']
    tot, cnt = np.bincount(cur, weights=la), np.bincount(cur)
    others = cnt[cur] - 1
    tokmean = np.where(others > 0, (tot[cur] - la) / np.maximum(others, 1), (la.sum() - la) / (run.n - 1))
    out = dict(entropy=dict(rho=spearman(H, la), pearson2=pearson2(H, la)),
               same_token_mean=dict(rho=spearman(tokmean, la), r2=r2(tokmean, la), pearson2=pearson2(tokmean, la),
                                    share_with_other=float((others > 0).mean())), rules={})
    lperm = la[np.random.default_rng(run.cfg['seed'] + 1).permutation(run.n)]     # as drawn in the walks unit
    for r in run.cfg['rules']:
        sm = run.smooth[a][r]
        out['rules'][r] = [dict(site=l, r2=r2(sm['loss'][l], la), rho=spearman(sm['loss'][l], la),
                                pearson2=pearson2(sm['loss'][l], la),
                                r2_perm=r2(sm['loss_perm'][l], lperm), rho_perm=spearman(sm['loss_perm'][l], lperm),
                                rho_entropy=spearman(sm['entropy'][l], H),
                                same_cur=float(sm['same_cur'][l].mean()), same_nxt=float(sm['same_nxt'][l].mean()),
                                same_prev=float(sm['same_prev'][l].mean()))
                           for l in range(run.sites(a))]
    return out


def cross_predict(run, a, b):
    """Walks of a predicting the loss of b and J(a, b); and the reverse."""
    z, flip = run.pair(a, b)
    ka, kb = ('smB', 'smA') if flip else ('smA', 'smB')
    J = z['js'].astype(float)
    out = {}
    for who, key, tgt in ((a, ka, b), (b, kb, a)):
        lt = run.loss(tgt)
        nm = f'{key}_loss' + ('B' if key == 'smA' else 'A')
        out[f'{who}->{tgt}'] = [dict(site=l, loss_r2=r2(z[nm][l], lt), loss_rho=spearman(z[nm][l], lt),
                                     js_r2=r2(z[f'{key}_js'][l], J), js_rho=spearman(z[f'{key}_js'][l], J))
                                for l in range(len(z[nm]))]
    return out


def bootstrap(run, a, b, l, rng, draws=1000):
    """Bootstrap over tokens (walks held fixed) of Spearman with J for each score at one site."""
    J, sc = run.js(a, b), run.scores(a, b, l)
    out = {}
    idx = rng.integers(0, run.n, (draws, run.n))
    for s in SCORES:
        if not np.isfinite(sc[s]).any():
            continue
        v = [spearman(sc[s][i], J[i]) for i in idx]
        out[s] = [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    dv = [spearman(sc['walk'][i], J[i]) - spearman(sc['pnka_raw'][i], J[i]) for i in idx]
    out['walk_minus_pnka_raw'] = [float(np.quantile(dv, 0.025)), float(np.quantile(dv, 0.975))]
    return out


def examples(run, a, b, c, l, k=12):
    """The k tokens of largest walk disagreement at site l, and k from the bottom, with their contexts."""
    vocab = run.pj['vocab']
    sc, J = run.scores(a, b, l), run.js(a, b)
    ids, clen = run.probe['ids'], run.probe['ctx_len']

    def one(i):
        ctx = ''.join(vocab[t] for t in ids[i, max(1, clen[i] - 25):clen[i] - 1])
        return dict(i=int(i), context=ctx, cur=vocab[run.probe['cur'][i]], nxt=vocab[run.probe['nxt'][i]],
                    angle=float(sc['walk'][i]), js=float(J[i]), loss_a=float(run.loss(a)[i]),
                    loss_b=float(run.loss(b)[i]), loss_c=float(run.loss(c)[i]), subset=str(run.probe['subset'][i]))
    order = np.argsort(-sc['walk'])
    return dict(top=[one(i) for i in order[:k]], bottom=[one(i) for i in order[-k:]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    run = Run(args.root)
    rng = np.random.default_rng(0)
    res = dict(run=Path(args.root).name, n=run.n, probe={k: v for k, v in run.pj.items() if k != 'vocab'},
               labels=LABEL, scores=SCORES,
               models={m: dict(info=run.info[m], n_sites=run.sites(m),
                               site_stats=[{k: s[k] for k in ('perplexity', 'rows_off_target', 'dup_rows', 'sinkhorn_err',
                                                             'zero_share')} for s in run.stats[m]['rules']['ea100']])
                       for m in run.names})
    seeds = [m for m in run.names if m.startswith('160m-s')]
    pairs = list(itertools.combinations(seeds, 2))
    mid = (run.sites(seeds[0]) - 2) // 2                      # midpoint block: site 6 of residual sites 0..12
    res['midpoint'] = mid
    res['l1'] = {}
    for a, b in pairs:
        rest = tuple(s for s in seeds if s not in (a, b))
        res['l1'][f'{a}|{b}'] = l1_pair(run, a, b, rest if len(rest) == 2 else None, rng)
    if len(seeds) == 4:
        res['double_difference'] = double_difference(run, seeds, range(run.sites(seeds[0])))
    res['l2'] = {f'{a}|{b}': l2_pair(run, a, b, next(s for s in seeds if s not in (a, b))) for a, b in pairs}
    res['l3'] = {a: l3_model(run, a, seeds[(i + 1) % len(seeds)]) for i, a in enumerate(seeds)}
    res['l4'] = {m: l4_model(run, m) for m in run.names}
    res['cross'] = {f'{a}|{b}': cross_predict(run, a, b) for a, b in pairs[:1]}
    res['bootstrap_mid'] = {f'{a}|{b}': bootstrap(run, a, b, mid, rng) for a, b in pairs[:1]}
    a, b = pairs[0]
    res['examples'] = examples(run, a, b, seeds[2], mid)
    sc = run.scores(a, b, mid)
    res['scatter'] = dict(pair=[a, b], site=mid, walk=np.round(sc['walk'], 4).tolist(),
                          pnka_raw=np.round(sc['pnka_raw'], 4).tolist(), js=np.round(run.js(a, b), 5).tolist(),
                          loss_c=np.round(run.loss(seeds[2]), 4).tolist())
    # other sizes, the untrained pair, and between sizes at the midpoint blocks
    res['other_pairs'] = {}
    for a, b in [('70m-s1', '70m-s2'), ('410m-s1', '410m-s2'), ('160m-init0', '160m-init1'), ('160m-s1', '160m-init0')]:
        if a in run.names and b in run.names:
            res['other_pairs'][f'{a}|{b}'] = l1_pair(run, a, b, None, rng)
    res['init_vs_trained_js'] = None
    if '160m-init0' in run.names:
        Jt = run.js(*pairs[0])
        res['init_vs_trained_js'] = [dict(site=l, **{s: spearman(v, Jt) for s, v in
                                                     run.scores('160m-init0', '160m-init1', l).items()})
                                     for l in range(run.sites('160m-init0'))]
    res['between_sizes'] = {}
    for a, b in [('70m-s1', '160m-s1'), ('160m-s1', '410m-s1'), ('70m-s1', '410m-s1')]:
        if a in run.names and b in run.names:
            la, lb = (run.sites(a) - 2) // 2, (run.sites(b) - 2) // 2
            sc, J = run.scores(a, b, la, lb), run.js(a, b)
            res['between_sizes'][f'{a}|{b}'] = dict(sites=[la, lb], **{
                s: dict(rho_js=spearman(v, J), hits_js=top_hits(v, J, run.n // 10))
                for s, v in sc.items() if np.isfinite(v).any()})
    Path(args.out).write_text(json.dumps(res))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
