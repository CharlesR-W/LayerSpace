"""Stage 3 (SPEC_LM.md): measured quantities and viewer data for one language-model roster.

    uv run --group embed python analyse_lm.py data/lm-<roster>-<lmrun> [--no-layouts]

Reads the fetched run (space/*.npz, walks/*/stats.json, roster.json, points_*.npz, local/local.npz) and writes
results/lm/<roster>.json (grids, summaries, layouts) and results/lm/<roster>.<geometry>.u8 (the full angle matrix of
the two viewer geometries, strict upper triangle row by row, one byte per pair: angle = byte / 255 * pi / 2).

Points are (model m, site l, position t), index m * S * T + l * T + (t - 1).  All angles in radians.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

import analyse_embed as AE

ROOT = Path(__file__).parent
GEOMS = [  # file, key, label, family; ordered local -> global
    ('perp-15', 'ea15', 'walk, 15 neighbours', 'walk'),
    ('primary', 'ea50', 'walk, 50 neighbours (primary)', 'walk'),
    ('perp-150', 'ea150', 'walk, 150 neighbours', 'walk'),
    ('cka', 'cka', 'CKA, unit-length activations', 'cka'),
    ('cka_raw', 'cka_raw', 'CKA, raw activations', 'cka'),
]
PRIMARY, VIEW = 'ea50', ('ea50', 'cka', 'cka_raw')   # geometries with layouts and a shipped matrix
COLLAPSE, OFF_TARGET, K = 1e-3, 0.05, 10


def angle(a):
    a = (a + a.T) / 2
    th = np.arccos(np.clip(a, -1, 1))
    np.fill_diagonal(th, 0)
    return th


def grid(th, M, S, T):
    return th.reshape(M, S, T, M, S, T)


def steps(th, a, M, S, T):
    """Layer step (M, S-1, T), token step (M, S, T-1), and the cosine between the two step chords (M, S-1, T-1)."""
    g, ga = grid(th, M, S, T), grid(a, M, S, T)
    m = np.arange(M)[:, None, None]
    l, t = np.arange(S)[None, :, None], np.arange(T)[None, None, :]
    lay = g[m, l[:, :-1], t, m, l[:, 1:], t]
    tok = g[m, l, t[:, :, :-1], m, l, t[:, :, 1:]]
    l0, t0 = l[:, :-1], t[:, :, :-1]
    a_up, a_right, a_diag = ga[m, l0, t0, m, l0 + 1, t0], ga[m, l0, t0, m, l0, t0 + 1], ga[m, l0 + 1, t0, m, l0, t0 + 1]
    nu, nv = 2 - 2 * a_up, 2 - 2 * a_right
    with np.errstate(invalid='ignore', divide='ignore'):
        cos = (a_diag - a_up - a_right + 1) / np.sqrt(nu * nv)
    cos[(nu < 1e-9) | (nv < 1e-9)] = np.nan
    return lay, tok, cos


def collapsed_sites(th, M, S, T):
    """(M, S) bool: every position of the site is one state (all pairwise angles below COLLAPSE)."""
    g = grid(th, M, S, T)
    return np.array([[g[m, l, :, m, l, :].max() < COLLAPSE for l in range(S)] for m in range(M)])


def reps(col, M, S, T):
    """(M, S, T) bool: one representative per state (position 1 of a collapsed site)."""
    r = np.ones((M, S, T), bool)
    for m, l in zip(*np.nonzero(col)):
        r[m, l, 1:] = False
    return r


def nearest(th, M, S, T, col, ok):
    """Depth correspondence and neighbour offsets between the two models.  `ok` (M, S, T): points on target."""
    g = grid(th, M, S, T)
    out = dict(same_t_site=[], same_t_angle=[], tau=[], free_site=[], free_pos=[], off_site=[], off_pos=[], chance_site=[], chance_pos=[],
               same_pos_share=[], unresolved_share=[])
    rp = reps(col, M, S, T)
    for m in range(M):
        o = 1 - m
        b = np.stack([g[m, :, t, o, :, t] for t in range(T)], 1)                  # (S, T, S'): same position
        b = np.where(ok[o].T[None], b, np.inf)                                    # candidates on target only
        out['same_t_site'].append(b.argmin(2))
        out['same_t_angle'].append(b.min(2))
        taus = [kendalltau(np.arange(S)[ok[m][:, t]], b[ok[m][:, t], t].argmin(1))[0] for t in range(T) if ok[m][:, t].sum() > 2]
        out['tau'].append(float(np.nanmean(taus)) if taus else None)
        f = np.where((rp[o] & ok[o])[None, None], g[m, :, :, o], np.inf).reshape(S, T, S * T)   # position free, one per state
        order = np.argsort(f, 2, kind='stable')[:, :, :K]
        ls, ts = order // T, order % T
        res = ~col[o][ls]                                                         # neighbour has a position of its own
        dl = np.abs(ls - np.arange(S)[:, None, None])
        dt = np.where(res, np.abs(ts - np.arange(T)[None, :, None]), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out['free_site'].append(ls[:, :, 0])
            out['free_pos'].append(np.where(res[:, :, 0], ts[:, :, 0], -1))
            out['off_site'].append(float(dl[ok[m]].mean()))
            out['off_pos'].append(float(np.nanmean(dt[ok[m]])))
            cand_l, cand_t = np.nonzero(rp[o] & ok[o])
            out['chance_site'].append(float(np.abs(cand_l[None] - np.arange(S)[:, None]).mean()))
            cr = ~col[o][cand_l]
            out['chance_pos'].append(float(np.abs(cand_t[cr][None] - np.arange(T)[:, None]).mean()))
            first_res = res[:, :, 0] & ok[m]
            out['same_pos_share'].append(float((ts[:, :, 0] == np.arange(T)[None])[first_res].mean()) if first_res.any() else None)
            out['unresolved_share'].append(float((~res[:, :, 0])[ok[m]].mean()))
    return out


def knn_sets(th, cand, k=K):
    """Indices of the k nearest candidate points of every point (itself excluded)."""
    d = np.where(cand[None], th, np.inf)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, 1, kind='stable')[:, :k]


def strata(M, S, T, keep, rng, n=60000):
    """Index pairs by stratum (subsampled), among kept points."""
    idx = np.arange(M * S * T).reshape(M, S, T)
    out = {}
    i, j = np.triu_indices(T, 1)
    a = idx[:, :, i].ravel(), idx[:, :, j].ravel()
    out['same site, other position'] = a
    i, j = np.triu_indices(S, 1)
    out['same position, other site'] = idx[:, i, :].ravel(), idx[:, j, :].ravel()
    i = rng.integers(0, S * T, 4 * n), rng.integers(0, S * T, 4 * n)
    out['other model'] = idx[0].ravel()[i[0]], idx[1].ravel()[i[1]]
    res = {}
    for k, (p, q) in out.items():
        ok = keep.ravel()[p] & keep.ravel()[q]
        p, q = p[ok], q[ok]
        sel = rng.permutation(len(p))[:n]
        res[k] = (p[sel], q[sel])
    return res


def layouts(a, th, rp, ref=None):
    """PCA / stress MDS / UMAP of the representative points, copied to the points they stand for; scored as in
    analyse_embed.  `ref`: PCA coordinates of the primary geometry, to which every layout is rotated."""
    from sklearn.manifold import MDS
    import umap
    flat = rp.ravel()
    ix = np.nonzero(flat)[0]
    M, S, T = rp.shape
    owner = np.arange(M * S * T).reshape(M, S, T).copy()
    for m in range(M):
        for l in range(S):
            if not rp[m, l].all():
                owner[m, l, :] = owner[m, l, 0]
    back = np.searchsorted(ix, owner.ravel())
    au, tu = a[np.ix_(ix, ix)], th[np.ix_(ix, ix)]
    n = len(ix)
    H = np.eye(n) - 1 / n
    w, V = np.linalg.eigh(H @ ((au + au.T) / 2) @ H)
    w, V = w[::-1], V[:, ::-1]
    pos = np.clip(w, 0, None)
    pca = V[:, :AE.N_PCA] * np.sqrt(pos[:AE.N_PCA])
    true_nn = AE.knn_sets(tu, K)
    out = dict(share=np.round(pos[:AE.N_PCA] / pos.sum(), 4).tolist(), participation=round(float(pos.sum() ** 2 / (pos ** 2).sum()), 1), lay={})
    target = pca if ref is None else ref[ix]
    for d in (2, 3):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mds = MDS(d, dissimilarity='precomputed', n_init=1, max_iter=300, eps=1e-5, random_state=0).fit(tu, init=pca[:, :d]).embedding_
            um = np.asarray(umap.UMAP(n_components=d, metric='precomputed', n_neighbors=15, min_dist=0.3, random_state=0).fit_transform(tu), float)
        for name, X in (('pca', pca[:, :d]), ('mds', mds), ('umap', um)):
            X = X - X.mean(0)
            if name != 'pca' or ref is not None:
                X = AE.procrustes_to(X, target)
            X = np.round(AE.unit_scale(X), 3)
            rho, per = AE.fidelity(X, tu, true_nn)
            out['lay'][f'{name}{d}'] = dict(xyz=X[back].tolist(), rho=round(rho, 3), nn=round(float(per.mean()), 3))
    out['pca_full'] = pca[back]
    return out


def local_check(z, th, M, S, T):
    """Quantity 7: fixed-t blocks under the position-specific subset, random subsets and the fixed probe."""
    P = M * S
    iu = np.triu_indices(P, 1)
    g = grid(th, M, S, T)
    res = {}
    for key in ('affinity', 'cka'):
        A = z[key]                                                 # (T, R, P, P); subset 0 is the top-ranked one
        R = A.shape[1]
        rows = dict(top_fixed=[], rand_fixed=[], top_rand=[], rand_rand=[], site_agree_top=[], site_agree_rand=[])
        for t in range(T):
            fixed = g[:, :, t, :, :, t].reshape(P, P)
            sub = [angle(A[t, k]) for k in range(R)]
            sp = lambda x, y: float(spearmanr(x[iu], y[iu])[0])
            win = lambda x: x[:S, S:].argmin(1)
            rows['top_fixed'].append(sp(sub[0], fixed))
            rows['rand_fixed'].append(float(np.mean([sp(s, fixed) for s in sub[1:]])))
            rows['top_rand'].append(float(np.mean([sp(sub[0], s) for s in sub[1:]])))
            rows['rand_rand'].append(sp(sub[1], sub[2]) if R > 2 else None)
            rows['site_agree_top'].append(float((win(sub[0]) == win(fixed)).mean()))
            rows['site_agree_rand'].append(float(np.mean([(win(s) == win(fixed)).mean() for s in sub[1:]])))
        res[key] = {k: dict(mean=round(float(np.mean(v)), 3), per_t=np.round(v, 3).tolist()) for k, v in rows.items() if v[0] is not None}
    return res


def rnd(x, nd=3):
    """Nested lists rounded; NaN and inf become None."""
    x = np.asarray(x, float)
    out = np.round(x, nd).astype(object)
    out[~np.isfinite(x)] = None
    return out.tolist()


def clean(x):
    """JSON-safe copy: non-finite floats become None."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def main(run_dir, do_layouts=True):
    d = Path(run_dir)
    roster = json.loads((d / 'roster.json').read_text())
    name, T, N = roster['roster'], roster['T'], roster['N']
    A, TH = {}, {}
    for f, key, _, _ in GEOMS:
        if (d / 'space' / f'{f}.npz').exists():
            z = np.load(d / 'space' / f'{f}.npz')
            A[key], nets, sizes = z['value'].astype(float), [str(x) for x in z['nets']], [int(x) for x in z['sizes']]
            A[key] = (A[key] + A[key].T) / 2
            TH[key] = angle(A[key])
    M, S = len(nets), sizes[0] // T
    assert sizes == [S * T] * M and PRIMARY in TH, (sizes, list(TH))
    pts = [np.load(d / f'points_{n}.npz') for n in nets]
    stats = [json.loads((d / 'walks' / n / 'stats.json').read_text()) for n in nets]
    dup = np.stack([(p['dup'] > 0).mean(1).reshape(S, T) for p in pts])           # share of rows with an exact duplicate
    ok = dup <= OFF_TARGET
    col = collapsed_sites(TH[PRIMARY], M, S, T)
    rp = reps(col, M, S, T)
    checks = dict(self_affinity_err={k: float(np.abs(np.diag(A[k]) - 1).max()) for k in A},
                  collapsed_sites=[np.nonzero(c)[0].tolist() for c in col], off_target_points=int((~ok).sum()),
                  rows_off_perplexity={n: int(sum(l['ea50']['rows_off_target'] for l in st['layers'])) for n, st in zip(nets, stats)})
    if roster['kind'] == 'tok':                                                   # control: site 0 is context-free
        g = grid(TH[PRIMARY], M, S, T)
        checks['site0_max_angle'] = [float(g[m, 0, :, m, 0, :].max()) for m in range(M)]
        assert max(checks['site0_max_angle']) < COLLAPSE, checks
    rng = np.random.default_rng(0)
    out = dict(roster=name, kind=roster['kind'], type=roster['type'], T=T, N=N, S=S, nets=nets, models=roster['models'],
               run=d.name, checks=checks, geoms=[dict(key=k, label=lab, family=fam) for _, k, lab, fam in GEOMS if k in TH],
               off_target=(~ok).astype(int).tolist(), dup_share=rnd(dup, 3), collapsed=col.astype(int).tolist(),
               mean_step=dict(tok=[rnd(p['mean_tok']) for p in pts], lay=[rnd(p['mean_lay']) for p in pts]), grids={}, compare={})
    for k in ('text', 'pieces', 'doc_rank', 'coverage', 'n_own', 'worst_rank', 'first_tokens', 'source'):
        if k in roster:
            out[k] = roster[k]
    if 'probe_pieces' in roster:
        out['probe_sample'] = roster['probe_pieces'][roster['n_own']:roster['n_own'] + 60]

    cand = (rp & ok).ravel()
    nn = {}
    for k, th in TH.items():
        lay, tok, cos = steps(th, A[k], M, S, T)
        g = grid(th, M, S, T)
        cross = g[0, np.arange(S)[:, None], np.arange(T)[None], 1, np.arange(S)[:, None], np.arange(T)[None]]
        G = dict(layer_step=rnd(lay), token_step=rnd(tok), step_cos=rnd(cos), cross=rnd(cross))
        if k.startswith('ea'):                                                    # exact permutation reference, cross-model same cell
            so, sd = [np.array([[l[k]['p1'][x] for l in st['layers']] for st in stats]).reshape(M, S, T) for x in ('s_off', 's_diag')]
            G['cross_perm'] = rnd(np.arccos(np.clip((so[0] * so[1] / (N * (N - 1)) + sd[0] * sd[1] / N) / N, -1, 1)))
        # adjacent layer step of a cell: mean of the steps to l-1 and l+1 (one at the ends), averaged over the two models
        adj = np.stack([np.nanmean(np.stack([np.concatenate([np.full((1, T), np.nan), lay[m]]), np.concatenate([lay[m], np.full((1, T), np.nan)])]), 0)
                        for m in range(M)]).mean(0)
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = np.where(adj > 1e-6, cross / adj, np.nan)
        G['cross_ratio'] = rnd(ratio)
        both = ok[0] & ok[1]
        nr = nearest(th, M, S, T, col, ok)
        G.update(near_site=[x.tolist() for x in nr['same_t_site']], near_angle=[rnd(x) for x in nr['same_t_angle']],
                 free_site=[x.tolist() for x in nr['free_site']], free_pos=[x.tolist() for x in nr['free_pos']])
        G['summary'] = dict(
            layer_step_median=[float(np.nanmedian(np.where(ok[m][:-1] & ok[m][1:], lay[m], np.nan))) for m in range(M)],
            token_step_median=[float(np.nanmedian(np.where((ok[m][:, :-1] & ok[m][:, 1:])[1:], tok[m][1:], np.nan))) for m in range(M)],
            token_step_by_site=[rnd(np.nanmedian(np.where(ok[m][:, :-1] & ok[m][:, 1:], tok[m], np.nan), 1)) for m in range(M)],
            layer_step_by_site=[rnd(np.nanmedian(np.where(ok[m][:-1] & ok[m][1:], lay[m], np.nan), 1)) for m in range(M)],
            step_cos_median=[float(np.nanmedian(cos[m][1:])) for m in range(M)],
            cross_by_site=rnd(np.nanmedian(np.where(both, cross, np.nan), 1)), cross_ratio_by_site=rnd(np.nanmedian(np.where(both, ratio, np.nan), 1)),
            cross_median=float(np.nanmedian(np.where(both, cross, np.nan)[1:])), cross_ratio_median=float(np.nanmedian(np.where(both, ratio, np.nan)[1:])),
            tau=nr['tau'], off_site=nr['off_site'], off_pos=nr['off_pos'], chance_site=nr['chance_site'], chance_pos=nr['chance_pos'],
            same_pos_share=nr['same_pos_share'], unresolved_share=nr['unresolved_share'],
            same_site_share=[float((nr['same_t_site'][m] == np.arange(S)[:, None])[ok[m]].mean()) for m in range(M)])
        out['grids'][k] = G
        nn[k] = knn_sets(th, cand)

    st = strata(M, S, T, rp & ok, rng)
    sc = {s: (p[:1500], q[:1500]) for s, (p, q) in st.items()}
    out['scatter'] = dict(strata=list(sc), geoms=list(TH), theta={s: {k: rnd(TH[k][p, q]) for k in TH} for s, (p, q) in sc.items()})
    for k in TH:
        if k == PRIMARY:
            continue
        ov = np.array([len(set(x) & set(y)) / K for x, y in zip(nn[PRIMARY], nn[k])]).reshape(M, S, T)
        out['compare'][k] = dict(spearman={s: round(float(spearmanr(TH[PRIMARY][p, q], TH[k][p, q])[0]), 3) for s, (p, q) in st.items()},
                                 nn_overlap=rnd(np.where(rp & ok, ov, np.nan), 2), nn_overlap_mean=round(float(ov[rp & ok].mean()), 3))
    if (d / 'local' / 'local.npz').exists():
        z = np.load(d / 'local' / 'local.npz')
        out['local'] = dict(m=int(z['m']), rule=str(z['rule']), **local_check(z, TH[PRIMARY], M, S, T))
        out['local']['cka_vs_fixed_cka'] = local_check(z, TH['cka'], M, S, T)['cka'] if 'cka' in TH else None

    res = ROOT / 'results' / 'lm'
    res.mkdir(parents=True, exist_ok=True)
    iu = np.triu_indices(M * S * T, 1)
    out['view'] = {}
    ref = None
    for k in VIEW:
        if k not in TH:
            continue
        (res / f'{name}.{k}.u8').write_bytes(np.round(TH[k][iu] / (np.pi / 2) * 255).clip(0, 255).astype(np.uint8).tobytes())
        if do_layouts:
            L = layouts(A[k], TH[k], rp, ref)
            ref = L.pop('pca_full') if ref is None else ref
            L.pop('pca_full', None)
            out['view'][k] = L
            print(name, k, {n: (v['rho'], v['nn']) for n, v in L['lay'].items()}, 'participation', L['participation'])
    (res / f'{name}.json').write_text(json.dumps(clean(out), separators=(',', ':'), allow_nan=False))
    s = out['grids'][PRIMARY]['summary']
    print(name, 'checks', checks)
    print(name, 'layer step', np.round(s['layer_step_median'], 3), 'token step', np.round(s['token_step_median'], 3), 'cross', round(s['cross_median'], 3),
          'ratio', round(s['cross_ratio_median'], 2), 'tau', s['tau'], 'cos', np.round(s['step_cos_median'], 2))
    print(name, 'vs primary', {k: (v['spearman'], v['nn_overlap_mean']) for k, v in out['compare'].items()})
    if 'local' in out:
        print(name, 'local', {k: v['mean'] for k, v in out['local']['affinity'].items()})


def long_inputs(meta_dir, data_dir='data', lmrun='lm-20261214-131136'):
    """How much of a reading's summed squared activation length its single longest probe input holds -> results/lm/long_inputs.json.

    Reads the per-input lengths of the centred activations that lm_grams saved (embed/<net>/<roster>/meta.npz on the results
    volume, here as <meta_dir>/<net>.<roster>.npz).  Raw-activation CKA weights each input by that length, so a share near 1
    means it compares one input; an even spread over N inputs gives 1/N."""
    out = {}
    for f in sorted(Path(meta_dir).glob('*.npz')):
        net, roster = f.stem.split('.', 1)
        ros = json.loads((Path(data_dir) / f'lm-{roster}-{lmrun}' / 'roster.json').read_text())
        T = ros['T']
        with np.load(f) as z:
            e = z['norms'].astype(np.float64) ** 2
        S = e.shape[0] // T
        e = e.reshape(S, T, -1)
        top = e.max(2) / e.sum(2)
        mid = slice(2, S - 1)                                # every block output but the first and the last
        d = dict(top1=np.median(top, 1).round(4).tolist(), mid=float(np.median(top[mid])), even=1 / e.shape[2])
        if 'probe_pieces' in ros:                            # token probe: which candidate is most often the longest in those layers
            v, c = np.unique(e[mid].argmax(2), return_counts=True)
            d.update(piece=ros['probe_pieces'][int(v[c.argmax()])], piece_share=float(c.max() / c.sum()))
        out.setdefault(roster, {})[net] = d
        print(roster, net, 'median share of the longest input, layers 2 to S-2:', round(d['mid'], 3), repr(d.get('piece')), d.get('piece_share'))
    (Path(__file__).parent / 'results' / 'lm' / 'long_inputs.json').write_text(json.dumps(out, separators=(',', ':'), allow_nan=False))


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--long-inputs' in sys.argv:                          # analyse_lm.py --long-inputs <dir of meta.npz files>
        long_inputs(args[0], *args[1:])
        sys.exit()
    for a in args:
        main(a, do_layouts='--no-layouts' not in sys.argv)
