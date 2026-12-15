"""Stage 3b (SPEC_LM2.md): measured quantities and viewer data for one language-model roster, M sheets.

    uv run --group embed python analyse_lm.py <run dir> <out dir> [--no-layouts]
    (on Modal: modal_lm.lm_analyse calls main(run_dir, out_dir, **opts))

Reads the fetched run (space/*.npz, null/*.npz, walks/*/stats.json, roster.json, units.json, points_*.npz, local/local.npz).
Every geometry is handled raw and with the clipped permutation-mean correction
    s_cal = max((s - E) / (1 - E), 0),   E_ij = s_off_i s_off_j / (n (n - 1)) + s_diag_i s_diag_j / n,
the exact mean of the affinity over permutations of the probe items (SPEC_LM2 "Calibration").  Nearest points under the
correction are taken on the unclipped (s - E) / (1 - E) (same order wherever the best value is positive; no ties at 0).

Writes into <out dir>, every file prefixed by the roster (all rosters of a run share the directory):
  <roster>.json              sheets, metadata, checks, per-sheet step grids (viewer geometries), checks K1-K3 raw and
                             corrected per ordered sheet pair, their places in the permutation distributions, the null
                             check, what the correction removes, the Mamba state comparison, scatter, local check.
  <roster>.<g>.lay.json      joint layouts of the viewer points (raw: PCA, MDS, UMAP; corrected: MDS, UMAP; 2-D and 3-D)
                             and the per-point sums s_off, s_diag with which the browser applies the correction.
  <roster>.<a>~<b>.json      per unordered sheet pair (a before b in sheet order): same-cell angles, nearest sites and
                             nearest points in both directions, for the viewer geometries, raw and corrected.
  <roster>.<g>.<a>~<b>.u8    exact raw angles between the viewer points of sheets a and b, one byte per pair
                             (angle = byte / 255 * pi / 2): a != b the full block row by row (a's points are rows),
                             a == b the strict upper triangle row by row.  Viewer points: every second position
                             (all when T < 8), ordered site-major within a sheet (index l * Tv + v).

Points are (sheet a, site l, position t), index a * S * T + l * T + (t - 1).  Angles in radians.  One geometry is in memory
at a time (four L x L float64 arrays: affinity, corrected, and their angles).
"""
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import analyse_embed as AE

GEOMS = [  # space/null file, key, label, family; ordered local -> global.  Primary first in processing (see ORDER).
    ('perp-15', 'ea15', 'walk, 15 neighbours', 'walk'),
    ('primary', 'ea50', 'walk, 50 neighbours', 'walk'),
    ('perp-150', 'ea150', 'walk, 150 neighbours', 'walk'),
    ('knnov', 'knn', 'shared 15 nearest neighbours', 'knn'),
    ('cka', 'cka', 'CKA, unit-length activations', 'cka'),
    ('cka_raw', 'cka_raw', 'CKA, raw activations', 'cka'),
]
PRIMARY, VIEW = 'ea50', ('ea50', 'cka', 'cka_raw')       # viewer geometries: layouts, angle blocks, pair files
VERS = ('raw', 'cor')
COLLAPSE, OFF_TARGET, KNN = 1e-3, 0.05, 10
BANDS = (('early', 1 / 3), ('middle', 2 / 3), ('late', 1.01))   # relative depth l / (S - 1) of the query, sites 1..S-1


# ---------------------------------------------------------------- small helpers

def angle(a):
    th = np.arccos(np.clip(a, -1, 1))
    np.fill_diagonal(th, 0)
    return th


def perm_mean(so, sd, n, so2=None, sd2=None):
    """Exact permutation mean of the affinity between items with sums (so, sd) and (so2, sd2) (default: the same set)."""
    so2 = so if so2 is None else so2
    sd2 = sd if sd2 is None else sd2
    return np.multiply.outer(so, so2) / (n * (n - 1)) + np.multiply.outer(sd, sd2) / n


def correct(A, E):
    """Unclipped (A - E) / (1 - E); diagonal 1.  The clipped value is np.maximum(., 0)."""
    C = (A - E) / np.maximum(1 - E, 1e-12)
    np.fill_diagonal(C, 1)
    return C


def tau_b(y, mask):
    """Kendall tau-b of y (..., n) against x = 0..n-1 over the items where mask (broadcast).  NaN with fewer than two items;
    0 when every y is tied (all answers at one site), so that permuted draws with a constant answer count as no order."""
    n = y.shape[-1]
    i, j = np.triu_indices(n, 1)
    mask = np.broadcast_to(mask, y.shape)
    w = mask[..., i] & mask[..., j]
    yi, yj = y[..., i], y[..., j]
    num = (np.sign(yj - yi) * w).sum(-1)
    n0 = w.sum(-1)
    ties = ((yi == yj) & w).sum(-1)
    den = np.sqrt(n0 * (n0 - ties).astype(float))
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return np.where((den == 0) & (n0 > 0), 0.0, r)                # answers all at one site: no order, tau 0 (common under permutation)


def place(stat, kth):
    """stat (K+1, ...): entry 0 observed, the rest under shared permutations.  The threshold is the kth smallest of all K+1
    values (the null unit's tau_0.05, Groger et al.); p = (1 + #{permuted >= observed}) / (K + 1)."""
    obs, perm = stat[0], stat[1:]
    q = np.sort(stat, 0)[kth - 1]
    with np.errstate(invalid='ignore', divide='ignore'):
        cal = np.maximum((obs - q) / (1 - q), 0)
    return dict(obs=obs, mean=np.nanmean(perm, 0), q=q, p=(1 + (perm >= obs).sum(0)) / len(stat), cal=cal)


def quant(x, q):
    """np.quantile that gives NaN for an empty sample (a roster can have no eligible points, e.g. the document probe at T = 4)."""
    x = np.asarray(x, float)
    return np.quantile(x, q) if x.size else np.full(np.shape(q), np.nan)


def rnd(x, nd=3):
    """Nested lists rounded; NaN and inf become None."""
    x = np.asarray(x, float)
    out = np.round(x, nd).astype(object)
    out[~np.isfinite(x)] = None
    return out.tolist()


def clean(x):
    """JSON-safe copy: numpy scalars to Python, non-finite floats to None."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


B64 = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-'


def enc(x):
    """Small non-negative integers (< 64) as one character each, row-major; -1 as '.'."""
    return ''.join('.' if v < 0 else B64[v] for v in np.asarray(x).ravel())


def nodiag(x):
    x = np.array(x, float)
    i = np.arange(x.shape[0])
    x[i, i] = np.nan
    return x


def pmat(M, f):
    """M x M nested list of f(a, b) for a != b (None on the diagonal)."""
    return [[None if a == b else f(a, b) for b in range(M)] for a in range(M)]


# ---------------------------------------------------------------- per-sheet and per-pair quantities

def steps(th, a, M, S, T, cos=True):
    """Layer step (M, S-1, T), token step (M, S, T-1), and (raw only) the cosine between the two step chords (M, S-1, T-1)."""
    g = th.reshape(M, S, T, M, S, T)
    m = np.arange(M)[:, None, None]
    l, t = np.arange(S)[None, :, None], np.arange(T)[None, None, :]
    lay = g[m, l[:, :-1], t, m, l[:, 1:], t]
    tok = g[m, l, t[:, :, :-1], m, l, t[:, :, 1:]]
    if not cos or T < 2:
        return lay, tok, None
    ga = a.reshape(M, S, T, M, S, T)
    l0, t0 = l[:, :-1], t[:, :, :-1]
    a_up, a_right, a_diag = ga[m, l0, t0, m, l0 + 1, t0], ga[m, l0, t0, m, l0, t0 + 1], ga[m, l0 + 1, t0, m, l0, t0 + 1]
    nu, nv = 2 - 2 * a_up, 2 - 2 * a_right
    with np.errstate(invalid='ignore', divide='ignore'):
        c = (a_diag - a_up - a_right + 1) / np.sqrt(nu * nv)
    c[(nu < 1e-9) | (nv < 1e-9)] = np.nan
    return lay, tok, c


def collapsed_sites(th, M, S, T):
    """(M, S) bool: every position of the site is one state (all pairwise angles below COLLAPSE)."""
    g = th.reshape(M, S, T, M, S, T)
    return np.array([[g[m, l, :, m, l, :].max() < COLLAPSE for l in range(S)] for m in range(M)])


def reps(col, M, S, T):
    """(M, S, T) bool: one representative per state (position 1 of a collapsed site)."""
    r = np.ones((M, S, T), bool)
    for m, l in zip(*np.nonzero(col)):
        r[m, l, 1:] = False
    return r


def band_of(S):
    rel = np.arange(S) / (S - 1)
    b = np.searchsorted([x for _, x in BANDS], rel, side='right')
    b[0] = -1                                                     # site 0 is never a query
    return b


def pair_answers(X, okq, oka, S, T):
    """X (S, T, S, T): affinity (or corrected affinity) of sheet a's points (rows) to sheet b's.
    Returns the nearest site of b at the same position (S, T; -1 if none) and the nearest point of b over all positions
    as (site, position) (S, T each)."""
    D = np.where(oka[None], X.diagonal(axis1=1, axis2=3), -np.inf)             # (l, l', t)
    ns = np.where(np.isfinite(D.max(1)), D.argmax(1), -1)
    F = np.where(oka.ravel()[None], X.reshape(S * T, S * T), -np.inf)
    r = F.argmax(1)
    r = np.where(np.isfinite(F.max(1)), r, -1).reshape(S, T)
    rs, rt = np.where(r >= 0, r // T, -1), np.where(r >= 0, r % T, -1)
    return ns, rs, rt


def k1(rt, okq, oka, band):
    """Same-position retrieval: share of eligible queries whose nearest point of b has t' = t, and |t' - t| <= 1; chance
    from the eligible answers (the share of b's eligible points at t, at |t' - t| <= 1, averaged over queries).
    Returns arrays (5, n_bands + 1): same, within1, chance same, chance within1, n queries; last column all bands."""
    S, T = okq.shape
    t = np.arange(T)
    cnt = oka.sum(0).astype(float)                                # eligible answers per position
    tot = cnt.sum()
    near1 = np.array([cnt[max(0, x - 1):x + 2].sum() for x in t])
    same = rt == t[None]
    w1 = (np.abs(rt - t[None]) <= 1) & (rt >= 0)
    ch, ch1 = np.broadcast_to(cnt / max(tot, 1), (S, T)), np.broadcast_to(near1 / max(tot, 1), (S, T))
    out = np.full((5, len(BANDS) + 1), np.nan)
    for bi in range(len(BANDS) + 1):
        q = okq & ((band >= 0)[:, None] if bi == len(BANDS) else (band == bi)[:, None])
        if q.sum() and tot:
            out[:, bi] = same[q].mean(), w1[q].mean(), ch[q].mean(), ch1[q].mean(), q.sum()
    return out


def k2(ns, okq):
    """Depth order: Kendall tau-b between l and the nearest site at the same t, per position (eligible queries with an
    answer), averaged over positions."""
    y = ns.T                                                      # (T, S)
    m = (okq & (ns >= 0)).T
    return float(np.nanmean(tau_b(y, m))) if m.any() else np.nan


# ---------------------------------------------------------------- the null unit's subsample

def null_checks(z, E_sub, ok_sub, M, S):
    """Placement of the observed statistics in their permutation distributions (raw and, if stored, corrected), and the
    Monte Carlo check of the exact mean.  ok_sub (M, S, J): eligible as a query (site >= 1, on target)."""
    K, kth, lo = int(z['K']), int(z['kth']), int(z['first_site'])
    q_ok = ok_sub.copy()
    q_ok[:, :lo] = False
    out = {}
    for ver, sfx in (('raw', ''), ('cor', '_cal')):
        if f'near{sfx}' not in z.files:
            out[ver] = None
            continue
        near = z[f'near{sfx}'].astype(int)                         # (K+1, a, l, b, j)
        ret = z[f'ret{sfx}'].astype(int)                           # (K+1, a, l, j, b)
        agg = z[f'agg{sfx}'].astype(float)                         # (K+1, a, b, j)
        J = near.shape[-1]
        y = near.transpose(0, 1, 3, 4, 2)                         # (K+1, a, b, j, l)
        m = q_ok.transpose(0, 2, 1)[None, :, None]                # (1, a, 1, j, l)
        t2 = np.nanmean(tau_b(y, m), -1)                          # (K+1, a, b)
        same = (ret % J) == np.arange(J)[None, None, None, :, None]
        qm = q_ok[None, :, :, :, None]
        k1s = (same & qm).sum((2, 3)) / np.maximum(qm.sum((2, 3)), 1)   # (K+1, a, b)
        pa = place(agg, kth)
        out[ver] = dict(k1=place(k1s, kth), k2=place(t2, kth),
                        agg=dict(obs=pa['obs'].mean(-1), q=pa['q'].mean(-1), cal=pa['cal'].mean(-1),
                                 sig=(pa['p'] <= 0.05).mean(-1), p=pa['p']))
    # Monte Carlo mean against the exact mean; tau_0.05 against the exact mean
    mean, sd, tau = z['mean'].astype(float), z['sd'].astype(float), z['tau'].astype(float)
    P = len(mean)
    off = ~np.eye(P, dtype=bool)
    se = sd / np.sqrt(K)
    with np.errstate(invalid='ignore', divide='ignore'):
        gap = np.where(off & (se > 0), np.abs(mean - E_sub) / se, np.nan)
    w = np.unravel_index(np.nanargmax(gap), gap.shape)
    J = P // (M * S)
    loc = lambda i: dict(sheet=int(i // (S * J)), site=int(i // J % S), pos=int(i % J))
    d = tau - E_sub
    out['mc'] = dict(K=K, max_gap_se=float(np.nanmax(gap)), median_gap_se=float(np.nanmedian(gap)),
                     share_gap_over_5se=float(np.nanmean(gap > 5)), worst=dict(i=loc(w[0]), j=loc(w[1]), mc_mean=float(mean[w]),
                     exact=float(E_sub[w]), sd=float(sd[w])),
                     tau_minus_exact=dict(median=float(np.median(d[off])), q95=float(quant(d[off], 0.95)), max=float(d[off].max()),
                                          share_below=float((d[off] < 0).mean())),
                     max_gap_by_pair=[[float(np.nanmax(gap.reshape(M, S * J, M, S * J)[a, :, b])) for b in range(M)] for a in range(M)])
    return out


def k3(z, ok_sub, M, S):
    """Probe reliability: Spearman between the two halves' affinities over point pairs of the subsample, per unordered sheet
    pair (a <= b), raw and corrected (each half's own exact mean, if stored).  Averaged over splits."""
    half = z['half'].astype(float)                                # (splits, 2, P, P)
    P = half.shape[-1]
    J = P // (M * S)
    elig = ok_sub.copy()
    elig[:, 0] = False
    elig = elig.ravel()
    sheet = np.repeat(np.arange(M), S * J)
    iu = np.triu_indices(P, 1)
    keep = elig[iu[0]] & elig[iu[1]]
    i, j = iu[0][keep], iu[1][keep]
    sa, sb = sheet[i], sheet[j]
    nh = int(z['half_items'].shape[-1])
    out = {}
    for ver in VERS:
        if ver == 'cor' and 'half_s_off' not in z.files:
            out[ver] = None
            continue
        R = np.full((half.shape[0], M, M), np.nan)
        Rall = []
        for s in range(half.shape[0]):
            v = []
            for h in range(2):
                X = half[s, h]
                if ver == 'cor':
                    X = np.maximum(correct(X, perm_mean(z['half_s_off'][s, h].astype(float), z['half_s_diag'][s, h].astype(float), nh)), 0)
                v.append(X[i, j])
            Rall.append(spearmanr(v[0], v[1])[0])
            for a in range(M):
                for b in range(a, M):
                    sel = (sa == a) & (sb == b)
                    if sel.sum() > 10:
                        R[s, a, b] = R[s, b, a] = spearmanr(v[0][sel], v[1][sel])[0]
        out[ver] = dict(pair=np.nanmean(R, 0), all=float(np.mean(Rall)))
    return out


# ---------------------------------------------------------------- layouts and the local check

def layouts(th, rp_flat, ver, ref=None, a=None):
    """Joint layouts of the representative viewer points, copied to the points they stand for; scored as in analyse_embed.
    Raw: PCA of the centred affinity, stress MDS and UMAP on angles.  Corrected: MDS and UMAP on the dissimilarities only
    (corrected affinities are not inner products).  `ref`: raw PCA of the primary geometry, onto which layouts are rotated."""
    from sklearn.manifold import MDS
    import umap
    ix, back = rp_flat
    tu = th[np.ix_(ix, ix)]
    n = len(ix)
    true_nn = AE.knn_sets(tu, KNN)
    out = dict(lay={})
    pca = None
    if ver == 'raw':
        au = a[np.ix_(ix, ix)]
        H = np.eye(n) - 1 / n
        w, V = np.linalg.eigh(H @ au @ H)
        w, V = w[::-1], V[:, ::-1]
        pos = np.clip(w, 0, None)
        pca = V[:, :AE.N_PCA] * np.sqrt(pos[:AE.N_PCA])
        out.update(share=np.round(pos[:AE.N_PCA] / pos.sum(), 4).tolist(), participation=round(float(pos.sum() ** 2 / (pos ** 2).sum()), 1))
    target = ref if ref is not None else pca
    for d in (2, 3):
        init = target[:, :d] if target is not None else None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            kw = dict(dissimilarity='precomputed', n_init=1, max_iter=300, eps=1e-5, random_state=0)
            mds = MDS(d, **kw).fit(tu, init=init).embedding_ if init is not None else MDS(d, **kw).fit(tu).embedding_
            um = np.asarray(umap.UMAP(n_components=d, metric='precomputed', n_neighbors=15, min_dist=0.3, random_state=0).fit_transform(tu), float)
        cands = (('pca', pca[:, :d]),) if pca is not None else ()
        for name, X in cands + (('mds', mds), ('umap', um)):
            X = X - X.mean(0)
            if target is not None and not (name == 'pca' and ref is None):
                X = AE.procrustes_to(X, target)
            X = np.round(AE.unit_scale(X), 2)
            rho, per = AE.fidelity(X, tu, true_nn)
            out['lay'][f'{name}{d}'] = dict(xyz=X[back].ravel().tolist(), rho=round(rho, 3), nn=round(float(per.mean()), 3))
    return out, pca


def local_check(z, th, M, S, T):
    """Fixed-position blocks under the position-specific probe subset, random subsets and the fixed probe (token rosters)."""
    P = M * S
    iu = np.triu_indices(P, 1)
    g = th.reshape(M, S, T, M, S, T)
    pairs = [(a, b) for a in range(M) for b in range(M) if a != b]
    res = {}
    for key in ('affinity', 'cka'):
        A = z[key]                                                 # (T, R, P, P); subset 0 is the top-ranked one
        R = A.shape[1]
        rows = dict(top_fixed=[], rand_fixed=[], top_rand=[], rand_rand=[], site_agree_top=[], site_agree_rand=[])
        sp = lambda x, y: float(spearmanr(x[iu], y[iu])[0])
        win = lambda x: np.array([x[a * S + 1:(a + 1) * S, b * S + 1:(b + 1) * S].argmin(1) for a, b in pairs])
        for t in range(T):
            fixed = g[:, :, t, :, :, t].reshape(P, P)
            sub = [angle((A[t, k] + A[t, k].T) / 2) for k in range(R)]
            rows['top_fixed'].append(sp(sub[0], fixed))
            rows['rand_fixed'].append(float(np.mean([sp(s, fixed) for s in sub[1:]])))
            rows['top_rand'].append(float(np.mean([sp(sub[0], s) for s in sub[1:]])))
            rows['rand_rand'].append(sp(sub[1], sub[2]) if R > 2 else None)
            rows['site_agree_top'].append(float((win(sub[0]) == win(fixed)).mean()))
            rows['site_agree_rand'].append(float(np.mean([(win(s) == win(fixed)).mean() for s in sub[1:]])))
        res[key] = {k: dict(mean=round(float(np.mean(v)), 3), per_t=np.round(v, 3).tolist()) for k, v in rows.items() if v[0] is not None}
    return res


def knn_rows(X, cand, k=KNN, chunk=1024):
    """k largest-affinity candidates of every row (itself excluded), in row chunks."""
    L = len(X)
    out = np.zeros((L, k), np.int64)
    for s in range(0, L, chunk):
        Y = np.where(cand[None], X[s:s + chunk], -np.inf)
        Y[np.arange(len(Y)), np.arange(s, s + len(Y))] = -np.inf
        p = np.argpartition(-Y, k, 1)[:, :k]
        out[s:s + chunk] = np.take_along_axis(p, np.argsort(-np.take_along_axis(Y, p, 1), 1, kind='stable'), 1)
    return out


def overlap(x, y):
    return np.array([len(set(a) & set(b)) for a, b in zip(x, y)]) / x.shape[1]


def strata(M, S, T, keep, indep, rng, n=60000):
    """Index pairs by stratum (subsampled), among kept points.  'other sheet' uses independent models only."""
    idx = np.arange(M * S * T).reshape(M, S, T)
    out = {}
    i, j = np.triu_indices(T, 1)
    out['same sheet and site, other position'] = idx[:, :, i].ravel(), idx[:, :, j].ravel()
    i, j = np.triu_indices(S, 1)
    out['same sheet and position, other site'] = idx[:, i, :].ravel(), idx[:, j, :].ravel()
    pr = [(a, b) for a in indep for b in indep if a < b]
    c = rng.integers(0, len(pr), 4 * n)
    a, b = np.array([pr[x][0] for x in c]), np.array([pr[x][1] for x in c])
    out['other model'] = idx[a, rng.integers(0, S, 4 * n), rng.integers(0, T, 4 * n)], idx[b, rng.integers(0, S, 4 * n), rng.integers(0, T, 4 * n)]
    res = {}
    for k, (p, q) in out.items():
        ok = keep.ravel()[p] & keep.ravel()[q]
        p, q = p[ok], q[ok]
        sel = rng.permutation(len(p))[:n]
        res[k] = (p[sel], q[sel])
    return res


def neg_mass(X):
    w = np.linalg.eigvalsh(X)
    return float(-w[w < 0].sum() / np.abs(w).sum())


# ---------------------------------------------------------------- main

def main(run_dir, out_dir, layouts_on=True, neg_eig=True, **opts):
    warnings.filterwarnings('ignore', category=RuntimeWarning)       # empty / all-NaN slices: ineligible sites
    t_start = time.time()
    d, res = Path(run_dir), Path(out_dir)
    res.mkdir(parents=True, exist_ok=True)
    roster = json.loads((d / 'roster.json').read_text())
    name, T, N = roster['roster'], int(roster['T']), int(roster['N'])
    run = d.name[len(f'lm-{name}-'):]                                    # run dirs are lm-<roster>-<run>; the run's setup is lm/<run>/setup.json
    for f in (d / 'setup.json', d.parent / 'lm' / run / 'setup.json'):   # tokenizers and document acceptance, for the page
        if f.exists():
            shutil.copy(f, res / 'setup.json')
            break
    geoms = [g for g in GEOMS if (d / 'space' / f'{g[0]}.npz').exists()]
    order = sorted(geoms, key=lambda g: g[1] != PRIMARY)               # primary first: collapse, eligibility and layout frame
    assert order[0][1] == PRIMARY, [g[1] for g in geoms]
    with np.load(d / 'space' / f'{order[0][0]}.npz') as z:
        nets, sizes = [str(x) for x in z['nets']], [int(x) for x in z['sizes']]
    M, S = len(nets), sizes[0] // T
    assert sizes == [S * T] * M, sizes
    L = M * S * T
    state = [i for i, x in enumerate(nets) if x.endswith('-state')]
    base = [nets.index(nets[i][:-len('-state')]) for i in state]
    indep = [i for i in range(M) if i not in state]                     # independent models: one reading each
    pts = [np.load(d / f'points_{x}.npz') for x in nets]
    stats = {x: json.loads((d / 'walks' / x / 'stats.json').read_text()) for x in nets if (d / 'walks' / x / 'stats.json').exists()}
    units = json.loads((d / 'units.json').read_text()) if (d / 'units.json').exists() else {}
    dup = np.stack([(p['dup'] > 0).mean(1).reshape(S, T) for p in pts])
    on = dup <= OFF_TARGET
    vt = np.arange(0, T, 2) if T >= 8 else np.arange(T)                # viewer positions (0-based)
    Tv = len(vt)
    vidx = (np.arange(M)[:, None, None] * S * T + np.arange(S)[None, :, None] * T + vt[None, None, :]).ravel()
    band = band_of(S)
    rng = np.random.default_rng(0)

    out = dict(roster=name, kind=roster['kind'], type=roster['type'], T=T, N=N, S=S, sheets=nets, models=roster.get('models'),
               run=d.name, indep=indep, state=[[b, s] for b, s in zip(base, state)], view_pos=(vt + 1).tolist(),
               bands=[[b for b, _ in BANDS], band.tolist()], geoms=[dict(key=k, label=lab, family=fam) for _, k, lab, fam in geoms],
               view=list(VIEW), dup_share=rnd(dup, 3), off_target=(~on).astype(int).tolist(),
               mean_step=dict(tok=[rnd(p['mean_tok']) for p in pts], lay=[rnd(p['mean_lay']) for p in pts]),
               grids={}, summary={}, crit={}, nullcheck={}, removed={}, mamba={}, compare={})
    for k in ('text', 'pieces', 'doc_rank', 'coverage', 'n_own', 'worst_rank', 'source', 'file', 'ref', 'ref_like', 'start',
              'doc_tokens_not_shared', 'row'):
        if k in roster:
            out[k] = roster[k]
    if 'probe_pieces' in roster:
        out['probe_sample'] = roster['probe_pieces'][roster['n_own']:roster['n_own'] + 60]
    if units:
        out['units'] = {k: dict(checks=v.get('checks'), dup_rows_share=v.get('dup_rows_share'), seconds=v.get('seconds')) for k, v in units.items()}
    for i, p in zip(state, [pts[i] for i in state]):
        if 'state_to_stream_energy' in p.files:
            out.setdefault('state_energy', {})[nets[i]] = rnd(p['state_to_stream_energy'], 4)

    ok = rp = col = None
    nn, samp, timing = {}, {}, {}
    st = None
    ref = None
    for f, key, _, _ in order:
        t0 = time.time()
        with np.load(d / 'space' / f'{f}.npz') as z:
            A = z['value'].astype(np.float64)
            so, sd = z['s_off'].astype(np.float64), z['s_diag'].astype(np.float64)
            assert [str(x) for x in z['nets']] == nets
        A += A.T
        A /= 2
        n = N
        E = perm_mean(so, sd, n)
        C = correct(A, E)
        th = angle(A)
        if key == PRIMARY:
            col = collapsed_sites(th, M, S, T)
            rp = reps(col, M, S, T)
            ok = on & ~col[:, :, None]
            ok[:, 0] = False                                            # site 0 is never a query or an answer
            out['collapsed'] = col.astype(int).tolist()
            out['checks'] = dict(collapsed_sites=[np.nonzero(c)[0].tolist() for c in col], off_target_points=int((~on).sum()),
                                 eligible_points=int(ok.sum()),
                                 rows_off_perplexity={x: int(sum(l['ea50']['rows_off_target'] for l in s['layers'])) for x, s in stats.items()})
            if roster['kind'] == 'tok':
                g = th.reshape(M, S, T, M, S, T)
                out['checks']['site0_max_angle'] = [float(g[m, 0, :, m, 0, :].max()) for m in range(M)]
            st = strata(M, S, T, rp & ok, indep, rng)
        out['checks'].setdefault('self_affinity_err', {})[key] = float(np.abs(np.diag(A) - 1).max())
        thc = angle(np.maximum(C, 0))
        offd = ~np.eye(M, dtype=bool)
        sheet = np.repeat(np.arange(M), S * T)

        # what the correction removes: between independent sheets, at the same position
        g6 = lambda X: X.reshape(M, S, T, M, S, T)
        same_t = np.stack([g6(E)[:, :, t, :, :, t] for t in range(T)], -1)          # (M, S, M, S, T)
        same_a = np.stack([g6(A)[:, :, t, :, :, t] for t in range(T)], -1)
        same_c = np.stack([g6(C)[:, :, t, :, :, t] for t in range(T)], -1)
        okm = ok[:, :, None, None, :] & ok[None, None]                                # (M, S, M, S, T)
        ind = np.zeros((M, M), bool)
        ind[np.ix_(indep, indep)] = True
        ind &= offd
        sel = okm & ind[:, None, :, None, None]
        rem = dict(E_median=float(np.median(same_t[sel])), E_q=[float(x) for x in quant(same_t[sel], [0.1, 0.25, 0.75, 0.9])],
                   raw_median=float(np.median(same_a[sel])), cor_median=float(np.median(np.maximum(same_c[sel], 0))),
                   clipped_share=float((same_c[sel] <= 0).mean()),
                   E_by_site=rnd([np.median(same_t[:, l, :, l][(okm[:, l, :, l]) & ind[:, :, None]]) if (okm[:, l, :, l] & ind[:, :, None]).any() else np.nan
                                  for l in range(S)], 4),
                   raw_by_site=rnd([np.median(same_a[:, l, :, l][(okm[:, l, :, l]) & ind[:, :, None]]) if (okm[:, l, :, l] & ind[:, :, None]).any() else np.nan
                                    for l in range(S)], 4))
        del same_t, same_a, same_c, okm, sel

        # nearest neighbours (raw, corrected), agreement between geometries and between raw and corrected
        cand = (rp & ok).ravel()
        nn[key] = dict(raw=knn_rows(A, cand), cor=knn_rows(C, cand))
        ov = overlap(nn[key]['raw'], nn[key]['cor'])[cand]
        rem['knn_kept'] = float(ov.mean())
        if neg_eig:
            Cc = np.maximum(C, 0)
            rem['neg_mass'] = neg_mass(Cc)
            del Cc
            rem['neg_mass_unclipped'] = neg_mass(C)
        out['removed'][key] = rem
        samp[key] = {v: {s: (X[p, q]) for s, (p, q) in st.items()} for v, X in (('raw', th), ('cor', thc))}

        # per-pair nearest answers, K1, K2 (all positions, eligible points)
        crit = {}
        pairs_out = {}
        for ver, X, TH in (('raw', A, th), ('cor', C, thc)):
            G6, TH6 = g6(X), g6(TH)
            k1a = np.full((M, M, 5, len(BANDS) + 1), np.nan)
            k2a = np.full((M, M), np.nan)
            ns_all = np.full((M, M, S, T), -1, np.int16)
            cross_by_site = np.full((M, M, S), np.nan)
            for a in range(M):
                for b in range(M):
                    if a == b:
                        continue
                    ns, rs, rt = pair_answers(G6[a, :, :, b], ok[a], ok[b], S, T)
                    ns_all[a, b] = ns
                    k1a[a, b] = k1(rt, ok[a], ok[b], band)
                    k2a[a, b] = k2(ns, ok[a])
                    if key in VIEW:
                        pairs_out.setdefault((min(a, b), max(a, b)), {}).setdefault(ver, {})[f'{a}>{b}'] = dict(
                            near=enc(ns), site=enc(rs), pos=enc(rt))
                    if a < b:
                        cr = TH6[a, np.arange(S)[:, None], np.arange(T)[None], b, np.arange(S)[:, None], np.arange(T)[None]]
                        both = ok[a] & ok[b]
                        cross_by_site[a, b] = cross_by_site[b, a] = [np.median(cr[l][both[l]]) if both[l].any() else np.nan for l in range(S)]
                        if key in VIEW:
                            pp = pairs_out.setdefault((a, b), {}).setdefault(ver, {})
                            pp['cross'] = rnd(cr, 2)
                            if ver == 'raw':
                                Eb = g6(E)[a, np.arange(S)[:, None], np.arange(T)[None], b, np.arange(S)[:, None], np.arange(T)[None]]
                                pp['cross_perm'] = rnd(np.arccos(np.clip(Eb, -1, 1)), 2)
            iv = [(a, b) for a in indep for b in indep if a != b]
            crit[ver] = dict(
                k1=rnd(k1a[:, :, 0, -1]), k1w=rnd(k1a[:, :, 1, -1]), k1c=rnd(k1a[:, :, 2, -1], 4), k1wc=rnd(k1a[:, :, 3, -1], 4),
                k1_band=rnd(k1a[:, :, 0, :-1]), k1c_band=rnd(k1a[:, :, 2, :-1], 4), k1_n=rnd(k1a[:, :, 4, -1], 0), k2=rnd(k2a),
                indep=dict(k1=float(np.mean([k1a[a, b, 0, -1] for a, b in iv])), k1c=float(np.mean([k1a[a, b, 2, -1] for a, b in iv])),
                           k1w=float(np.mean([k1a[a, b, 1, -1] for a, b in iv])), k1wc=float(np.mean([k1a[a, b, 3, -1] for a, b in iv])),
                           k1_band=[float(np.nanmean([k1a[a, b, 0, x] for a, b in iv])) for x in range(len(BANDS))],
                           k1c_band=[float(np.nanmean([k1a[a, b, 2, x] for a, b in iv])) for x in range(len(BANDS))],
                           k2=float(np.nanmean([k2a[a, b] for a, b in iv]))),
                cross_by_site=rnd(cross_by_site))
            if ver == 'raw':
                ns_raw = ns_all
            else:
                ch = (ns_all != ns_raw) & (ns_raw >= 0)
                q = np.broadcast_to(ok[:, None, :, :], ch.shape) & offd[:, :, None, None]
                rem['near_site_changed'] = float(ch[q].mean())
                rem['near_site_changed_indep'] = float(ch[q & ind[:, :, None, None]].mean())

            # Mamba: stream against stream + state
            for bi, si in zip(base, state):
                mz = out['mamba'].setdefault(key, {}).setdefault(ver, {})
                selfang = TH6[bi, np.arange(S)[:, None], np.arange(T)[None], si, np.arange(S)[:, None], np.arange(T)[None]]
                both = ok[bi] & ok[si]
                mz['self'] = rnd([np.median(selfang[l][both[l]]) if both[l].any() else np.nan for l in range(S)])
                mz['self_median'] = float(np.median(selfang[both]))
                tw = {}
                for x in indep:
                    if x == bi:
                        continue
                    D = []
                    for y in (bi, si):
                        Dy = np.where(ok[y][None], TH6[x, :, :, y].diagonal(axis1=1, axis2=3), np.inf).min(1)   # (S, T): nearest at same t
                        D.append(Dy)
                    dd = np.where(ok[x], D[1] - D[0], np.nan)
                    tw[nets[x]] = dict(diff_by_site=rnd(np.nanmedian(dd, 1)), diff_median=float(np.nanmedian(dd)),
                                       closer_share=float(np.nanmean(dd[ok[x]] < 0)),
                                       k1_stream=float(k1a[x, bi, 0, -1]), k1_state=float(k1a[x, si, 0, -1]),
                                       k1_from_stream=float(k1a[bi, x, 0, -1]), k1_from_state=float(k1a[si, x, 0, -1]),
                                       k2_stream=float(k2a[x, bi]), k2_state=float(k2a[x, si]))
                mz['toward'] = tw
        out['crit'][key] = crit

        # the null unit's subsample: placement, Monte Carlo check, split halves
        nf = d / 'null' / f'{f}.npz'
        if nf.exists():
            with np.load(nf) as z:
                pos = z['pos'].astype(int) - 1
                ok_sub = ok[:, :, pos]
                sub = (np.arange(M)[:, None, None] * S * T + np.arange(S)[None, :, None] * T + pos[None, None, :]).ravel()
                E_sub = perm_mean(z['s_off'].astype(float), z['s_diag'].astype(float), int(z['n']))
                nc = null_checks(z, E_sub, ok_sub, M, S)
                nc['obs_vs_space'] = float(np.abs(z['obs'].astype(float) - A[np.ix_(sub, sub)]).max())
                nc['J'] = len(pos)
                nc['first_site'] = int(z['first_site'])
                kk = k3(z, ok_sub, M, S)
            for ver in VERS:
                c = out['crit'][key][ver]
                pl = nc.get(ver)
                if pl:
                    c['null'] = {s: {f: rnd(nodiag(v), 4) for f, v in pl[s].items() if f != 'p' or s != 'agg'} for s in ('k1', 'k2', 'agg')}
                    c['indep']['null'] = {s: {f: float(np.nanmean([pl[s][f][a, b] for a, b in iv])) for f in ('obs', 'q', 'cal')}
                                          for s in ('k1', 'k2', 'agg')}
                    c['indep']['null']['k1']['chance'] = 1 / len(pos)
                if kk.get(ver):
                    c['k3'] = rnd(kk[ver]['pair'])
                    c['k3_all'] = kk[ver]['all']
                    c['indep']['k3'] = float(np.nanmean([kk[ver]['pair'][a, b] for a in indep for b in indep if a < b]))
                    c['indep']['k3_within'] = float(np.nanmean([kk[ver]['pair'][a, a] for a in indep]))
            out['nullcheck'][key] = dict(mc=nc['mc'], obs_vs_space=nc['obs_vs_space'], J=nc['J'], first_site=nc['first_site'],
                                         corrected_stored=nc.get('cor') is not None)

        # per-sheet grids (viewer geometries) and summaries (all)
        sm = {}
        for ver, X, TH in (('raw', A, th), ('cor', C, thc)):
            lay, tok, cs = steps(TH, X, M, S, T, cos=(ver == 'raw'))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                sm[ver] = dict(
                    layer_step_by_site=[rnd(np.nanmedian(np.where(ok[m][:-1] & ok[m][1:], lay[m], np.nan), 1)) for m in range(M)],
                    token_step_by_site=[rnd(np.nanmedian(np.where(ok[m][:, :-1] & ok[m][:, 1:], tok[m], np.nan), 1)) for m in range(M)] if T > 1 else None,
                    step_cos_median=[float(np.nanmedian(cs[m][1:])) for m in range(M)] if cs is not None else None)
            if key in VIEW:
                G = out['grids'].setdefault(key, {}).setdefault(ver, {})
                G.update(layer_step=rnd(lay, 3), token_step=rnd(tok, 3))
                if cs is not None:
                    G['step_cos'] = rnd(cs, 2)
        out['summary'][key] = sm

        # viewer: pair files, angle blocks, layouts
        if key in VIEW:
            for (a, b), v in pairs_out.items():
                pf = res / f'{name}.{nets[a]}~{nets[b]}.json'
                cur = json.loads(pf.read_text()) if pf.exists() and key != VIEW[0] else dict(roster=name, a=nets[a], b=nets[b], S=S, T=T, geoms={})
                cur['geoms'][key] = v
                pf.write_text(json.dumps(clean(cur), separators=(',', ':'), allow_nan=False))
            Tv6 = th.reshape(M, S, T, M, S, T)[:, :, vt][:, :, :, :, :, vt]
            for a in range(M):
                for b in range(a, M):
                    X = Tv6[a, :, :, b].reshape(S * Tv, S * Tv)
                    if a == b:
                        X = X[np.triu_indices(S * Tv, 1)]
                    (res / f'{name}.{key}.{nets[a]}~{nets[b]}.u8').write_bytes(np.round(X / (np.pi / 2) * 255).clip(0, 255).astype(np.uint8).tobytes())
            del Tv6
            lay_out = dict(roster=name, geom=key, n=n, s_off=rnd(so[vidx], 4), s_diag=rnd(sd[vidx], 4), pos=(vt + 1).tolist())
            if layouts_on:
                rpv = rp.reshape(M, S, T)[:, :, vt]
                if col is not None:                                     # collapsed sites: first viewer position stands for all
                    for m, l in zip(*np.nonzero(col)):
                        rpv[m, l, :] = False
                        rpv[m, l, 0] = True
                flat = rpv.ravel()
                ix = np.nonzero(flat)[0]
                owner = np.arange(M * S * Tv).reshape(M, S, Tv).copy()
                for m in range(M):
                    for l in range(S):
                        if not rpv[m, l].all():
                            owner[m, l, :] = owner[m, l, 0]
                back = np.searchsorted(ix, owner.ravel())
                for ver, TH in (('raw', th), ('cor', thc)):
                    sub_th = TH[np.ix_(vidx, vidx)]
                    sub_a = A[np.ix_(vidx, vidx)] if ver == 'raw' else None
                    L_, pca = layouts(sub_th, (ix, back), ver, ref=ref, a=sub_a)
                    if ref is None and ver == 'raw':
                        ref = pca
                    lay_out[ver] = L_
                    print(name, key, ver, {k: (v['rho'], v['nn']) for k, v in L_['lay'].items()}, flush=True)
            (res / f'{name}.{key}.lay.json').write_text(json.dumps(clean(lay_out), separators=(',', ':'), allow_nan=False))
        del A, C, E, th, thc
        timing[key] = round(time.time() - t0, 1)
        print(name, key, 'done in', timing[key], 's', flush=True)

    # agreement between geometries (each against the primary, raw with raw and corrected with corrected)
    cand = (rp & ok).ravel()
    for _, key, _, _ in geoms:
        if key == PRIMARY:
            continue
        out['compare'][key] = {v: dict(
            spearman={s: round(float(spearmanr(samp[PRIMARY][v][s], samp[key][v][s])[0]), 3) for s in st},
            nn_overlap=float(overlap(nn[PRIMARY][v], nn[key][v])[cand].mean()),
            nn_overlap_by_sheet=[float(overlap(nn[PRIMARY][v], nn[key][v])[cand & (np.repeat(np.arange(M), S * T) == m)].mean()) for m in range(M)])
            for v in VERS}
    keys = [k for _, k, _, _ in geoms]
    out['scatter'] = dict(strata=list(st), geoms=keys, theta={v: {s: {k: rnd(samp[k][v][s][:1000], 2) for k in keys} for s in st} for v in VERS})
    if (d / 'local' / 'local.npz').exists():
        with np.load(d / 'local' / 'local.npz') as z:
            with np.load(d / 'space' / 'primary.npz') as zz:
                th = angle((zz['value'] + zz['value'].T) / 2)
            lnets = [str(x) for x in z['nets']]
            out['local'] = dict(m=int(z['m']), rule=str(z['rule']), nets=lnets, **local_check(z, th, M, S, T)) if lnets == nets else None
            del th
    out['timing'] = dict(by_geometry=timing, total=round(time.time() - t_start, 1))
    (res / f'{name}.json').write_text(json.dumps(clean(out), separators=(',', ':'), allow_nan=False))
    ivr, ivc = out['crit'][PRIMARY]['raw']['indep'], out['crit'][PRIMARY]['cor']['indep']
    print(name, 'checks', out['checks'])
    print(name, 'ea50 independent pairs: K1', round(ivr['k1'], 3), '(chance', round(ivr['k1c'], 3), ') corrected', round(ivc['k1'], 3),
          'K2', round(ivr['k2'], 3), round(ivc['k2'], 3), 'K3', ivr.get('k3'), ivc.get('k3'))
    print(name, 'removed', {k: (round(v['E_median'], 3), round(v['knn_kept'], 2), v.get('neg_mass')) for k, v in out['removed'].items()})
    print(name, 'total', out['timing']['total'], 's')
    return out['timing']


def long_inputs(meta_dir, data_dir='data', lmrun='lm-20261214-131136'):
    """Stage 3: how much of a reading's summed squared activation length its single longest probe input holds ->
    results/lm/long_inputs.json.  Reads embed/<net>/<roster>/meta.npz from the results volume as <meta_dir>/<net>.<roster>.npz."""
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
        mid = slice(2, S - 1)
        d = dict(top1=np.median(top, 1).round(4).tolist(), mid=float(np.median(top[mid])), even=1 / e.shape[2])
        if 'probe_pieces' in ros:
            v, c = np.unique(e[mid].argmax(2), return_counts=True)
            d.update(piece=ros['probe_pieces'][int(v[c.argmax()])], piece_share=float(c.max() / c.sum()))
        out.setdefault(roster, {})[net] = d
    (Path(__file__).parent / 'results' / 'lm' / 'long_inputs.json').write_text(json.dumps(out, separators=(',', ':'), allow_nan=False))


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--long-inputs' in sys.argv:
        long_inputs(args[0], *args[1:])
        sys.exit()
    main(args[0], args[1], layouts_on='--no-layouts' not in sys.argv, neg_eig='--no-eig' not in sys.argv)
