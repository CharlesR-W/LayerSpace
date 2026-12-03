"""Quantities 1-7 of SPEC.md from a layer-by-layer angle matrix.  numpy only.

Layers are ordered network by network, sites in order: layer index = net_index * S + site.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ Stage 1 roster (frozen in SPEC.md)

RECIPES = {
    'c10': 'cls', 'c10x': 'cls', 'c100': 'cls', 'c100c': 'cls', 'svhn': 'cls', 'anim': 'cls', 'veh': 'cls',
    'in32': 'cls', 'rand': 'rand', 'ae10': 'ae', 'ae64': 'ae', 'init': 'init',
}
NETS23 = [f'{r}-s{s}' for r in ('c10', 'c10x', 'c100', 'c100c', 'svhn', 'anim', 'veh', 'in32') for s in (0, 1)] + \
         ['rand-s0'] + [f'{r}-s{s}' for r in ('ae10', 'ae64', 'init') for s in (0, 1)]
NETS18 = [n for n in NETS23 if not n.startswith('ae') and n != 'c10x-s1']
SITES = ['stem'] + [f'b{i}' for i in range(1, 10)] + ['pool', 'last']
TRUNK = 10                                   # sites 0..9 are the trunk; pool and the last site are the head
PAIR_TYPES = ['untrained twin', 'trained twin', 'trained vs untrained', 'random labels', 'autoencoder, other width',
              'autoencoder vs classifier', 'same data, other trainer', 'other classifier recipe']


def recipe(net):
    return net.rsplit('-s', 1)[0]


def seed(net):
    return int(net.rsplit('-s', 1)[1])


def twin(net, nets):
    other = f'{recipe(net)}-s{1 - seed(net)}'
    return other if other in nets else None


def pair_type(a, b):
    """The first rule of SPEC.md that applies to the unordered pair of networks (a, b)."""
    ra, rb = recipe(a), recipe(b)
    ka, kb = RECIPES[ra], RECIPES[rb]
    if ra == rb:
        return 'untrained twin' if ka == 'init' else 'trained twin'
    if 'init' in (ka, kb):
        return 'trained vs untrained'
    if 'rand' in (ka, kb):
        return 'random labels'
    if ka == kb == 'ae':
        return 'autoencoder, other width'
    if 'ae' in (ka, kb):
        return 'autoencoder vs classifier'
    if {ra, rb} == {'c10', 'c10x'}:
        return 'same data, other trainer'
    return 'other classifier recipe'


VERIFIED_INIT = {'init', 'c10', 'c10x', 'ae10', 'ae64'}       # DepthEmbedding ae/README.md, stage ae_check


def same_seed(a, b):
    """Same seed number.  Does not imply equal initial weights (the output layer is drawn before the trunk)."""
    return seed(a) == seed(b)


def verified_same_init(a, b):
    """Same seed number and both recipes among those whose initial trunk weights DepthEmbedding checked equal."""
    return seed(a) == seed(b) and recipe(a) in VERIFIED_INIT and recipe(b) in VERIFIED_INIT


# ------------------------------------------------------------------ helpers


def _blocks(theta, n_nets, S):
    return theta.reshape(n_nets, S, n_nets, S).transpose(0, 2, 1, 3)       # [A, B, site of A, site of B]


def _argmin_ties(x, axis):
    """argmin with lowest-index tie-breaking, and whether the minimum is tied."""
    am = x.argmin(axis)
    mn = x.min(axis, keepdims=True)
    return am, (np.isclose(x, mn, rtol=0, atol=1e-12).sum(axis) > 1)


def _ratio(num, den):
    return [float(x / y) if y > 0 else None for x, y in zip(num, den)]


def adjacent_step(theta, n_nets, S):
    """(n_nets, S): for site l, the mean of the network's own steps to l-1 and l+1 (one step at the ends)."""
    B = _blocks(theta, n_nets, S)
    out = np.zeros((n_nets, S))
    for a in range(n_nets):
        own = B[a, a]
        step = np.array([own[l, l + 1] for l in range(S - 1)])
        out[a] = [(step[max(l - 1, 0):l + 1]).mean() if 0 < l < S - 1 else step[min(l, S - 2)] for l in range(S)]
    return out


# ------------------------------------------------------------------ quantities


def measure(theta, nets, S=12, seed_ref=0, k_nn=5, draws=1000):
    """theta (L, L) angles, L = len(nets) * S.  Returns a JSON-able dict of quantities 1-5."""
    n = len(nets)
    B = _blocks(theta, n, S)
    adj = adjacent_step(theta, n, S)
    ar = np.arange(S)
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    out = dict(nets=list(nets), S=S, adjacent=adj.tolist(), pairs=[])
    # 1-3: per pair of networks
    for a, b in pairs:
        same = B[a, b][ar, ar]
        ab, tie_ab = _argmin_ties(B[a, b], 1)                    # nearest site in B for each site of A
        ba, tie_ba = _argmin_ties(B[a, b], 0)                    # nearest site in A for each site of B
        out['pairs'].append(dict(
            a=nets[a], b=nets[b], type=pair_type(nets[a], nets[b]), same_seed=same_seed(nets[a], nets[b]), same_init=verified_same_init(nets[a], nets[b]),
            same_site=same.tolist(), ratio=_ratio(same, (adj[a] + adj[b]) / 2),
            near_ab=ab.tolist(), near_ba=ba.tolist(),
            near_angle_ab=B[a, b].min(1).tolist(), near_angle_ba=B[a, b].min(0).tolist(),
            ties=int(tie_ab.sum() + tie_ba.sum())))
    # 4: recipe identification.  Nearest layer outside the query's own network.
    L = n * S
    net_of = np.repeat(np.arange(n), S)
    masked = theta.copy()
    masked[net_of[:, None] == net_of[None, :]] = np.inf
    win_layer = masked.argmin(1)
    win_net = net_of[win_layer]
    tw = np.array([nets.index(twin(x, nets)) if twin(x, nets) else -1 for x in nets])
    elig = tw[net_of] >= 0
    hit = (win_net == tw[net_of]) & elig
    rng = np.random.default_rng(seed_ref)
    en = np.flatnonzero(tw >= 0)
    ref = []
    for _ in range(draws):                                       # random perfect matching of the eligible networks
        p = rng.permutation(en)
        m = np.full(n, -1)
        m[p[0::2]], m[p[1::2]] = p[1::2], p[0::2]
        ref.append(float((win_net == m[net_of])[elig].mean()))
    site_of = np.tile(ar, n)
    rec_of = np.repeat(np.array([recipe(x) for x in nets]), S)
    out['recipe_id'] = dict(
        hit=hit.astype(int).tolist(), eligible=elig.astype(int).tolist(), winner_layer=win_layer.tolist(),
        rate=float(hit[elig].mean()), rate_trunk=float(hit[elig & (site_of < TRUNK)].mean()),
        rate_head=float(hit[elig & (site_of >= TRUNK)].mean()),
        by_recipe={r: float(hit[elig & (rec_of == r)].mean()) for r in sorted(set(rec_of[elig]))},
        uniform=float(S / (L - S)), shuffled_mean=float(np.mean(ref)),
        shuffled_q=[float(np.quantile(ref, q)) for q in (0.025, 0.975)], n_queries=int(elig.sum()))
    # 5: neighbour composition
    own = theta.copy()
    np.fill_diagonal(own, np.inf)
    nn = np.argsort(own, 1, kind='stable')[:, :k_nn]
    cross = net_of[nn] != net_of[:, None]
    types = np.array([[pair_type(nets[a], nets[b]) if a != b else 'own network' for b in range(n)] for a in range(n)])
    comp = {}
    for t in PAIR_TYPES + ['own network']:
        obs = (types[net_of[:, None], net_of[nn]] == t).mean(1)                    # per query layer
        cand = ((types[net_of[:, None], net_of[None, :]] == t) & ~np.eye(L, dtype=bool)).sum(1) / (L - 1)
        comp[t] = dict(observed=[float(obs[site_of == s].mean()) for s in range(S)],
                       expected=[float(cand[site_of == s].mean()) for s in range(S)])
    out['neighbours'] = dict(k=k_nn, cross_share=[float(cross[site_of == s].mean()) for s in range(S)],
                             uniform=float((L - S) / (L - 1)), by_type=comp)
    return out


def summarise(m):
    """Pair-type summaries of quantities 1 and 3 from measure()'s output, trunk and head separately."""
    S = m['S']
    out = {}
    for t in PAIR_TYPES:
        ps = [p for p in m['pairs'] if p['type'] == t]
        if not ps:
            continue
        ratio = np.array([p['ratio'] for p in ps], float)
        near = np.concatenate([np.array([p['near_ab'] for p in ps]), np.array([p['near_ba'] for p in ps])])
        exact, within = near == np.arange(S), np.abs(near - np.arange(S)) <= 1
        out[t] = dict(n_pairs=len(ps), ratio_median=np.nanmedian(ratio, 0).tolist(),
                      ratio_min=np.nanmin(ratio, 0).tolist(), ratio_max=np.nanmax(ratio, 0).tolist(),
                      depth_exact=float(exact.mean()), depth_within1=float(within.mean()),
                      depth_exact_trunk=float(exact[:, :TRUNK].mean()), depth_exact_head=float(exact[:, TRUNK:].mean()),
                      depth_exact_by_site=exact.mean(0).tolist())
    return out


def winners(theta, n_nets, S):
    """Every retrieval decision of quantities 3 and 4 as one integer vector (for winner agreement between variants)."""
    B = _blocks(theta, n_nets, S)
    near = np.concatenate([B[a, b].argmin(1) for a in range(n_nets) for b in range(n_nets) if a != b])
    net_of = np.repeat(np.arange(n_nets), S)
    masked = theta.copy()
    masked[net_of[:, None] == net_of[None, :]] = np.inf
    return near, masked.argmin(1)


def spearman_strata(t1, t2, n_nets, S):
    """Spearman correlation of two angle matrices over the strict upper triangle, in SPEC.md's three strata."""
    from scipy.stats import spearmanr
    L = n_nets * S
    iu = np.triu_indices(L, 1)
    net_of, site_of = np.repeat(np.arange(n_nets), S), np.tile(np.arange(S), n_nets)
    cross = net_of[iu[0]] != net_of[iu[1]]
    same_site = cross & (site_of[iu[0]] == site_of[iu[1]])
    x, y = t1[iu], t2[iu]
    return {k: float(spearmanr(x[s], y[s]).statistic) for k, s in
            (('all', slice(None)), ('cross-network', cross), ('cross-network, same site', same_site))}


# ------------------------------------------------------------------ joint readout (quantity 6)


def centred_cosine(a, tol=1e-6):
    """Affinity matrix a (L, L) -> cosine Gram of layer vectors centred on the roster mean, and the kept indices."""
    g = a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean()
    d = np.sqrt(np.clip(np.diag(g), 0, None))
    keep = d > tol * np.median(d)
    g = g[np.ix_(keep, keep)] / d[keep][:, None] / d[keep][None, :]
    return np.clip(g, -1, 1), np.flatnonzero(keep)


def joint_modes(cos, rule='ea10', n_modes=9):
    """Lazy walk M = (I + P) / 2 over layers; non-constant modes by decreasing eigenvalue; coordinates lam * psi."""
    from .kernel import build_walk
    P = build_walk(cos, rule)['P']
    w, U = np.linalg.eigh((np.eye(len(P)) + P) / 2)
    order = np.argsort(-w)
    w, U = w[order], U[:, order] * np.sqrt(len(P))
    return dict(eigenvalues=w[:n_modes + 1].tolist(), modes=U[:, 1:n_modes + 1], coords=U[:, 1:n_modes + 1] * w[1:n_modes + 1])


def eta2(x, groups):
    """One-way eta squared of x over integer group labels (marginal)."""
    x = np.asarray(x, float)
    tot = ((x - x.mean()) ** 2).sum()
    between = sum(((x[groups == g].mean() - x.mean()) ** 2) * (groups == g).sum() for g in np.unique(groups))
    return float(between / tot) if tot > 0 else float('nan')


def classical_mds(theta, dim=2):
    """Classical MDS of the chords 2 sin(theta / 2).  Returns coordinates and the share of squared distance kept."""
    d2 = (2 * np.sin(theta / 2)) ** 2
    n = len(d2)
    J = np.eye(n) - 1 / n
    w, U = np.linalg.eigh(-J @ d2 @ J / 2)
    order = np.argsort(-w)
    w, U = w[order], U[:, order]
    return U[:, :dim] * np.sqrt(np.clip(w[:dim], 0, None)), float(w[:dim].sum() / np.clip(w, 0, None).sum())


def mode_blocks(eigenvalues, first=1, last=9, tol=0.02):
    """Blocks of consecutive modes (0-based indices into the eigenvalue list, constant mode = 0) whose eigenvalues
    differ by less than tol, covering modes first..last-1 whole."""
    w = np.asarray(eigenvalues)
    blocks, cur = [], [first]
    for k in range(first + 1, len(w)):
        if w[k - 1] - w[k] < tol:
            cur.append(k)
        else:
            blocks.append(cur)
            if k >= last:
                return blocks
            cur = [k]
    return blocks + [cur]


def explained_energy(U, groups):
    """Share of an orthonormal block U (L, m) lying in the span of the centred indicators of `groups`."""
    ind = (groups[:, None] == np.unique(groups)[None, :]).astype(float)
    ind -= ind.mean(0)
    Q = np.linalg.qr(ind)[0][:, :ind.shape[1] - 1]
    return float((Q.T @ U).__pow__(2).sum() / U.shape[1])


def subspace_overlap(U, V):
    """Mean squared cosine of the principal angles between the column spans of U and V (same rows)."""
    return subspace_cosines(U, V)[0]


def subspace_cosines(U, V):
    """(mean, smallest) squared cosine of the principal angles between the column spans of U and V."""
    qu, qv = np.linalg.qr(U)[0], np.linalg.qr(V)[0]
    c2 = np.linalg.svd(qu.T @ qv, compute_uv=False) ** 2
    return float(c2.mean()), float(c2.min())
