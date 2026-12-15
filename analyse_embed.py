"""Low-dimensional pictures of the layer space, for the site's embedding viewer.  Writes results/embed.json.

The affinity matrix a(A, B) = <z_A, z_B> is the Gram of the layer vectors, so every layout here is computed from
stored affinities alone (no forward passes, no walks).  Per roster:

- pca:   principal components of the layer vectors centred on the roster mean (eigenvectors of H a H; identical to
         classical MDS of the chords).  Linear and exact; 10 components kept.
- mds:   metric MDS of the angles (SMACOF stress minimisation, started from PCA), in 2 and 3 dimensions.
- umap:  UMAP on the angles (15 neighbours), in 2 and 3 dimensions.  Keeps neighbourhoods, not distances.
- dmap:  the joint readout of SPEC quantity 6 (ea10 walk over layers, lazy, one-step diffusion coordinates).

Every layout is scored against the full-space angles (Spearman over layer pairs; mean overlap of the 10 nearest
layers), per layout and per layer, and each layer's 10 true nearest layers are stored so a viewer can show them (and
recompute the per-layer overlap for any choice of principal components).  The PCA scores are also stored for every
choice of 2 or 3 of the 10 components (`pca.subsets`, key "i,j" or "i,j,k", zero-based, sorted).  `readings` holds a
few full-space summaries quoted by the site (nearest layers outside a layer's own network: architecture, depth, stage).

Each roster also carries `geoms`: the same layouts, components and neighbours for every stored geometry of that roster
(the walk at several neighbourhood sizes and two CKA matrices, ordered local to global; the primary one repeats the
top-level fields), each rotated onto the primary's layout so that switching geometry moves points as little as
possible.  `compare` sets each geometry against the primary: Spearman of the angles over layer pairs (all, within one
network, between networks), each layer's share of its 10 nearest layers kept, and a sample of layer pairs with their
angle in every geometry (for a scatter).

    uv run --group embed python analyse_embed.py
    uv run --group embed python analyse_embed.py --angles-only  # reuse the saved layouts
"""
import argparse
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from layerspace import measure

ROOT = Path(__file__).parent
K_NN, N_PCA, N_NEIGH = 10, 10, 10
ROSTERS = [  # key, run directory, results file carrying the metadata, title
    ('s1-c10', 'c10-23-20261203-053910', 'c10-23', 'Stage 1 · 23 ResNet-20s · CIFAR-10 probe'),
    ('s2-inval', 's2-inval-20261203-064914', 's2-inval', 'Stage 2 · 23 vision networks · ImageNet probe'),
    ('s2-c10up', 's2-c10up-20261203-064915', 's2-c10up', 'Stage 2 · 23 vision networks · upsampled CIFAR-10 probe'),
    ('joint', 's2-joint-20261203-064916', 's2-joint', 'Joint · all 46 networks · CIFAR-10 probe images (32 px for Stage 1, upsampled to 224 px for Stage 2)'),
]


GEOMS = [  # space file, key, label, family; ordered local -> global.  A roster uses those it has stored.
    ('perp-30', 'ea30', 'walk, 30 neighbours', 'walk'),
    ('primary', 'ea100', 'walk, 100 neighbours (primary)', 'walk'),
    ('perp-300', 'ea300', 'walk, 300 neighbours', 'walk'),
    ('cka', 'cka', 'CKA, unit-length activations', 'cka'),
    ('cka_raw', 'cka_raw', 'CKA, raw activations', 'cka'),
]
N_SCATTER = 1500


def load_json(name):
    return json.loads((ROOT / 'results' / f'{name}.json').read_text())


def stage1_meta(nets, sites):
    """Per-network attributes and per-layer rows for the ResNet-20 roster (12 sites each, network-major order)."""
    kind = {'init': 'none', 'rand': 'shuffled labels', 'ae10': 'autoencoder', 'ae64': 'autoencoder'}
    attrs, layers = [], []
    for n in nets:
        rec = measure.recipe(n)
        attrs.append(dict(net=n, family='resnet20', arch='convnet', signal=kind.get(rec, 'labels'), recipe=rec, stage=1))
        for i, s in enumerate(sites):
            layers.append(dict(net=n, site=s, index=i, depth=i / (len(sites) - 1), readout=s in ('pool', 'last')))
    return attrs, layers


def stage2_meta(res):
    attrs = [dict(net=n, family=a['family'], arch=a['arch'], signal=a['signal'], recipe=a.get('pipeline', n), stage=2)
             for n, a in zip(res['nets'], res['attrs'])]
    return attrs, [dict(l) for l in res['layers']]


def procrustes_to(X, ref):
    """Rotate/reflect X (centred) onto ref's leading columns; no scaling.  Makes switching layouts less jarring."""
    X = X - X.mean(0)
    U, _, Vt = np.linalg.svd(X.T @ ref[:, :X.shape[1]])
    return X @ (U @ Vt)


def unit_scale(X):
    return X / np.sqrt((X ** 2).sum(1).mean())


def knn_sets(D, k):
    D = D + np.diag(np.full(len(D), np.inf))
    return np.argsort(D, 1, kind='stable')[:, :k]


def fidelity(X, theta, true_nn):
    """Spearman of layout distance against full-space angle over pairs; per-layer share of the K_NN true nearest kept."""
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    iu = np.triu_indices(len(theta), 1)
    lay_nn = knn_sets(D, K_NN)
    per = np.array([len(set(a) & set(b)) / K_NN for a, b in zip(true_nn, lay_nn)])
    return float(spearmanr(D[iu], theta[iu])[0]), per


def readings(theta, attrs, layers):
    """Full-space summaries for the site's prose.  'Outside' = the 10 nearest layers among other networks' layers."""
    by = {x['net']: x for x in attrs}
    net = np.array([l['net'] for l in layers])
    depth = np.array([l['depth'] for l in layers])
    arch = np.array([by[x]['arch'] for x in net])
    sig = np.array([by[x]['signal'] for x in net])
    stage = np.array([by[x]['stage'] for x in net])
    other = net[:, None] != net[None]
    D = np.where(other, theta, np.inf)
    out_nn = np.argsort(D, 1, kind='stable')[:, :K_NN]
    trained = sig != 'none'
    r = dict(n_trained=int(trained.sum()), n_untrained=int((~trained).sum()))
    gap = np.abs(depth[out_nn] - depth[:, None]).mean(1)
    gap_chance = np.array([np.abs(depth[other[i]] - depth[i]).mean() for i in range(len(net))])
    r['depth_gap'] = dict(observed=round(float(gap.mean()), 3), chance=round(float(gap_chance.mean()), 3))
    own = (net[knn_sets(theta, K_NN)] == net[:, None]).mean(1)
    r['own_net_share'] = dict(trained=round(float(own[trained].mean()), 3),
                              untrained=round(float(own[~trained].mean()), 3) if (~trained).any() else None)
    near = D.min(1)
    r['nearest_outside_median'] = dict(trained=round(float(np.median(near[trained])), 3),
                                       untrained=round(float(np.median(near[~trained])), 3) if (~trained).any() else None)
    if len(set(arch)) > 1:
        same = (arch[out_nn] == arch[:, None]).mean(1)
        cand = np.array([(arch[other[i]] == arch[i]).mean() for i in range(len(net))])
        thirds = [(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01)]
        r['same_arch'] = dict(observed=round(float(same[trained].mean()), 3), candidates=round(float(cand[trained].mean()), 3),
                              by_third=[round(float(same[trained & (depth >= lo) & (depth < hi)].mean()), 3) for lo, hi in thirds])
    if len(set(stage)) > 1:
        same = (stage[out_nn] == stage[:, None]).mean(1)
        cand = np.array([(stage[other[i]] == stage[i]).mean() for i in range(len(net))])
        r['same_stage'] = {str(s): dict(observed=round(float(same[stage == s].mean()), 3), candidates=round(float(cand[stage == s].mean()), 3))
                           for s in (1, 2)}
    return r


def angles(a):
    theta = np.arccos(np.clip((a + a.T) / 2, -1, 1))
    np.fill_diagonal(theta, 0)
    return theta


def export_angles():
    """Keep exact per-network minima, since byte rounding can create ties."""
    dest = ROOT / 'results' / 'embed'
    dest.mkdir(exist_ok=True)
    runs = {key: run for key, run, _, _ in ROSTERS}
    sources = {key: name for name, key, _, _ in GEOMS}
    for r in load_json('embed')['rosters']:
        key, n = r['key'], r['n_layers']
        nets = [x['net'] for x in r['nets']]
        ids = [x['net'] for x in r['layers']]
        sizes = [ids.count(net) for net in nets]
        assert ids == np.repeat(nets, sizes).tolist() and max(sizes) <= 256
        iu = np.triu_indices(n, 1)
        for g in r['geoms']:
            stem = f"{key}.{g['key']}"
            with np.load(ROOT / 'data' / runs[key] / 'space' / (sources[g['key']] + '.npz'), allow_pickle=True) as z:
                assert list(z['nets']) == nets and z['value'].shape == (n, n), stem
                theta = angles(z['value'].astype(float))
            nn = np.array([x['idx'] for x in g['neighbours']])
            assert np.array_equal(knn_sets(theta, N_NEIGH), nn), stem
            assert np.isfinite(theta).all() and theta.max() <= np.pi / 2, stem
            data = np.rint(theta[iu] * (255 / (np.pi / 2))).astype('u1')
            # In browser order the saved ten must be a valid nearest set, allowing byte ties.
            packed = np.zeros((n, n), dtype='u1')
            packed[iu] = data
            packed += packed.T
            near = np.take_along_axis(packed, nn, axis=1)
            assert np.all(np.diff(near.astype(int), axis=1) >= 0), stem
            np.fill_diagonal(packed, 255)
            np.put_along_axis(packed, nn, 255, axis=1)
            assert np.all(near[:, -1] <= packed.min(axis=1)), stem
            best = np.column_stack([a.argmin(axis=1) for a in np.split(theta, np.cumsum(sizes)[:-1], axis=1)])
            data.tofile(dest / f'{stem}.u8')
            best.astype('u1').tofile(dest / f'{stem}.nearest.u8')
            print(stem, n, 'layers checked')


def embed(a, ref=None):
    """`ref`: the primary geometry's PCA coordinates.  Layouts are then rotated onto it, and each principal component
    takes the sign that agrees with the primary's component of the same rank (the axes stay this geometry's own)."""
    from sklearn.manifold import MDS
    import umap
    n = len(a)
    theta = angles(a)
    a = (a + a.T) / 2
    H = np.eye(n) - 1 / n
    w, V = np.linalg.eigh(H @ a @ H)
    w, V = w[::-1], V[:, ::-1]
    pos = np.clip(w, 0, None)
    pca = V[:, :N_PCA] * np.sqrt(pos[:N_PCA])
    if ref is not None:
        pca = pca * np.where((pca * ref).sum(0) < 0, -1, 1)
    out = dict(pca=pca, share=(pos[:N_PCA] / pos.sum()), participation=float(pos.sum() ** 2 / (pos ** 2).sum()))
    pca = pca if ref is None else ref                               # what the non-linear layouts are rotated onto
    for d in (2, 3):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = MDS(d, dissimilarity='precomputed', n_init=1, max_iter=1000, eps=1e-6, random_state=0).fit(theta, init=pca[:, :d])
            u = umap.UMAP(n_components=d, metric='precomputed', n_neighbors=15, min_dist=0.3, random_state=0).fit_transform(theta)
        out[f'mds{d}'] = procrustes_to(m.embedding_, pca)
        out[f'umap{d}'] = procrustes_to(np.asarray(u, float), pca)
    cos, kept = measure.centred_cosine(a)
    assert len(kept) == n, 'a layer has no centred norm; the diffusion map would drop it'
    j = measure.joint_modes(cos, 'ea10', 3)
    co = np.asarray(j['coords'])
    out['dmap3'] = procrustes_to(co, pca)
    out['dmap2'] = procrustes_to(co[:, :2], pca)  # the first two diffusion coordinates, rotated in their own plane
    out['dmap_eigenvalues'] = j['eigenvalues']
    return theta, out


def block(a, ref=None):
    """Layouts, principal components and neighbours of one geometry (one Gram of unit vectors over the layers)."""
    theta, e = embed(a, ref)
    true_nn = knn_sets(theta, K_NN)
    layouts = {}
    for name, X in [('pca2', e['pca'][:, :2]), ('pca3', e['pca'][:, :3]), ('mds2', e['mds2']), ('mds3', e['mds3']),
                    ('umap2', e['umap2']), ('umap3', e['umap3']), ('dmap2', e['dmap2']), ('dmap3', e['dmap3'])]:
        X = np.round(unit_scale(X), 3)  # score exactly the coordinates the page draws
        rho, per = fidelity(X, theta, true_nn)
        layouts[name] = dict(xyz=X.tolist(), spearman=round(rho, 3),
                             nn_overlap=round(float(per.mean()), 3), nn_per_layer=np.round(per, 2).tolist())
    e['pca'] = np.round(e['pca'], 4)  # as stored and drawn
    rho10, per10 = fidelity(e['pca'], theta, true_nn)
    subsets = {}
    for d in (2, 3):
        for cols in itertools.combinations(range(N_PCA), d):
            rho, per = fidelity(e['pca'][:, cols], theta, true_nn)
            subsets[','.join(map(str, cols))] = [round(rho, 3), round(float(per.mean()), 3)]
    nn = knn_sets(theta, N_NEIGH)
    return dict(
        theta=theta, layouts=layouts,
        pca=dict(coords=e['pca'].tolist(), share=np.round(e['share'], 4).tolist(),
                 participation=round(e['participation'], 1), spearman10=round(rho10, 3), nn_overlap10=round(float(per10.mean()), 3),
                 subsets=subsets),
        dmap_eigenvalues=np.round(e['dmap_eigenvalues'], 4).tolist(),
        neighbours=[dict(idx=row.tolist(), theta=np.round(theta[i, row], 4).tolist()) for i, row in enumerate(nn)],
        theta_range=[round(float(theta[np.triu_indices(len(a), 1)].min()), 4), round(float(theta.max()), 4)])


def main():
    s1, s2 = load_json('c10-23'), load_json('s2-inval')
    s1_attrs, s1_layers = stage1_meta(s1['nets'], s1['sites'])
    result = dict(k_nn=K_NN, n_neighbours=N_NEIGH, rosters=[])
    for key, run, res_name, title in ROSTERS:
        z = np.load(ROOT / 'data' / run / 'space' / 'primary.npz', allow_pickle=True)
        a, nets = z['value'].astype(float), [str(x) for x in z['nets']]
        # the stored matrix follows the run's cfg order, which is not the order of results/*.json: look up by name
        if key == 's1-c10':
            pool_a, pool_l = s1_attrs, s1_layers
        elif key == 'joint':
            a2, l2 = stage2_meta(s2)
            pool_a, pool_l = s1_attrs + a2, s1_layers + l2
        else:
            pool_a, pool_l = stage2_meta(load_json(res_name))
        by_net = {x['net']: x for x in pool_a}
        attrs = [by_net[n] for n in nets]
        layers = [l for n in nets for l in pool_l if l['net'] == n]
        sizes = [int(x) for x in z['sizes']] if 'sizes' in z.files else [12] * len(nets)
        assert sizes == [sum(l['net'] == n for l in layers) for n in nets] and len(layers) == len(a), f'{key}: layer layout'
        assert all(l['index'] == i for n in nets for i, l in enumerate(x for x in layers if x['net'] == n)), f'{key}: site order'
        prim = block(a)
        geoms, thetas = [], {}
        for f, gkey, label, fam in GEOMS:
            path = ROOT / 'data' / run / 'space' / f'{f}.npz'
            if not path.exists():
                continue
            if f == 'primary':
                g = prim
            else:
                zz = np.load(path, allow_pickle=True)
                assert [str(x) for x in zz['nets']] == nets and zz['value'].shape == a.shape, f'{key}/{f}: layer layout'
                g = block(zz['value'].astype(float), ref=np.asarray(prim['pca']['coords']))
            thetas[gkey] = g.pop('theta')
            geoms.append(dict(key=gkey, label=label, family=fam, primary=f == 'primary', **g))
        pkey = next(g['key'] for g in geoms if g['primary'])
        theta = thetas[pkey]
        net_of = np.array([l['net'] for l in layers])
        iu = np.triu_indices(len(a), 1)
        same = net_of[iu[0]] == net_of[iu[1]]
        rng = np.random.default_rng(0)
        pick = np.sort(np.concatenate([rng.permutation(np.nonzero(m)[0])[:N_SCATTER] for m in (same, ~same)]))
        nn_p = knn_sets(theta, K_NN)
        compare = dict(primary=pkey, strata=['all pairs', 'same network', 'other network'], geoms={},
                       scatter=dict(i=iu[0][pick].tolist(), j=iu[1][pick].tolist(), same_net=same[pick].astype(int).tolist(),
                                    theta={k: np.round(t[iu][pick], 3).tolist() for k, t in thetas.items()}))
        for k, t in thetas.items():
            if k == pkey:
                continue
            ov = np.array([len(set(x) & set(y)) / K_NN for x, y in zip(nn_p, knn_sets(t, K_NN))])
            compare['geoms'][k] = dict(spearman=[round(float(spearmanr(theta[iu][m], t[iu][m])[0]), 3) for m in (slice(None), same, ~same)],
                                       nn_overlap=round(float(ov.mean()), 3), nn_per_layer=np.round(ov, 2).tolist())
        result['rosters'].append(dict(
            key=key, title=title, run=run, n_layers=len(a), nets=attrs, layers=layers, readings=readings(theta, attrs, layers),
            geoms=geoms, compare=compare, **{k: v for k, v in prim.items() if k != 'theta'}))
        print(key, len(a), {k: (v['spearman'], v['nn_overlap']) for k, v in prim['layouts'].items()},
              'pca share', np.round(sum(prim['pca']['share'][:3]), 3), 'participation', prim['pca']['participation'])
        print(key, 'vs primary', {k: (v['spearman'], v['nn_overlap']) for k, v in compare['geoms'].items()})
    (ROOT / 'results' / 'embed.json').write_text(json.dumps(result, separators=(',', ':')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--angles-only', action='store_true', help='export viewer matrices without recomputing layouts')
    if not parser.parse_args().angles_only:
        main()
    export_angles()
