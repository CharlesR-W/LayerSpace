"""Stage 2 numbers (SPEC.md, "Stage 2"): networks with different numbers of sites.  Local, CPU.

    uv run python analyse2.py data/<run_id> --manifest data/pre_manifest.json --cfg cfg/<name>.json --out results/<name>.json

Layer order is network by network (cfg order), sites in stored order; `sizes` in each space/*.npz gives the counts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

from layerspace import space

PAIR_TYPES = ['untrained involved', 'both labels', 'labels vs label-free (ImageNet-1k)',
              'both label-free (ImageNet-1k)', 'other data involved']
FAMILIES = {'resnet50': 'ResNet-50', 'vitb16': 'ViT-B/16'}


def attrs(man, net):
    """Network attributes used to read results.  Stage 1 ResNet-20s (not in the manifest) get their own class."""
    x = man['networks'].get(net)
    if x is None:
        return dict(backbone='resnet20', arch='convnet-32px', signal='stage1', data='stage1', sites=None)
    sig = {'labels': 'labels', 'nothing': 'none', 'CLIP': 'image-text'}.get(x['trained'], 'label-free')
    return dict(backbone=x['family'], arch='vit' if x['arch'] == 'vit' else 'convnet', signal=sig, data=x['data'],
                sites=x['sites'], pipeline=x['pipeline'], group=x.get('group'), trained=x['trained'])


def family_pair_type(a, b):
    if 'none' in (a['signal'], b['signal']):
        return 'untrained involved'
    if a['data'] != 'ImageNet-1k' or b['data'] != 'ImageNet-1k':
        return 'other data involved'
    if a['signal'] == b['signal'] == 'labels':
        return 'both labels'
    if 'labels' in (a['signal'], b['signal']):
        return 'labels vs label-free (ImageNet-1k)'
    return 'both label-free (ImageNet-1k)'


def angle(a):
    return np.arccos(np.clip(a, -1, 1))


def adjacent(theta, sizes, offs):
    out = []
    for k, o in zip(sizes, offs):
        own = theta[o:o + k, o:o + k]
        step = np.array([own[l, l + 1] for l in range(k - 1)])
        out.append(np.array([step[max(l - 1, 0):l + 1].mean() if 0 < l < k - 1 else step[min(l, k - 2)] for l in range(k)]))
    return out


def nearest_map(block, adj_a):
    """block (S_A, S_B) angles.  The map from A's layers to their nearest layers in B and its summaries."""
    idx = block.argmin(1)
    ang = block.min(1)
    ties = int((np.isclose(block, ang[:, None], rtol=0, atol=1e-12).sum(1) > 1).sum())
    sb = block.shape[1]
    tau = kendalltau(np.arange(len(idx)), idx, variant='b').statistic if len(set(idx.tolist())) > 1 else None
    frac = idx / (sb - 1)
    ratio = np.where(adj_a > 0, ang / np.where(adj_a > 0, adj_a, 1), np.nan)
    return dict(index=idx.tolist(), angle=ang.tolist(), mean_angle=float(ang.mean()), mean_ratio=float(np.nanmean(ratio)),
                tau_b=None if tau is None or not np.isfinite(tau) else float(tau), hit_min=float(frac.min()),
                hit_max=float(frac.max()), ties=ties)


def network_matrices(theta, sizes, offs, adj, keep=None):
    """Quantity 3: path distance (mean nearest angle, both directions averaged), its first-half and second-half
    versions (halves of the query network's depth), the endpoint angle, and the per-direction tau-b and ratio."""
    n = len(sizes)
    keep = keep if keep is not None else [np.ones(k, bool) for k in sizes]
    path, first, second, end = (np.zeros((n, n)) for _ in range(4))
    one_way, tau, ratio = np.full((n, n), np.nan), np.full((n, n), np.nan), np.full((n, n), np.nan)
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            blk = theta[offs[a]:offs[a] + sizes[a], offs[b]:offs[b] + sizes[b]][keep[a]][:, keep[b]]
            m = nearest_map(blk, adj[a][keep[a]])
            one_way[a, b], ratio[a, b] = m['mean_angle'], m['mean_ratio']
            tau[a, b] = np.nan if m['tau_b'] is None else m['tau_b']
            ang = np.array(m['angle'])
            h = len(ang) // 2
            first[a, b], second[a, b] = ang[:h].mean(), ang[h:].mean()
            end[a, b] = theta[offs[a] + sizes[a] - 1, offs[b] + sizes[b] - 1]
    path = (one_way + one_way.T) / 2
    np.fill_diagonal(path, 0)
    return dict(path=path, one_way=one_way, first_half=(first + first.T) / 2, second_half=(second + second.T) / 2,
                endpoint=end, tau_b=tau, ratio=ratio)


def strata_spearman(t1, t2, net_of, backbone_of):
    iu = np.triu_indices(len(t1), 1)
    cross = net_of[iu[0]] != net_of[iu[1]]
    xb = backbone_of[iu[0]] != backbone_of[iu[1]]
    x, y = t1[iu], t2[iu]
    return {k: float(spearmanr(x[s], y[s]).statistic) for k, s in (('all', slice(None)), ('cross-network', cross), ('cross-backbone', xb))}


def offdiag_spearman(A, B):
    iu = np.triu_indices(len(A), 1)
    return float(spearmanr(A[iu], B[iu]).statistic)


def references(root, nets, rule='ea100', power=1):
    so, sd, B, D, counts, n = [], [], [], [], None, None
    for net in nets:
        st = json.loads((root / 'walks' / net / 'stats.json').read_text())
        counts = np.array(st['class_counts']) if st.get('class_counts') else None
        n = st['n']
        for lay in st['layers']:
            o = lay[rule][f'p{power}']
            so.append(o['s_off'])
            sd.append(o['s_diag'])
            if counts is not None and 'block' in o:
                B.append(np.array(o['block']))
                D.append(np.array(o['block_diag']))
    ref = space.perm_reference(np.array(so), np.array(sd), n)
    cls = None
    if counts is not None and len(B) == len(so):
        L = len(so)
        cls = np.ones((L, L))
        for i in range(L):
            for j in range(i + 1, L):
                cls[i, j] = cls[j, i] = space.class_reference(B[i], D[i], B[j], D[j], counts)
    return ref, cls


def load_fid(root, kind, L):
    d = root / 'fid' / kind
    if not d.exists():
        return None
    f, seen = np.eye(L), np.eye(L, dtype=bool)
    for p in sorted(d.glob('rows_*.npz')):
        z = np.load(p)
        lo, v = int(z['lo']), z['value']
        for r in range(v.shape[0]):
            ok = np.isfinite(v[r])
            f[lo + r, ok] = v[r, ok]
            f[ok, lo + r] = v[r, ok]
            seen[lo + r, ok] = seen[ok, lo + r] = True
    return f if seen.all() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    root = Path(a.run)
    cfg = json.loads(Path(a.cfg).read_text())
    man = json.loads(Path(a.manifest).read_text())
    nets = cfg['nets']
    z = np.load(root / 'space' / 'primary.npz')
    assert list(z['nets']) == nets
    sizes = [int(x) for x in z['sizes']]
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    L = int(offs[-1])
    A = [attrs(man, x) for x in nets]
    stats = [json.loads((root / 'walks' / x / 'stats.json').read_text()) for x in nets]
    sites = [st['sites'] or [f's{i}' for i in range(k)] for st, k in zip(stats, sizes)]
    net_of = np.repeat(np.arange(len(nets)), sizes)
    backbone_of = np.unique([A[i]['backbone'] for i in net_of], return_inverse=True)[1]
    frac = np.concatenate([np.arange(k) / (k - 1) for k in sizes])
    # fragile layers: neighbour lists DepthEmbedding flags (ties among the 15 nearest, or a zero 5th-percentile gap)
    fragile = np.zeros(L, bool)
    for i, st in enumerate(stats):
        fr = st.get('fragile') or {}
        if 'ties15' in fr and len(fr['ties15']) >= sizes[i]:
            fragile[offs[i]:offs[i] + sizes[i]] |= np.array(fr['ties15'][:sizes[i]]) > 0
        if 'gap15_p5' in fr and len(fr['gap15_p5']) >= sizes[i]:
            fragile[offs[i]:offs[i] + sizes[i]] |= np.array(fr['gap15_p5'][:sizes[i]]) <= 0
    theta = {'primary': angle(z['value'])}
    names = {'cka': 'baseline: CKA', 'knnov': 'baseline: neighbour overlap'}
    for b in cfg.get('baselines', []):
        if b in names and (root / 'space' / f'{b}.npz').exists():
            theta[names[b]] = angle(np.load(root / 'space' / f'{b}.npz')['value'])
    f = load_fid(root, 'procrustes', L)
    if f is not None:
        theta['baseline: Procrustes'] = angle(f)
    ref, cls = references(root, nets)
    res = dict(run=root.name, probe=cfg['probe'], nets=nets, sizes=sizes, sites=sites, attrs=A, fragile=fragile.tolist(),
               self_err=float(np.abs(np.diag(z['value']) - 1).max()), variants={}, inputs={})
    # input checks
    ids = [st.get('ids') for st in stats if st.get('probe') == cfg['probe']]
    sha = {st.get('probe_sha256') for st in stats if st.get('probe') == cfg['probe']}
    res['inputs'] = dict(ids_identical=all(i == ids[0] for i in ids) if ids and ids[0] else None, n_probe_hashes=len(sha),
                         sites_match_manifest=all(A[i]['sites'] is None or A[i]['sites'][:sizes[i]] == sites[i] or cfg.get('gram_files') for i in range(len(nets))),
                         max_row_err=float(max(l['ea100']['row_err'] for st in stats for l in st['layers'])),
                         perplexity_range=[float(min(l['ea100']['perplexity'] for st in stats for l in st['layers'])),
                                           float(max(l['ea100']['perplexity'] for st in stats for l in st['layers']))],
                         knn_rows_differing=int(sum(l.get('knn_rows_differing', 0) for st in stats for l in st['layers'])),
                         n_fragile=int(fragile.sum()),
                         fragile_layers=[f'{nets[net_of[i]]}:{sites[net_of[i]][i - offs[net_of[i]]]}' for i in np.flatnonzero(fragile)])
    keep_solid = [~fragile[offs[i]:offs[i] + sizes[i]] for i in range(len(nets))]
    for name, t in theta.items():
        adj = adjacent(t, sizes, offs)
        nm = network_matrices(t, sizes, offs, adj)
        v = dict(matrices={k: np.where(np.isfinite(m), m, None).tolist() for k, m in nm.items()},
                 spearman_vs_primary=strata_spearman(t, theta['primary'], net_of, backbone_of),
                 path_spearman_vs_primary=offdiag_spearman(nm['path'], network_matrices(theta['primary'], sizes, offs, adjacent(theta['primary'], sizes, offs))['path']))
        if all(k.sum() >= 3 for k in keep_solid) and fragile.any():
            v['path_without_fragile'] = network_matrices(t, sizes, offs, adj, keep_solid)['path'].tolist()
        # quantity 1: same-site closeness within the two backbone families
        fam = {}
        for key, label in FAMILIES.items():
            members = [i for i in range(len(nets)) if A[i]['backbone'] == key]
            rows = []
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    i, j = members[x], members[y]
                    same = np.array([t[offs[i] + l, offs[j] + l] for l in range(sizes[i])])
                    den = (adj[i] + adj[j]) / 2
                    rows.append(dict(a=nets[i], b=nets[j], type=family_pair_type(A[i], A[j]), same_site=same.tolist(),
                                     ratio=[float(s / d) if d > 0 else None for s, d in zip(same, den)]))
            fam[label] = dict(members=[nets[i] for i in members], sites=sites[members[0]] if members else [], pairs=rows,
                              adjacent={nets[i]: adj[i].tolist() for i in members})
        v['families'] = fam
        if name == 'primary':
            # quantity 2 for every ordered pair, and the reference angles for the family lines
            maps = {}
            for i in range(len(nets)):
                for j in range(len(nets)):
                    if i != j:
                        maps[f'{nets[i]}>{nets[j]}'] = nearest_map(t[offs[i]:offs[i] + sizes[i], offs[j]:offs[j] + sizes[j]], adj[i])
            v['maps'] = maps
            v['theta'] = np.round(t, 4).tolist()
            v['excess'] = np.round(z['value'] - ref, 4).tolist()
            v['ref_perm_angle_mean'] = float(angle(ref[np.triu_indices(L, 1)]).mean())
            v['ref_perm_angle'] = np.round(angle(ref), 3).tolist()
            v['ref_class_angle'] = np.round(angle(cls), 3).tolist() if cls is not None else None
            v['adjacent'] = [x.tolist() for x in adj]
            # quantity 4: neighbour composition by depth bin
            masked = t.copy()
            masked[net_of[:, None] == net_of[None, :]] = np.inf
            nn = np.argsort(masked, 1, kind='stable')[:, :5]
            bb = np.array([A[i]['backbone'] for i in net_of])
            ar = np.array([A[i]['arch'] for i in net_of])
            cat = np.where(bb[:, None] == bb[None, :], 0, np.where(ar[:, None] == ar[None, :], 1, 2))
            other = net_of[:, None] != net_of[None, :]
            bins = np.minimum((frac * 5).astype(int), 4)
            comp = []
            for c, label in enumerate(['same backbone', 'same class, other backbone', 'other class']):
                obs = (np.take_along_axis(cat, nn, 1) == c).mean(1)
                exp = ((cat == c) & other).sum(1) / other.sum(1)
                comp.append(dict(category=label, observed=[float(obs[bins == q].mean()) for q in range(5)],
                                 expected=[float(exp[bins == q].mean()) for q in range(5)],
                                 by_class={k: [float(obs[(bins == q) & (ar == k)].mean()) if ((bins == q) & (ar == k)).any() else None for q in range(5)]
                                           for k in sorted(set(ar.tolist()))}))
            v['neighbours'] = comp
            d2 = (2 * np.sin(t / 2)) ** 2
            J = np.eye(L) - 1 / L
            w, U = np.linalg.eigh(-J @ d2 @ J / 2)
            o = np.argsort(-w)
            v['mds'] = dict(xy=(U[:, o[:3]] * np.sqrt(np.clip(w[o[:3]], 0, None))).tolist(),
                            retained_2d=float(w[o[:2]].sum() / np.clip(w, 0, None).sum()),
                            retained_3d=float(w[o[:3]].sum() / np.clip(w, 0, None).sum()))
        res['variants'][name] = v
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))
    P = np.array(res['variants']['primary']['matrices']['path'], float)
    print(f"{root.name}: {len(nets)} networks, {L} layers; fragile {int(fragile.sum())}; self err {res['self_err']:.1e}")
    for i, x in enumerate(nets):
        o = np.argsort(np.where(np.arange(len(nets)) == i, np.inf, P[i]))[:3]
        print(f"  {x:16s} nearest: " + ', '.join(f'{nets[j]} {P[i, j]:.2f}' for j in o))
    for name, v in res['variants'].items():
        print(f"  {name:30s} rho {v['spearman_vs_primary']}  path rho {v['path_spearman_vs_primary']:.2f}")


if __name__ == '__main__':
    main()
