"""Turn a fetched run (data/<run_id>/) into the numbers of SPEC.md.  Local, CPU, seconds.

    uv run python analyse.py data/<run_id> [--out results/<name>.json]

Reads space/*.npz (layer-by-layer matrices), fid/<kind>/rows_*.npz (exact fidelities), walks/<net>/stats.json
(per-layer statistics for the two references).  Writes one JSON with every variant's angle matrix summary,
quantities 1-7 and the joint readout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from layerspace import measure, space

S = 12


def angle(a):
    return np.arccos(np.clip(a, -1, 1))


def load_fid(root, kind, L):
    d = root / 'fid' / kind
    if not d.exists():
        return None
    f = np.eye(L)
    seen = np.eye(L, dtype=bool)
    for p in sorted(d.glob('rows_*.npz')):
        z = np.load(p)
        lo, v = int(z['lo']), z['value']
        for r in range(v.shape[0]):
            ok = np.isfinite(v[r])
            f[lo + r, ok] = v[r, ok]
            f[ok, lo + r] = v[r, ok]
            seen[lo + r, ok] = seen[ok, lo + r] = True
    return f if seen.all() else None


def references(root, nets, rule, power):
    """Exact permutation and within-class reference affinity matrices for one square-root variant."""
    so, sd, B, D = [], [], [], []
    counts = None
    for net in nets:
        st = json.loads((root / 'walks' / net / 'stats.json').read_text())
        counts = np.array(st['class_counts']) if st.get('class_counts') else None
        n = st['n']
        for lay in st['layers']:
            o = lay[rule][f'p{power}']
            so.append(o['s_off'])
            sd.append(o['s_diag'])
            if counts is not None:
                B.append(np.array(o['block']))
                D.append(np.array(o['block_diag']))
    ref = space.perm_reference(np.array(so), np.array(sd), n)
    cls = None
    if counts is not None:
        L = len(so)
        cls = np.ones((L, L))
        for i in range(L):
            for j in range(i + 1, L):
                cls[i, j] = cls[j, i] = space.class_reference(B[i], D[i], B[j], D[j], counts)
    return ref, cls


def walk_report(root, nets, rules):
    out = {}
    for r in rules:
        rows = [lay[r] for net in nets for lay in json.loads((root / 'walks' / net / 'stats.json').read_text())['layers']]
        perp = np.array([x['perplexity'] for x in rows])
        out[r] = dict(perplexity_min=float(perp.min()), perplexity_median=float(np.median(perp)),
                      perplexity_max=float(perp.max()), max_row_err=float(max(x['row_err'] for x in rows)),
                      max_zero_share=float(max(x['zero_share'] for x in rows)),
                      rows_off_target=int(sum(x.get('rows_off_target', 0) for x in rows)),
                      max_sinkhorn_err=float(max(x['sinkhorn_err'] for x in rows)))
    lays = [lay for net in nets for lay in json.loads((root / 'walks' / net / 'stats.json').read_text())['layers']]
    out['inputs'] = dict(max_diag_err=float(max(x['diag_err'] for x in lays)), max_sym_err=float(max(x['sym_err'] for x in lays)),
                         knn_rows_differing=int(sum(x.get('knn_rows_differing', 0) for x in lays)),
                         knn_rows_total=len(lays) * json.loads((root / 'walks' / nets[0] / 'stats.json').read_text())['n'],
                         max_G_negative_mass=float(max((x['G']['negative_mass'] for x in lays if 'G' in x), default=0)))
    labels = [json.loads((root / 'walks' / net / 'stats.json').read_text())['labels'] for net in nets]
    out['inputs']['labels_identical'] = all(l == labels[0] for l in labels)
    return out


def joint(aff, nets, centred=True, rule='ea10'):
    L = len(nets) * S
    site = np.tile(np.arange(S), len(nets))
    rec = np.repeat(np.array([measure.recipe(x) for x in nets]), S)
    if centred:
        cos, kept = measure.centred_cosine(aff)
    else:
        cos, kept = np.clip(aff, -1, 1), np.arange(L)
    jm = measure.joint_modes(cos, rule, n_modes=min(14, len(kept) - 2))
    w = np.array(jm['eigenvalues'])
    blocks = [b for b in measure.mode_blocks(w) if b[-1] < len(w) - 1 or len(b) == 1]
    U = jm['modes'] / np.sqrt(len(kept))                         # orthonormal columns; column k-1 is mode k
    rep = []
    for b in blocks:
        Ub = U[:, [k - 1 for k in b]]
        item = dict(modes=[k + 1 for k in b], eigenvalues=w[b].tolist(),
                    site_energy=measure.explained_energy(Ub, site[kept]),
                    recipe_energy=measure.explained_energy(Ub, np.unique(rec[kept], return_inverse=True)[1]))
        if len(b) == 1:
            from scipy.stats import spearmanr
            item['abs_spearman_site'] = float(abs(spearmanr(Ub[:, 0], site[kept]).statistic))
        rep.append(item)
    return dict(eigenvalues=w.tolist(), blocks=rep, coords=jm['coords'][:, :3].tolist(), kept=kept.tolist(),
                modes=jm['modes'][:, :6].tolist(), dropped=sorted(set(range(L)) - set(kept.tolist()))), U, kept, blocks


def loro(aff, nets, U_full, kept_full, blocks):
    """Leave-one-recipe-out: cumulative subspace overlap through each block, per removed recipe."""
    out = {}
    recs = sorted({measure.recipe(x) for x in nets})
    for r in recs:
        keep_nets = [x for x in nets if measure.recipe(x) != r]
        idx = np.array([i * S + l for i, x in enumerate(nets) if measure.recipe(x) != r for l in range(S)])
        _, U_red, kept_red, blocks_red = joint(aff[np.ix_(idx, idx)], keep_nets)
        common = np.intersect1d(kept_full, idx[kept_red])
        rows_full = np.searchsorted(kept_full, common)
        rows_red = np.searchsorted(idx[kept_red], common)
        ends_red = {b[-1] for b in blocks_red}
        res = []
        for b in blocks:
            k = b[-1]                                             # modes 1..k (non-constant), columns 0..k-1
            if k not in ends_red or k > U_red.shape[1]:
                res.append(None)                                  # unresolved: the cutoff splits a reduced-roster block
                continue
            A, Bm = U_full[rows_full][:, :k], U_red[rows_red][:, :k]
            if min(np.linalg.matrix_rank(A), np.linalg.matrix_rank(Bm)) < k:
                res.append(None)
                continue
            res.append(measure.subspace_overlap(A, Bm))
        out[r] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--out')
    a = ap.parse_args()
    root = Path(a.run)
    man = json.loads((root / 'MANIFEST.json').read_text())
    cfg = man['cfg']
    nets = cfg['nets']
    n, L = len(nets), len(nets) * S
    res = dict(run_id=man['run_id'], probe=cfg['probe'], half=cfg.get('half'), nets=nets, sites=measure.SITES,
               recipes=[measure.recipe(x) for x in nets], variants={}, failed=man['failed'])
    rules = sorted({r for r, _ in cfg['variants'].values()})
    res['walks'] = walk_report(root, nets, rules)
    theta, aff = {}, {}
    for name, (rule, power) in cfg['variants'].items():
        z = np.load(root / 'space' / f'{name}.npz')
        assert list(z['nets']) == nets
        aff[name] = z['value']
        theta[name] = angle(z['value'])
        ref, cls = references(root, nets, rule, int(power))
        res['variants'][name] = dict(kind='square-root', rule=rule, power=int(power), self_err=float(np.abs(np.diag(z['value']) - 1).max()),
                                     ref_perm=ref.tolist() if name == 'primary' else None,
                                     ref_class=cls.tolist() if name == 'primary' and cls is not None else None,
                                     ref_perm_mean=float(ref[np.triu_indices(L, 1)].mean()))
    for name in cfg.get('baselines', []):
        z = np.load(root / 'space' / f'{name}.npz')
        key = {'cka': 'baseline: CKA', 'knnov': 'baseline: neighbour overlap', 'bures_r': 'bures (rank 256)',
               'procrustes_r': 'baseline: Procrustes (rank 256)'}[name]
        theta[key] = angle(z['value'])
        res['variants'][key] = dict(kind='baseline' if 'baseline' in key else 'fidelity', self_err=float(np.abs(np.diag(z['value']) - 1).max()))
        if 'share' in z:
            res['variants'][key]['retained_share'] = z['share'].tolist()
    for kind, key in (('bures', 'bures'), ('procrustes', 'baseline: Procrustes')):
        f = load_fid(root, kind, L)
        if f is not None:
            theta[key] = angle(f)
            res['variants'][key] = dict(kind='baseline' if 'baseline' in key else 'fidelity', exact=True)
            rk = key + ' (rank 256)' if kind == 'bures' else 'baseline: Procrustes (rank 256)'
            if rk in theta:
                iu = np.triu_indices(L, 1)
                share = np.array(res['variants'][rk]['retained_share'])
                bound = np.arccos(np.sqrt(share))[:, None] + np.arccos(np.sqrt(share))[None, :]
                err = np.abs(theta[rk] - theta[key])
                res['variants'][rk]['vs_exact'] = dict(max_abs=float(err[iu].max()), median_abs=float(np.median(err[iu])),
                                                       bound_violations=int((err[iu] > bound[iu] + 1e-6).sum()),
                                                       median_bound=float(np.median(bound[iu])))
    near0, rec0 = measure.winners(theta['primary'], n, S)
    for name, t in theta.items():
        m = measure.measure(t, nets, S)
        near, rec = measure.winners(t, n, S)
        v = res['variants'][name]
        v['summary'] = measure.summarise(m)
        v['recipe_id'] = {k: m['recipe_id'][k] for k in ('rate', 'rate_trunk', 'rate_head', 'by_recipe', 'uniform',
                                                         'shuffled_mean', 'shuffled_q', 'n_queries')}
        v['winner_agreement'] = dict(depth=float((near == near0).mean()), recipe=float((rec == rec0).mean()))
        v['spearman_vs_primary'] = measure.spearman_strata(t, theta['primary'], n, S)
        v['ties'] = int(sum(p['ties'] for p in m['pairs']))
        if name == 'primary':
            res['primary'] = dict(theta=t.tolist(), affinity=aff['primary'].tolist(), pairs=m['pairs'],
                                  adjacent=m['adjacent'], recipe_id=m['recipe_id'], neighbours=m['neighbours'])
            xy, kept = measure.classical_mds(t, 3)
            res['primary']['mds'] = dict(xy=xy.tolist(), retained_2d=measure.classical_mds(t, 2)[1], retained_3d=kept)
    names = list(theta)
    res['spearman'] = dict(names=names, strata={})
    for stratum in ('all', 'cross-network', 'cross-network, same site'):
        M = np.eye(len(names))
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                M[i, j] = M[j, i] = measure.spearman_strata(theta[names[i]], theta[names[j]], n, S)[stratum]
        res['spearman']['strata'][stratum] = M.tolist()
    if n >= 6:
        jr, U, kept, blocks = joint(aff['primary'], nets)
        jr['leave_one_recipe_out'] = loro(aff['primary'], nets, U, kept, blocks)
        jr['uncentred'] = joint(aff['primary'], nets, centred=False)[0]
        jr['knn5'] = joint(aff['primary'], nets, rule='knn5')[0]
        for k in ('uncentred', 'knn5'):
            jr[k] = dict(eigenvalues=jr[k]['eigenvalues'], blocks=jr[k]['blocks'])
        res['joint'] = jr
    res['timing'] = {k: dict(wall_s=v['wall_s'], unit_seconds=v['unit_seconds'], n_units=len(v['units']))
                     for k, v in man['stages'].items()}
    out = Path(a.out) if a.out else Path('results') / f"{man['run_id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    # console summary
    print(f"{man['run_id']}: {n} networks, {L} layers, probe {cfg['probe']}; failed units: {len(man['failed'])}")
    for name, v in res['variants'].items():
        s = v.get('summary', {})
        tw = s.get('trained twin', {})
        oc = s.get('other classifier recipe', {})
        print(f"  {name:34s} depth-id twin {tw.get('depth_exact', float('nan')):.2f} other {oc.get('depth_exact', float('nan')):.2f}"
              f"  recipe-id {v['recipe_id']['rate']:.2f} (unif {v['recipe_id']['uniform']:.3f})"
              f"  rho_all {v['spearman_vs_primary']['all']:.2f}")
    print('  timing', json.dumps(res['timing']))


if __name__ == '__main__':
    main()
