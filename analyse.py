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


KS = (1, 2, 3, 5, 8)                                             # cumulative subspaces: non-constant modes 1..k


def joint(aff, nets, centred=True, rule='ea10'):
    """Quantity 6.  Returns (report, U, kept, w): U has orthonormal columns, column k-1 is non-constant mode k."""
    from scipy.stats import spearmanr
    L = len(nets) * S
    site = np.tile(np.arange(S), len(nets))
    rec = np.unique(np.repeat(np.array([measure.recipe(x) for x in nets]), S), return_inverse=True)[1]
    if centred:
        cos, kept = measure.centred_cosine(aff)
    else:
        cos, kept = np.clip(aff, -1, 1), np.arange(L)
    jm = measure.joint_modes(cos, rule, n_modes=24)
    w = np.array(jm['eigenvalues'])
    U = jm['modes'] / np.sqrt(len(kept))
    blocks = []
    for b in measure.mode_blocks(w):                             # SPEC.md's rule: gaps below 0.02 join modes
        Ub = U[:, [k - 1 for k in b]]
        item = dict(modes=[int(b[0]), int(b[-1])], open_ended=bool(b[-1] >= len(w) - 1),
                    site_energy=measure.explained_energy(Ub, site[kept]), recipe_energy=measure.explained_energy(Ub, rec[kept]))
        if len(b) == 1:
            item['abs_spearman_site'] = float(abs(spearmanr(Ub[:, 0], site[kept]).statistic))
        blocks.append(item)
    cum = [dict(k=k, gap_after=float(w[k] - w[k + 1]), site_energy=measure.explained_energy(U[:, :k], site[kept]),
                recipe_energy=measure.explained_energy(U[:, :k], rec[kept])) for k in KS]
    per_mode = [dict(mode=k, eigenvalue=float(w[k]), abs_spearman_site=float(abs(spearmanr(U[:, k - 1], site[kept]).statistic)),
                     site_eta2=measure.eta2(U[:, k - 1], site[kept]), recipe_eta2=measure.eta2(U[:, k - 1], rec[kept]))
                for k in range(1, 9)]
    rep = dict(eigenvalues=w.tolist(), blocks=blocks, cumulative=cum, per_mode=per_mode, kept=kept.tolist(),
               coords=jm['coords'][:, :3].tolist(), modes=jm['modes'][:, :8].tolist(),
               dropped=sorted(set(range(L)) - set(kept.tolist())))
    return rep, U, kept, w


def loro(aff, nets, U_full, kept_full, w_full):
    """Leave-one-recipe-out: overlap of the cumulative subspaces (modes 1..k) with the full roster's, on the common
    layers, with the reduced roster's eigengap after mode k.  None if a restricted basis loses rank."""
    out = {}
    for r in sorted({measure.recipe(x) for x in nets}):
        keep_nets = [x for x in nets if measure.recipe(x) != r]
        idx = np.array([i * S + l for i, x in enumerate(nets) if measure.recipe(x) != r for l in range(S)])
        _, U_red, kept_red, w_red = joint(aff[np.ix_(idx, idx)], keep_nets)
        common = np.intersect1d(kept_full, idx[kept_red])
        rows_full, rows_red = np.searchsorted(kept_full, common), np.searchsorted(idx[kept_red], common)
        res = []
        for k in KS:
            A, Bm = U_full[rows_full][:, :k], U_red[rows_red][:, :k]
            ok = min(np.linalg.matrix_rank(A), np.linalg.matrix_rank(Bm)) == k
            mean, worst = measure.subspace_cosines(A, Bm) if ok else (None, None)
            res.append(dict(k=k, overlap=mean, worst=worst, gap_after=float(w_red[k] - w_red[k + 1]),
                            gap_after_full=float(w_full[k] - w_full[k + 1])))
        # the spec's whole-block overlap: cumulative through each full-roster block that also ends a reduced block
        ends_red = {b[-1] for b in measure.mode_blocks(w_red) if b[-1] < len(w_red) - 1}
        blocks = []
        for b in measure.mode_blocks(w_full):
            k = b[-1]
            if k >= len(w_full) - 1 or k not in ends_red or k > U_red.shape[1]:
                blocks.append(dict(through=int(k), overlap=None))               # unresolved
            else:
                mean, worst = measure.subspace_cosines(U_full[rows_full][:, :k], U_red[rows_red][:, :k])
                blocks.append(dict(through=int(k), overlap=mean, worst=worst))
        out[r] = dict(prefixes=res, blocks=blocks)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--out')
    ap.add_argument('--cfg', help='config file, used when the run has no MANIFEST.json')
    a = ap.parse_args()
    root = Path(a.run)
    if (root / 'MANIFEST.json').exists():
        man = json.loads((root / 'MANIFEST.json').read_text())
    else:
        man = dict(run_id=root.name, cfg=json.loads(Path(a.cfg).read_text()), failed=[], stages={})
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
        jr, U, kept, w_main = joint(aff['primary'], nets)
        jr['leave_one_recipe_out'] = loro(aff['primary'], nets, U, kept, w_main)
        for k, kw in (('uncentred', dict(centred=False)), ('knn5', dict(rule='knn5'))):
            alt, U2, kept2, w2 = joint(aff['primary'], nets, **kw)
            common = np.intersect1d(kept, kept2)
            ra, rb = np.searchsorted(kept, common), np.searchsorted(kept2, common)
            ov = []
            for q in KS:
                mean, worst = measure.subspace_cosines(U[ra][:, :q], U2[rb][:, :q])
                ov.append(dict(k=q, overlap=mean, worst=worst, gap_after=float(w2[q] - w2[q + 1]), gap_after_main=float(w_main[q] - w_main[q + 1])))
            jr[k] = dict(eigenvalues=alt['eigenvalues'][:10], cumulative=alt['cumulative'], blocks=alt['blocks'], overlap_with_main=ov)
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
