"""Double difference for the Stage 2 image networks at the representation endpoints (added after the review).

    uv run python pointwise/vision_dd.py data/pointwise/vision/<run> --out results/pointwise-vision-dd.json

For every four networks A, B, C, D and each of the three ways to pair them, the contrast x_AB + x_CD - x_AC - x_BD of
the per-image dissimilarity is correlated (Spearman) with the same contrast of the Jensen-Shannon divergence J.  Additive
per-image and per-network effects cancel in the contrast, so what is left is specific to the pairs.
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

MEAS = ['ea100', 'ea30', 'knn15', 'knn100', 'cka']


def sp(x, y):
    a, b = rankdata(x), rankdata(y)
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); root = Path(a.root)
    beh = np.load(root / 'behaviour.npz')
    nets = sorted(p.name for p in (root / 'net' / 's2').iterdir())
    X, J = {}, {}
    for d in (root / 'pair' / 's2').iterdir():
        pj = json.loads((d / 'pair.json').read_text()); z = np.load(d / 'pair.npz')
        A, B = pj['A'], pj['B']
        end = (len(pj['sites_A']) - 1, len(pj['sites_B']) - 1)
        k = [i for i, s in enumerate(z['sel'].tolist()) if tuple(s) == end]
        assert len(k) == 1, (A, B, end)
        key = frozenset((A, B))
        X[key] = {m: (np.arccos(np.clip(z[f'b_{m}'][k[0]].astype(float), 0, 1)) if m.startswith('ea') else 1 - z[f'b_{m}'][k[0]].astype(float)) for m in MEAS}
        J[key] = (beh[f'J__s2:{A}/{B}'] if f'J__s2:{A}/{B}' in beh.files else beh[f'J__s2:{B}/{A}']).astype(float)
    rows = {m: [] for m in MEAS}; raw = {m: [] for m in MEAS}
    quads = []
    for q in itertools.combinations(nets, 4):
        A, B, C, D = q
        for (p1, p2), (q1, q2) in [(((A, B), (C, D)), ((A, C), (B, D))), (((A, B), (C, D)), ((A, D), (B, C))), (((A, C), (B, D)), ((A, D), (B, C)))]:
            j = [J[frozenset(p)] for p in (p1, p2, q1, q2)]; cj = j[0] + j[1] - j[2] - j[3]
            quads.append(q)
            for m in MEAS:
                x = [X[frozenset(p)][m] for p in (p1, p2, q1, q2)]
                rows[m].append(sp(x[0] + x[1] - x[2] - x[3], cj))
    for key in X:
        for m in MEAS:
            raw[m].append(sp(X[key][m], J[key]))
    # the walk against each other measure on the same contrasts, and with each network left out in turn
    paired = {}
    for m in MEAS:
        if m == 'ea100':
            continue
        d = np.array(rows['ea100']) - np.array(rows[m])
        loo = [float(d[[n not in q for q in quads]].mean()) for n in nets]
        paired[m] = dict(mean_diff=float(d.mean()), share_walk_larger=float((d > 0).mean()), loo_net_min=min(loo), loo_net_max=max(loo))
    out = dict(nets=nets, n_contrasts=len(rows['ea100']), n_pairs=len(X),
               double_difference={m: dict(mean=float(np.mean(v)), q05=float(np.quantile(v, .05)), q50=float(np.median(v)), q95=float(np.quantile(v, .95)), share_positive=float(np.mean(np.array(v) > 0))) for m, v in rows.items()},
               paired_vs_ea100=paired,
               raw={m: dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v))) for m, v in raw.items()})
    Path(a.out).write_text(json.dumps(out)); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
