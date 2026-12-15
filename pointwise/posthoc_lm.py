"""Post-hoc readings added after probe A was seen (not part of the fixed analysis; reported as such).

    uv run python pointwise/posthoc_lm.py data/pointwise/<run> --out results/pointwise-lm-posthoc-<tag>.json

What does a token's between-seed dissimilarity track?  Per site and score, averaged over the six 160m seed pairs:
Spearman with the loss of a third seed, the same given the pair's mean prediction entropy, Spearman with that entropy,
and Spearman with how many probe tokens share the token's current token id.
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np
from analyse_lm import SCORES, Run, spearman, partial_spearman, quintiles


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); run = Run(a.root)
    seeds = [m for m in run.names if m.startswith('160m-s')]
    cur = run.probe['cur']; mult = np.bincount(cur)[cur].astype(float)
    S = run.sites(seeds[0]); rows = []
    for l in range(S):
        acc = {s: dict(rho_loss=[], partial_loss_entropy=[], rho_entropy=[], rho_multiplicity=[]) for s in SCORES}
        byq = []
        for x, y in itertools.combinations(seeds, 2):
            c = next(s for s in seeds if s not in (x, y))
            lc, H = run.loss(c), (run.entropy(x) + run.entropy(y)) / 2
            sc = run.scores(x, y, l)
            q = quintiles(H)
            byq.append([float(sc['walk'][q == j].mean()) for j in range(5)])
            for s in SCORES:
                if not np.isfinite(sc[s]).any():
                    continue
                acc[s]['rho_loss'].append(spearman(sc[s], lc)); acc[s]['partial_loss_entropy'].append(partial_spearman(sc[s], lc, [H]))
                acc[s]['rho_entropy'].append(spearman(sc[s], H)); acc[s]['rho_multiplicity'].append(spearman(sc[s], mult))
        rows.append(dict(site=l, walk_angle_by_entropy_quintile=np.mean(byq, 0).tolist(),
                         **{s: {k: dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v))) for k, v in d.items() if v}
                            for s, d in acc.items() if d['rho_loss']}))
    Path(a.out).write_text(json.dumps(dict(run=Path(a.root).name, n=run.n, n_pairs=6, rows=rows))); print('wrote', a.out)


if __name__ == '__main__':
    main()
