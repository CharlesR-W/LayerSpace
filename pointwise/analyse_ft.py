"""Known-answer check: a network fine-tuned on one Pile subset, compared with its base, token by token.

    uv run python pointwise/analyse_ft.py data/pointwise/<run> --out results/pointwise-lm-ft.json

For each fine-tune F of the base network on subset X: does each per-token dissimilarity between base and F pick out
the probe tokens that come from X (area under the ROC curve), and does it track the per-token change of the
next-token distribution?  The same with a different seed as the reference network: score(ref, F) - score(ref, base).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from analyse_lm import SCORES, Run, spearman

ALL = SCORES + ['actcos']


def auc(score, member):
    """Probability that a member has a larger score than a non-member (ties count half)."""
    ok = np.isfinite(score)
    s, m = score[ok], member[ok]
    n1, n0 = int(m.sum()), int((~m).sum())
    if n1 == 0 or n0 == 0:
        return None
    return float((rankdata(s)[m].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def scores(run, a, b, l):
    sc = run.scores(a, b, l)
    z, _ = run.pair(a, b)
    sc['actcos'] = (1 - z['actcos'][l].astype(float)) if 'actcos' in z.files and l < len(z['actcos']) \
        else np.full(run.n, np.nan)
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--out', required=True)
    ap.add_argument('--base', default='160m-s1')
    ap.add_argument('--ref', default='160m-s2')
    args = ap.parse_args()
    run = Run(args.root)
    base, ref = args.base, args.ref
    subset = run.probe['subset'].astype(str)
    S = run.sites(base)
    res = dict(run=Path(args.root).name, n=run.n, base=base, ref=ref, scores=ALL, n_sites=S,
               subsets={k: int(v) for k, v in zip(*np.unique(subset, return_counts=True))}, finetunes={})
    Jref = run.js(base, ref)
    for ft in run.cfg['finetunes']:
        F, X = ft['name'], ft['subset']
        mem = subset == X
        J = run.js(base, F)
        gain = run.loss(base) - run.loss(F)
        info = json.loads((run.root / 'ft' / F / 'info.json').read_text()) if (run.root / 'ft' / F / 'info.json').exists() else {}
        e = dict(spec=ft, members=int(mem.sum()),
                 train_loss=[float(np.mean(info['losses'][:20])), float(np.mean(info['losses'][-20:]))] if info else None,
                 loss_gain=dict(on=float(gain[mem].mean()), off=float(gain[~mem].mean())),
                 js=dict(on=float(J[mem].mean()), off=float(J[~mem].mean()), auc=auc(J, mem),
                         seed_pair_mean=float(Jref.mean())),
                 by_subset={k: dict(js=float(J[subset == k].mean()), gain=float(gain[subset == k].mean()))
                            for k in res['subsets'] if (subset == k).sum() >= 50},
                 direct=[], via_ref=[])
        for l in range(S):
            sc = scores(run, base, F, l)
            row = dict(site=l, angle_on=float(sc['walk'][mem].mean()), angle_off=float(sc['walk'][~mem].mean()),
                       walk_by_subset={k: float(sc['walk'][subset == k].mean()) for k in e['by_subset']})
            for s in ALL:
                if np.isfinite(sc[s]).any():
                    row[s] = dict(auc=auc(sc[s], mem), rho_js=spearman(sc[s], J), rho_gain=spearman(sc[s], np.abs(gain)))
            e['direct'].append(row)
            sf, sb = scores(run, ref, F, l), scores(run, ref, base, l)
            row = dict(site=l)
            for s in ALL:
                d = sf[s] - sb[s]
                if np.isfinite(d).any():
                    row[s] = dict(auc=auc(d, mem), rho_js=spearman(d, J))
            e['via_ref'].append(row)
        res['finetunes'][F] = e
    # contrast of two fine-tunes on different subsets: score(o, F1) - score(o, F2) should be larger on F1's subset than on
    # F2's.  Token-level properties cancel.  o = the base (same weights' basis) or the other seed (different basis).
    res['contrast'] = []
    fts = run.cfg['finetunes']
    for i, f1 in enumerate(fts):
        for f2 in fts[i + 1:]:
            if f1['subset'] == f2['subset'] or f1['lr'] != f2['lr']:
                continue
            m1, m2 = subset == f1['subset'], subset == f2['subset']
            both = m1 | m2
            e = dict(plus=f1['name'], minus=f2['name'], n=[int(m1.sum()), int(m2.sum())],
                     js_auc=auc((run.js(base, f1['name']) - run.js(base, f2['name']))[both], m1[both]),
                     gain_auc=auc(((run.loss(base) - run.loss(f1['name'])) - (run.loss(base) - run.loss(f2['name'])))[both], m1[both]))
            for key, o in (('direct', base), ('via_ref', ref)):
                rows = []
                for l in range(S):
                    s1, s2 = scores(run, o, f1['name'], l), scores(run, o, f2['name'], l)
                    rows.append(dict(site=l, **{s: auc((s1[s] - s2[s])[both], m1[both]) for s in ALL
                                                if np.isfinite(s1[s]).any() and np.isfinite(s2[s]).any()}))
                e[key] = rows
            res['contrast'].append(e)
    # the unrelated-seed pair: how well does a between-seed score "find" each subset (no fine-tune; reference level)
    res['seed_pair'] = {}
    for X in {ft['subset'] for ft in run.cfg['finetunes']}:
        mem = subset == X
        res['seed_pair'][X] = [dict(site=l, **{s: auc(v, mem) for s, v in scores(run, base, ref, l).items()
                                               if np.isfinite(v).any()}) for l in range(S)]
    Path(args.out).write_text(json.dumps(res))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
