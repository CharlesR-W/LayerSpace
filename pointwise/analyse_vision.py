"""Fixed analyses L1, L2 and the leave-one-out walk regression on the image track (SPEC_POINTWISE.md V1, V2).

    uv run python pointwise/analyse_vision.py data/pointwise/vision/<run_id> [--out results/pointwise-vision.json]

Reads the parts fetched by `modal_vision.py fetch`; writes one JSON (every number a figure needs) and
<run dir>/behaviour.npz (per-image loss, entropy, top class per network; J per analysed pair).
Angles are radians; phi = arccos b.  Spearman(phi, J) > 0 means larger point angle goes with larger disagreement.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision  # noqa: E402
from vision import MEASURES, S1_CIFAR10_OUT, S1_TWINS, S2_NETS, angle, auc, lift, partial_spearman, spearman  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S1_SITES = ['stem'] + [f'b{i}' for i in range(1, 10)] + ['pool', 'logits']   # DepthEmbedding xp/common.py SITES
S2_ATTR = {  # manifest `family` and `arch` (pre_manifest.json), copied so the analysis runs offline
    'r18-sup-tv1': ('resnet18', 'convnet'), 'r50-sup-tv1': ('resnet50', 'convnet'), 'r50-sup-tv2': ('resnet50', 'convnet'),
    'r50-sup-a1': ('resnet50', 'convnet'), 'r101-sup-tv1': ('resnet101', 'convnet'),
    'cnxt-t-sup': ('convnext_tiny', 'convnet'), 'cnxt-b-sup': ('convnext_base', 'convnet'),
    'vits-sup-deit': ('vits16', 'vit'), 'vitb-sup-deit': ('vitb16', 'vit'), 'vitb-sup-augreg': ('vitb16', 'vit')}


def r(x, d=4):
    if isinstance(x, dict):
        return {k: r(v, d) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r(v, d) for v in x]
    if isinstance(x, np.ndarray):
        return r(x.tolist(), d)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(f'{float(x):.{d}g}')
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def cols(rows):
    """A list of per-site dicts -> one dict of per-site lists (columnar, for a compact JSON)."""
    return {k: [row[k] for row in rows] for k in rows[0]}


def group_of(a, b):
    (fa, ca), (fb, cb) = S2_ATTR[a], S2_ATTR[b]
    if fa == fb:
        return 'same family'
    if ca == cb == 'convnet':
        return 'convnet vs convnet (other family)'
    if ca == cb == 'vit':
        return 'ViT vs ViT (other family)'
    return 'convnet vs ViT'


class Data:
    def __init__(self, run):
        self.run = Path(run)
        self.beh = {}
        for st in ('s1', 's2'):
            for f in sorted((self.run / 'logits' / st).glob('*.npz')):
                z = np.load(f)
                net = f.stem
                cifar_loss = st == 's2' or net.split('-')[0] in S1_CIFAR10_OUT
                b = vision.behaviour(z['logits'], z['labels'] if cifar_loss else None)
                b['check'] = json.loads(str(z['check']))
                b['labels'] = z['labels']
                self.beh[(st, net)] = b

    def pair(self, st, a, b):
        d = self.run / 'pair' / st / f'{a}__{b}'
        return np.load(d / 'pair.npz'), json.loads((d / 'pair.json').read_text())

    def net(self, st, a):
        d = self.run / 'net' / st / a
        return np.load(d / 'net.npz'), json.loads((d / 'net.json').read_text())

    def J(self, st, a, b):
        return vision.js(self.beh[(st, a)]['p'], self.beh[(st, b)]['p'])


def step_angle(steps, l):
    """Per-image adjacent step at site l: the mean of the steps to l-1 and l+1 (one step at the ends), as an angle."""
    ph = angle(steps)                       # (L-1, N): phi((l, l+1))
    L = ph.shape[0] + 1
    parts = [ph[l - 1]] if l > 0 else []
    parts += [ph[l]] if l < L - 1 else []
    return np.mean(parts, 0)


def l1_block(phi, J, ent, phiperm, mism, dloss=None, topdiff=None, untrained=None):
    """The L1 numbers for one per-image angle vector against one pair's behaviour."""
    out = dict(spearman=float(spearman(phi, J)), partial_entropy=float(partial_spearman(phi, J, ent)),
               lift_top10=lift(phi, J), perm=float(spearman(phiperm, J)),
               mismatched=float(np.mean([spearman(phi, j) for j in mism])) if mism else None)
    if out['mismatched'] is not None:
        out['matched_minus_mismatched'] = out['spearman'] - out['mismatched']
    if dloss is not None:
        out['spearman_absdloss'] = float(spearman(phi, dloss))
    if topdiff is not None:
        out['auc_topdiff'] = auc(phi, topdiff)
        out['share_topdiff'] = float(np.mean(topdiff))
    if untrained is not None:
        out['untrained_phi_vs_J'] = float(spearman(untrained, J))
    return out


def quintiles(x, lossC, yard):
    q = np.quantile(lossC, [0.2, 0.4, 0.6, 0.8])
    k = np.searchsorted(q, lossC, side='right')
    return dict(mean_phi=[float(x[k == j].mean()) for j in range(5)],
                mean_step=[float(yard[k == j].mean()) for j in range(5)],
                n=[int((k == j).sum()) for j in range(5)])


# ------------------------------------------------------------------ V1: Stage 1 twins

def stage1(D):
    st = 's1'
    twins = [(f'{t}-s0', f'{t}-s1') for t in S1_TWINS]
    has_J = [(a, b) for a, b in twins if (st, a) in D.beh and (st, b) in D.beh]
    trained_J = [p for p in has_J if not p[0].startswith('init')]
    loss_nets = [n for (s, n) in D.beh if s == st and 'loss' in D.beh[(s, n)]]
    phi = {}
    for a, b in twins:
        z, _ = D.pair(st, a, b)
        phi[(a, b)] = {m: angle(z[f'b_{m}']) for m in MEASURES} | {f'perm_{m}': angle(z[f'bperm_{m}']) for m in MEASURES}
    steps = {}
    for a, b in twins + [('rand-s0', None)]:
        for n in (a, b):
            if n:
                z, _ = D.net(st, n)
                steps[n] = {m: z[f'step_{m}'] for m in MEASURES}
    L = 12
    out = dict(pairs=[], label_sets={
        'loss defined (outputs are the CIFAR-10 classes)': [n for n in loss_nets],
        'J and top-class disagreement only (other label set)': [f'{a}, {b}' for a, b in trained_J
                                                                 if 'loss' not in D.beh[(st, a)]],
        'no classifier output (autoencoders: L2 only)': ['ae10-s0, ae10-s1', 'ae64-s0, ae64-s1']})
    Js = {p: D.J(st, *p) for p in has_J}
    for a, b in twins:
        rec = dict(a=a, b=b, recipe=a.split('-')[0], untrained=a.startswith('init'))
        if (a, b) in Js:
            J = Js[(a, b)]
            ent = (D.beh[(st, a)]['entropy'] + D.beh[(st, b)]['entropy']) / 2
            dl = np.abs(D.beh[(st, a)]['loss'] - D.beh[(st, b)]['loss']) if 'loss' in D.beh[(st, a)] else None
            td = D.beh[(st, a)]['top'] != D.beh[(st, b)]['top']
            others = [p for p in trained_J if p != (a, b)]
            rec['J_mean'] = float(J.mean())
            rec['L1'] = {m: cols([l1_block(phi[(a, b)][m][l], J, ent, phi[(a, b)][f'perm_{m}'][l],
                                      [Js[p] for p in others], dl, td,
                                      untrained=None if rec['untrained'] else phi[('init-s0', 'init-s1')][m][l])
                             for l in range(L)]) for m in MEASURES}
        # L2: third network's loss
        C = 'c10-s0' if a.startswith('c10x') else 'c10x-s0'
        lossC = D.beh[(st, C)]['loss']
        eligible = [n for n in ('c10-s0', 'c10-s1', 'c10x-s0', 'c10x-s1') if n not in (a, b)]
        rec['L2'] = dict(C=C, eligible_C=eligible, by_measure={})
        for m in MEASURES:
            yard = [(step_angle(steps[a][m], l) + step_angle(steps[b][m], l)) / 2 for l in range(L)]
            rec['L2']['by_measure'][m] = dict(
                spearman=[float(spearman(phi[(a, b)][m][l], lossC)) for l in range(L)],
                spearman_each_C={c: [float(spearman(phi[(a, b)][m][l], D.beh[(st, c)]['loss'])) for l in range(L)]
                                 for c in eligible},
                quintiles=cols([quintiles(phi[(a, b)][m][l], lossC, yard[l]) for l in range(L)]))
        out['pairs'].append(rec)
    return out, Js


# ------------------------------------------------------------------ V2: Stage 2 supervised ImageNet networks

def stage2(D):
    st = 's2'
    pairs = list(combinations(S2_NETS, 2))
    Js = {p: D.J(st, *p) for p in pairs}
    steps = {n: D.net(st, n)[0] for n in S2_NETS}
    out = dict(groups={}, pairs=[])
    for a, b in pairs:
        z, js_ = D.pair(st, a, b)
        sel = [tuple(s) for s in z['sel']]
        idx = {s: i for i, s in enumerate(sel)}
        J = Js[(a, b)]
        ent = (D.beh[(st, a)]['entropy'] + D.beh[(st, b)]['entropy']) / 2
        dl = np.abs(D.beh[(st, a)]['loss'] - D.beh[(st, b)]['loss'])
        td = D.beh[(st, a)]['top'] != D.beh[(st, b)]['top']
        mism = [Js[p] for p in pairs if not set(p) & {a, b}]
        Cs = [c for c in S2_NETS if c not in (a, b)]
        C = Cs[0]
        lossC = D.beh[(st, C)]['loss']
        eA, eB = js_['endpoint']
        near_ab, near_ba = js_['near_ab'], js_['near_ba']
        rec = dict(a=a, b=b, group=group_of(a, b), sites_A=js_['sites_A'], sites_B=js_['sites_B'],
                   endpoint=[eA, eB], near_ab=near_ab, near_ba=near_ba, J_mean=float(J.mean()),
                   share_topdiff=float(td.mean()), n_mismatched=len(mism), C=C, eligible_C=Cs,
                   theta_ea100=r(np.arccos(np.clip(z['aff_ea100'], -1, 1)), 3),
                   rho_all_sites={m: r(z[f'rho_{m}'], 3) for m in MEASURES}, endpoint_L1={}, map_ab={}, map_ba={},
                   endpoint_L2={}, map_ab_L2={})

        def blk(m, s):
            i = idx[s]
            return l1_block(angle(z[f'b_{m}'][i]), J, ent, angle(z[f'bperm_{m}'][i]), mism, dl, td)

        def l2(m, s, yard):
            ph = angle(z[f'b_{m}'][idx[s]])
            return dict(spearman=float(spearman(ph, lossC)),
                        spearman_mean_over_C=float(np.mean([spearman(ph, D.beh[(st, c)]['loss']) for c in Cs])),
                        quintiles=quintiles(ph, lossC, yard))

        for m in MEASURES:
            rec['endpoint_L1'][m] = blk(m, (eA, eB))
            rec['map_ab'][m] = cols([blk(m, (l, near_ab[l])) for l in range(len(near_ab))])
            rec['map_ba'][m] = cols([blk(m, (near_ba[k], k)) for k in range(len(near_ba))])
            sa, sb = steps[a][f'step_{m}'], steps[b][f'step_{m}']
            rec['endpoint_L2'][m] = l2(m, (eA, eB), (step_angle(sa, eA) + step_angle(sb, eB)) / 2)
            rec['map_ab_L2'][m] = cols([l2(m, (l, near_ab[l]), step_angle(sa, l)) for l in range(len(near_ab))])
        out['pairs'].append(rec)
    for g in sorted({p['group'] for p in out['pairs']}):
        ps = [p for p in out['pairs'] if p['group'] == g]
        out['groups'][g] = dict(n_pairs=len(ps), pairs=[f"{p['a']} / {p['b']}" for p in ps], by_measure={
            m: dict(endpoint_spearman=[p['endpoint_L1'][m]['spearman'] for p in ps],
                    endpoint_mismatched=[p['endpoint_L1'][m]['mismatched'] for p in ps],
                    endpoint_perm=[p['endpoint_L1'][m]['perm'] for p in ps],
                    map_ab_mean_spearman=[float(np.mean(p['map_ab'][m]['spearman'])) for p in ps],
                    map_ab_mean_mismatched=[float(np.mean(p['map_ab'][m]['mismatched'])) for p in ps])
            for m in MEASURES})
    return out, Js


# ------------------------------------------------------------------ leave-one-out walk regression

def loo(D):
    out = {}
    for (st, n), b in sorted(D.beh.items()):
        if 'loss' not in b:
            continue
        z, js_ = D.net(st, n)
        loss = b['loss']
        assert np.allclose(z['loss'], loss, atol=1e-5)
        perm = z['perm']
        js_['sites'] = js_['sites'] or S1_SITES
        rec = dict(stage=st, sites=js_['sites'])
        for m in ('ea100', 'ea30'):
            def fit(pred, target):
                rr = np.corrcoef(pred, target)[0, 1]
                return dict(r2=float(rr * rr), spearman=float(spearman(pred, target)))
            S = range(len(js_['sites']))
            rec[m] = dict(
                Ploss=cols([fit(z[f'Ploss_{m}'][l], loss) for l in S]),
                Ploss_permuted=cols([fit(z[f'Plossperm_{m}'][l], loss[perm]) for l in S]),
                sameclass_vs_loss=cols([fit(z[f'sameclass_{m}'][l], loss) for l in S]),
                sameclass_mean=[float(z[f'sameclass_{m}'][l].mean()) for l in range(len(js_['sites']))])
        out[f'{st}:{n}'] = rec
    return out


# ------------------------------------------------------------------ checks

def checks(D):
    out = dict(logits={f'{s}:{n}': b['check'] for (s, n), b in D.beh.items()})
    for c in out['logits'].values():
        c.pop('weights', None)
    # mean_i b_i (ea100) against the stored layer-level affinities
    s1 = json.loads((ROOT / 'results/c10-23.json').read_text())
    nets1, A1 = s1['nets'], np.array(s1['primary']['affinity'])
    ov1 = np.cos(np.array(s1['variants']['baseline: neighbour overlap']['theta'])) if 'theta' in s1['variants'].get(
        'baseline: neighbour overlap', {}) else None
    diffs = {}
    for t in ('c10', 'c100', 'ae10', 'init'):
        a, b = f'{t}-s0', f'{t}-s1'
        z, _ = D.pair('s1', a, b)
        ia, ib = nets1.index(a) * 12, nets1.index(b) * 12
        diffs[f's1 {a}/{b}'] = float(np.abs(z['aff_ea100'] - A1[ia:ia + 12, ib:ib + 12]).max())
    s2 = json.loads((ROOT / 'results/s2-inval.json').read_text())
    lay = s2['layers']
    T = np.array(s2['variants']['primary']['theta'])
    for a, b in (('r50-sup-tv1', 'vitb-sup-deit'), ('cnxt-b-sup', 'r101-sup-tv1'), ('r18-sup-tv1', 'vits-sup-deit')):
        z, js_ = D.pair('s2', *sorted((a, b), key=S2_NETS.index))
        A, B = sorted((a, b), key=S2_NETS.index)
        ia = [i for i, x in enumerate(lay) if x['net'] == A]
        ib = [i for i, x in enumerate(lay) if x['net'] == B]
        diffs[f's2 {A}/{B}'] = float(np.abs(z['aff_ea100'] - np.cos(T[np.ix_(ia, ib)])).max())
    out['mean_b_vs_stored_affinity_maxabs'] = diffs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--out', default=str(ROOT / 'results/pointwise-vision.json'))
    a = ap.parse_args()
    D = Data(a.run)
    s1, J1 = stage1(D)
    s2, J2 = stage2(D)
    res = dict(run=Path(a.run).name, measures=MEASURES, n_images=2000,
               notes=dict(phi='arccos of the pointwise agreement b_i; ea* = walk (Bhattacharyya), knn* = directed '
                              'neighbour overlap, cka = row cosine of doubly centred Grams',
                          spearman='over the 2,000 probe images, average ranks for ties',
                          lift='share of the top 10% by J among the top 10% by phi, over 0.1 (ties at the cutoff '
                               'weighted)',
                          mismatched='mean Spearman of phi(A,B) with J of each disjoint pair (C,D) of the same stage',
                          perm='phi with B\'s images relabelled by one fixed uniform permutation (seed 0), against J(A,B)',
                          L2_quintiles='quintiles of the third network C\'s loss; mean_step is the mean adjacent-site '
                                       'step angle (mean of steps to l-1 and l+1), averaged over A and B (Stage 1, '
                                       'endpoint) or of A (Stage 2 map)'),
               checks=checks(D), stage1=s1, stage2=s2, loo=loo(D))
    Path(a.out).write_text(json.dumps(r(res), separators=(',', ':')))
    np.savez_compressed(Path(a.run) / 'behaviour.npz',
                        **{f'{k}__{s}:{n}': v for (s, n), b in D.beh.items() for k, v in b.items()
                           if k in ('loss', 'entropy', 'top')},
                        **{f'J__s1:{p[0]}/{p[1]}': v for p, v in J1.items()},
                        **{f'J__s2:{p[0]}/{p[1]}': v for p, v in J2.items()})
    print('wrote', a.out, f'{Path(a.out).stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
