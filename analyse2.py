"""Stage 2 readouts (SPEC.md). CPU only; reads fetched producer outputs, not Gram/walk banks.

    uv run python analyse2.py data/<run_id> --cfg cfg/<name>.json --out results/<name>.json
    uv run python analyse2.py data --checks --out results/s2-checks.json
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import kendalltau, spearmanr

from layerspace import measure, space

N = 2000
FAMILIES = {'resnet50': 'ResNet-50', 'vitb16': 'ViT-B/16', 'vits16': 'ViT-S/16'}
TABLE_ORDER = (
    'r50-sup-tv1', 'r50-sup-tv2', 'r50-sup-a1', 'r50-dino', 'r50-swav', 'r50-vicreg', 'r50-init',
    'vitb-sup-deit', 'vitb-sup-augreg', 'vitb-dino', 'vitb-mae', 'vitb-clip', 'vitb-dinov3', 'vitb-init',
    'vits-sup-deit', 'vits-dino', 'r18-sup-tv1', 'r101-sup-tv1', 'cnxt-t-sup', 'cnxt-b-sup',
    'vits-dinov2', 'vitb-dinov2', 'vitl-dinov2',
)
SIGNALS = ('labels', 'label-free', 'image-text', 'none')
PAIR_TYPES = ('untrained involved', 'both labels', 'labels vs label-free (ImageNet-1k)',
              'both label-free (ImageNet-1k)', 'other data involved')
BASELINES = {'cka': 'baseline: CKA', 'knnov': 'baseline: neighbour overlap', 'procrustes': 'baseline: Procrustes'}
RUNS = dict(inval='s2-inval-20261203-064914', c10up='s2-c10up-20261203-064915',
            pooled='s2-inval-pooled-20261203-064915', joint='s2-joint-20261203-064916')
CFGS = dict(inval='s2-inval', c10up='s2-c10up', pooled='s2-inval-pooled', joint='s2-joint')
RULE_MAP = ('vitb-sup-deit', 'vitb-mae')
JOINT_MAPS = (('c10-s0', 'r50-sup-tv1'), ('c10-s0', 'vitb-sup-deit'), ('in32-s0', 'r50-sup-tv1'))
NEIGHBOUR_CATEGORIES = ('same family', 'same architecture class, another family', 'other architecture class')
HALF_LABELS = dict(first_half='early queries, any target depth', second_half='late queries, any target depth')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def attrs(manifest, net):
    if net not in manifest['networks']:
        return dict(family='resnet20', arch='convnet', signal='stage1', data='stage1', endpoint='pool')
    x = manifest['networks'][net]
    signal = {'labels': 'labels', 'nothing': 'none', 'CLIP': 'image-text'}.get(x['trained'], 'label-free')
    return dict(family=x['family'], arch='vit' if x['arch'] == 'vit' else 'convnet', signal=signal,
                data=x['data'], endpoint=x['endpoint'], head_sites=x['head_sites'], pipeline=x['pipeline'],
                trained=x['trained'], group=x.get('group'))


def family_pair_type(a, b):
    signals = {a['signal'], b['signal']}
    if 'none' in signals:
        return PAIR_TYPES[0]
    if signals == {'labels'}:
        return PAIR_TYPES[1]
    if a['data'] == b['data'] == 'ImageNet-1k':
        if signals == {'labels', 'label-free'}:
            return PAIR_TYPES[2]
        if signals == {'label-free'}:
            return PAIR_TYPES[3]
    return PAIR_TYPES[4]


def angle(value):
    return np.arccos(np.clip(value, -1, 1))


def mean_or_none(x):
    return float(np.mean(x)) if len(x) else None


def depth(s):
    return np.arange(s) / max(s - 1, 1)


@dataclass
class Layout:
    nets: list[str]
    sites: list[list[str]]
    attrs: list[dict]

    @cached_property
    def sizes(self):
        return [len(ss) for ss in self.sites]

    @cached_property
    def chains(self):
        off = np.r_[0, np.cumsum(self.sizes)]
        return [np.arange(a, b) for a, b in zip(off, off[1:])]

    @cached_property
    def layer_net(self):
        return np.repeat(np.arange(len(self.nets)), self.sizes)

    @cached_property
    def layer_depth(self):
        return np.concatenate([depth(s) for s in self.sizes])

    def layout_json(self):
        return dict(nets=self.nets, sites=self.sites, sizes=self.sizes, attrs=self.attrs,
                    layers=[dict(net=n, site=site, index=i, depth=float(d), readout=site in ('pool', 'out'))
                            for n, ss in zip(self.nets, self.sites) for i, (site, d) in enumerate(zip(ss, depth(len(ss))))])

    def subset(self, theta, selections):
        """A new chain per net: steps, position, and depth are redefined on this reduced grid."""
        indices = np.concatenate([chain[sel] for chain, sel in zip(self.chains, selections)])
        sites = [np.asarray(ss)[sel].tolist() for ss, sel in zip(self.sites, selections)]
        return theta[np.ix_(indices, indices)], Layout(self.nets, sites, self.attrs)

    def matrix_order(self):
        """Keep the spec's family order; group signals within a family, stable within signal."""
        family = list(dict.fromkeys(a['family'] for a in self.attrs))
        return sorted(range(len(self.nets)), key=lambda i: (
            family.index(self.attrs[i]['family']), SIGNALS.index(self.attrs[i]['signal'])))


def adjacent_steps(theta, layout):
    out = []
    for c in layout.chains:
        step = theta[c[:-1], c[1:]]
        out.append(np.r_[step[0], (step[:-1] + step[1:]) / 2, step[-1]] if len(step) else np.zeros(len(c)))
    return out


def nearest_map(block, adj_a, query_indices=None, target_indices=None, target_size=None):
    """Map a surviving block; index/depth and step denominators refer to the unfiltered chain."""
    na, nb = block.shape
    if not na or not nb:
        return None
    qi = np.arange(na) if query_indices is None else np.asarray(query_indices)
    ti = np.arange(nb) if target_indices is None else np.asarray(target_indices)
    idx = block.argmin(axis=1)  # lowest index wins an exact tie
    hits = ti[idx]
    ang = block[np.arange(na), idx]
    ratios = np.divide(ang, adj_a, out=np.full(na, np.nan), where=np.asarray(adj_a) > 0)
    valid_ratios = np.isfinite(ratios)
    frac = depth(nb if target_size is None else target_size)[hits]
    unique = np.unique(hits).size
    tie_rows = (block == ang[:, None]).sum(axis=1) > 1
    tau = float(kendalltau(qi, hits, variant='b').statistic) if unique > 1 else None
    return dict(query_index=qi, index=hits, depth=frac, angle=ang, ratio=ratios,
                mean_angle=float(ang.mean()), mean_ratio=mean_or_none(ratios[valid_ratios]), tau_b=tau,
                share_hit=unique / nb, hit_min=float(frac.min()), hit_max=float(frac.max()),
                n_target=nb, ties=int(tie_rows.sum()), undefined_ratio=int((~valid_ratios).sum()))


def query_halves(angles, query_indices, original_size):
    first = np.asarray(query_indices) < original_size / 2
    angles = np.asarray(angles)
    return mean_or_none(angles[first]), mean_or_none(angles[~first])


def endpoint_angles(theta, layout, keep=None):
    ends = [c[ss.index(a['endpoint'])] if a['endpoint'] in ss and
            (keep is None or keep[i][ss.index(a['endpoint'])]) else None
            for i, (c, ss, a) in enumerate(zip(layout.chains, layout.sites, layout.attrs))]
    end = np.full((len(ends), len(ends)), np.nan)
    for i, a in enumerate(ends):
        for j, b in enumerate(ends):
            if a is not None and b is not None:
                end[i, j] = 0 if i == j else theta[a, b]
    return end


def directed_map(theta, layout, i, j, adjacent, keep_indices):
    qi, ti = keep_indices[i], keep_indices[j]
    ci, cj = layout.chains[i], layout.chains[j]
    return nearest_map(theta[np.ix_(ci[qi], cj[ti])], adjacent[i][qi], qi, ti, len(cj))


def network_readouts(theta, layout, *, keep=None, endpoint=True, include_maps=True):
    """Quantities 2–3. A keep mask freezes indices, depth, early/late membership and step sizes."""
    n = len(layout.nets)
    adj = adjacent_steps(theta, layout)
    ki = [np.flatnonzero(k) for k in keep] if keep is not None else [np.arange(s) for s in layout.sizes]
    one_way, tau, share, first, second = (np.full((n, n), np.nan) for _ in range(5))
    maps = {}
    for i, a in enumerate(layout.nets):
        for j, b in enumerate(layout.nets):
            if i == j:
                if ki[i].size:
                    one_way[i, i] = 0
                    first[i, i], second[i, i] = query_halves(np.zeros(ki[i].size), ki[i], layout.sizes[i])
                continue
            m = directed_map(theta, layout, i, j, adj, ki)
            if include_maps:
                maps[f'{a}>{b}'] = m
            if m is not None:
                one_way[i, j], tau[i, j], share[i, j] = m['mean_angle'], m['tau_b'], m['share_hit']
                first[i, j], second[i, j] = query_halves(m['angle'], m['query_index'], layout.sizes[i])
    sym = lambda x: (x + x.T) / 2  # an unavailable direction makes the symmetric entry unavailable
    mats = dict(path=sym(one_way), one_way=one_way, tau_b=tau, share_hit=share, first_half=sym(first), second_half=sym(second))
    if endpoint:
        mats['endpoint'] = endpoint_angles(theta, layout, keep)
    order = layout.matrix_order()
    out = dict(matrix_nets=[layout.nets[i] for i in order], half_labels=HALF_LABELS,
               matrices={k: v[np.ix_(order, order)] for k, v in mats.items()})
    if include_maps:
        out.update(maps=maps, adjacent=adj)
    return out


def strata_spearman(t1, t2, layout):
    i, j = np.triu_indices(len(t1), 1)
    net = layout.layer_net
    family = np.array([a['family'] for a in layout.attrs])
    cross, cross_family = net[i] != net[j], family[net[i]] != family[net[j]]
    return {k: float(spearmanr(t1[i[s], j[s]], t2[i[s], j[s]]).statistic)
            for k, s in [('all', slice(None)), ('cross-network', cross), ('cross-family', cross_family)]}


def offdiag_spearman(a, b):
    iu = np.triu_indices(len(a), 1)
    return float(spearmanr(a[iu], b[iu]).statistic)


def reference_matrices(stats, probe):
    rows = [r['ea100']['p1'] for s in stats for r in s['layers']]
    perm = space.perm_reference(np.array([r['s_off'] for r in rows]), np.array([r['s_diag'] for r in rows]), N)
    if probe != 'inval':
        return perm, None
    counts = np.array(stats[0]['class_counts'])
    # The weighted orbit sums form a separate bank, with the same exact denominator as space.class_reference.
    block = np.array([r['block'] for r in rows], dtype=float)
    diag = np.array([r['block_diag'] for r in rows], dtype=float)
    w = counts[:, None] * counts[None, :]
    idx = np.arange(len(counts))
    block[:, idx, idx] -= diag
    w[idx, idx] = counts * (counts - 1)
    bank = np.concatenate([block[:, w > 0] / np.sqrt(N * w[w > 0]), diag / np.sqrt(N * counts)], axis=1)
    return perm, bank @ bank.T


def same_site(theta, layout, references):
    adj, chains = adjacent_steps(theta, layout), layout.chains
    out = {}
    for family, label in FAMILIES.items():
        members = [i for i, a in enumerate(layout.attrs) if a['family'] == family]
        pairs = []
        for i, j in combinations(members, 2):
            require(layout.sites[i] == layout.sites[j], f'non-homologous site lists: {layout.nets[i]}, {layout.nets[j]}')
            ci, cj = chains[i], chains[j]
            d, den = theta[ci, cj], (adj[i] + adj[j]) / 2
            ratio = np.divide(d, den, out=np.full(len(d), np.nan), where=den > 0)
            pairs.append(dict(a=layout.nets[i], b=layout.nets[j], type=family_pair_type(layout.attrs[i], layout.attrs[j]),
                              same_site=d, ratio=ratio, median_ratio=median_or_none(ratio),
                              ref_perm_angle=angle(references[0][ci, cj]) if references else None,
                              ref_class_angle=angle(references[1][ci, cj]) if references and references[1] is not None else None))
        by_type = {}
        for t in PAIR_TYPES:
            group = [p['ratio'] for p in pairs if p['type'] == t]
            ratios = np.concatenate(group) if group else np.empty(0)
            by_type[t] = dict(pairs=len(group), defined_ratios=int(np.isfinite(ratios).sum()), median_ratio=median_or_none(ratios))
        out[label] = dict(members=[layout.nets[i] for i in members], sites=layout.sites[members[0]] if members else [],
                          pairs=pairs, adjacent={layout.nets[i]: adj[i] for i in members}, by_type=by_type)
    return out


def median_or_none(x):
    valid = x[np.isfinite(x)]
    return float(np.median(valid)) if len(valid) else None


def label_recipe_check(families):
    """Compare all label-pair / untrained-pair combinations, at each site and by pair mean."""
    out = {}
    for fam, x in families.items():
        labels, init = ([p for p in x['pairs'] if p['type'] == t] for t in (PAIR_TYPES[1], PAIR_TYPES[0]))
        if not labels or not init:
            out[fam] = None
            continue
        readings = {}
        for metric in ('same_site', 'ratio'):
            a, b = (np.array([p[metric] for p in group]) for group in (labels, init))
            valid = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
            margin = np.where(valid, np.min(b, axis=0) - np.max(a, axis=0), np.nan)
            readings[metric] = dict(all_sites=bool((margin > 0).all()) if valid.all() else None, site_margin=margin,
                                    all_pair_means=bool(a.mean(axis=1).max() < b.mean(axis=1).min()) if valid.all() else None)
        out[fam] = dict(**readings, label_pairs=len(labels), untrained_pairs=len(init))
    return out


def neighbour_composition(theta, layout, keep=None):
    """Per-query layer shares; uniform-candidate reference and bin means weight queries equally."""
    net = layout.layer_net
    family, arch = (np.array([a[key] for a in layout.attrs])[net] for key in ('family', 'arch'))
    use = np.ones(len(net), dtype=bool) if keep is None else np.concatenate(keep)
    other = (net[:, None] != net[None, :]) & use[:, None] & use[None, :]
    cat = np.where(family[:, None] == family[None, :], 0, np.where(arch[:, None] == arch[None, :], 1, 2))
    bin_id = np.minimum((layout.layer_depth * 5).astype(int), 4)
    counts = other.sum(1)
    expected = [np.divide(((cat == c) & other).sum(1), counts, out=np.full(len(net), np.nan), where=counts > 0)
                for c in range(3)]

    def bins(values):
        return [mean_or_none(values[(bin_id == b) & np.isfinite(values)]) for b in range(5)]

    out = dict(bin_edges=np.linspace(0, 1, 6), query_counts=np.bincount(bin_id[use], minlength=5),
               candidate_share={c: bins(x) for c, x in zip(NEIGHBOUR_CATEGORIES, expected)})
    if theta is not None:
        require((counts >= 5).all(), 'fewer than five outside-network candidates')
        nn = np.argsort(np.where(other, theta, np.inf), axis=1, kind='stable')[:, :5]
        nc = np.take_along_axis(cat, nn, axis=1)
        distinct = np.array([len(set(r)) for r in net[nn]])
        out.update(observed_share={label: bins((nc == c).mean(1)) for c, label in enumerate(NEIGHBOUR_CATEGORIES)},
                   distinct_networks=dict(per_query=distinct, bin_mean=bins(distinct),
                                          bin_counts=[np.bincount(distinct[bin_id == b], minlength=6)[1:] for b in range(5)]))
    return out


def block_outputs(sites, count=None):
    blocks = np.array([i for i, s in enumerate(sites) if re.fullmatch(r'b[1-9][0-9]*', s)], dtype=int)
    if count is None:
        return blocks
    require(len(blocks) >= count, f'need {count} block outputs, found {len(blocks)}')
    return blocks[np.rint(np.linspace(0, len(blocks) - 1, count)).astype(int)]


def density_check(theta, layout):
    out = {}
    for name, count in [('all_blocks', None), ('eight_blocks', 8)]:
        t, reduced = layout.subset(theta, [block_outputs(ss, count) for ss in layout.sites])
        out[name] = dict(sites=reduced.sites, layers=reduced.layout_json()['layers'],
                         **network_readouts(t, reduced, endpoint=False), neighbours=neighbour_composition(t, reduced))
    return out


def gap_keep(ties15):
    return [np.asarray(t) == 0 for t in ties15]


def gap_report(ties15, layout, sources):
    flagged = [dict(net=n, site=s, ties15=int(t), affected_share=int(t) / N)
               for n, ss, counts in zip(layout.nets, layout.sites, ties15) if counts is not None
               for s, t in zip(ss, counts) if t > 0]
    missing = [n for n, t in zip(layout.nets, ties15) if t is None]
    return dict(flagged_sites=flagged, n_flagged=len(flagged), counts=ties15, sources=sources, unavailable_nets=missing,
                n_sites_with_counts=sum(len(t) for t in ties15 if t is not None))


def load_pooled_ties(path, cfg, manifest, refresh=False):
    """Fetch small metadata only; the source volume is never mounted or modified by this script."""
    if not refresh:
        return read_json(path)
    import modal

    vol = modal.Volume.from_name('crw-depth-xp-results')
    cache = {}
    for net in cfg['nets']:
        src = f'/embed/{net}/inval/meta.npz'
        with np.load(BytesIO(b''.join(vol.read_file(src)))) as meta:
            sites, probe_hash = meta['sites'].tolist(), str(meta['probe_sha256'])
            require(sites == manifest['networks'][net]['sites'], f'{src}: incorrect site names')
            require(probe_hash == manifest['probes']['inval']['sha256'], f'{src}: incorrect probe hash')
            counts = {key: meta[key].tolist() for key in ('ties15_chanmean', 'ties15_meanpatch') if key in meta}
            rule = Path(cfg['gram_files'][net]).stem.removeprefix('gram_')
            require(f'ties15_{rule}' in counts, f'{src}: missing tie counts for {rule}')
            cache[net] = dict(sites=sites, probe_sha256=probe_hash, **counts)
    write_json(path, cache)
    return cache


def read_matrix(path, nets, sizes):
    with np.load(path) as z:
        require(z['nets'].tolist() == nets and z['sizes'].tolist() == sizes, f'{path}: wrong network/sites order')
        v = z['value']
    require(v.shape == (sum(sizes),) * 2, f'{path}: wrong matrix dimensions {v.shape}')
    require(np.isfinite(v).all() and np.max(np.abs(v - v.T)) <= 1e-12, f'{path}: nonfinite/asymmetric')
    # The GPU stores float64 sums of float32 tile products; retain the measured diagonal error.
    # Clip tiny range excursions only when taking acos, not when computing affinity excess.
    require(v.min() >= -1e-5 and v.max() <= 1 + 1e-5, f'{path}: outside valid similarity range (beyond roundoff)')
    return v


def load_fid(root, size, step):
    """The producer writes only the strict upper triangle. Do not splice incomplete parts."""
    f = np.eye(size)
    missing = []
    expected = 0
    for lo in range(0, size - 1, step):
        hi = min(lo + step, size)
        expected += 1
        path = root / 'fid' / 'procrustes' / f'rows_{lo:04d}_{hi:04d}.npz'
        if not path.exists():
            missing.append(path.name)
            continue
        with np.load(path) as z:
            v = z['value']
            require(int(z['lo']) == lo and int(z['hi']) == hi and v.shape == (hi - lo, size), f'{path}: invalid row range')
        upper = np.arange(lo, hi)[:, None] < np.arange(size)
        require(np.isfinite(v[upper]).all() and np.isnan(v[~upper]).all(), f'{path}: invalid triangular coverage')
        require(((v[upper] >= 0) & (v[upper] <= 1 + 1e-6)).all(), f'{path}: invalid fidelity')
        i, j = np.where(upper)
        f[lo + i, j] = f[j, lo + i] = v[i, j]
    return (None if missing else f), dict(parts_expected=expected, parts_present=expected - len(missing), missing=missing,
                                          diagonal='identity by construction; not computed by the producer')


def verify_inputs(stats, layout, cfg, manifest):
    per_net, by_probe = {}, {}
    for net, s, ss in zip(layout.nets, stats, layout.sites):
        probe = cfg.get('probes', {}).get(net, cfg['probe'])
        gram = cfg.get('gram_files', {}).get(net, 'gram.npy')
        require((s['net'], s['probe'], s['gram_file']) == (net, probe, gram), f'{net}: inconsistent run metadata')
        require(s['n'] == N and s['n_sites'] == len(s['layers']) == len(ss), f'{net}: wrong Gram shape')
        require([r['site'] for r in s['layers']] == list(range(len(ss))), f'{net}: incorrect walk site order')
        labels = np.asarray(s['labels'])
        require(labels.shape == (N,), f'{net}: wrong label count')
        label_counts = np.unique(labels, return_counts=True)[1].tolist()
        if cfg.get('class_ref', True):
            require(s['class_counts'] == label_counts, f'{net}: class-count mismatch')
        if probe == 'inval':
            require(label_counts == [50] * 40, f'{net}: invalid class balance')
        if net in manifest['networks']:
            require(s['sites'] == ss, f'{net}: meta.npz sites do not match manifest')
            require(s['probe_sha256'] == manifest['probes'][probe]['sha256'], f'{net}: probe hash mismatch')
            require(s['ids'] is not None and len(s['ids']) == len(set(s['ids'])) == N, f'{net}: invalid probe ids')
            ids_hash = sha256(np.asarray(s['ids'], dtype='<i8').tobytes()).hexdigest()
            require(ids_hash == manifest['probes'][probe]['ids_sha256'], f'{net}: ordered ids do not match manifest')
            labels_hash = sha256(labels.astype('<i8').tobytes()).hexdigest()
            require(labels_hash == manifest['probes'][probe]['labels_sha256'], f'{net}: ordered labels do not match manifest')
        previous = by_probe.setdefault(probe, s)
        require(s['ids'] == previous['ids'] and s['probe_sha256'] == previous['probe_sha256'] and s['labels'] == previous['labels'],
                f'{net}: probe metadata mismatch across networks')
        w = [l['ea100'] for l in s['layers']]
        require(all(x['finite'] and x['min'] >= 0 and x['row_err'] <= 1e-8 and x['p1']['diag_mass'] == 0
                    and x['p1']['s_diag'] == 0 for x in w), f'{net}: invalid base walk')
        per_net[net] = dict(probe=probe, gram_file=gram, gram_shape=[len(ss), N, N],
                            done_at_walk_generation=True, manifest_sites_match=True if s['sites'] is not None and probe != 'c10' else None,
                            max_gram_diag_err=max(l['diag_err'] for l in s['layers']),
                            max_gram_sym_err=max(l['sym_err'] for l in s['layers']),
                            walk_max_row_err=max(x['row_err'] for x in w), walk_finite_nonnegative_zero_diag=True,
                            walk_symmetry_checked_by_producer_atol=1e-12,
                            conditional_rows_off_target=sum(x['rows_off_target'] for x in w),
                            conditional_target_reached_per_layer=[x['rows_off_target'] == 0 for x in w],
                            walk_zero_share_per_layer=[x['zero_share'] for x in w],
                            walk_perplexity_per_layer=[x['perplexity'] for x in w],
                            # A zero-centred activation has Gram diagonal 0, hence diag_err >= 1.
                            zero_norm_rows_per_layer=[0 if l['diag_err'] < 1 else None for l in s['layers']],
                            stored_knn_rows_differing=sum(l['knn_rows_differing'] for l in s['layers'])
                            if all('knn_rows_differing' in l for l in s['layers']) else None)
    if {'c10', 'c10up'} <= by_probe.keys():
        require(by_probe['c10']['labels'] == by_probe['c10up']['labels'], 'joint probe label order mismatch')
        if by_probe['c10']['ids'] is not None:
            require(by_probe['c10']['ids'] == by_probe['c10up']['ids'], 'joint probe id order mismatch')
    return dict(per_network=per_net,
                probes={p: dict(ids_identical=True if s['ids'] is not None else None, labels_identical=True,
                                hash_identical=True if s['probe_sha256'] is not None else None,
                                sha256=s['probe_sha256'], class_counts=np.unique(s['labels'], return_counts=True)[1])
                        for p, s in by_probe.items()},
                joint_order_provenance=('DepthEmbedding c10up uses probes.npz c10_idx in order; labels checked across both resolutions; '
                                        'legacy c10 per-network ids/hash absent' if 'c10' in by_probe and by_probe['c10']['ids'] is None
                                        else None),
                construction_check2=dict(common_permutation_and_reference='synthetic checks in tests/test_space.py',
                                         layer_vector_self_error_bound=max(x['walk_max_row_err'] for x in per_net.values()),
                                         stored_affinity_self='checked separately from walk-mass identity'))


@dataclass
class Run:
    root: Path
    cfg: dict
    layout: Layout
    stats: list[dict]
    values: dict
    inputs: dict
    availability: dict


def load_run(root, cfg, manifest, *, primary_only=False):
    nets = cfg['nets']
    stats = [read_json(root / 'walks' / n / 'stats.json') for n in nets]
    joint = bool(cfg.get('probes'))
    stage1 = measure.NETS23 if joint else []
    require(nets[:len(stage1)] == stage1 and set(nets[len(stage1):]) == set(TABLE_ORDER)
            and len(nets) == len(stage1) + len(TABLE_ORDER), 'unexpected Stage 2 roster/order')
    sites = [([*measure.SITES[:11], 'code' if n.startswith('ae') else 'logits'] if n in stage1 else manifest['networks'][n]['sites'])
             for n in nets]
    for n, s, ss in zip(nets, stats, sites):
        require(s['sites'] is None or s['sites'] == ss, f'{n}: stored sites disagree with expected order')
    require(sum(map(len, sites[len(stage1):])) == 399, 'expected 399 pretrained layers')
    layout = Layout(nets, sites, [attrs(manifest, n) for n in nets])
    inputs = verify_inputs(stats, layout, cfg, manifest)
    values = {'primary': read_matrix(root / 'space' / 'primary.npz', nets, layout.sizes)}
    availability = {'primary': 'available'}
    if not primary_only:
        for kind in cfg.get('baselines', []):
            p = root / 'space' / f'{kind}.npz'
            availability[kind] = 'available' if p.exists() else 'not fetched or incomplete'
            if p.exists():
                values[kind] = read_matrix(p, nets, layout.sizes)
        if 'procrustes' in cfg.get('fid', []):
            require(cfg['fid_exact'], 'Stage 2 requires exact Procrustes')
            f, coverage = load_fid(root, sum(layout.sizes), cfg['rows_per_unit'])
            availability['procrustes'] = coverage
            g = [r['G'] for s in stats for r in s['layers']]
            require(all(np.isfinite(x['trace']) and x['trace'] > 0 for x in g), 'invalid centred Gram trace')
            inputs['procrustes_gram_negative_mass'] = dict(max=max(x['negative_mass'] for x in g),
                                                         n_above_1e_4=sum(x['negative_mass'] > 1e-4 for x in g))
            if f is not None:
                values['procrustes'] = f
    inputs['affinity_diagonal_max_error'] = {k: float(np.max(np.abs(np.diag(v) - 1))) for k, v in values.items() if k != 'procrustes'}
    inputs['affinity_diagonal_within_1e_6'] = {k: err <= 1e-6 for k, err in inputs['affinity_diagonal_max_error'].items()}
    inputs['affinity_diagonal_sites_above_1e_6'] = {
        k: int(np.count_nonzero(np.abs(np.diag(v) - 1) > 1e-6)) for k, v in values.items() if k != 'procrustes'}
    manifest_path = root / 'MANIFEST.json'
    if manifest_path.exists():
        m = read_json(manifest_path)
        require(m['run_id'] == root.name and m['cfg'] == cfg, f'{root}: producer config mismatch')
        availability['producer_failures'] = m['failed']
    return Run(root, cfg, layout, stats, values, inputs, availability)


def first_walk(volume, path, size):
    """Read just the .npy prefix and one 2000 x 2000 slice; don't fetch the bank."""
    buf = BytesIO()
    with closing(volume.read_file(path)) as chunks:
        buf.write(next(chunks))
        buf.seek(0)
        require(np.lib.format.read_magic(buf) == (1, 0), f'{path}: expected NumPy format 1.0')
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(buf)
        require(shape == (size, N, N) and not fortran_order and dtype == '<f4', f'{path}: unexpected bank layout')
        start, length = buf.tell(), N * N * dtype.itemsize
        buf.seek(0, 2)
        while buf.tell() < start + length:
            buf.write(next(chunks))
    return np.frombuffer(buf.getbuffer(), dtype=dtype, count=N * N, offset=start).reshape(N, N)


def audit_walks(run):
    """Spot-check common relabelling and producer affinity on two actual walks (one per network)."""
    import modal

    volume = modal.Volume.from_name('crw-layerspace-results')
    layout = run.layout
    pair = ('c10-s0', 'r50-sup-tv1') if run.cfg.get('probes') else ('r50-sup-tv1', 'vitb-sup-deit')
    indices = [layout.nets.index(n) for n in pair]
    walks = [first_walk(volume, f'/{run.root.name}/walks/{n}/P_ea100.npy', layout.sizes[i]) for i, n in zip(indices, pair)]
    vectors = [np.sqrt(p.astype(np.float64) / N).ravel() for p in walks]
    p = np.random.default_rng(214).permutation(N)
    affinity = float(vectors[0] @ vectors[1])
    relabelled = float(np.sum(vectors[0].reshape(N, N)[np.ix_(p, p)] * vectors[1].reshape(N, N)[np.ix_(p, p)]))
    a, b = [layout.chains[i][0] for i in indices]
    errors = dict(self_error=max(abs(float(z @ z) - 1) for z in vectors),
                  producer_affinity_error=abs(affinity - run.values['primary'][a, b]),
                  simultaneous_permutation_error=abs(relabelled - affinity))
    require(max(errors['self_error'], errors['simultaneous_permutation_error']) <= 1e-6,
            f'{run.root}: saved walk identity/invariance check failed: {errors}')
    # The producer's float32 tile products can drift by more than 1e-6; the identity check
    # above still uses 1e-6. This separate, coarser alignment check catches a wrong bank/site.
    require(errors['producer_affinity_error'] <= 1e-4, f'{run.root}: saved walk disagrees with producer affinity: {errors}')
    run.inputs['construction_check2']['real_walk_spot_check'] = dict(
        sites=[f'{n}:{layout.sites[i][0]}' for i, n in zip(indices, pair)], **errors)


def run_ties(run, pooled):
    counts, sources = [], []
    for net, sites, s in zip(run.layout.nets, run.layout.sites, run.stats):
        rule = Path(s['gram_file']).stem.removeprefix('gram_')
        if pooled is not None:
            record = pooled[net]
            require(record['sites'] == sites and record['probe_sha256'] == s['probe_sha256'], f'{net}: stale pooled-tie cache')
            key = f'ties15_{rule}'
            t, source = record[key], key
        else:
            t, source = (s.get('fragile') or {}).get('ties15'), 'ties15'
        if t is not None:
            require(len(t) == len(sites) and all(isinstance(x, int) and 0 <= x <= N for x in t), f'{net}: invalid ties15')
        elif net not in measure.NETS23:
            raise ValueError(f'{net}: missing 15-NN boundary tie counts')
        counts.append(t)
        sources.append(source if t is not None else None)
    return counts, sources


def stage1_link(theta, layout):
    n1 = len(measure.NETS23)
    pre = layout.nets[n1:]
    adj, idx = adjacent_steps(theta, layout), [np.arange(s) for s in layout.sizes]
    per_net, example = {}, {}
    for i, a in enumerate(layout.nets[:n1]):
        row = {}
        for j, b in enumerate(pre, n1):
            ab, ba = (directed_map(theta, layout, x, y, adj, idx) for x, y in [(i, j), (j, i)])
            row[b] = dict(to_pretrained=ab['mean_angle'], from_pretrained=ba['mean_angle'])
            if (a, b) in JOINT_MAPS:
                example[f'{a}>{b}'] = ab
        per_net[a] = row
    by_recipe = {}
    for recipe in dict.fromkeys(map(measure.recipe, per_net)):
        seeds = [n for n in per_net if measure.recipe(n) == recipe]
        by_recipe[recipe] = {b: dict(seeds={n: per_net[n][b] for n in seeds},
                                     mean={key: float(np.mean([per_net[n][b][key] for n in seeds]))
                                           for key in ('to_pretrained', 'from_pretrained')}) for b in pre}
    return dict(label='Mixes architecture, resolution, preprocessing and training.', per_network=per_net,
                by_recipe=by_recipe, examples=example)


def analyse(run, pooled):
    ties, sources = run_ties(run, pooled)
    layout, stats = run.layout, run.stats
    val = run.values['primary']
    common = dict(run=run.root.name, probe=run.cfg['probe'], inputs=run.inputs, availability=run.availability)
    if run.cfg.get('probes'):
        n1 = len(measure.NETS23)
        theta, sub = layout.subset(angle(val), [np.arange(s - (i < n1)) for i, s in enumerate(layout.sizes)])
        ties = [t[:sub.sizes[i]] if t is not None else None for i, t in enumerate(ties)]
        return dict(**common, **sub.layout_json(), gap=gap_report(ties, sub, sources), stage1_link=stage1_link(theta, sub))

    # Layer panels use the literal spec table order. Network-level matrices have a separate signal-grouped order.
    chains = layout.chains
    ids = [layout.nets.index(n) for n in TABLE_ORDER]
    ix = np.concatenate([chains[i] for i in ids])
    layout = Layout(list(TABLE_ORDER), [layout.sites[i] for i in ids], [layout.attrs[i] for i in ids])
    ties, sources, stats = ([x[i] for i in ids] for x in (ties, sources, stats))
    gap = gap_report(ties, layout, sources)
    keep = gap_keep(ties)
    gap.update(candidate_shares=neighbour_composition(None, layout, keep))
    ref, cls = reference_matrices(stats, run.cfg['probe'])
    primary_theta = angle(val[np.ix_(ix, ix)])
    variants = {}
    for kind, mat in run.values.items():
        theta = angle(mat[np.ix_(ix, ix)])
        readout = network_readouts(theta, layout)
        readout.update(families=same_site(theta, layout, (ref, cls) if kind == 'primary' else None),
                       without_flagged=network_readouts(theta, layout, keep=keep))
        if kind == 'primary':
            mds_theta = theta.copy()
            np.fill_diagonal(mds_theta, 0)  # self-distance is exactly zero; ignore GPU diagonal roundoff in MDS
            xy, share3 = measure.classical_mds(mds_theta, dim=3)
            share2 = share3 * float(np.sum(xy[:, :2] ** 2) / np.sum(xy ** 2))
            readout.update(theta=theta.round(4), excess=(mat[np.ix_(ix, ix)] - ref).round(4),
                           ref_perm_angle=angle(ref).round(4), ref_class_angle=angle(cls).round(4) if cls is not None else None,
                           neighbours=neighbour_composition(theta, layout), density=density_check(theta, layout),
                           mds=dict(xy=xy, retained_2d=share2, retained_3d=share3, metric='chord'))
            run.inputs['label_recipe_expectation'] = label_recipe_check(readout['families'])
        else:
            readout.update(spearman_vs_primary=strata_spearman(theta, primary_theta, layout),
                           path_spearman_vs_primary=offdiag_spearman(readout['matrices']['path'], variants['primary']['matrices']['path']))
        variants[BASELINES.get(kind, kind)] = readout
    return dict(**common, **layout.layout_json(), gap=gap, variants=variants)


def compare(data, cfg_dir, manifest):
    available = {}
    for k in ('inval', 'c10up', 'pooled'):
        root = data / RUNS[k]
        if (root / 'space' / 'primary.npz').is_file():
            available[k] = load_run(root, read_json(cfg_dir / f'{CFGS[k]}.json'), manifest, primary_only=True)
    out = dict(runs={k: r.root.name for k, r in available.items()}, missing_runs=[k for k in ('inval', 'c10up', 'pooled') if k not in available],
               rule_check=None, probe_check=None)
    if 'inval' not in available:
        return out
    a = available['inval']
    for k, key in [('pooled', 'rule_check'), ('c10up', 'probe_check')]:
        if k not in available:
            continue
        b = available[k]
        require(a.layout.nets == b.layout.nets and a.layout.sites == b.layout.sites, f'{key}: incomparable site lists')
        if k == 'pooled':
            require(all(x['ids'] == y['ids'] and x['probe_sha256'] == y['probe_sha256'] for x, y in zip(a.stats, b.stats)),
                    'site-rule check: incomparable probe order')
        order = [a.layout.nets.index(n) for n in TABLE_ORDER]
        ix = np.concatenate([a.layout.chains[i] for i in order])
        lay = Layout(list(TABLE_ORDER), [a.layout.sites[i] for i in order], [a.layout.attrs[i] for i in order])
        ta, tb = (angle(r.values['primary'][np.ix_(ix, ix)]) for r in (a, b))
        ma, mb = ta, tb
        reduced = lay
        if k == 'pooled':
            sel = [np.array([s != 'pool' for s in ss]) if attr['arch'] == 'convnet' else np.ones(len(ss), dtype=bool)
                   for ss, attr in zip(lay.sites, lay.attrs)]
            ma, reduced = lay.subset(ta, sel)
            mb, _ = lay.subset(tb, sel)
        x, y = (network_readouts(t, reduced, endpoint=False, include_maps=False) for t in (ma, mb))
        out[key] = dict(layer_spearman=strata_spearman(ma, mb, reduced),
                        path_spearman=offdiag_spearman(x['matrices']['path'], y['matrices']['path']), n_layers=len(ma))
        if k == 'pooled':
            mo = lay.matrix_order()
            for t, summary in [(ta, x), (tb, y)]:
                summary['matrices']['endpoint'] = endpoint_angles(t, lay)[np.ix_(mo, mo)]
            i, j = (reduced.nets.index(n) for n in RULE_MAP)
            maps = [directed_map(t, reduced, i, j, adjacent_steps(t, reduced), [np.arange(s) for s in reduced.sizes])
                    for t in (ma, mb)]
            out[key].update(nets=reduced.nets, sites=reduced.sites, stored=x, pooled=y, example_pair=RULE_MAP,
                            example_maps=dict(stored=maps[0], pooled=maps[1]))
    return out


def json_ready(x):
    if isinstance(x, np.ndarray):
        return json_ready(x.tolist())
    if isinstance(x, np.generic):
        return json_ready(x.item())
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: json_ready(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_ready(v) for v in x]
    return x


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(result), separators=(',', ':'), allow_nan=False) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path, help='fetched run directory, or data directory with --checks')
    ap.add_argument('--manifest', type=Path, default=Path('data/pre_manifest.json'))
    ap.add_argument('--cfg', type=Path)
    ap.add_argument('--checks', action='store_true')
    ap.add_argument('--cfg-dir', type=Path, default=Path('cfg'))
    ap.add_argument('--ties', type=Path, default=Path('data/pre_ties.json'))
    ap.add_argument('--fetch-pooled-ties', action='store_true', help='refresh cache (requires --with modal and pooled cfg)')
    ap.add_argument('--audit-walks', action='store_true', help='audit two saved ea100 walks (requires --with modal)')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    man = read_json(args.manifest)
    if args.checks:
        result = compare(args.run, args.cfg_dir, man)
    else:
        if args.cfg is None:
            ap.error('--cfg is required for a single run')
        cfg = read_json(args.cfg)
        if args.fetch_pooled_ties and not cfg.get('gram_files'):
            ap.error('--fetch-pooled-ties requires the pooled cfg')
        run = load_run(args.run, cfg, man)
        if args.audit_walks:
            audit_walks(run)
        pooled = load_pooled_ties(args.ties, cfg, man, args.fetch_pooled_ties) if cfg.get('gram_files') else None
        result = analyse(run, pooled)
    write_json(args.out, result)
    print(f'{args.out}: {args.out.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
