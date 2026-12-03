"""Checks 1-4 and 6 of SPEC.md on synthetic data."""
import itertools
import math

import numpy as np
import torch

from layerspace import kernel, measure, space

torch.manual_seed(0)


def cos_gram(n, d, rng, groups=None, noise=1.0, centres=None):
    x = rng.normal(size=(n, d)) * noise
    if groups is not None:
        x = x + centres[groups]
    x = x - x.mean(0)
    x = x / np.linalg.norm(x, axis=1)[:, None]
    return x @ x.T


def test_port_matches_numpy():
    rng = np.random.default_rng(0)
    for rule in ('ea30', 'knn15'):
        C = cos_gram(300, 20, rng)
        P, info = space.walk(torch.from_numpy(C), rule)
        ref = kernel.build_walk(C, rule)['P']
        assert np.abs(P.numpy() - ref).max() < 1e-9, rule
        assert info['finite'] and info['row_err'] < 1e-8 and info['min'] >= 0
        assert (P - P.T).abs().max() < 1e-12 and P.diagonal().abs().max() == 0


def test_identity_and_common_permutation():
    rng = np.random.default_rng(1)
    PA, _ = space.walk(torch.from_numpy(cos_gram(200, 10, rng)), 'ea20')
    PB, _ = space.walk(torch.from_numpy(cos_gram(200, 10, rng)), 'ea20')
    za, zb = space.layer_vector(PA).double(), space.layer_vector(PB).double()
    assert abs(float(za @ za) - 1) < 1e-6
    perm = torch.from_numpy(rng.permutation(200))
    za2, zb2 = (space.layer_vector(P[perm][:, perm]).double() for P in (PA, PB))
    assert abs(float(za @ zb) - float(za2 @ zb2)) < 1e-6
    assert abs(space.fidelity(PA, PA, PA.norm(), PA.norm()) - 1) < 1e-6
    f = space.fidelity(PA, PB, PA.norm(), PB.norm())
    f2 = space.fidelity(PA[perm][:, perm], PB[perm][:, perm], PA.norm(), PB.norm())
    assert 0 < f < 1 and abs(f - f2) < 1e-9


def test_perm_reference_exact():
    rng = np.random.default_rng(2)
    n = 60
    PA, _ = space.walk(torch.from_numpy(cos_gram(n, 8, rng)), 'ea10')
    PB, _ = space.walk(torch.from_numpy(cos_gram(n, 8, rng)), 'ea10')
    for QA, QB in ((PA, PB), (PA @ PA, PB @ PB)):                  # zero diagonal, then non-zero diagonal
        sa, sb = np.array(space.ref_stats(QA)), np.array(space.ref_stats(QB))
        exact = space.perm_reference(np.array([sa[0], sb[0]]), np.array([sa[1], sb[1]]), n)[0, 1]
        za = space.layer_vector(QA).double()
        draws = []
        for _ in range(2000):
            p = torch.from_numpy(rng.permutation(n))
            draws.append(float(za @ space.layer_vector(QB[p][:, p]).double()))
        assert abs(np.mean(draws) - exact) < 4 * np.std(draws) / math.sqrt(len(draws))


def test_tiny_cases_by_hand():
    # two walks on 4 points: a 4-cycle and the complete graph
    cyc = torch.tensor([[0, .5, 0, .5], [.5, 0, .5, 0], [0, .5, 0, .5], [.5, 0, .5, 0]], dtype=torch.float64)
    full = (torch.ones(4, 4, dtype=torch.float64) - torch.eye(4, dtype=torch.float64)) / 3
    a = float(space.layer_vector(cyc).double() @ space.layer_vector(full).double())
    assert abs(a - 8 * math.sqrt(.5 / 3) / 4) < 1e-6           # 8 shared entries, sqrt(1/2 * 1/3) each, over N = 4
    # fidelity against a dense reference: tr sqrt(sqrt(A) B sqrt(A)) for A = cyc^2, B = full^2
    A, B = cyc @ cyc, full @ full
    wa, Ua = torch.linalg.eigh(A)
    rA = (Ua * wa.clamp_min(0).sqrt()) @ Ua.T
    ref = torch.linalg.eigvalsh(rA @ B @ rA).clamp_min(0).sqrt().sum() / math.sqrt(A.trace() * B.trace())
    assert abs(space.fidelity(cyc, full, cyc.norm(), full.norm()) - float(ref)) < 1e-7


def test_truncation_bound_and_procrustes():
    rng = np.random.default_rng(3)
    Ps = [space.walk(torch.from_numpy(cos_gram(150, 6, rng)), 'ea15')[0] for _ in range(2)]
    exact = math.acos(min(1, space.fidelity(Ps[0], Ps[1], Ps[0].norm(), Ps[1].norm())))
    F = [space.truncated_factor(P, 40) for P in Ps]
    trunc = math.acos(min(1, space.fidelity_truncated(F[0][0], F[1][0], F[0][1], F[1][1])))
    bound = sum(math.acos(math.sqrt(f[2])) for f in F)
    assert abs(exact - trunc) <= bound + 1e-9
    G = space.centre(torch.from_numpy(cos_gram(150, 6, rng)))
    r, tr, neg = space.psd_sqrt(G)
    assert abs(space.fidelity(r, r, math.sqrt(tr), math.sqrt(tr)) - 1) < 1e-6 and neg < 1e-6


def test_half_gram_is_an_independent_construction():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(120, 9)) + rng.normal(size=9)
    xc = x - x.mean(0)
    nrm = np.linalg.norm(xc, axis=1)
    C = (xc / nrm[:, None]) @ (xc / nrm[:, None]).T
    idx = rng.permutation(120)[:60]
    h = x[idx] - x[idx].mean(0)
    h = h / np.linalg.norm(h, axis=1)[:, None]
    got = space.half_gram(torch.from_numpy(C), torch.from_numpy(nrm), torch.from_numpy(idx))
    assert np.abs(got.numpy() - h @ h.T).max() < 1e-9


def test_planted_groups():
    """Check 6: same planted groups, independent within-group noise -> above the permutation reference and above
    different groups (20 groups of 100, fixed seeds)."""
    rng = np.random.default_rng(5)
    n, g = 2000, 20
    lab1, lab2 = np.repeat(np.arange(g), n // g), rng.permutation(np.repeat(np.arange(g), n // g))
    c1, c2, c3 = (rng.normal(size=(g, 30)) * 1.5 for _ in range(3))
    grams = [cos_gram(n, 30, rng, lab1, 1.0, c1), cos_gram(n, 30, rng, lab1, 1.0, c2),
             cos_gram(n, 30, rng, lab2, 1.0, c3)]
    Ps = [space.walk(torch.from_numpy(C), 'ea100')[0] for C in grams]
    z = [space.layer_vector(P).double() for P in Ps]
    st = np.array([space.ref_stats(P) for P in Ps])
    ref = space.perm_reference(st[:, 0], st[:, 1], n)
    same, diff = float(z[0] @ z[1]), float(z[0] @ z[2])
    assert same > ref[0, 1] + 0.05 and same > diff + 0.05


def test_measure_on_planted_paths():
    """Two recipes x two seeds, S sites on a line: twins coincide up to small noise, recipes are offset."""
    rng = np.random.default_rng(6)
    nets, S = ['c100-s0', 'c100-s1', 'svhn-s0', 'svhn-s1', 'rand-s0'], 12
    base = np.zeros((S, 40))
    base[:, 0] = np.arange(S)
    pts = []
    for i, nname in enumerate(nets):
        off = np.zeros(40)
        off[1 + measure.NETS23.index(nname) // 2] = 0.3
        pts.append(base + off + rng.normal(size=(S, 40)) * 0.01)
    x = np.concatenate(pts)
    x = x / np.linalg.norm(x, axis=1)[:, None] if False else x
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    theta = d / d.max() * 1.5
    m = measure.measure(theta, nets, S, draws=200)
    s = measure.summarise(m)
    assert s['trained twin']['depth_exact'] == 1.0 and s['other classifier recipe']['depth_exact'] == 1.0
    assert m['recipe_id']['rate'] == 1.0 and m['recipe_id']['n_queries'] == 4 * S
    assert max(s['trained twin']['ratio_max']) < 0.2 < min(s['other classifier recipe']['ratio_min'])
    assert measure.pair_type('ae10-s0', 'ae64-s1') == 'autoencoder, other width'
    assert measure.pair_type('init-s0', 'rand-s0') == 'trained vs untrained'
    types = [measure.pair_type(a, b) for a, b in itertools.combinations(measure.NETS23, 2)]
    assert len(types) == 253 and types.count('trained twin') == 10 and types.count('untrained twin') == 1
    xy, kept = measure.classical_mds(theta, 2)
    assert xy.shape == (len(theta), 2) and 0 < kept <= 1


def test_class_reference_exact():
    rng = np.random.default_rng(7)
    n, C = 60, 4
    y = np.repeat(np.arange(C), n // C)
    Y = torch.nn.functional.one_hot(torch.from_numpy(y), C).double()
    PA, _ = space.walk(torch.from_numpy(cos_gram(n, 8, rng)), 'ea10')
    PB, _ = space.walk(torch.from_numpy(cos_gram(n, 8, rng)), 'ea10')
    for QA, QB in ((PA, PB), (PA @ PA, PB @ PB)):
        (BA, dA), (BB, dB) = (tuple(t.numpy() for t in space.block_stats(Q, Y)) for Q in (QA, QB))
        exact = space.class_reference(BA, dA, BB, dB, np.bincount(y))
        za = space.layer_vector(QA).double()
        draws = []
        for _ in range(2000):
            p = np.arange(n)
            for c in range(C):
                idx = np.flatnonzero(y == c)
                p[idx] = rng.permutation(idx)
            p = torch.from_numpy(p)
            draws.append(float(za @ space.layer_vector(QB[p][:, p]).double()))
        assert abs(np.mean(draws) - exact) < 4 * np.std(draws) / math.sqrt(len(draws))
    z = torch.stack([space.layer_vector(PA), space.layer_vector(PB)])
    g = space.gram_affinity(z, 'cpu', step=1000)
    assert abs(float(g[0, 1]) - float(z[0].double() @ z[1].double())) < 1e-6


def test_perm_reference_by_enumeration():
    rng = np.random.default_rng(8)
    n = 6
    Qs = []
    for _ in range(2):
        A = rng.random((n, n))
        A = A + A.T                                             # any symmetric non-negative object, diagonal included
        Qs.append(torch.from_numpy(A / A.sum() * n))
    st = np.array([space.ref_stats(Q) for Q in Qs])
    exact = space.perm_reference(st[:, 0], st[:, 1], n)[0, 1]
    za = space.layer_vector(Qs[0]).double()
    vals = [float(za @ space.layer_vector(Qs[1][list(p)][:, list(p)]).double()) for p in itertools.permutations(range(n))]
    assert len(vals) == 720 and abs(np.mean(vals) - exact) < 1e-6


def test_nuclear_eigh_matches_svd():
    rng = np.random.default_rng(9)
    Ps = [space.walk(torch.from_numpy(cos_gram(400, 12, rng)), 'ea40')[0] for _ in range(2)]
    M = Ps[0] @ Ps[1]
    a, b = float(space.nuclear(M)), float(space.nuclear_eigh(M))
    assert abs(a - b) / a < 1e-7
