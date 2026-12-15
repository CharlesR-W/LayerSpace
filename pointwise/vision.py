"""Pointwise LayerSpace on image models (SPEC_POINTWISE.md, "Image models").  The per-image computation.

Every measure turns a layer's cosine Gram C (N, N) into a bank U of unit rows, so that the pointwise agreement of two
layers at image i is the inner product b_i = <U^A_i, U^B_i>:

  ea100, ea30   U = sqrt(P), P the walk of layerspace.space.walk (rows of P sum to 1): the Bhattacharyya coefficient
  knn15, knn100 U = indicator of the directed k nearest neighbours by C (self excluded) / sqrt(k): |N_A ∩ N_B| / k
  cka           U = rows of G = H C H normalised: the row cosine of the doubly centred Grams (pointwise linear CKA)

The point angle is phi_i = arccos b_i.  The mean over i of b_i under ea100 is the stored layer-level affinity.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from layerspace import space

MEASURES = ['ea100', 'ea30', 'knn15', 'knn100', 'cka']

# Rosters (fixed before any result was seen)
S1_TWINS = ['c10', 'c10x', 'c100', 'c100c', 'svhn', 'anim', 'veh', 'in32', 'ae10', 'ae64', 'init']
S1_NETS = [f'{r}-s{s}' for r in S1_TWINS for s in (0, 1)] + ['rand-s0']
S1_LOGITS = [n for n in S1_NETS if not n.startswith('ae')]
S1_CIFAR10_OUT = ['c10', 'c10x', 'rand', 'init']     # outputs are the CIFAR-10 classes: loss on the c10 probe is defined
S2_NETS = ['r18-sup-tv1', 'r50-sup-tv1', 'r50-sup-tv2', 'r50-sup-a1', 'r101-sup-tv1', 'cnxt-t-sup', 'cnxt-b-sup',
           'vits-sup-deit', 'vitb-sup-deit', 'vitb-sup-augreg']


# ------------------------------------------------------------------ banks and pointwise agreement (GPU)

def bank(C, measure):
    """C (N, N) cosine Gram (torch, any float) -> (U (N, N) float32 with unit rows, info dict)."""
    C = C.double()
    n = len(C)
    info = {}
    if measure.startswith('ea'):
        P, info = space.walk(C, measure)
        assert info['finite'] and info['min'] >= 0 and info['row_err'] < 1e-8, info
        U = P.clamp_min(0).sqrt()
    elif measure.startswith('knn'):
        k = int(measure[3:])
        nn = space.knn_sets(C, k)
        U = torch.zeros((n, n), dtype=torch.float64, device=C.device)
        U[torch.arange(n, device=C.device)[:, None], nn] = 1 / math.sqrt(k)
    elif measure == 'cka':
        G = space.centre(C)
        U = G / G.norm(dim=1, keepdim=True).clamp_min(1e-300)
    else:
        raise ValueError(measure)
    return U.float(), info


def pair_b(UA, UB, chunk=200):
    """UA (LA, N, N), UB (LB, N, N) float32 banks -> b (LA, LB, N) float32: b[l, m, i] = <UA[l, i], UB[m, i]>."""
    LA, N, _ = UA.shape
    out = torch.empty((LA, UB.shape[0], N), dtype=torch.float32, device=UA.device)
    for a in range(0, N, chunk):
        xa = UA[:, a:a + chunk].permute(1, 0, 2).double()          # (c, LA, N)
        xb = UB[:, a:a + chunk].permute(1, 2, 0).double()          # (c, N, LB)
        out[:, :, a:a + chunk] = torch.bmm(xa, xb).permute(1, 2, 0).float()
    return out


def angle(b):
    return np.arccos(np.clip(b, -1.0, 1.0))


# ------------------------------------------------------------------ behaviour from logits

def behaviour(logits, y=None):
    """logits (N, K) -> dict(p, entropy, top[, loss]); loss only when y (true labels in the output's class ids)."""
    z = torch.as_tensor(logits, dtype=torch.float64)
    logp = torch.log_softmax(z, 1)
    p = logp.exp()
    out = dict(p=p.numpy(), entropy=(-(p * logp).sum(1)).numpy(), top=z.argmax(1).numpy())
    if y is not None:
        out['loss'] = (-logp[torch.arange(len(z)), torch.as_tensor(y, dtype=torch.long)]).numpy()
    return out


def js(pA, pB):
    """Jensen-Shannon divergence (nats) per row of two (N, K) probability arrays."""
    m = (pA + pB) / 2

    def kl(p, q):
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(p > 0, p * (np.log(p) - np.log(q)), 0.0)
        return t.sum(1)
    return np.clip((kl(pA, m) + kl(pB, m)) / 2, 0, math.log(2))


# ------------------------------------------------------------------ rank statistics (CPU, numpy)

def ranks(x):
    """Average ranks along the last axis (ties share their mean rank)."""
    from scipy.stats import rankdata
    return rankdata(x, axis=-1, method='average')


def _corr_last(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (a * b).sum(-1) / np.where(den > 0, den, 1), np.nan)


def spearman(x, y):
    """Spearman along the last axis; x (..., N), y (N,) or (..., N)."""
    return _corr_last(ranks(x), ranks(np.broadcast_to(y, np.shape(x)) if np.ndim(y) == 1 else y))


def partial_spearman(x, y, z):
    """Spearman of x and y given z (partial correlation of the ranks)."""
    rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def top_weights(x, k):
    """Membership weight of each point in the k largest of x; points tied at the cutoff share the remaining places."""
    x = np.asarray(x)
    thr = np.sort(x)[-k]
    w = (x > thr).astype(float)
    tied = x == thr
    w[tied] = (k - w.sum()) / tied.sum()
    return w


def lift(x, y, frac=0.1):
    """Share of the top-frac points by y among the top-frac points by x, divided by frac (expected under random ties)."""
    k = int(round(frac * len(x)))
    return float((top_weights(x, k) * top_weights(y, k)).sum() / k / frac)


def auc(x, flag):
    """P(x of a flagged point > x of an unflagged point), ties counted half; nan without both groups."""
    flag = np.asarray(flag, bool)
    n1, n0 = flag.sum(), (~flag).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = ranks(x)
    return float((r[flag].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
