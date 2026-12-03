"""Layers as vectors: walks (torch port of kernel.py), layer vectors, affinities, references, fidelities.

Everything here works on one ordered probe.  A walk P is (N, N), symmetric, doubly stochastic.  Notation follows
SPEC.md.  torch, float64 unless stated; runs on CPU or GPU.
"""
from __future__ import annotations

import math

import torch

# ------------------------------------------------------------------ walks (port of kernel.py, checked in tests)


def sinkhorn_sym(K, tol=1e-11, max_iter=400):
    """v > 0 with v_i (K v)_i = 1 for a symmetric non-negative K.  Same iteration as kernel.sinkhorn_sym."""
    v = torch.full((len(K),), 1 / math.sqrt(K.sum(1).mean().item()), dtype=K.dtype, device=K.device)
    err = math.inf
    for it in range(max_iter):
        r = v * (K @ v)
        err = (r - 1).abs().max().item()
        if err < tol:
            break
        if it < 30 or err > 0.5:
            v = v / r.sqrt()
            continue
        P = v[:, None] * K * v[None, :]
        A = P + torch.diag(r)
        du = torch.linalg.solve((A + A.T) / 2, -r * r.log())
        step, ok, v2 = 1.0, False, v
        while step > 1e-4:
            v2 = v * torch.exp((step * du).clamp(-50, 50))
            e2 = (v2 * (K @ v2) - 1).abs().max().item()
            if math.isfinite(e2) and e2 < err:
                ok = True
                break
            step /= 2
        v = v2 if ok else v / r.sqrt()
    return v, err


def _cond_rows(d, perp):
    """Per-row Gaussian conditionals on distances d (n, n), self masked, Shannon perplexity `perp`."""
    n = len(d)
    d = d.clone()
    d[torch.arange(n), torch.arange(n)] = math.inf
    dmin = d.min(1).values
    ds = d - dmin[:, None]
    fin = torch.where(torch.isfinite(ds), ds, torch.zeros_like(ds))
    target = math.log(perp)

    def cond(beta):
        lg = -beta[:, None] * ds
        logz = torch.logsumexp(lg, 1)
        logp = lg - logz[:, None]
        ent = logz + beta * (logp.exp() * fin).sum(1)
        return ent, logp

    lo, hi = torch.zeros(n, dtype=d.dtype, device=d.device), torch.ones(n, dtype=d.dtype, device=d.device)
    for _ in range(60):
        bad = cond(hi)[0] > target
        if not bad.any():
            break
        hi[bad] *= 2
    for _ in range(50):
        beta = (lo + hi) / 2
        ent = cond(beta)[0]
        lo = torch.where(ent > target, beta, lo)
        hi = torch.where(ent > target, hi, beta)
    ent, logp = cond((lo + hi) / 2)
    return logp, ent


def walk(C, rule):
    """C (n, n) cosine Gram -> dict(P, info).  rule: 'ea<perp>' or 'knn<k>' (see kernel.py)."""
    C = C.to(torch.float64)
    n = len(C)
    info = {}
    if rule.startswith('ea'):
        perp = float(rule[2:])
        logp, ent = _cond_rows(1 - C, perp)
        K = (logp.exp() + logp.T.exp()) / 2
        info['rows_off_target'] = int(((ent - math.log(perp)).abs() > 1e-6).sum())
    elif rule.startswith('knn'):
        k = int(rule[3:])
        D = 1 - C
        D[torch.arange(n), torch.arange(n)] = math.inf
        nn = D.topk(k, dim=1, largest=False).indices
        mask = torch.zeros((n, n), dtype=torch.bool, device=C.device)
        mask[torch.arange(n, device=C.device)[:, None], nn] = True
        mask = mask | mask.T
        K = torch.where(mask, 1.0, 1e-6).to(torch.float64)
    else:
        raise ValueError(rule)
    K.fill_diagonal_(0)
    v, err = sinkhorn_sym(K)
    P = v[:, None] * K * v[None, :]
    P = (P + P.T) / 2
    H = -(P * torch.where(P > 0, P, torch.ones_like(P)).log()).sum(1)
    off = ~torch.eye(n, dtype=torch.bool, device=P.device)
    info.update(sinkhorn_err=float(err), perplexity=float(H.mean().exp()),
                row_err=float((P.sum(1) - 1).abs().max()), zero_share=float((P[off] == 0).float().mean()),
                min=float(P.min()), finite=bool(torch.isfinite(P).all()))
    return P, info


def half_gram(C, norms, idx):
    """The cosine Gram an independent construction on the probe subset `idx` would give.

    C: stored cosine Gram of activations centred on the full-probe mean; norms: their centred norms.  D C D is the
    Gram of the centred activations; double-centring it on the subset re-centres on the subset mean."""
    C = C.to(torch.float64)
    d = norms.to(torch.float64)[idx]
    G = d[:, None] * C[idx][:, idx] * d[None, :]
    G = G - G.mean(0, keepdim=True) - G.mean(1, keepdim=True) + G.mean()
    s = G.diagonal().clamp_min(1e-300).sqrt()
    return (G / s[:, None] / s[None, :]).clamp(-1, 1)


# ------------------------------------------------------------------ square-root layer vectors


def layer_vector(Q):
    """Q (n, n) non-negative with total mass n (a walk or a power of one) -> unit vector sqrt(Q / n), float32."""
    return (Q.clamp_min(0) / len(Q)).sqrt().flatten().to(torch.float32)


def ref_stats(Q):
    """(S_off, S_diag) of SPEC.md's permutation reference for the object Q."""
    r = Q.clamp_min(0).sqrt()
    sd = r.diagonal().sum()
    return float(r.sum() - sd), float(sd)


def perm_reference(s_off, s_diag, n):
    """s_off, s_diag (L,) arrays from ref_stats -> (L, L) exact mean affinity when one layer's probe images are
    relabelled by a uniform random permutation."""
    so, sd = s_off, s_diag
    return (so[:, None] * so[None, :] / (n * (n - 1)) + sd[:, None] * sd[None, :] / n) / n


def bank_affinity(bank, device=None, chunk=24):
    """bank (L, D) float32 unit rows (on CPU) -> (L, L) float64 inner products, accumulated in float64 by blocks."""
    L, D = bank.shape
    device = device or bank.device
    out = torch.zeros((L, L), dtype=torch.float64)
    step = 1 << 20
    for i in range(0, L, chunk):
        for j in range(i, L, chunk):
            acc = torch.zeros((min(chunk, L - i), min(chunk, L - j)), dtype=torch.float64, device=device)
            for at in range(0, D, step):
                a = bank[i:i + chunk, at:at + step].to(device)
                b = bank[j:j + chunk, at:at + step].to(device)
                acc += (a @ b.T).double()
            out[i:i + chunk, j:j + chunk] = acc.cpu()
            out[j:j + chunk, i:i + chunk] = acc.T.cpu()
    return out


# ------------------------------------------------------------------ fidelities (Bures on P^2; Procrustes on G)


def nuclear(M):
    return torch.linalg.svdvals(M).sum()


def nuclear_eigh(M):
    """Nuclear norm from the eigenvalues of M^T M (float64).  Much faster than svdvals on a GPU."""
    return torch.linalg.eigvalsh(M.T @ M).clamp_min(0).sqrt().sum()


def psd_sqrt(G):
    """Symmetric square root of a PSD matrix stored with float32 noise: negative eigenvalues are clipped to zero,
    every positive one is kept.  Returns (sqrt, trace of the clipped matrix, clipped negative mass / trace)."""
    w, U = torch.linalg.eigh((G + G.T) / 2)
    neg = float(-w.clamp_max(0).sum() / w.clamp_min(0).sum())
    w = w.clamp_min(0)
    return (U * w.sqrt()) @ U.T, float(w.sum()), neg


def centre(C):
    C = C.to(torch.float64)
    return C - C.mean(0, keepdim=True) - C.mean(1, keepdim=True) + C.mean()


def fidelity(XA, XB, nA, nB):
    """Root fidelity ||XA XB||_* / (nA nB) for factors X with X X^T = the state's matrix; nA = sqrt(trace)."""
    return float(nuclear(XA @ XB) / (nA * nB))


def truncated_factor(X, r):
    """Symmetric X -> (U diag(|lam|)) (n, r) for the r largest |eigenvalues|, its norm, and the retained share s."""
    w, U = torch.linalg.eigh((X + X.T) / 2)
    order = w.abs().argsort(descending=True)[:r]
    lam = w[order].abs()
    return U[:, order] * lam, float(lam.square().sum().sqrt()), float(lam.square().sum() / w.square().sum())


def fidelity_truncated(FA, FB, nA, nB):
    """Root fidelity between the renormalised rank-r truncations (factors from truncated_factor)."""
    return float(nuclear(FA.T @ FB) / (nA * nB))


def linear_cka(GA, GB):
    """Linear CKA of two doubly centred Grams."""
    return float((GA * GB).sum() / (GA.norm() * GB.norm()))


def knn_sets(C, k=15):
    C = C.clone()
    C.fill_diagonal_(-math.inf)
    return C.topk(k, dim=1).indices


def knn_overlap(na, nb, n):
    """Mean overlap of directed neighbour sets na, nb (n, k)."""
    k = na.shape[1]
    ma = torch.zeros((n, n), dtype=torch.bool, device=na.device)
    ma[torch.arange(n, device=na.device)[:, None], na] = True
    return float(ma.gather(1, nb).float().sum(1).mean() / k)


# ------------------------------------------------------------------ within-class permutation reference (exact)


def block_stats(Q, Y):
    """Q (n, n) object, Y (n, C) one-hot labels -> (B, d): B[c, c'] = sum of sqrt(Q) over the class block,
    d[c] = sum of sqrt(Q_ii) over class c.  Labels are used only to read results."""
    r = Q.clamp_min(0).sqrt()
    return Y.T @ r @ Y, Y.T @ r.diagonal()


def class_reference(BA, dA, BB, dB, counts):
    """Exact mean affinity when one layer's probe images are relabelled by a uniform permutation within each
    class: a pair (i, j) in classes (c, c') goes uniformly to the pairs of that block (off-diagonal to
    off-diagonal, diagonal to diagonal).  All arguments numpy; counts (C,) class sizes."""
    import numpy as np
    n = counts.sum()
    nn = np.outer(counts, counts).astype(float)
    off = ~np.eye(len(counts), dtype=bool)
    tot = (BA * BB)[off] @ (1 / nn[off])
    wA, wB = np.diag(BA) - dA, np.diag(BB) - dB
    m = counts > 1
    tot += (wA[m] * wB[m] / (counts[m] * (counts[m] - 1))).sum() + (dA * dB / counts).sum()
    return float(tot / n)


def gram_affinity(bank, device, step=1 << 18):
    """bank (L, D) float32 -> (L, L) float64 Gram of its rows, accumulated in float64 over column blocks."""
    L, D = bank.shape
    out = torch.zeros((L, L), dtype=torch.float64, device=device)
    for at in range(0, D, step):
        x = bank[:, at:at + step].to(device)
        out += (x @ x.T).double()
    return out.cpu()
