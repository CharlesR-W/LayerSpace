"""Pointwise LayerSpace on language models (SPEC_POINTWISE.md).  Writes volume `crw-layerspace-pt` under /lm/<run>.

    uv run --with modal python pointwise/modal_lm.py deploy
    uv run --with modal python pointwise/modal_lm.py launch pointwise/cfg_lm.json   # spawns the coordinator
    uv run --with modal python pointwise/modal_lm.py status <id>
    uv run --with modal python pointwise/modal_lm.py fetch <id> data/pointwise      # small files only (no walks)

Stages, each a map over independent units and each skipped where its part already exists:
  probe    one unit: N token positions, one per document, from the Pile validation split
  extract  one unit per network: residual stream at the probe position for every site, next-token log-probabilities
  walks    one unit per network: the walk of every site (and of the output site sqrt(p)) under every rule,
           neighbour lists, leave-one-out walk averages of the network's own per-token quantities
  pair     one unit per ordered pair (A, B), A = B included: per-token row affinities b_i for every pair of sites,
           the pointwise baselines, output divergences, cross-network walk averages

cfg: {"n": 4000, "seed": 0, "rules": ["ea100", "ea30"],
      "models": [{"name": "160m-s1", "hf": "EleutherAI/pythia-160m-seed1"},
                 {"name": "160m-init0", "hf": "EleutherAI/pythia-160m", "init_seed": 0}],
      "pairs": [["160m-s1", "160m-s2"], ...]}
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

DEV = os.environ.get('PT_DEVICE', 'cuda')      # 'cpu' deploys a second app without GPUs (used when the workspace's GPUs are taken)
APP_NAME = 'crw-layerspace-pt' + ('-cpu' if DEV == 'cpu' else '')
GPU = None if DEV == 'cpu' else 'A10G'
NCPU = 16 if DEV == 'cpu' else 4
IMAGE = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.5.1', 'numpy', 'scipy', 'transformers==4.46.3', 'datasets==3.1.0', 'zstandard'))
if DEV == 'cpu':
    IMAGE = IMAGE.env({'PT_DEVICE': 'cpu', 'OMP_NUM_THREADS': '16'})
IMAGE = IMAGE.add_local_python_source('layerspace')
app = modal.App(APP_NAME)
vol = modal.Volume.from_name('crw-layerspace-pt', create_if_missing=True)
OUT = '/out'
TOKENIZER = 'EleutherAI/pythia-160m'
PILE_VAL = 'https://huggingface.co/datasets/monology/pile-uncopyrighted/resolve/main/val.jsonl.zst'
CTX = 256            # longest context in tokens, the leading <|endoftext|> included
T_MIN = 32


def _root(run_id):
    return Path(OUT) / 'lm' / run_id


def _npz(path):
    """Read an .npz fully and close it: an open file blocks vol.reload() in a reused container."""
    import numpy as np
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ probe


@app.function(image=IMAGE, cpu=4, memory=8192, timeout=60 * 60, volumes={OUT: vol})
def build_probe(run_id: str, cfg: dict) -> str:
    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer

    part = _root(run_id) / 'probe.npz'
    if part.exists():
        return str(part)
    t0 = time.time()
    n, rng = cfg['n'], np.random.default_rng(cfg['seed'])
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    bos = tok.eos_token_id
    stream = load_dataset('json', data_files=PILE_VAL, split='train', streaming=True)
    ids = np.zeros((n, CTX), np.int64)
    t, cur, prev, nxt, doc = (np.zeros(n, np.int64) for _ in range(5))
    subset, seen, short, dup, heads = [], 0, 0, 0, set()
    counts = np.zeros(len(tok), np.int64)
    k = 0
    for row in stream:
        seen += 1
        if seen <= cfg.get('skip_docs', 0):
            continue
        x = tok(row['text'][:8000])['input_ids'][:CTX]
        if len(x) < T_MIN + 34:                                  # at least 66 tokens
            short += 1
            continue
        head = hash(tuple(x[:64]))
        if head in heads:                                        # two documents opening with the same 64 tokens
            dup += 1
            continue
        heads.add(head)
        ti = int(rng.integers(T_MIN, len(x) - 2 + 1))            # x[ti + 1] exists; bos + x[0..ti] is at most CTX long
        np.add.at(counts, np.asarray(x), 1)
        ids[k, 0] = bos
        ids[k, 1:ti + 2] = x[:ti + 1]
        t[k], cur[k], prev[k], nxt[k], doc[k] = ti, x[ti], x[ti - 1], x[ti + 1], seen - 1
        subset.append((row.get('meta') or {}).get('pile_set_name', ''))
        k += 1
        if k == n:
            break
    assert k == n, f'only {k} documents'
    part.parent.mkdir(parents=True, exist_ok=True)
    np.savez(part, ids=ids, t=t, ctx_len=t + 2, cur=cur, prev=prev, nxt=nxt, doc=doc, subset=np.array(subset),
             counts=counts, bos=bos)
    ex = [dict(t=int(t[i]), cur=tok.decode([cur[i]]), nxt=tok.decode([nxt[i]]), subset=subset[i]) for i in range(5)]
    (part.parent / 'probe.json').write_text(json.dumps(dict(
        n=n, seen=seen, too_short=short, duplicate_heads=dup, seconds=time.time() - t0, examples=ex,
        source=PILE_VAL, tokenizer=TOKENIZER, vocab=[tok.decode([i]) for i in range(len(tok))])))
    vol.commit()
    return str(part)


# ------------------------------------------------------------------ fine-tunes (known-answer interventions)


@app.function(image=IMAGE, gpu=GPU, cpu=NCPU, memory=16384, timeout=2 * 60 * 60, volumes={OUT: vol}, max_containers=12)
def finetune(run_id: str, ft: dict, cfg: dict) -> str:
    """Continue training `ft['hf']` on documents of one Pile subset, taken from the validation stream after
    `ft['skip_docs']` documents (beyond both probes).  One sequence per document: its first 256 tokens."""
    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert DEV == 'cpu' or torch.cuda.is_available()
    d = _root(run_id) / 'ft' / ft['name']
    if (d / 'DONE').exists():
        return str(d)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    steps, bs = ft['steps'], ft.get('batch', 16)
    seqs, seen = [], 0
    for row in load_dataset('json', data_files=PILE_VAL, split='train', streaming=True):
        seen += 1
        if seen <= ft['skip_docs'] or (row.get('meta') or {}).get('pile_set_name', '') != ft['subset']:
            continue
        x = tok(row['text'][:8000])['input_ids'][:CTX - 1]
        if len(x) < CTX - 1:
            continue
        seqs.append([tok.eos_token_id] + x)
        if len(seqs) == steps * bs:
            break
    assert len(seqs) == steps * bs, f'only {len(seqs)} sequences of {ft["subset"]}'
    data = torch.tensor(seqs)
    torch.manual_seed(ft.get('seed', 0))
    model = AutoModelForCausalLM.from_pretrained(ft['hf']).to(DEV).train()
    opt = torch.optim.AdamW(model.parameters(), lr=ft['lr'], weight_decay=0.0)
    warm = ft.get('warmup', 0)
    losses = []
    for i in range(steps):
        for g in opt.param_groups:
            g['lr'] = ft['lr'] * min(1.0, (i + 1) / warm) if warm else ft['lr']
        x = data[i * bs:(i + 1) * bs].to(DEV)
        loss = model(input_ids=x, labels=x).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
    d.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(d / 'model')
    (d / 'info.json').write_text(json.dumps(dict(ft=ft, docs_seen=seen, losses=losses, seconds=time.time() - t0)))
    (d / 'DONE').write_text('')
    vol.commit()
    return str(d)


# ------------------------------------------------------------------ extract


@app.function(image=IMAGE, gpu=GPU, cpu=NCPU, memory=16384, timeout=2 * 60 * 60, volumes={OUT: vol}, max_containers=12)
def extract(run_id: str, spec: dict, cfg: dict) -> str:
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    assert DEV == 'cpu' or torch.cuda.is_available()
    d = _root(run_id) / 'acts' / spec['name']
    if (d / 'DONE').exists():
        return str(d)
    t0 = time.time()
    vol.reload()
    pr = _npz(_root(run_id) / 'probe.npz')
    ids, clen, nxt = torch.from_numpy(pr['ids']), torch.from_numpy(pr['ctx_len']), torch.from_numpy(pr['nxt'])
    if 'init_seed' in spec:
        torch.manual_seed(spec['init_seed'])
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(spec['hf']))
    elif 'ft' in spec:
        model = AutoModelForCausalLM.from_pretrained(_root(run_id) / 'ft' / spec['ft'] / 'model')
    else:
        model = AutoModelForCausalLM.from_pretrained(spec['hf'])
    model = model.to(DEV).eval()
    n = len(ids)
    order = torch.argsort(clen)
    acts, logp = None, None
    loss, ent = torch.zeros(n), torch.zeros(n)
    top, rank = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
    bs = spec.get('batch', 64)
    with torch.no_grad():
        for at in range(0, n, bs):
            ix = order[at:at + bs]
            T = int(clen[ix].max())
            x = ids[ix, :T].to(DEV)
            mask = (torch.arange(T)[None, :] < clen[ix][:, None]).to(DEV)
            out = model(input_ids=x, attention_mask=mask.long(), output_hidden_states=True)
            last = (clen[ix] - 1).to(DEV)
            rows = torch.arange(len(ix), device=DEV)
            hs = torch.stack([h[rows, last] for h in out.hidden_states]).float().cpu()      # (S, b, d)
            lp = torch.log_softmax(out.logits[rows, last].double(), -1)
            if acts is None:
                acts = torch.zeros((hs.shape[0], n, hs.shape[2]), dtype=torch.float32)
                logp = torch.zeros((n, lp.shape[1]), dtype=torch.float16)
            acts[:, ix] = hs
            logp[ix] = lp.to(torch.float16).cpu()
            y = nxt[ix].to(DEV)
            ly = lp[rows, y]
            loss[ix] = (-ly).float().cpu()
            ent[ix] = (-(lp.exp() * lp).sum(-1)).float().cpu()
            top[ix] = lp.argmax(-1).cpu()
            rank[ix] = (lp > ly[:, None]).sum(-1).cpu()
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / 'acts.npy', acts.numpy())
    np.save(d / 'logp.npy', logp.numpy())
    np.savez(d / 'token.npz', loss=loss.numpy(), entropy=ent.numpy(), top=top.numpy(), rank=rank.numpy())
    info = dict(spec=spec, sites=acts.shape[0], width=acts.shape[2], vocab=logp.shape[1],
                mean_loss=float(loss.mean()), top1=float((top == nxt).float().mean()), seconds=time.time() - t0,
                device=torch.cuda.get_device_name() if DEV == 'cuda' else f'cpu x{NCPU}')
    (d / 'info.json').write_text(json.dumps(info))
    (d / 'DONE').write_text('')
    vol.commit()
    return str(d)


# ------------------------------------------------------------------ walks


def _sites(d, dev):
    """Yield (X float64 (N, D) on dev) for every site of the network stored in d: residual sites, then `out`."""
    import numpy as np
    import torch

    acts = np.load(d / 'acts.npy', mmap_mode='r')
    for l in range(acts.shape[0]):
        yield torch.from_numpy(np.ascontiguousarray(acts[l])).to(dev, torch.float64)
    lp = torch.from_numpy(np.load(d / 'logp.npy')).to(dev, torch.float32)
    yield (lp / 2).exp().to(torch.float64)


def _cos_gram(X):
    """Centred, row-normalised Gram (the construction's C) and the centred activations."""
    Xc = X - X.mean(0, keepdim=True)
    nrm = Xc.norm(dim=1).clamp_min(1e-12)
    Xn = Xc / nrm[:, None]
    return (Xn @ Xn.T).clamp(-1, 1), Xc, nrm


@app.function(image=IMAGE, gpu=GPU, cpu=NCPU, memory=32768, timeout=2 * 60 * 60, volumes={OUT: vol}, max_containers=12)
def walks(run_id: str, spec: dict, cfg: dict) -> str:
    import numpy as np
    import torch
    from layerspace import space

    assert DEV == 'cpu' or torch.cuda.is_available()
    name = spec['name']
    src, d = _root(run_id) / 'acts' / name, _root(run_id) / 'walks' / name
    if (d / 'DONE').exists():
        return str(d)
    t0 = time.time()
    vol.reload()
    d.mkdir(parents=True, exist_ok=True)
    dev = DEV
    pr = _npz(_root(run_id) / 'probe.npz')
    tk = _npz(src / 'token.npz')
    n = len(pr['t'])
    rng = np.random.default_rng(cfg['seed'] + 1)
    f = dict(loss=tk['loss'], entropy=tk['entropy'], loss_perm=tk['loss'][rng.permutation(n)])
    F = torch.tensor(np.stack([f[k] for k in f]), dtype=torch.float64, device=dev)          # (3, N)
    same = {k: torch.tensor(pr[k][:, None] == pr[k][None, :], device=dev) for k in ('cur', 'nxt', 'prev')}
    rules = cfg['rules']
    stats, knn = {r: [] for r in rules}, []
    sm = {r: {k: [] for k in list(f) + ['same_cur', 'same_nxt', 'same_prev', 'rowsqrt']} for r in rules}
    P_all = {r: [] for r in rules}
    for X in _sites(src, dev):
        C, _, nrm = _cos_gram(X)
        Cn = C.clone()
        Cn.fill_diagonal_(-2)
        knn.append(Cn.topk(100, dim=1).indices.to(torch.int16).cpu())
        del Cn
        for r in rules:
            P, info = space.walk(C, r)
            so, sd = space.ref_stats(P)
            info.update(s_off=so, s_diag=sd, min_norm=float(nrm.min()),
                        dup_rows=int(((C > 1 - 1e-9).sum(1) > 1).sum()))
            stats[r].append(info)
            for k, v in zip(f, (P @ F.T).T):
                sm[r][k].append(v.float().cpu())
            sm[r]['rowsqrt'].append(P.sqrt().sum(1).float().cpu())   # sum_j sqrt(P_ij): the row's concentration
            for k in same:
                sm[r]['same_' + k].append((P * same[k]).sum(1).float().cpu())
            P_all[r].append(P.float().cpu())
            del P
        del C, X
        torch.cuda.empty_cache() if DEV == 'cuda' else None
    for r in rules:
        np.save(d / f'{r}.npy', torch.stack(P_all[r]).numpy())
        np.savez(d / f'smooth_{r}.npz', **{k: torch.stack(v).numpy() for k, v in sm[r].items()})
    np.save(d / 'knn100.npy', torch.stack(knn).numpy())
    (d / 'stats.json').write_text(json.dumps(dict(name=name, n_sites=len(knn), rules=stats,
                                                  seconds=time.time() - t0)))
    (d / 'DONE').write_text('')
    vol.commit()
    return str(d)


# ------------------------------------------------------------------ pairs


def _rowdot(SA, SB):
    """SA (a, N, N), SB (b, N, N) -> (a, b, N): row-wise inner products for every pair of sites."""
    import torch

    out = torch.zeros((len(SA), len(SB), SA.shape[1]), dtype=torch.float32, device=SA.device)
    for l in range(len(SA)):
        for m in range(len(SB)):
            out[l, m] = (SA[l] * SB[m]).sum(1)
    return out


def _centred_rows(d, dev, raw):
    """Unit rows of the doubly centred Gram of every site: of the cosine Gram C (raw=False), or of the Gram of
    centred, un-normalised activations (raw=True).  (S, N, N) float32."""
    import torch

    out = []
    for X in _sites(d, dev):
        C, Xc, _ = _cos_gram(X)
        G = Xc @ Xc.T if raw else C
        G = G - G.mean(0, keepdim=True) - G.mean(1, keepdim=True) + G.mean()
        out.append((G / G.norm(dim=1, keepdim=True).clamp_min(1e-300)).float())
        del C, Xc, G, X
    return torch.stack(out)


def _procrustes(da, db, dev, seed):
    """Baseline: orthogonal Procrustes fitted on half the probe, per-token cosine on the other half (two folds).

    Residual sites only (not `out`).  Centred activations, each scaled by its Frobenius norm on the fitting half;
    the narrower network is zero-padded.  Every pair of sites when the site counts differ, same site otherwise.
    Returns (S_A, S_B, N) float32 with nan where not computed."""
    import numpy as np
    import torch

    def load(d):
        acts = np.load(d / 'acts.npy')
        X = torch.from_numpy(acts).to(dev, torch.float64)
        return X - X.mean(1, keepdim=True)

    XA, XB = load(da), load(db)
    n, w = XA.shape[1], max(XA.shape[2], XB.shape[2])
    XA = torch.nn.functional.pad(XA, (0, w - XA.shape[2]))
    XB = torch.nn.functional.pad(XB, (0, w - XB.shape[2]))
    order = torch.tensor(np.random.default_rng(seed).permutation(n), device=dev)
    folds = [(order[:n // 2], order[n // 2:]), (order[n // 2:], order[:n // 2])]
    out = torch.full((len(XA) + 1, len(XB) + 1, n), float('nan'), dtype=torch.float32, device=dev)
    for l in range(len(XA)):
        for m in (range(len(XB)) if len(XA) != len(XB) else [l]):
            for tr, te in folds:
                A, B = XA[l] / XA[l][tr].norm(), XB[m] / XB[m][tr].norm()
                U, _, Vh = torch.linalg.svd((A[tr].T @ B[tr]).cpu())      # LAPACK: the GPU driver stalls on these
                R = (U @ Vh).to(dev)
                out[l, m, te] = torch.nn.functional.cosine_similarity(A[te] @ R, B[te], dim=1).float()
    return out.cpu().numpy()


@app.function(image=IMAGE, gpu=GPU, cpu=NCPU, memory=49152, timeout=2 * 60 * 60, volumes={OUT: vol}, max_containers=12)
def pair(run_id: str, ab: list, cfg: dict) -> str:
    import numpy as np
    import torch

    assert DEV == 'cpu' or torch.cuda.is_available()
    a, b = ab
    part = _root(run_id) / 'pairs' / f'{a}__{b}.npz'
    if part.exists():
        return str(part)
    t0 = time.time()
    vol.reload()
    dev = DEV
    root = _root(run_id)
    out = {}
    n = cfg['n']
    perm = torch.tensor(np.random.default_rng(cfg['seed'] + 2).permutation(n), device=dev)

    def load(name, rule):
        return torch.from_numpy(np.load(root / 'walks' / name / f'{rule}.npy')).to(dev)

    for r in cfg['rules']:
        PA = load(a, r)
        PB = PA if a == b else load(b, r)
        SA, SB = PA.sqrt(), PB.sqrt()
        out[f'b_{r}'] = _rowdot(SA, SB).cpu().numpy()
        if len(SA) == len(SB):                                # control: B's points relabelled by one permutation
            out[f'bperm_{r}'] = torch.stack([(SA[l] * SB[l][perm][:, perm]).sum(1) for l in range(len(SA))]
                                            ).cpu().numpy()
        if r == cfg['rules'][0]:
            PAp, PBp = PA.double(), PB.double()
        del PA, PB, SA, SB
    # neighbour overlaps from the stored lists (sorted by similarity, so the first k are the k nearest)
    ka = torch.from_numpy(np.load(root / 'walks' / a / 'knn100.npy').astype(np.int64)).to(dev)
    kb = torch.from_numpy(np.load(root / 'walks' / b / 'knn100.npy').astype(np.int64)).to(dev)
    for k in (15, 100):
        def masks(kn):
            M = torch.zeros((len(kn), n, n), dtype=torch.float32, device=dev)
            M.scatter_(2, kn[:, :, :k], 1.0)
            return M
        out[f'ov{k}'] = (_rowdot(masks(ka), masks(kb)) / k).cpu().numpy()
    del ka, kb
    torch.cuda.empty_cache() if DEV == 'cuda' else None
    for raw in (False, True):
        GA = _centred_rows(root / 'acts' / a, dev, raw)
        GB = GA if a == b else _centred_rows(root / 'acts' / b, dev, raw)
        out['pnka_raw' if raw else 'pnka_c'] = _rowdot(GA, GB).cpu().numpy()
        del GA, GB
        torch.cuda.empty_cache() if DEV == 'cuda' else None
    if a != b:
        Aa, Ab = np.load(root / 'acts' / a / 'acts.npy'), np.load(root / 'acts' / b / 'acts.npy')
        if Aa.shape == Ab.shape:      # same-basis reference: cosine of the two centred residual vectors of a token
            Xa, Xb = (torch.from_numpy(v).to(dev, torch.float64) for v in (Aa, Ab))
            Xa, Xb = Xa - Xa.mean(1, keepdim=True), Xb - Xb.mean(1, keepdim=True)
            out['actcos'] = torch.nn.functional.cosine_similarity(Xa, Xb, dim=2).float().cpu().numpy()
            del Xa, Xb
        del Aa, Ab
        out['proc'] = _procrustes(root / 'acts' / a, root / 'acts' / b, dev, cfg['seed'] + 3)
    # behaviour: output divergences, then cross-network walk averages under the primary rule
    la = torch.from_numpy(np.load(root / 'acts' / a / 'logp.npy')).to(dev, torch.float32).double()
    lb = torch.from_numpy(np.load(root / 'acts' / b / 'logp.npy')).to(dev, torch.float32).double()
    la, lb = torch.log_softmax(la, -1), torch.log_softmax(lb, -1)      # renormalise after the float16 round trip
    pa, pb = la.exp(), lb.exp()
    lm = torch.log((pa + pb) / 2)
    J = 0.5 * (pa * (la - lm)).sum(1) + 0.5 * (pb * (lb - lm)).sum(1)
    out.update(js=J.cpu().numpy(), kl_ab=(pa * (la - lb)).sum(1).cpu().numpy(),
               kl_ba=(pb * (lb - la)).sum(1).cpu().numpy(), bc_out=(0.5 * (la + lb)).exp().sum(1).cpu().numpy(),
               top_agree=(la.argmax(1) == lb.argmax(1)).cpu().numpy())
    del la, lb, pa, pb, lm
    ta, tb = _npz(root / 'acts' / a / 'token.npz'), _npz(root / 'acts' / b / 'token.npz')
    lossA = torch.tensor(ta['loss'], dtype=torch.float64, device=dev)
    lossB = torch.tensor(tb['loss'], dtype=torch.float64, device=dev)
    out.update(smA_lossB=(PAp @ lossB).float().cpu().numpy(), smB_lossA=(PBp @ lossA).float().cpu().numpy(),
               smA_js=(PAp @ J).float().cpu().numpy(), smB_js=(PBp @ J).float().cpu().numpy())
    part.parent.mkdir(parents=True, exist_ok=True)
    np.savez(part, seconds=time.time() - t0, **out)
    vol.commit()
    return str(part)


# ------------------------------------------------------------------ coordinator


@app.function(image=IMAGE, timeout=12 * 60 * 60, volumes={OUT: vol})
def coordinator(run_id: str, cfg: dict) -> dict:
    root = _root(run_id)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'cfg.json').write_text(json.dumps(cfg))
    vol.commit()
    log = {'run_id': run_id, 'stages': {}}

    def stage(name, fn, units):
        t0 = time.time()
        res = list(fn.map([run_id] * len(units), units, [cfg] * len(units), return_exceptions=True))
        failed = [dict(unit=u, error=repr(r)) for u, r in zip(units, res) if isinstance(r, Exception)]
        log['stages'][name] = dict(n=len(units), failed=failed, seconds=time.time() - t0)
        vol.reload()
        (root / 'MANIFEST.json').write_text(json.dumps(log, indent=1))
        vol.commit()
        return not failed

    build_probe.remote(run_id, cfg)
    models = cfg['models']
    ok = (not cfg.get('finetunes')) or stage('finetune', finetune, cfg['finetunes'])
    ok = ok and stage('extract', extract, models) and stage('walks', walks, models)
    if ok and cfg.get('pairs'):
        stage('pair', pair, cfg['pairs'])
    return log


# ------------------------------------------------------------------ laptop side


def _runs():
    d = Path(__file__).resolve().parent.parent / 'runs'
    d.mkdir(exist_ok=True)
    return d


def cmd_launch(cfg_path, run_id=None):
    cfg = json.loads(Path(cfg_path).read_text())
    run_id = run_id or f"{Path(cfg_path).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    call = modal.Function.from_name(APP_NAME, 'coordinator').spawn(run_id, cfg)
    rec = dict(run_id=run_id, call_id=call.object_id, cfg=cfg_path, gpu=GPU, launched=time.ctime())
    (_runs() / f'{run_id}.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def cmd_status(run_id):
    rec = json.loads((_runs() / f'{run_id}.json').read_text())
    call = modal.FunctionCall.from_id(rec['call_id'])
    try:
        log = call.get(timeout=0)
        print('finished', json.dumps({k: dict(n=v['n'], failed=v['failed'], seconds=round(v['seconds']))
                                      for k, v in log['stages'].items()}, indent=1))
    except TimeoutError:
        for sub in ('acts', 'walks', 'pairs'):
            try:
                print(sub, len(vol.listdir(f'/lm/{run_id}/{sub}')))
            except Exception:
                print(sub, 0)
    except Exception as error:
        print(f'coordinator FAILED: {error!r}')


def cmd_fetch(run_id, out):
    dest = Path(out) / run_id
    n = 0
    for e in vol.listdir(f'/lm/{run_id}', recursive=True):
        if e.type != modal.volume.FileEntryType.FILE:
            continue
        rel = Path(e.path).relative_to(f'lm/{run_id}')
        big = rel.name in ('acts.npy', 'logp.npy') or (rel.parts[0] == 'walks' and rel.name.startswith('ea'))
        target = dest / rel
        if big or (target.exists() and target.stat().st_size == e.size):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b''.join(vol.read_file(e.path)))
        n += 1
    print(f'fetched {n} files to {dest}')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'deploy':
        import subprocess
        subprocess.run([sys.executable, '-m', 'modal', 'deploy', __file__], check=True)
    elif a[0] == 'launch':
        cmd_launch(*a[1:])
    elif a[0] == 'status':
        cmd_status(a[1])
    elif a[0] == 'fetch':
        cmd_fetch(a[1], a[2] if len(a) > 2 else 'data/pointwise')
    else:
        sys.exit(__doc__)
