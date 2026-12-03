"""LayerSpace on Modal.  Reads DepthEmbedding's stored Grams (read-only); writes volume `crw-layerspace-results`.

    uv run --with modal python modal_run.py deploy
    uv run --with modal python modal_run.py launch cfg/<name>.json     # spawns the coordinator, saves runs/<id>.json
    uv run --with modal python modal_run.py status <id>
    uv run --with modal python modal_run.py fetch <id> data/           # small files only (no walks)

A run is one roster on one probe (or one half of a probe).  Three stages, each a map over independent units:
  walks   one unit per network: the walks of its sites under every rule, sqrt(G), neighbour sets, per-layer stats
  space   one unit per variant or baseline: the layer-by-layer matrix (affinity, CKA, overlap, truncated fidelity)
  fid     one unit per block of rows: exact fidelities (Bures on P^2, Procrustes on G) against all later layers

cfg.json: {"probe": "c10", "nets": [...], "variants": {"primary": ["ea100", 1], ...}, "baselines": ["cka", "knnov"],
           "fid": ["bures", "procrustes"], "fid_exact": true, "rank": 256, "rows_per_unit": 12,
           "half": null | {"seed": 0, "side": 0}, "bures_rule": "ea100", "time_probe": false}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

APP_NAME = 'crw-layerspace'
GPU = 'A10G'
IMAGE = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.5.1', 'numpy', 'scipy')
         .add_local_python_source('layerspace'))
app = modal.App(APP_NAME)
vol = modal.Volume.from_name('crw-layerspace-results', create_if_missing=True)
src = modal.Volume.from_name('crw-depth-xp-results').read_only()
OUT, IN = '/out', '/in'
VOLS = {OUT: vol, IN: src}
S = 12


def _idx(cfg, n):
    import numpy as np
    if not cfg.get('half'):
        return None
    perm = np.random.default_rng(int(cfg['half']['seed'])).permutation(n)
    return np.sort(perm[:n // 2] if int(cfg['half']['side']) == 0 else perm[n // 2:])


def _rules(cfg):
    rules = {r: set() for r, _ in cfg['variants'].values()}
    for r, p in cfg['variants'].values():
        rules[r].add(int(p))
    if cfg.get('fid'):
        rules.setdefault(cfg.get('bures_rule', 'ea100'), set())
    return rules


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=24576, timeout=3600, volumes=VOLS, max_containers=24)
def walks(run_id: str, net: str, cfg: dict) -> dict:
    import numpy as np
    import torch
    from layerspace import space
    assert torch.cuda.is_available()
    t0 = time.time()
    d = Path(IN) / 'embed' / net / cfg['probe']
    gram = np.load(d / 'gram.npy', mmap_mode='r')
    meta = np.load(d / 'meta.npz')
    n = gram.shape[1]
    assert gram.shape == (S, n, n), gram.shape
    idx = _idx(cfg, n)
    labels = meta['labels'] if idx is None else meta['labels'][idx]
    classes = np.unique(labels)
    use_classes = len(classes) <= 100 and cfg.get('class_ref', True)
    Y = torch.nn.functional.one_hot(torch.from_numpy(np.searchsorted(classes, labels)), len(classes)).double().cuda()
    rules = _rules(cfg)
    out = Path(OUT) / run_id / 'walks' / net
    out.mkdir(parents=True, exist_ok=True)
    m = n if idx is None else len(idx)
    Ps = {r: np.zeros((S, m, m), np.float32) for r in rules}
    sqrtG = np.zeros((S, m, m), np.float32) if 'procrustes' in cfg.get('fid', []) or 'procrustes_r' in cfg.get('baselines', []) else None
    knn = np.zeros((S, m, 15), np.int16)
    stats = dict(net=net, probe=cfg['probe'], n=m, labels=labels.tolist(), layers=[], timing={})
    stored_knn = np.load(d / 'knn.npy') if idx is None else None
    tw = tg = 0.0
    for l in range(S):
        C = torch.from_numpy(np.ascontiguousarray(gram[l])).cuda().double()
        lay = dict(site=l, diag_err=float((C.diagonal() - 1).abs().max()), sym_err=float((C - C.T).abs().max()))
        if idx is not None:
            C = space.half_gram(C, torch.from_numpy(meta['norms'][l]).cuda(), torch.from_numpy(idx).cuda())
        nn = space.knn_sets(C)
        knn[l] = nn.cpu().numpy()
        if stored_knn is not None:                                    # check 5: directed neighbour sets
            a = np.sort(knn[l], 1)
            b = np.sort(stored_knn[l].astype(np.int16), 1)
            lay['knn_rows_differing'] = int((a != b).any(1).sum())
        t1 = time.time()
        for r, powers in rules.items():
            P, info = space.walk(C, r)
            assert info['finite'] and info['min'] >= 0 and info['row_err'] < 1e-8, (net, l, r, info)
            assert float((P - P.T).abs().max()) < 1e-12 and float(P.diagonal().abs().max()) == 0
            Ps[r][l] = P.float().cpu().numpy()
            info['frob'] = float(P.norm())
            Q, have = P, 1
            for p in sorted(powers):
                while have < p:
                    Q, have = Q @ Q, have * 2
                assert have == p, 'powers must be powers of two'
                so, sd = space.ref_stats(Q)
                info[f'p{p}'] = dict(s_off=so, s_diag=sd, row_err=float((Q.sum(1) - 1).abs().max()),
                                     diag_mass=float(Q.diagonal().sum() / len(Q)))
                if use_classes:
                    B, dd = space.block_stats(Q, Y)
                    info[f'p{p}']['block'] = B.cpu().numpy().tolist()
                    info[f'p{p}']['block_diag'] = dd.cpu().numpy().tolist()
            lay[r] = info
        tw += time.time() - t1
        t1 = time.time()
        if sqrtG is not None:
            r_, tr, neg = space.psd_sqrt(space.centre(C))
            sqrtG[l] = r_.float().cpu().numpy()
            lay['G'] = dict(trace=tr, negative_mass=neg)
        tg += time.time() - t1
        stats['layers'].append(lay)
    for r in rules:
        np.save(out / f'P_{r}.npy', Ps[r])
    if sqrtG is not None:
        np.save(out / 'sqrtG.npy', sqrtG)
    np.save(out / 'knn.npy', knn)
    if idx is not None:                                               # halves: the re-centred Grams for CKA
        np.save(out / 'idx.npy', idx)
    stats['class_counts'] = np.bincount(np.searchsorted(classes, labels)).tolist() if use_classes else None
    stats['timing'] = dict(walks_s=tw, sqrtG_s=tg, total_s=time.time() - t0, n_walks=S * len(rules))
    (out / 'stats.json').write_text(json.dumps(stats))
    vol.commit()
    return dict(net=net, **stats['timing'])


def _layer_grams(cfg, net, device):
    """The cosine Grams of one network's sites as this run sees them (re-centred on the half for a half run)."""
    import numpy as np
    import torch
    from layerspace import space
    d = Path(IN) / 'embed' / net / cfg['probe']
    gram = np.load(d / 'gram.npy', mmap_mode='r')
    idx = _idx(cfg, gram.shape[1])
    norms = np.load(d / 'meta.npz')['norms'] if idx is not None else None
    for l in range(S):
        C = torch.from_numpy(np.ascontiguousarray(gram[l])).to(device).double()
        if idx is not None:
            C = space.half_gram(C, torch.from_numpy(norms[l]).to(device), torch.from_numpy(idx).to(device))
        yield C


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=49152, timeout=2 * 3600, volumes=VOLS, max_containers=16)
def space_unit(run_id: str, name: str, cfg: dict) -> dict:
    """One layer-by-layer matrix.  name: a variant, or 'cka', 'knnov', 'bures_r', 'procrustes_r'."""
    import numpy as np
    import torch
    from layerspace import space
    assert torch.cuda.is_available()
    t0 = time.time()
    vol.reload()
    nets = cfg['nets']
    root = Path(OUT) / run_id
    L = len(nets) * S
    n = json.loads((root / 'walks' / nets[0] / 'stats.json').read_text())['n']
    res = {}
    if name in ('bures_r', 'procrustes_r'):
        r = int(cfg.get('rank', 256))
        F = torch.zeros((L, n, r), dtype=torch.float32)
        norm, share = np.zeros(L), np.zeros(L)
        for a, net in enumerate(nets):
            X = np.load(root / 'walks' / net / ('P_%s.npy' % cfg.get('bures_rule', 'ea100') if name == 'bures_r' else 'sqrtG.npy'))
            for l in range(S):
                f, nm, sh = space.truncated_factor(torch.from_numpy(X[l]).cuda().double(), r)
                F[a * S + l], norm[a * S + l], share[a * S + l] = f.float().cpu(), nm, sh
        Fg = F.cuda()
        fid = np.eye(L)
        for i in range(L):
            M = torch.einsum('nr,jns->jrs', Fg[i].double(), Fg[i + 1:].double()) if i + 1 < L else None
            if M is not None:
                sv = torch.linalg.svdvals(M).sum(1).cpu().numpy()
                fid[i, i + 1:] = fid[i + 1:, i] = sv / (norm[i] * norm[i + 1:])
        res = dict(value=fid, share=share)
    else:
        if name == 'cka':
            def rows(net):
                for C in _layer_grams(cfg, net, 'cuda'):
                    G = space.centre(C)
                    yield (G / G.norm()).flatten().float()
        elif name == 'knnov':
            def rows(net):
                K = np.load(root / 'walks' / net / 'knn.npy').astype(np.int64)
                for l in range(S):
                    ind = torch.zeros((n, n), dtype=torch.float32, device='cuda')
                    ind[torch.arange(n, device='cuda')[:, None], torch.from_numpy(K[l]).cuda()] = 1
                    yield (ind / (15 * n) ** 0.5).flatten()
        else:
            rule, power = cfg['variants'][name]

            def rows(net):
                Pn = np.load(root / 'walks' / net / f'P_{rule}.npy')
                for l in range(S):
                    Q = torch.from_numpy(Pn[l]).cuda().double()
                    have = 1
                    while have < int(power):
                        Q, have = Q @ Q, have * 2
                    yield space.layer_vector(Q)
        bank = torch.zeros((L, n * n), dtype=torch.float32, device='cuda' if L * n * n * 4 < 17e9 else 'cpu')
        for a, net in enumerate(nets):
            for l, z in enumerate(rows(net)):
                bank[a * S + l] = z.to(bank.device)
        res = dict(value=space.gram_affinity(bank, 'cuda').numpy())
        del bank
    out = root / 'space'
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f'{name}.npz', nets=np.array(nets), **res)
    vol.commit()
    return dict(name=name, seconds=time.time() - t0, L=L)


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=49152, timeout=6 * 3600, volumes=VOLS, max_containers=24,
              retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=1.0))
def fid_unit(run_id: str, kind: str, lo: int, hi: int, cfg: dict) -> dict:
    """Exact root fidelities of layers lo..hi-1 against every later layer.  kind: 'bures' (X = P) or 'procrustes'
    (X = sqrt(G)); fidelity = ||X_i X_j||_* / (||X_i||_F ||X_j||_F)."""
    import numpy as np
    import torch
    assert torch.cuda.is_available()
    t0 = time.time()
    vol.reload()
    nets = cfg['nets']
    root = Path(OUT) / run_id
    out = root / 'fid' / kind
    part = out / f'rows_{lo:04d}_{hi:04d}.npz'
    if part.exists():
        return dict(kind=kind, lo=lo, hi=hi, seconds=0.0, cached=True)
    fname = 'P_%s.npy' % cfg.get('bures_rule', 'ea100') if kind == 'bures' else 'sqrtG.npy'
    L = len(nets) * S
    first_net = lo // S
    X = {a: np.load(root / 'walks' / nets[a] / fname, mmap_mode='r') for a in range(first_net, len(nets))}

    def layer(i):
        return torch.from_numpy(np.ascontiguousarray(X[i // S][i % S])).cuda().double()

    val = np.full((hi - lo, L), np.nan)
    timing = {}
    cache = {}
    for i in range(lo, hi):
        Xi = layer(i)
        ni = Xi.norm()
        for j in range(i + 1, L):
            if j not in cache:
                if len(cache) > 40:
                    cache.pop(next(iter(cache)))
                Xj = layer(j)
                cache[j] = (Xj, Xj.norm())
            Xj, nj = cache[j]
            M = Xi @ Xj
            if cfg.get('time_probe') and not timing:
                for meth, fn in (('svd_gpu', lambda: torch.linalg.svdvals(M).sum()),
                                 ('eigh_gpu', lambda: torch.linalg.eigvalsh(M.T @ M).clamp_min(0).sqrt().sum()),
                                 ('svd_gpu_f32', lambda: torch.linalg.svdvals(M.float()).sum()),
                                 ('svd_cpu', lambda: torch.linalg.svdvals(M.cpu()).sum())):
                    t1 = time.time()
                    v = float(fn())
                    torch.cuda.synchronize()
                    timing[meth] = dict(seconds=time.time() - t1, value=v)
            meth = cfg.get('fid_method', 'svd_gpu')
            if meth == 'eigh_gpu':
                nuc = torch.linalg.eigvalsh(M.T @ M).clamp_min(0).sqrt().sum()
            else:
                nuc = torch.linalg.svdvals(M).sum()
            val[i - lo, j] = float(nuc / (ni * nj))
    out.mkdir(parents=True, exist_ok=True)
    np.savez(part, lo=lo, hi=hi, value=val)
    vol.commit()
    n_pairs = int(np.isfinite(val).sum())
    return dict(kind=kind, lo=lo, hi=hi, seconds=time.time() - t0, pairs=n_pairs, timing=timing)


@app.function(image=IMAGE, timeout=24 * 3600, volumes=VOLS)
def coordinator(run_id: str, cfg: dict) -> dict:
    t0 = time.time()
    nets = cfg['nets']
    L = len(nets) * S
    man = dict(run_id=run_id, cfg=cfg, stages={}, failed=[])

    def stage(name, fn, args):
        t1 = time.time()
        res = list(fn.starmap(args, return_exceptions=True))
        ok = [r for r in res if not isinstance(r, Exception)]
        bad = [dict(stage=name, args=list(a[1:-1]), error=repr(r)) for a, r in zip(args, res) if isinstance(r, Exception)]
        man['stages'][name] = dict(wall_s=time.time() - t1, units=ok, unit_seconds=sum(r.get('seconds', r.get('total_s', 0)) for r in ok))
        man['failed'] += bad
        return not bad

    ok = stage('walks', walks, [(run_id, net, cfg) for net in nets])
    if ok:
        names = list(cfg['variants']) + list(cfg.get('baselines', []))
        stage('space', space_unit, [(run_id, nm, cfg) for nm in names])
        if cfg.get('fid') and cfg.get('fid_exact', True):
            step = int(cfg.get('rows_per_unit', 12))
            stage('fid', fid_unit, [(run_id, kind, lo, min(lo + step, L), cfg)
                                    for kind in cfg['fid'] for lo in range(0, L - 1, step)])
    man['wall_s'] = time.time() - t0
    p = Path(OUT) / run_id / 'MANIFEST.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(man, indent=1))
    vol.commit()
    return dict(run_id=run_id, failed=len(man['failed']), wall_s=man['wall_s'])


# ------------------------------------------------------------------ local CLI

def _runs():
    d = Path(__file__).parent / 'runs'
    d.mkdir(exist_ok=True)
    return d


def cmd_launch(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    run_id = cfg.get('run_id') or f"{Path(cfg_path).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    call = modal.Function.from_name(APP_NAME, 'coordinator').spawn(run_id, cfg)
    rec = dict(run_id=run_id, call_id=call.object_id, cfg=cfg_path, launched=time.ctime(), gpu=GPU)
    (_runs() / f'{run_id}.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def cmd_status(run_id):
    rec = json.loads((_runs() / f'{run_id}.json').read_text())
    try:
        print('finished:', modal.FunctionCall.from_id(rec['call_id']).get(timeout=0))
    except TimeoutError:
        try:
            parts = [e.path for e in vol.listdir(f'/{run_id}', recursive=True)]
        except Exception:
            parts = []
        print('running:', sum(p.endswith('stats.json') for p in parts), 'walk units,',
              sum('/space/' in p for p in parts), 'space units,', sum('/fid/' in p for p in parts), 'fid units written')
    except Exception as e:
        print('coordinator FAILED:', repr(e))


def cmd_fetch(run_id, out='data'):
    dest = Path(out) / run_id
    n = 0
    for e in vol.listdir(f'/{run_id}', recursive=True):
        if e.type != modal.volume.FileEntryType.FILE or (e.path.endswith('.npy')):
            continue
        target = dest / Path(e.path).relative_to(run_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b''.join(vol.read_file(e.path)))
        n += 1
    print(f'fetched {n} files to {dest}')


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a or a[0] == 'deploy':
        import subprocess
        subprocess.run([sys.executable, '-m', 'modal', 'deploy', __file__], check=True)
    elif a[0] == 'launch':
        cmd_launch(a[1])
    elif a[0] == 'status':
        cmd_status(a[1])
    elif a[0] == 'fetch':
        cmd_fetch(*a[1:])
    else:
        sys.exit(__doc__)
