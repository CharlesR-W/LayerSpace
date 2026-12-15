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


def _src(cfg, net):
    """(directory, gram file) of one network: cfg 'probes' and 'gram_files' may override per network."""
    probe = cfg.get('probes', {}).get(net, cfg['probe'])
    root = Path(cfg['src_root']) if cfg.get('src_root') else Path(IN) / 'embed'      # Stage 3 Grams live on the results volume
    return root / net / probe, cfg.get('gram_files', {}).get(net, 'gram.npy')


def _sizes(root, nets):
    """Number of sites per network and the offset of each network's first layer (from the walks stage)."""
    stats = [json.loads((root / 'walks' / net / 'stats.json').read_text()) for net in nets]
    sizes = [st.get('n_sites', len(st['layers'])) for st in stats]
    offs = [0]
    for k in sizes:
        offs.append(offs[-1] + k)
    return sizes, offs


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
    vol.reload()
    store = cfg.get('store_walks', True)          # False: per-layer statistics only; the space stage rebuilds each walk
    d, gfile = _src(cfg, net)
    assert (d / 'DONE').exists(), f'{d} has no DONE'
    gram = np.load(d / gfile, mmap_mode='r')
    meta = np.load(d / 'meta.npz')
    S, n = gram.shape[0], gram.shape[1]
    assert gram.shape == (S, n, n), gram.shape
    norms_all = meta[cfg.get('norm_keys', {}).get(net, 'norms')] if cfg.get('half') else None
    idx = _idx(cfg, n)
    labels = meta['labels'] if idx is None else meta['labels'][idx]
    classes = np.unique(labels)
    use_classes = len(classes) <= 100 and cfg.get('class_ref', True)
    Y = torch.nn.functional.one_hot(torch.from_numpy(np.searchsorted(classes, labels)), len(classes)).double().cuda()
    rules = _rules(cfg)
    out = Path(OUT) / run_id / 'walks' / net
    out.mkdir(parents=True, exist_ok=True)
    m = n if idx is None else len(idx)
    Ps = {r: np.zeros((S, m, m), np.float32) for r in rules} if store else {}
    want_g = 'procrustes' in cfg.get('fid', []) or 'procrustes_r' in cfg.get('baselines', [])
    sqrtG = np.zeros((S, m, m), np.float32) if want_g else None
    knn = np.zeros((S, m, 15), np.int16)
    stats = dict(net=net, probe=d.name, gram_file=gfile, n=m, n_sites=S, labels=labels.tolist(), layers=[], timing={},
                 sites=[str(x) for x in meta['sites']] if 'sites' in meta else None,
                 ids=meta['ids'].tolist() if 'ids' in meta else None,
                 probe_sha256=str(meta['probe_sha256']) if 'probe_sha256' in meta else None,
                 fragile={k: meta[k].tolist() for k in ('ties15', 'gap15_p5', 'cnorm_median') if k in meta})
    stored_knn = np.load(d / 'knn.npy') if idx is None and gfile == 'gram.npy' and (d / 'knn.npy').exists() else None
    tw = tg = 0.0
    for l in range(S):
        C = torch.from_numpy(np.ascontiguousarray(gram[l])).cuda().double()
        lay = dict(site=l, diag_err=float((C.diagonal() - 1).abs().max()), sym_err=float((C - C.T).abs().max()))
        if idx is not None:
            C = space.half_gram(C, torch.from_numpy(norms_all[l]).cuda(), torch.from_numpy(idx).cuda())
        nn = space.knn_sets(C)
        knn[l] = nn.cpu().numpy()
        if stored_knn is not None:                                    # check 5: directed neighbour sets
            a = np.sort(knn[l], 1)
            b = np.sort(stored_knn[l][:, :15].astype(np.int16), 1)
            lay['knn_rows_differing'] = int((a != b).any(1).sum())
        t1 = time.time()
        for r, powers in rules.items():
            P, info = space.walk(C, r)
            assert info['finite'] and info['min'] >= 0 and info['row_err'] < 1e-8, (net, l, r, info)
            assert float((P - P.T).abs().max()) < 1e-12 and float(P.diagonal().abs().max()) == 0
            if store:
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
    for r in Ps:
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
    return dict(net=net, n_sites=S, **stats['timing'])


def _layer_grams(cfg, net, device, with_norms=False):
    """The cosine Grams of one network's sites as this run sees them (re-centred on the half for a half run).
    with_norms (full probe only): yields (C, centred norms), so that D C D is the Gram of the centred activations."""
    import numpy as np
    import torch
    from layerspace import space
    d, gfile = _src(cfg, net)
    gram = np.load(d / gfile, mmap_mode='r')
    idx = _idx(cfg, gram.shape[1])
    assert not (with_norms and idx is not None), 'raw-activation CKA is defined on the full probe only'
    norms = np.load(d / 'meta.npz')[cfg.get('norm_keys', {}).get(net, 'norms')] if idx is not None or with_norms else None
    for l in range(gram.shape[0]):
        C = torch.from_numpy(np.ascontiguousarray(gram[l])).to(device).double()
        if idx is not None:
            C = space.half_gram(C, torch.from_numpy(norms[l]).to(device), torch.from_numpy(idx).to(device))
        yield (C, torch.from_numpy(norms[l]).to(device).double()) if with_norms else C


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=65536, timeout=3 * 3600, volumes=VOLS, max_containers=16)
def space_unit(run_id: str, name: str, cfg: dict) -> dict:
    """One layer-by-layer matrix.  name: a variant, or 'cka', 'cka_raw', 'knnov', 'bures_r', 'procrustes_r'.

    'cka' is linear CKA of the centred, row-normalised activations (the cosine Gram, doubly centred); 'cka_raw' is
    conventional linear CKA of the centred activations (their Gram D C D, D the centred norms)."""
    import numpy as np
    import torch
    from layerspace import space
    assert torch.cuda.is_available()
    t0 = time.time()
    vol.reload()
    nets = cfg['nets']
    root = Path(OUT) / run_id
    sizes, offs = _sizes(root, nets)
    L = offs[-1]
    n = json.loads((root / 'walks' / nets[0] / 'stats.json').read_text())['n']
    res = {}
    if name in ('bures_r', 'procrustes_r'):
        r = int(cfg.get('rank', 256))
        F = torch.zeros((L, n, r), dtype=torch.float32)
        norm, share = np.zeros(L), np.zeros(L)
        for a, net in enumerate(nets):
            X = np.load(root / 'walks' / net / ('P_%s.npy' % cfg.get('bures_rule', 'ea100') if name == 'bures_r' else 'sqrtG.npy'))
            for l in range(sizes[a]):
                f, nm, sh = space.truncated_factor(torch.from_numpy(X[l]).cuda().double(), r)
                F[offs[a] + l], norm[offs[a] + l], share[offs[a] + l] = f.float().cpu(), nm, sh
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
        elif name == 'cka_raw':
            def rows(net):
                for C, d in _layer_grams(cfg, net, 'cuda', with_norms=True):
                    G = d[:, None] * C * d[None, :]                  # Gram of the centred activations: already doubly centred
                    yield (G / G.norm()).flatten().float()
        elif name == 'knnov':
            def rows(net):
                K = np.load(root / 'walks' / net / 'knn.npy').astype(np.int64)
                for l in range(len(K)):
                    ind = torch.zeros((n, n), dtype=torch.float32, device='cuda')
                    ind[torch.arange(n, device='cuda')[:, None], torch.from_numpy(K[l]).cuda()] = 1
                    yield (ind / (15 * n) ** 0.5).flatten()
        else:
            rule, power = cfg['variants'][name]

            def rows(net):
                f = root / 'walks' / net / f'P_{rule}.npy'
                Pn = np.load(f) if f.exists() else None             # cfg store_walks false: rebuild from the Grams
                src = range(len(Pn)) if Pn is not None else _layer_grams(cfg, net, 'cuda')
                for x in src:
                    Q = torch.from_numpy(Pn[x]).cuda().double() if Pn is not None else space.walk(x, rule)[0]
                    have = 1
                    while have < int(power):
                        Q, have = Q @ Q, have * 2
                    yield space.layer_vector(Q)
        bank = torch.zeros((L, n * n), dtype=torch.float32, device='cuda' if L * n * n * 4 < 17e9 else 'cpu')
        s_off, s_diag = np.zeros(L), np.zeros(L)             # of each unit vector, as an (n, n) matrix: its exact
        for a, net in enumerate(nets):                       # mean inner product under a permutation of the probe
            for l, z in enumerate(rows(net)):                # follows from these (space.perm_reference times n)
                bank[offs[a] + l] = z.to(bank.device)
                s_diag[offs[a] + l] = float(z.view(n, n).diagonal().double().sum())
                s_off[offs[a] + l] = float(z.double().sum()) - s_diag[offs[a] + l]
        res = dict(value=space.gram_affinity(bank, 'cuda').numpy(), s_off=s_off, s_diag=s_diag)
        del bank
    out = root / 'space'
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f'{name}.npz', nets=np.array(nets), sizes=np.array(sizes), **res)
    vol.commit()
    return dict(name=name, seconds=time.time() - t0, L=L)


def _fid(run_id, kind, lo, hi, cfg):
    """Exact root fidelities of layers lo..hi-1 against every later layer.  kind: 'bures' (X = P) or 'procrustes'
    (X = sqrt(G)); fidelity = ||X_i X_j||_* / (||X_i||_F ||X_j||_F).  Runs on the GPU if there is one."""
    import numpy as np
    import torch
    from layerspace import space
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    vol.reload()
    nets = cfg['nets']
    root = Path(OUT) / run_id
    out = root / 'fid' / kind
    part = out / f'rows_{lo:04d}_{hi:04d}.npz'
    if part.exists():
        return dict(kind=kind, lo=lo, hi=hi, seconds=0.0, cached=True)
    fname = 'P_%s.npy' % cfg.get('bures_rule', 'ea100') if kind == 'bures' else 'sqrtG.npy'
    sizes, offs = _sizes(root, nets)
    L = offs[-1]
    first_net = max(a for a in range(len(nets)) if offs[a] <= lo)
    X = torch.cat([torch.from_numpy(np.load(root / 'walks' / nets[a] / fname)).to(dev)
                   for a in range(first_net, len(nets))])          # float32 on the device, layers offs[first_net] ..

    def layer(i):
        return X[i - offs[first_net]].double()

    val = np.full((hi - lo, L), np.nan)
    timing = {}
    cache = {}
    for i in range(lo, hi):
        Xi = layer(i)
        ni = Xi.norm()
        for j in range(i + 1, L):
            Xj = layer(j)
            if j not in cache:
                cache[j] = Xj.norm()
            nj = cache[j]
            M = Xi @ Xj
            if cfg.get('time_probe') and not timing:
                for meth, fn in (('svd_gpu', lambda: torch.linalg.svdvals(M).sum()),
                                 ('eigh_gpu', lambda: torch.linalg.eigvalsh(M.T @ M).clamp_min(0).sqrt().sum()),
                                 ('svd_gpu_f32', lambda: torch.linalg.svdvals(M.float()).sum()),
                                 ('svd_cpu', lambda: torch.linalg.svdvals(M.cpu()).sum())):
                    t1 = time.time()
                    v = float(fn())
                    timing[meth] = dict(seconds=time.time() - t1, value=v)
            # nuclear norm from the eigenvalues of M^T M in float64: 20x faster than svdvals on the GPU and equal
            # to it to 1e-8 relative on the pilot (cfg fid_method 'svd_gpu' keeps the slow path)
            if cfg.get('fid_method', 'eigh_gpu') == 'eigh_gpu':
                nuc = space.nuclear_eigh(M)
            else:
                nuc = torch.linalg.svdvals(M).sum()
            val[i - lo, j] = float(nuc / (ni * nj))
    out.mkdir(parents=True, exist_ok=True)
    np.savez(part, lo=lo, hi=hi, value=val)
    vol.commit()
    n_pairs = int(np.isfinite(val).sum())
    return dict(kind=kind, lo=lo, hi=hi, seconds=time.time() - t0, pairs=n_pairs, timing=timing, device=dev)


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=49152, timeout=6 * 3600, volumes=VOLS, max_containers=24,
              retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=1.0))
def fid_unit(run_id: str, kind: str, lo: int, hi: int, cfg: dict) -> dict:
    return _fid(run_id, kind, lo, hi, cfg)


@app.function(image=IMAGE, cpu=8, memory=32768, timeout=6 * 3600, volumes=VOLS, max_containers=64,
              retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=1.0))
def fid_unit_cpu(run_id: str, kind: str, lo: int, hi: int, cfg: dict) -> dict:
    return _fid(run_id, kind, lo, hi, cfg)


@app.function(image=IMAGE, timeout=24 * 3600, volumes=VOLS)
def coordinator(run_id: str, cfg: dict) -> dict:
    t0 = time.time()
    nets = cfg['nets']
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
        L = sum(u['n_sites'] for u in man['stages']['walks']['units'])
        names = list(cfg['variants']) + list(cfg.get('baselines', []))
        stage('space', space_unit, [(run_id, nm, cfg) for nm in names])
        if cfg.get('fid') and cfg.get('fid_exact', True):
            step = int(cfg.get('rows_per_unit', 12))
            stage('fid', fid_unit_cpu if cfg.get('fid_device') == 'cpu' else fid_unit, [(run_id, kind, lo, min(lo + step, L), cfg)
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
