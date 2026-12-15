"""Pointwise LayerSpace, image track (SPEC_POINTWISE.md V1, V2) on Modal.  App `crw-layerspace-ptv`.

Reads `crw-depth-xp-results` (DepthEmbedding's Grams, probes, weights) and `cm-cifar-coherent` (the ModelZoo
ResNet-20 checkpoints behind c10-s0/s1 and init-s0/s1), both read-only; writes volume `crw-layerspace-pt` under
/vision/<run_id>/.

    uv run --with modal python pointwise/modal_vision.py deploy
    uv run --with modal python pointwise/modal_vision.py launch [run_id]     # spawns the coordinator
    uv run --with modal python pointwise/modal_vision.py status <run_id>
    uv run --with modal python pointwise/modal_vision.py fetch <run_id> data/pointwise/vision   # small files only

Units (one container each):
  logits s1          every Stage 1 classifier on the c10 probe (one unit)
  logits s2 <net>    one supervised ImageNet-1k network on the inval probe
  pair <s> <A> <B>   b_i for every pair of sites and every measure; per-image arrays for the selected site pairs
  net <s> <A>        adjacent-site steps, and the leave-one-out walk regression of the network's own loss
Logits are recomputed from the stored weights and probe images (none are stored); each is checked against the
stored Gram of its logits site.
"""
from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vision import S1_CIFAR10_OUT, S1_LOGITS, S1_NETS, S1_TWINS, S2_NETS  # noqa: E402

DE = Path.home() / 'Programming/DepthEmbedding/xp'
APP_NAME = 'crw-layerspace-ptv'
GPU = 'A10G'
R, OUT = '/results', '/pt'

image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.15.0', 'torchvision==0.29.2', 'timm==1.0.31', 'huggingface_hub', 'safetensors',
                      'numpy', 'scipy')
         .env({'PYTHONPATH': '/root/src:/root/cc', 'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'TORCH_HOME': '/root/torch'})
         .add_local_dir(str(Path.home() / 'Programming/ModelZoo/src'), remote_path='/root/src')
         .add_local_file(str(DE / 'pretrained.py'), remote_path='/root/cc/pretrained.py')
         .add_local_file(str(DE / 'common.py'), remote_path='/root/cc/common.py')
         .add_local_python_source('layerspace')
         .add_local_file(str(HERE / 'vision.py'), remote_path='/root/cc/vision.py'))
app = modal.App(APP_NAME)
vol = modal.Volume.from_name('crw-layerspace-pt', create_if_missing=True)
VOLS = {OUT: vol, R: modal.Volume.from_name('crw-depth-xp-results').read_only(),
        '/out': modal.Volume.from_name('cm-cifar-coherent').read_only()}

# ------------------------------------------------------------------ rosters (fixed before any result was seen)

PROBE = {'s1': 'c10', 's2': 'inval'}


def units():
    u = [('logits', 's1', '', '')] + [('logits', 's2', n, '') for n in S2_NETS]
    u2 = [('pair', 's1', f'{r}-s0', f'{r}-s1') for r in S1_TWINS] + \
         [('pair', 's2', a, b) for a, b in combinations(S2_NETS, 2)] + \
         [('net', 's1', n, '') for n in S1_NETS] + [('net', 's2', n, '') for n in S2_NETS]
    return u, u2


# ------------------------------------------------------------------ helpers (run in the container)

def _grams(stage, net):
    import numpy as np
    d = Path(R) / 'embed' / net / PROBE[stage]
    assert (d / 'DONE').exists(), d
    meta = np.load(d / 'meta.npz')
    sites = [str(s) for s in meta['sites']] if 'sites' in meta else None
    return np.load(d / 'gram.npy', mmap_mode='r'), meta, sites


def _cos_gram(X):
    """Centre on the probe mean, normalise rows, cosine Gram (float64): DepthEmbedding's Gram definition."""
    X = X.double()
    X = X - X.mean(0)
    X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (X @ X.T).clamp(-1, 1)


def _logits_s1(out):
    import numpy as np
    import torch
    import common
    pz = np.load(Path(R) / 'probes.npz')
    x8, y = pz['c10_x'], pz['c10_y']
    res = {}
    for net in S1_LOGITS:
        model, mean, std = common.load_net(net)
        with torch.inference_mode():
            z = torch.cat([model(common.normalize(torch.from_numpy(x8[a:a + 500]).cuda().float() / 255, mean, std))
                           for a in range(0, len(x8), 500)]).double()
        gram, meta, _ = _grams('s1', net)
        chk = dict(classes=int(z.shape[1]), labels_equal=bool((meta['labels'] == y).all()),
                   gram_logits_maxdiff=float((_cos_gram(z).cpu() - torch.from_numpy(np.asarray(gram[11]))).abs().max()))
        if z.shape[1] == 10:
            chk['acc'] = float((z.argmax(1).cpu().numpy() == y).mean())
        np.savez(out / f'{net}.npz', logits=z.cpu().numpy().astype(np.float32), labels=y, check=json.dumps(chk))
        res[net] = chk
    return res


def _logits_s2(net, out):
    import numpy as np
    import torch
    import pretrained
    man = json.loads((Path(R) / 'pre_manifest.json').read_text())['networks'][net]
    model, linfo = pretrained.load(net, pin=man['weights'])
    x8, y, ids, pmeta = pretrained.load_probe('inval')
    with torch.inference_mode():
        z = torch.cat([model(pretrained.normalize(torch.from_numpy(x8[a:a + 100]).cuda().float() / 255,
                                                  linfo['mean'], linfo['std'])) for a in range(0, len(x8), 100)]).double()
    d = Path(R) / 'embed' / net / 'inval'
    meta = np.load(d / 'meta.npz')
    hs = [str(s) for s in meta['head_sites']]
    gh = np.load(d / 'gram_head.npy', mmap_mode='r')[hs.index('logits')]
    chk = dict(classes=int(z.shape[1]), labels_equal=bool((meta['labels'] == y).all()), head_sites=hs,
               gram_logits_maxdiff=float((_cos_gram(z).cpu() - torch.from_numpy(np.asarray(gh))).abs().max()),
               acc=float((z.argmax(1).cpu().numpy() == y).mean()), weights=linfo['weights'])
    np.savez(out / f'{net}.npz', logits=z.cpu().numpy().astype(np.float32), labels=y, ids=ids, check=json.dumps(chk))
    return {net: chk}


def _behaviour(run, stage, net):
    import numpy as np
    f = Path(OUT) / 'vision' / run / 'logits' / stage / f'{net}.npz'
    if not f.exists():
        return None
    z = np.load(f)
    return z['logits'], z['labels']


def _banks(gram, measure, dev):
    import numpy as np
    import torch
    import vision
    U, infos = [], []
    for l in range(gram.shape[0]):
        u, info = vision.bank(torch.from_numpy(np.ascontiguousarray(gram[l])).to(dev), measure)
        U.append(u)
        infos.append({k: info[k] for k in ('perplexity', 'row_err', 'rows_off_target') if k in info})
    return torch.stack(U), infos


def _pair(run, stage, A, B, out):
    import numpy as np
    import torch
    import vision
    dev = 'cuda'
    gA, mA, sA = _grams(stage, A)
    gB, mB, sB = _grams(stage, B)
    assert (mA['labels'] == mB['labels']).all()
    N = gA.shape[1]
    bA, bB = _behaviour(run, stage, A), _behaviour(run, stage, B)
    J = None
    if bA and bB:
        J = vision.js(vision.behaviour(bA[0])['p'], vision.behaviour(bB[0])['p'])
    perm = np.random.default_rng(0).permutation(N)
    pt = torch.from_numpy(perm).to(dev)
    res = dict(A=A, B=B, sites_A=sA, sites_B=sB, perm_seed=0, timing={})
    aff, rho, sel_b, sel_bperm = {}, {}, {}, {}
    sel = None
    full = out / 'full'
    full.mkdir(exist_ok=True)
    for meas in vision.MEASURES:
        t0 = time.time()
        UA, iA = _banks(gA, meas, dev)
        UB, iB = _banks(gB, meas, dev)
        b = vision.pair_b(UA, UB).cpu().numpy()                    # (LA, LB, N)
        aff[meas] = b.astype(np.float64).mean(-1)
        if sel is None:                                             # site pairs kept per image, from the primary
            LA, LB = aff[meas].shape
            if stage == 's1':
                sel = [(l, l) for l in range(LA)]
            else:
                eA, eB = sA.index(str(mA['endpoint'])), sB.index(str(mB['endpoint']))
                near_ab = aff[meas].argmax(1)                       # largest affinity = smallest angle
                near_ba = aff[meas].argmax(0)
                sel = sorted({(eA, eB)} | {(l, int(near_ab[l])) for l in range(LA)} |
                             {(int(near_ba[m]), m) for m in range(LB)})
                res.update(endpoint=[eA, eB], near_ab=near_ab.tolist(), near_ba=near_ba.tolist())
            res['sel'] = sel
        li, mi = [l for l, _ in sel], [m for _, m in sel]
        sel_b[meas] = b[li, mi]
        bp = []
        for l, m in sel:
            UBp = UB[m][pt][:, pt]
            bp.append((UA[l] * UBp).double().sum(1).float().cpu().numpy())
        sel_bperm[meas] = np.stack(bp)
        if J is not None:
            rho[meas] = -vision.spearman(b.reshape(-1, N), J).reshape(b.shape[:2])   # Spearman(phi, J), phi = arccos b
        np.save(full / f'b_{meas}.npy', b.astype(np.float16))
        res['timing'][meas] = time.time() - t0
        if meas.startswith('ea'):
            res[f'walk_{meas}'] = dict(A=iA, B=iB)
        del UA, UB
        torch.cuda.empty_cache()
    np.savez(out / 'pair.npz', sel=np.array(sel), perm=perm,
             **{f'aff_{k}': v for k, v in aff.items()}, **{f'rho_{k}': v for k, v in rho.items()},
             **{f'b_{k}': v for k, v in sel_b.items()}, **{f'bperm_{k}': v for k, v in sel_bperm.items()})
    (out / 'pair.json').write_text(json.dumps(res))
    return dict(unit=f'pair {stage} {A} {B}', timing=res['timing'])


def _net(run, stage, A, out):
    import numpy as np
    import torch
    import vision
    dev = 'cuda'
    g, meta, sites = _grams(stage, A)
    L, N = g.shape[0], g.shape[1]
    y = np.asarray(meta['labels'])
    beh = _behaviour(run, stage, A)
    loss = None
    if beh is not None:
        K = beh[0].shape[1]
        if (stage == 's2' and K == 1000) or (stage == 's1' and A.split('-')[0] in S1_CIFAR10_OUT):
            loss = vision.behaviour(beh[0], beh[1])['loss']
    perm = np.random.default_rng(1).permutation(N)
    Y = torch.from_numpy(y[:, None] == y[None, :]).to(dev).double()
    arrs, res = {}, dict(net=A, sites=sites, has_loss=loss is not None, timing={})
    for meas in vision.MEASURES:
        t0 = time.time()
        U, info = _banks(g, meas, dev)
        arrs[f'step_{meas}'] = (U[:-1] * U[1:]).double().sum(-1).float().cpu().numpy()      # (L-1, N)
        if meas.startswith('ea'):
            res[f'walk_{meas}'] = info
            P = U.double() ** 2                                      # the walks back from their square roots
            arrs[f'sameclass_{meas}'] = (P * Y).sum(-1).float().cpu().numpy()                 # (L, N)
            if loss is not None:
                lt = torch.from_numpy(loss).to(dev)
                arrs[f'Ploss_{meas}'] = (P @ lt).cpu().numpy()
                arrs[f'Plossperm_{meas}'] = (P @ lt[torch.from_numpy(perm).to(dev)]).cpu().numpy()
            del P
        res['timing'][meas] = time.time() - t0
        del U
        torch.cuda.empty_cache()
    np.savez(out / 'net.npz', perm=perm, **arrs, **({'loss': loss} if loss is not None else {}))
    (out / 'net.json').write_text(json.dumps(res))
    return dict(unit=f'net {stage} {A}', timing=res['timing'])


@app.function(image=image, gpu=GPU, cpu=4, memory=16384, timeout=1800, volumes=VOLS, max_containers=24,
              retries=modal.Retries(max_retries=1, initial_delay=5.0))
def unit(run: str, kind: str, stage: str, a: str, b: str) -> dict:
    import torch
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    base = Path(OUT) / 'vision' / run
    vol.reload()
    if kind == 'logits':
        out = base / 'logits' / stage
        out.mkdir(parents=True, exist_ok=True)
        r = _logits_s1(out) if stage == 's1' else _logits_s2(a, out)
    else:
        out = base / kind / stage / (f'{a}__{b}' if kind == 'pair' else a)
        out.mkdir(parents=True, exist_ok=True)
        r = _pair(run, stage, a, b, out) if kind == 'pair' else _net(run, stage, a, out)
    vol.commit()
    return dict(kind=kind, stage=stage, a=a, b=b, result=r, seconds=time.time() - t0,
                gpu=torch.cuda.get_device_name())


@app.function(image=image, cpu=1, memory=2048, timeout=4 * 3600, volumes={OUT: vol})
def coordinator(run: str, only: list | None = None) -> dict:
    t0 = time.time()
    man = dict(run=run, stages={}, failed=[])
    u1, u2 = units()
    if only:
        u1 = [u for u in u1 if ' '.join(u).strip() in only or u[0] in only]
        u2 = [u for u in u2 if ' '.join(u).strip() in only or u[0] in only]
    for name, us in (('logits', u1), ('measure', u2)):
        t1 = time.time()
        res = list(unit.starmap([(run, *u) for u in us], return_exceptions=True))
        man['stages'][name] = dict(wall_s=time.time() - t1, units=[r for r in res if not isinstance(r, Exception)])
        man['failed'] += [dict(unit=list(u), error=repr(r)) for u, r in zip(us, res) if isinstance(r, Exception)]
    man['wall_s'] = time.time() - t0
    man['unit_seconds'] = sum(r['seconds'] for s in man['stages'].values() for r in s['units'])
    vol.reload()
    p = Path(OUT) / 'vision' / run / 'MANIFEST.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(man, indent=1))
    vol.commit()
    return dict(run=run, failed=len(man['failed']), wall_s=man['wall_s'], unit_seconds=man['unit_seconds'])


# ------------------------------------------------------------------ local CLI

RUNS = HERE.parent / 'runs'


def cmd_launch(run=None, *only):
    run = run or f"ptv-{time.strftime('%Y%m%d-%H%M%S')}"
    call = modal.Function.from_name(APP_NAME, 'coordinator').spawn(run, list(only) or None)
    rec = dict(run=run, call_id=call.object_id, only=list(only), launched=time.ctime(), gpu=GPU)
    RUNS.mkdir(exist_ok=True)
    (RUNS / f'{run}.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def cmd_status(run):
    rec = json.loads((RUNS / f'{run}.json').read_text())
    try:
        print('finished:', modal.FunctionCall.from_id(rec['call_id']).get(timeout=0))
    except TimeoutError:
        try:
            parts = [e.path for e in vol.listdir(f'/vision/{run}', recursive=True)]
        except Exception:
            parts = []
        print('running:', sum(p.endswith('.npz') and '/logits/' in p for p in parts), 'logits,',
              sum(p.endswith('pair.json') for p in parts), 'pairs,', sum(p.endswith('net.json') for p in parts), 'nets')
    except Exception as e:
        print('coordinator FAILED:', repr(e))


def cmd_fetch(run, out='data/pointwise/vision'):
    dest = Path(out) / run
    n = 0
    for e in vol.listdir(f'/vision/{run}', recursive=True):
        if e.type != modal.volume.FileEntryType.FILE or '/full/' in e.path:
            continue
        target = dest / Path(e.path).relative_to(f'vision/{run}')
        if target.exists() and target.stat().st_size == e.size:
            continue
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
        cmd_launch(*a[1:])
    elif a[0] == 'status':
        cmd_status(a[1])
    elif a[0] == 'fetch':
        cmd_fetch(*a[1:])
    else:
        sys.exit(__doc__)
