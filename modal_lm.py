"""LayerSpace Stage 3 on Modal: language models over sites and token positions (SPEC_LM.md).

    uv run --with modal python modal_lm.py deploy                  # also deploy modal_run.py (walks, space) first
    uv run --with modal python modal_lm.py launch cfg/lm.json      # spawns the coordinator, saves runs/<lmrun>.json
    uv run --with modal python modal_lm.py status <lmrun>
    uv run --with modal python modal_lm.py fetch <lmrun> data/     # every roster's small files

A roster is one ordered probe.  A point is (model, site l, position t); points are stored site-major, index
l * T + (t - 1), as the "sites" of the Stage 1 pipeline, so `modal_run.py`'s walks and space stages run unchanged
on the Grams written here (cfg `src_root`).  Units:
  lm_setup   once: model and data download, the six rosters (documents, candidate tokens, ranks)
  lm_grams   roster x model: forward passes and the cosine Gram of every point
  (walks, space_unit of app crw-layerspace, one coordinator per roster)
  lm_local   token-probe roster: the position-specific probe check (SPEC_LM quantity 7)

cfg.json: {"T": 64, "N": 1024, "seed": 0, "rosters": ["tok-prose-a", ...], "models": {"pythia-1b": "EleutherAI/...",
           ...}, "variants": {"primary": ["ea50", 1], ...}, "baselines": ["cka"], "local": {"m": 128, "rule": "ea13"}}
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import modal

APP_NAME = 'crw-layerspace-lm'
MAIN_APP = 'crw-layerspace'
GPU = 'A10G'
IMAGE = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.5.1', 'numpy', 'scipy', 'transformers==4.46.3', 'pandas', 'pyarrow', 'huggingface_hub')
         .env({'HF_HOME': '/hf', 'TOKENIZERS_PARALLELISM': 'false'})
         .add_local_python_source('layerspace'))
app = modal.App(APP_NAME)
vol = modal.Volume.from_name('crw-layerspace-results', create_if_missing=True)
hf = modal.Volume.from_name('crw-layerspace-hf', create_if_missing=True)
OUT, HF = '/out', '/hf'
VOLS = {OUT: vol, HF: hf}
SECRETS = [modal.Secret.from_dict({'HF_TOKEN': os.environ['HF_TOKEN']})] if os.environ.get('HF_TOKEN') else []
SOURCES = {  # document type -> (dataset repo, parquet path prefix, text field)
    'prose': ('wikimedia/wikipedia', '20231101.en/train-', 'text'),
    'code': ('Nan-Do/code-search-net-python', 'data/train-', 'code'),
}


def _root(lmrun):
    return Path(OUT) / 'lm' / lmrun


def _kind(roster):
    """'tok-prose-a' -> ('tok', 'prose', 0); 'doc-code' -> ('doc', 'code', None)."""
    p = roster.split('-')
    return p[0], p[1], ('ab'.index(p[2]) if len(p) > 2 else None)


def _load(repo):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32).cuda().eval()
    return model


def _hidden(model, ids, pos=None, batch=128):
    """ids (B, S) LongTensor -> list over sites of (B, d) float32 on the GPU at position `pos`, or of (B, S, d) on
    the CPU when pos is None.  Runs the backbone only: the vocabulary logits of a full batch do not fit beside it."""
    import torch
    body, outs = model.base_model, None
    with torch.no_grad():
        for at in range(0, len(ids), batch):
            hs = body(input_ids=ids[at:at + batch].cuda(), output_hidden_states=True).hidden_states
            hs = [h.float().cpu() if pos is None else h[:, pos].float() for h in hs]
            outs = [[h] for h in hs] if outs is None else [o + [h] for o, h in zip(outs, hs)]
    return [torch.cat(o) for o in outs]


def _gram(X):
    """X (N, d) activations -> (cosine Gram of the centred rows, float32; centred norms; rows with a duplicate)."""
    X = X.double()
    X = X - X.mean(0, keepdim=True)
    nrm = X.norm(dim=1)
    Xn = X / nrm.clamp_min(1e-12)[:, None]
    C = (Xn @ Xn.T).clamp(-1, 1)
    C.fill_diagonal_(1.0)
    off = C - 2 * __import__('torch').eye(len(C), dtype=C.dtype, device=C.device)
    dup = (off > 1 - 1e-6).sum(1)                       # other rows that coincide with this one
    return C.float().cpu().numpy(), nrm.float().cpu().numpy(), dup.cpu().numpy()


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=32768, timeout=3600, volumes=VOLS, secrets=SECRETS)
def lm_setup(lmrun: str, cfg: dict) -> dict:
    """Downloads, then the rosters: documents (seeded sample of one parquet shard per type), and for each
    token-probe document the N candidate tokens with their ranks under both models at every position."""
    import numpy as np
    import pandas as pd
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer
    t0 = time.time()
    T, N, seed = int(cfg['T']), int(cfg['N']), int(cfg.get('seed', 0))
    out = _root(lmrun) / 'rosters'
    out.mkdir(parents=True, exist_ok=True)
    names = list(cfg['models'])
    toks = {k: AutoTokenizer.from_pretrained(r) for k, r in cfg['models'].items()}
    ref = toks[names[0]]
    start = {k: int(t.eos_token_id) for k, t in toks.items()}      # NOT shared: <|endoftext|> is id 0 in Pythia, 50279 in OLMo
    V = min(len(t) for t in toks.values())
    strs = [t.convert_ids_to_tokens(list(range(V))) for t in toks.values()]
    special = set().union(*[set(t.all_special_ids) for t in toks.values()])
    valid = np.array([all(s[i] == strs[0][i] for s in strs) and i not in special for i in range(V)])

    docs = {}                                             # type -> (n_docs, T) token ids, every tokenizer agreeing
    for typ in sorted({_kind(r)[1] for r in cfg['rosters']}):
        repo, prefix, field = SOURCES[typ]
        files = sorted(f for f in HfApi().list_repo_files(repo, repo_type='dataset') if f.startswith(prefix) and f.endswith('.parquet'))
        df = pd.read_parquet(hf_hub_download(repo, files[0], repo_type='dataset'), columns=[field])
        order = np.random.default_rng(seed).permutation(len(df))
        rows, texts, src = [], [], []
        for i in order:
            text = df[field].iloc[int(i)]
            ids = ref(text[:4000], add_special_tokens=False)['input_ids'][:T]
            if len(ids) < T or not valid[ids].all():
                continue
            if any(t(text[:4000], add_special_tokens=False)['input_ids'][:T] != ids for t in toks.values()):
                continue
            rows.append(ids), texts.append(ref.decode(ids)), src.append(int(i))
            if len(rows) == N:
                break
        assert len(rows) == N, (typ, len(rows))
        docs[typ] = dict(ids=np.array(rows), text=texts, row=src, file=files[0], repo=repo)

    models = {k: _load(r) for k, r in cfg['models'].items()}
    hf.commit()
    summary = {}
    for roster in cfg['rosters']:
        kind, typ, which = _kind(roster)
        D = docs[typ]
        rec = dict(roster=roster, kind=kind, type=typ, T=T, N=N, models=cfg['models'], start=start, source=D['repo'], file=D['file'])
        if kind == 'doc':
            rec.update(rows=D['row'], first_tokens=[ref.convert_ids_to_tokens(r[:8].tolist()) for r in D['ids'][:20]])
            np.savez(out / f'{roster}.npz', ids=D['ids'])
        else:
            doc = D['ids'][which]
            rank = np.zeros((len(names), T, V), np.int32)        # rank[m, t-1, c]: rank of c for position t given x_<t
            prob = np.zeros((len(names), T, V))
            for a, k in enumerate(names):
                seq = torch.tensor([[start[k]] + doc.tolist()])
                with torch.no_grad():
                    lg = models[k](input_ids=seq.cuda()).logits[0, :T, :V].double()   # logits at t-1 predict position t
                lg[:, ~torch.from_numpy(valid).cuda()] = -1e9
                order = lg.argsort(1, descending=True)
                r_ = torch.empty_like(order)
                r_.scatter_(1, order, torch.arange(V, device='cuda').expand(T, V))
                rank[a] = r_.cpu().numpy()
                prob[a] = lg.softmax(1).cpu().numpy()
            best, pmax = rank.min((0, 1)), prob.max((0, 1))
            own = list(dict.fromkeys(doc.tolist()))            # the document's own tokens first, in order of appearance
            rest = [c for c in np.lexsort((np.arange(V), -pmax, best)) if valid[c] and c not in set(own)]
            probe = np.array(own + rest[:N - len(own)])
            assert len(probe) == N == len(set(probe.tolist()))
            np.savez(out / f'{roster}.npz', doc=doc, probe=probe, rank=rank[:, :, probe])
            # how much of each model's local prediction the pooled probe covers, per position
            rec['coverage'] = {k: dict(mass=np.round(prob[a][:, probe].sum(1), 4).tolist(),
                                       top10=[int((rank[a, t, probe] < 10).sum()) for t in range(T)],
                                       top50=[int((rank[a, t, probe] < 50).sum()) for t in range(T)]) for a, k in enumerate(names)}
            rec.update(row=D['row'][which], text=D['text'][which], tokens=ref.convert_ids_to_tokens(doc.tolist()),
                       pieces=[ref.decode([c]) for c in doc.tolist()], n_own=len(own), worst_rank=int(best[probe].max()),
                       probe_pieces=[ref.decode([int(c)]) for c in probe],
                       doc_rank={k: [int(rank[a, t, doc[t]]) for t in range(T)] for a, k in enumerate(names)})
            assert all(int(rank[a, t].argmin()) == int(prob[a, t].argmax()) for a in range(len(names)) for t in range(T))
        (out / f'{roster}.json').write_text(json.dumps(rec))
        summary[roster] = {k: rec[k] for k in ('n_own', 'worst_rank', 'text') if k in rec}
    vol.commit()
    out = dict(seconds=time.time() - t0, valid_tokens=int(valid.sum()), rosters=summary)
    (_root(lmrun) / 'setup.json').write_text(json.dumps(out))
    vol.commit()
    return out


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=49152, timeout=3600, volumes=VOLS, secrets=SECRETS, max_containers=12)
def lm_grams(lmrun: str, roster: str, net: str, cfg: dict) -> dict:
    """The cosine Gram of every point of one model on one roster -> embed/<net>/<roster>/{gram.npy, meta.npz, DONE}."""
    import numpy as np
    import torch
    assert torch.cuda.is_available()
    t0 = time.time()
    gc.collect()                                                         # drop file handles a failed input left open
    vol.reload()
    d = _root(lmrun) / 'embed' / net / roster
    if (d / 'DONE').exists() and (d / 'unit.json').exists():                      # resumed run
        return json.loads((d / 'unit.json').read_text())
    T, N = int(cfg['T']), int(cfg['N'])
    kind = _kind(roster)[0]
    with np.load(_root(lmrun) / 'rosters' / f'{roster}.npz') as f:               # eager: an open file blocks the next reload
        z = {k: f[k] for k in f.files}
    start = json.loads((_root(lmrun) / 'rosters' / f'{roster}.json').read_text())['start'][net]
    model = _load(cfg['models'][net])
    S = model.config.num_hidden_layers + 1
    gram = np.zeros((S * T, N, N), np.float32)
    norms = np.zeros((S * T, N), np.float32)
    dup = np.zeros((S * T, N), np.int32)
    means = [None] * (S * T)
    checks = {}

    def put(l, t, X):
        i = l * T + t - 1
        gram[i], norms[i], dup[i] = _gram(X)
        means[i] = X.double().mean(0)

    tf = time.time()
    if kind == 'doc':
        seqs = torch.cat([torch.full((N, 1), start), torch.from_numpy(z['ids'])], 1)
        hs = _hidden(model, seqs)                                                 # S x (N, T + 1, d), on the CPU
        tf = time.time() - tf
        for l in range(S):
            for t in range(1, T + 1):
                put(l, t, hs[l][:, t].cuda())
    else:
        doc, probe = torch.from_numpy(z['doc']), torch.from_numpy(z['probe'])
        seq = torch.cat([torch.tensor([start]), doc])
        true = [h.cuda() for h in _hidden(model, seq[None])]                      # the document itself: S x (1, T + 1, d)
        emb = model.get_input_embeddings().weight[probe.cuda()].float()
        own_err = site0_err = 0.0
        for t in range(1, T + 1):
            ids = torch.cat([seq[:t].expand(N, t), probe[:, None]], 1)             # true prefix, then each candidate
            hs = _hidden(model, ids, pos=t)
            i = int((probe == doc[t - 1]).nonzero()[0])                           # the candidate that is the true token
            own_err = max(own_err, max(float((h[i] - tr[0, t]).norm() / tr[0, t].norm()) for h, tr in zip(hs, true)))
            site0_err = max(site0_err, float((hs[0] - emb).norm() / emb.norm()))
            for l, X in enumerate(hs):
                put(l, t, X)
        tf = time.time() - tf
        checks = dict(own_token_rel_err=own_err, site0_embedding_rel_err=site0_err)
        assert own_err < 1e-3, checks                                             # the batch reproduces the plain forward pass
    # companion to the centred geometry: how far the probe mean moves, in units of the within-probe RMS spread
    mu = torch.stack(means).reshape(S, T, -1)
    rms = torch.from_numpy(norms).double().square().mean(1).sqrt().reshape(S, T).cuda()
    mean_tok = ((mu[:, 1:] - mu[:, :-1]).norm(dim=2) / ((rms[:, 1:] + rms[:, :-1]) / 2)).cpu().numpy()
    mean_lay = ((mu[1:] - mu[:-1]).norm(dim=2) / ((rms[1:] + rms[:-1]) / 2)).cpu().numpy()
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / 'gram.npy', gram)
    np.savez(d / 'meta.npz', labels=np.zeros(N, np.int64), norms=norms, dup=dup, mean_tok=mean_tok, mean_lay=mean_lay,
             rms=rms.cpu().numpy(), sites=np.array([f'l{l}:t{t}' for l in range(S) for t in range(1, T + 1)]))
    out = dict(roster=roster, net=net, n_points=S * T, seconds=time.time() - t0, forward_s=tf, checks=checks,
               dup_rows_share=float((dup > 0).mean()), zero_norm_rows=int((norms < 1e-9).sum()))
    (d / 'unit.json').write_text(json.dumps(out))
    (d / 'DONE').write_text('ok')
    vol.commit()
    return out


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=32768, timeout=3600, volumes=VOLS, max_containers=6)
def lm_local(lmrun: str, roster: str, run_id: str, cfg: dict) -> dict:
    """Position-specific probe: at each t the m candidates best ranked there, Grams re-centred on that subset, walks
    by cfg local.rule; the (points at t) x (points at t) affinity and CKA at every t, beside the same block
    of the fixed-probe matrices' inputs (the fixed-probe matrices themselves come from the space stage)."""
    import numpy as np
    import torch
    from layerspace import space
    t0 = time.time()
    gc.collect()                                                         # drop file handles a failed input left open
    vol.reload()
    T = int(cfg['T'])
    m, rule = int(cfg['local']['m']), cfg['local']['rule']
    with np.load(_root(lmrun) / 'rosters' / f'{roster}.npz') as f:               # eager: an open file blocks the next reload
        z = {k: f[k] for k in f.files}
    nets = list(cfg['models'])
    grams = [np.load(_root(lmrun) / 'embed' / k / roster / 'gram.npy', mmap_mode='r') for k in nets]
    norms = [np.load(_root(lmrun) / 'embed' / k / roster / 'meta.npz')['norms'] for k in nets]
    S = grams[0].shape[0] // T
    P = len(nets) * S
    R = 1 + int(cfg['local'].get('random', 2))            # subset 0: best ranked at t within the pool; the rest: random
    N = z['rank'].shape[2]
    rng = np.random.default_rng(int(cfg.get('seed', 0)))
    aff, cka, subsets = np.zeros((T, R, P, P)), np.zeros((T, R, P, P)), np.zeros((T, R, m), np.int32)
    for t in range(T):
        Cs = [(torch.from_numpy(np.ascontiguousarray(grams[a][l * T + t])).cuda(), torch.from_numpy(norms[a][l * T + t]).cuda())
              for a in range(len(nets)) for l in range(S)]
        for k in range(R):
            idx = np.sort(np.argsort(z['rank'][:, t].min(0), kind='stable')[:m] if k == 0 else rng.permutation(N)[:m])
            subsets[t, k] = idx
            it = torch.from_numpy(idx).cuda()
            Z, G = [], []
            for C0, nr in Cs:
                C = space.half_gram(C0, nr, it)
                Pw, info = space.walk(C, rule)
                assert info['finite'] and info['row_err'] < 1e-8, (roster, t, k, info)
                Z.append(space.layer_vector(Pw).double())
                g = space.centre(C)
                G.append((g / g.norm()).flatten())
            Z, G = torch.stack(Z), torch.stack(G)
            aff[t, k], cka[t, k] = (Z @ Z.T).cpu().numpy(), (G @ G.T).cpu().numpy()
    out = Path(OUT) / run_id / 'local'
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'local.npz', affinity=aff, cka=cka, subsets=subsets, nets=np.array(nets), S=S, m=m, rule=rule)
    vol.commit()
    return dict(roster=roster, seconds=time.time() - t0)


def _run_id(roster, lmrun):
    return f'lm-{roster}-{lmrun}'


def _main_cfg(roster, lmrun, cfg):
    return dict(probe=roster, nets=list(cfg['models']), src_root=str(_root(lmrun) / 'embed'), class_ref=False, store_walks=False,
                variants=cfg['variants'], baselines=cfg.get('baselines', ['cka']), fid=[], fid_exact=False, half=None)


@app.function(image=IMAGE, timeout=12 * 3600, volumes=VOLS)
def lm_coordinator(lmrun: str, cfg: dict) -> dict:
    t0 = time.time()
    man = dict(lmrun=lmrun, cfg=cfg, stages={}, failed=[], runs={r: _run_id(r, lmrun) for r in cfg['rosters']})

    def save():
        man['wall_s'] = time.time() - t0
        p = _root(lmrun) / 'MANIFEST.json'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(man, indent=1))
        vol.commit()

    t1 = time.time()
    try:
        gc.collect()
        vol.reload()
        prev = _root(lmrun) / 'setup.json'
        man['stages']['setup'] = dict(result=json.loads(prev.read_text()) if prev.exists() else lm_setup.remote(lmrun, cfg), wall_s=time.time() - t1)
    except Exception as e:                                               # nothing downstream can run
        man['failed'].append(dict(stage='setup', error=repr(e)))
        save()
        return dict(lmrun=lmrun, failed=1)
    t1 = time.time()
    args = [(lmrun, r, k, cfg) for r in cfg['rosters'] for k in cfg['models']]
    res = list(lm_grams.starmap(args, return_exceptions=True))
    man['stages']['grams'] = dict(wall_s=time.time() - t1, units=[x for x in res if not isinstance(x, Exception)])
    bad = {a[1] for a, x in zip(args, res) if isinstance(x, Exception)}
    man['failed'] += [dict(stage='grams', args=list(a[1:3]), error=repr(x)) for a, x in zip(args, res) if isinstance(x, Exception)]
    save()
    ok = [r for r in cfg['rosters'] if r not in bad]
    t1 = time.time()
    coord = modal.Function.from_name(MAIN_APP, 'coordinator')
    import numpy as np
    gc.collect()                                                         # drop file handles a failed input left open
    vol.reload()
    small = {}                                                           # each roster's small files travel with its run
    for r in ok:
        small[r] = dict(roster=(_root(lmrun) / 'rosters' / f'{r}.json').read_text(), points={})
        for k in cfg['models']:
            with np.load(_root(lmrun) / 'embed' / k / r / 'meta.npz') as meta:
                small[r]['points'][k] = {x: meta[x] for x in ('dup', 'sites', 'mean_tok', 'mean_lay', 'rms')}
    done = {r: Path(OUT) / _run_id(r, lmrun) / 'MANIFEST.json' for r in ok}
    done = {r: json.loads(p.read_text()) for r, p in done.items() if p.exists()}          # resumed run
    calls = {r: coord.spawn(_run_id(r, lmrun), _main_cfg(r, lmrun, cfg)) for r in ok if r not in done}
    for r in ok:
        d = Path(OUT) / _run_id(r, lmrun)
        d.mkdir(parents=True, exist_ok=True)
        (d / 'roster.json').write_text(small[r]['roster'])
        for k, v in small[r]['points'].items():
            np.savez(d / f'points_{k}.npz', **v)
    vol.commit()
    loc = [r for r in ok if _kind(r)[0] == 'tok'] if cfg.get('local') else []
    lres = list(lm_local.starmap([(lmrun, r, _run_id(r, lmrun), cfg) for r in loc], return_exceptions=True))
    man['failed'] += [dict(stage='local', args=[r], error=repr(x)) for r, x in zip(loc, lres) if isinstance(x, Exception)]
    man['stages']['local'] = dict(units=[x for x in lres if not isinstance(x, Exception)])
    space = {r: dict(resumed=True, failed=len(m.get('failed', [])) if isinstance(m.get('failed'), list) else m.get('failed', 0)) for r, m in done.items()}
    for r, c in calls.items():
        try:
            space[r] = c.get()
            if space[r].get('failed'):
                man['failed'].append(dict(stage='space', args=[r], error=f"{space[r]['failed']} failed units; see its MANIFEST"))
        except Exception as e:
            man['failed'].append(dict(stage='space', args=[r], error=repr(e)))
    man['stages']['space'] = dict(wall_s=time.time() - t1, runs=space)
    save()
    return dict(lmrun=lmrun, failed=len(man['failed']), wall_s=man['wall_s'])


# ------------------------------------------------------------------ local CLI

def _runs():
    d = Path(__file__).parent / 'runs'
    d.mkdir(exist_ok=True)
    return d


def cmd_launch(cfg_path, lmrun=None):
    """A second argument resumes that run: finished setup, Gram units and space runs are kept."""
    cfg = json.loads(Path(cfg_path).read_text())
    lmrun = lmrun or cfg.get('run_id') or f"{Path(cfg_path).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    call = modal.Function.from_name(APP_NAME, 'lm_coordinator').spawn(lmrun, cfg)
    rec = dict(run_id=lmrun, call_id=call.object_id, cfg=cfg_path, launched=time.ctime(), gpu=GPU,
               runs={r: _run_id(r, lmrun) for r in cfg['rosters']})
    (_runs() / f'{lmrun}.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def cmd_status(lmrun):
    rec = json.loads((_runs() / f'{lmrun}.json').read_text())
    try:
        print('finished:', modal.FunctionCall.from_id(rec['call_id']).get(timeout=0))
    except TimeoutError:
        def count(path, pred):
            try:
                return sum(pred(e.path) for e in vol.listdir(path, recursive=True))
            except Exception:
                return 0
        print('running:', count(f'/lm/{lmrun}/rosters', lambda p: p.endswith('.json')), 'rosters,',
              count(f'/lm/{lmrun}/embed', lambda p: p.endswith('DONE')), 'gram units,',
              {r: count(f'/{i}', lambda p: '/space/' in p) for r, i in rec['runs'].items()}, 'space units')
    except Exception as e:
        print('coordinator FAILED:', repr(e))


def cmd_fetch(lmrun, out='data'):
    rec = json.loads((_runs() / f'{lmrun}.json').read_text())
    n = 0
    for path in [f'lm/{lmrun}/MANIFEST.json'] + list(rec['runs'].values()):
        entries = vol.listdir('/' + path, recursive=True) if not path.endswith('.json') else [None]
        for e in entries:
            p = path if e is None else e.path
            if e is not None and (e.type != modal.volume.FileEntryType.FILE or p.endswith('.npy')):
                continue
            target = Path(out) / p
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b''.join(vol.read_file(p)))
            n += 1
    print(f'fetched {n} files under {out}')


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
