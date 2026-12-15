"""LayerSpace Stage 3 on Modal: language models over sites and token positions (SPEC_LM.md, SPEC_LM2.md).

    uv run --with modal python modal_lm.py deploy                  # also deploy modal_run.py (walks, space) first
    uv run --with modal python modal_lm.py launch cfg/lm6.json     # spawns the coordinator, saves runs/<lmrun>.json
    uv run --with modal python modal_lm.py status <lmrun>
    uv run --with modal python modal_lm.py analyse <lmrun>         # analyse_lm.py on Modal -> lm/<lmrun>/view/
    uv run --with modal python modal_lm.py fetch <lmrun> data/     # the view files and manifests (add --all: every small file)

A sheet is one model read one way (Mamba gives two: its residual stream, and the stream joined with the recurrent
state).  A roster is one ordered probe shared by every sheet.  A point is (sheet, site l, position t); a sheet's
points are stored site-major, index l * T + (t - 1), as the "sites" of the Stage 1 pipeline, so `modal_run.py`'s walks
and space stages run unchanged on the Grams written here (cfg `src_root`).  Units:
  lm_setup   once: downloads, the shared candidate tokens, documents, the rosters (candidate pool, ranks)
  lm_grams   roster x model: forward passes and the cosine Gram of every point (Mamba writes two sheets)
  (walks, space_unit of app crw-layerspace, one coordinator per roster)
  lm_null    roster: permutation null on a subsample of points, and the split-half rebuild (SPEC_LM2)
  lm_local   token-probe roster: the position-specific probe check (SPEC_LM quantity 7)
  lm_analyse roster: analyse_lm.py on the full matrices, writing the viewer files

cfg.json: {"T": 64, "N": 1024, "sites": 17, "seed": 0, "rosters": [...],
           "models": {"pythia-1b": {"repo": "EleutherAI/pythia-1b", "start": "<|endoftext|>"}, ...,
                      "mamba-1.4b": {"repo": ..., "start": ..., "state": "mamba-1.4b-state", "batch": 64}},
           "variants": {"primary": ["ea50", 1], ...}, "baselines": ["knnov", "cka", "cka_raw"],
           "null": {"K": 200, "splits": 2}, "local": {"m": 128, "rule": "ea13"}}
The first model's tokenizer is the reference: positions and candidate strings are defined by it.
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
         .pip_install('torch==2.5.1', 'numpy', 'scipy', 'transformers==4.57.3', 'sentencepiece', 'protobuf', 'pandas',
                      'pyarrow', 'huggingface_hub')
         .env({'HF_HOME': '/hf', 'TOKENIZERS_PARALLELISM': 'false'})
         .add_local_python_source('layerspace'))
AIMAGE = (modal.Image.debian_slim(python_version='3.12')
          .pip_install('torch==2.5.1', 'numpy==2.5.5', 'scipy==1.18.1', 'umap-learn==0.6.0', 'scikit-learn==1.9.1', index_url='https://download.pytorch.org/whl/cpu',
                       extra_index_url='https://pypi.org/simple')
          .add_local_python_source('layerspace', 'analyse_lm', 'analyse_embed'))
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
DEC = dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _root(lmrun):
    return Path(OUT) / 'lm' / lmrun


def _kind(roster):
    """'tok-prose-a' -> ('tok', 'prose', 0); 'doc-code' -> ('doc', 'code', None)."""
    p = roster.split('-')
    return p[0], p[1], ('ab'.index(p[2]) if len(p) > 2 else None)


def _models(cfg):
    return {k: (v if isinstance(v, dict) else {'repo': v}) for k, v in cfg['models'].items()}


def _sheets(cfg):
    out = []
    for k, m in _models(cfg).items():
        out += [k] + ([m['state']] if m.get('state') else [])
    return out


def _blocks(B, S):
    """Block after which each of S sites is read, at equal fractions of the depth of B blocks (round half up)."""
    return [int(l * B / (S - 1) + 0.5) for l in range(S)]


def _load(repo):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32).cuda().eval()


def _tok(repo):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(repo)


def _enc(tok, texts):
    return tok(list(texts), add_special_tokens=False)['input_ids']


def _strings(tok):
    """The text each token contributes after an ordinary token ('.'); None for special tokens and for tokens that
    are not valid text on their own (a partial multi-byte character)."""
    a = _enc(tok, ['.'])[0]
    assert len(a) == 1 and tok.decode(a, **DEC) == '.', a
    special = set(tok.all_special_ids)
    out = tok.batch_decode([[a[0], j] for j in range(len(tok))], **DEC)
    return [s[1:] if s.startswith('.') and len(s) > 1 and '�' not in s and j not in special else None for j, s in enumerate(out)]


def _read(model, ids, last, blocks, mamba, batch):
    """ids (B, L) LongTensor, rows right-padded; last (B,) index of each row's read position.
    -> (acts, states): lists over sites of (B, d) float32 on the GPU.  states is None for attention models; for Mamba
    it holds the recurrent state of the site's block after the whole row (None at site 0), which is why a Mamba row
    must end at its read position.  Runs the backbone only: the vocabulary logits of a batch do not fit beside it."""
    import torch
    body, acts, states = model.base_model, None, None
    if body is model:                                     # Gemma 3 names no base model; its backbone is .model
        body = model.model
    with torch.no_grad():
        for at in range(0, len(ids), batch):
            x, la = ids[at:at + batch].cuda(), last[at:at + batch].cuda()
            r = torch.arange(len(x), device='cuda')
            if mamba:                                     # hidden_states: after each block, then after the final norm
                assert bool((la == x.shape[1] - 1).all()), 'padding would enter the recurrent state'
                o = body(input_ids=x, use_cache=True, output_hidden_states=True)
                assert len(o.hidden_states) == blocks[-1] + 1
                hs = [body.get_input_embeddings()(x)] + [o.hidden_states[b - 1] for b in blocks[1:-1]] + [o.last_hidden_state]
                st = [None] + [o.cache_params.ssm_states[b - 1][:len(x)].flatten(1).float() for b in blocks[1:]]
                states = [[s] for s in st] if states is None else [a + [s] for a, s in zip(states, st)]
            else:                                         # hidden_states: the embedding, then after each block
                mask = (torch.arange(x.shape[1], device='cuda')[None] <= la[:, None]).long()
                o = body(input_ids=x, attention_mask=mask, output_hidden_states=True)
                assert len(o.hidden_states) == blocks[-1] + 1
                hs = [o.hidden_states[b] for b in blocks[:-1]] + [o.last_hidden_state]
            hs = [h[r, la].float() for h in hs]
            acts = [[h] for h in hs] if acts is None else [a + [h] for a, h in zip(acts, hs)]
            del o
    acts = [torch.cat(a) for a in acts]
    if states is not None:
        states = [None if s[0] is None else torch.cat(s) for s in states]
    return acts, states


def _read_rows(model, rows, blocks, mamba, batch, pad):
    """rows: list of token-id lists, each read at its last token.  Attention models: right padding under a mask.
    Mamba: rows grouped by exact length, so nothing is padded."""
    import torch
    lens = torch.tensor([len(r) for r in rows])
    groups = [torch.arange(len(rows))] if not mamba else [(lens == L).nonzero()[:, 0] for L in sorted(set(lens.tolist()))]
    acts = states = None
    for g in groups:
        ids = torch.full((len(g), int(lens[g].max())), pad, dtype=torch.long)
        for i, j in enumerate(g.tolist()):
            ids[i, :len(rows[j])] = torch.tensor(rows[j])
        a, s = _read(model, ids, lens[g] - 1, blocks, mamba, batch)
        if len(groups) == 1:
            return a, s
        if acts is None:
            acts = [torch.zeros((len(rows), x.shape[1]), device='cuda') for x in a]
            states = None if s is None else [None if x is None else torch.zeros((len(rows), x.shape[1]), device='cuda') for x in s]
        for l in range(len(a)):
            acts[l][g.cuda()] = a[l]
            if s is not None and s[l] is not None:
                states[l][g.cuda()] = s[l]
    return acts, states


def _gram_t(X):
    """X (N, d) activations -> (cosine Gram of the centred rows, centred norms), float64 on X's device."""
    X = X.double()
    X = X - X.mean(0, keepdim=True)
    nrm = X.norm(dim=1)
    X = X / nrm.clamp_min(1e-12)[:, None]
    C = (X @ X.T).clamp(-1, 1)
    C.fill_diagonal_(1.0)
    return C, nrm


def _pack(C, nrm):
    """-> (Gram float32, norms float32, per row the number of other rows that coincide with it), numpy."""
    import torch
    dup = ((C - 2 * torch.eye(len(C), dtype=C.dtype, device=C.device)) > 1 - 1e-6).sum(1)
    return C.float().cpu().numpy(), nrm.float().cpu().numpy(), dup.cpu().numpy()


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=32768, timeout=3 * 3600, volumes=VOLS, secrets=SECRETS)
def lm_setup(lmrun: str, cfg: dict) -> dict:
    """Downloads; the candidate strings every tokenizer has as one token; documents (seeded sample of one parquet
    shard per type); for each token-probe document the N candidates with their ranks under every model."""
    import numpy as np
    import pandas as pd
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    t0 = time.time()
    T, N, seed = int(cfg['T']), int(cfg['N']), int(cfg.get('seed', 0))
    TD = int(cfg.get('doc_T', T))                          # documents are accepted on their first TD reference tokens
    out = _root(lmrun) / 'rosters'
    out.mkdir(parents=True, exist_ok=True)
    mods = _models(cfg)
    names = list(mods)
    toks = {k: _tok(m['repo']) for k, m in mods.items()}
    ref = toks[names[0]]
    start = {}
    for k, m in mods.items():
        start[k] = int(toks[k].convert_tokens_to_ids(m['start']))
        assert toks[k].decode([start[k]], **DEC) == m['start'], (k, start[k])

    # --- candidate strings: one token in every tokenizer
    strs = {k: _strings(t) for k, t in toks.items()}
    V = len(strs[names[0]])
    maps = {}
    for k in names:
        mp = {}
        for j, s in enumerate(strs[k]):
            if s is not None:
                mp.setdefault(s, []).append(j)
        maps[k] = mp
    first = {}
    for i, s in enumerate(strs[names[0]]):
        if s is not None and s not in first:
            first[s] = i
    cand = [i for s, i in first.items() if all(s in maps[k] for k in names)]
    cid = {k: np.full(V, -1, np.int64) for k in names}    # cid[k][i]: model k's token for reference token i's string
    alone = {}
    for k in names:
        canon = _enc(toks[k], [strs[names[0]][i] for i in cand])
        hits = 0
        for i, c in zip(cand, canon):
            opts = maps[k][strs[names[0]][i]]
            ok = len(c) == 1 and c[0] in opts
            hits += ok
            cid[k][i] = c[0] if ok else opts[0]
        alone[k] = hits / len(cand)                        # share that the tokenizer itself gives for the bare string
    cid[names[0]][cand] = cand
    U = np.array(sorted(cand))
    usable = np.zeros(V, bool)
    usable[U] = True
    ref_like = {k: bool((cid[k][U] == U).all()) for k in names}
    present = {k: int(sum(s in maps[k] for s in first)) for k in names}

    # --- documents
    def check(ids):
        pre = ref.batch_decode([ids[:t] for t in range(1, TD + 1)], **DEC)
        if any('�' in p for p in pre):
            return 'partial character'
        for k in names:
            enc = _enc(toks[k], pre)
            if ref_like[k]:
                if any(e != ids[:t + 1] for t, e in enumerate(enc)):
                    return f'retokenized differently by {k}'
            elif toks[k].batch_decode(enc, **DEC) != pre:
                return f'text not preserved by {k}'
        return None

    docs, accept = {}, {}
    for typ in sorted({_kind(r)[1] for r in cfg['rosters']}):
        repo, prefix, field = SOURCES[typ]
        files = sorted(f for f in HfApi().list_repo_files(repo, repo_type='dataset') if f.startswith(prefix) and f.endswith('.parquet'))
        df = pd.read_parquet(hf_hub_download(repo, files[0], repo_type='dataset'), columns=[field])
        order = np.random.default_rng(seed).permutation(len(df))
        rows, src, why, seen = [], [], {}, 0
        for i in order:
            if len(rows) == N:
                break
            seen += 1
            ids = ref(df[field].iloc[int(i)][:4000], add_special_tokens=False)['input_ids'][:TD]
            bad = 'shorter than the window' if len(ids) < TD else check(ids)
            if bad:
                why[bad] = why.get(bad, 0) + 1
                continue
            rows.append(ids), src.append(int(i))
        assert len(rows) == N, (typ, len(rows), why)
        share = usable[np.array(rows)].mean(1)
        docs[typ] = dict(ids=np.array(rows)[:, :T], row=src, file=files[0], repo=repo)
        accept[typ] = dict(scanned=seen, accepted=N, rejected=why, tokens_that_are_shared_candidates=float(share.mean()),
                           documents_with_every_token_shared=int((share == 1).sum()))

    # --- next-token distributions of every model on the token-probe documents
    tokr = [r for r in cfg['rosters'] if _kind(r)[0] == 'tok']
    rank = {r: np.zeros((len(names), T, len(U)), np.int32) for r in tokr}       # rank among the shared candidates
    prob = {r: np.zeros((len(names), T, len(U))) for r in tokr}                # probability in the model's full softmax
    cover = {r: {} for r in tokr}
    pref = {}
    for r in tokr:
        d = docs[_kind(r)[1]]['ids'][_kind(r)[2]]            # the first documents of the shuffle, as in Stage 3
        pref[r] = [''] + ref.batch_decode([d[:t].tolist() for t in range(1, T + 1)], **DEC)   # pref[t]: text of the first t tokens
    Ut = torch.from_numpy(U).cuda()
    for a, k in enumerate(names):
        model = _load(mods[k]['repo'])
        ck = torch.from_numpy(cid[k]).cuda()[Ut]
        for r in tokr:
            top = []
            for t, seq in enumerate(_enc(toks[k], pref[r][:T])):                  # logits after the prefix predict position t + 1
                with torch.no_grad():
                    lg = model(input_ids=torch.tensor([[start[k]] + seq]).cuda()).logits[0, -1].double()
                p = lg.softmax(0)
                order = lg[ck].argsort(descending=True)
                rk = torch.empty_like(order)
                rk[order] = torch.arange(len(order), device='cuda')
                rank[r][a, t], prob[r][a, t] = rk.cpu().numpy(), p[ck].cpu().numpy()
                top.append(p.topk(50).indices.cpu().numpy())
            cover[r][k] = np.array(top)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    hf.commit()

    summary = {}
    pos = np.full(V, -1, np.int64)
    pos[U] = np.arange(len(U))
    common = dict(T=T, N=N, models={k: m['repo'] for k, m in mods.items()}, sheets=_sheets(cfg), start=start, ref=names[0],
                  ref_like=ref_like, sites=int(cfg.get('sites', 17)))
    for roster in cfg['rosters']:
        kind, typ, which = _kind(roster)
        D = docs[typ]
        rec = dict(roster=roster, kind=kind, type=typ, source=D['repo'], file=D['file'], **common)
        if kind == 'doc':
            rec.update(rows=D['row'], first_tokens=[ref.convert_ids_to_tokens(r[:8].tolist()) for r in D['ids'][:20]])
            np.savez(out / f'{roster}.npz', ids=D['ids'])
        else:
            doc = D['ids'][which]
            rk, pr = rank[roster], prob[roster]
            best, pmax = rk.min((0, 1)), pr.max((0, 1))
            own = [c for c in dict.fromkeys(doc.tolist()) if usable[c]]          # the document's own tokens first, in order
            rest = [int(U[u]) for u in np.lexsort((np.arange(len(U)), -pmax, best)) if int(U[u]) not in set(own)]
            probe = np.array(own + rest[:N - len(own)])
            assert len(probe) == N == len(set(probe.tolist()))
            pp = pos[probe]
            np.savez(out / f'{roster}.npz', doc=doc, probe=probe, rank=rk[:, :, pp], cid=np.stack([cid[k][probe] for k in names]))
            rec['coverage'] = {}
            for a, k in enumerate(names):
                mine = set(cid[k][probe].tolist())
                rec['coverage'][k] = dict(mass=np.round(pr[a][:, pp].sum(1), 4).tolist(),                # of the model's whole prediction
                                          shared_mass=np.round(pr[a].sum(1), 4).tolist(),               # all shared candidates
                                          top10=[int(sum(int(x) in mine for x in cover[roster][k][t][:10])) for t in range(T)],
                                          top50=[int(sum(int(x) in mine for x in cover[roster][k][t])) for t in range(T)])
            rec.update(row=D['row'][which], text=pref[roster][T], prefixes=pref[roster],
                       tokens=ref.convert_ids_to_tokens(doc.tolist()), pieces=[strs[names[0]][c] or '' for c in doc.tolist()],
                       n_own=len(own), doc_tokens_not_shared=int((~usable[doc]).sum()), worst_rank=int(best[pp].max()),
                       probe_pieces=[strs[names[0]][int(c)] for c in probe],
                       doc_rank={k: [int(rk[a, t, pos[doc[t]]]) if usable[doc[t]] else -1 for t in range(T)] for a, k in enumerate(names)})
        (out / f'{roster}.json').write_text(json.dumps(rec))
        summary[roster] = {k: rec[k] for k in ('n_own', 'doc_tokens_not_shared', 'worst_rank', 'text') if k in rec}
    res = dict(seconds=time.time() - t0, shared_candidates=int(len(U)), reference_strings=len(first), present=present,
               bare_string_is_that_token=alone, ref_like=ref_like, documents=accept, rosters=summary)
    (_root(lmrun) / 'setup.json').write_text(json.dumps(res))
    vol.commit()
    return res


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=49152, timeout=5 * 3600, volumes=VOLS, secrets=SECRETS, max_containers=12)
def lm_grams(lmrun: str, roster: str, net: str, cfg: dict) -> dict:
    """The cosine Gram of every point of one model on one roster -> embed/<sheet>/<roster>/{gram.npy, meta.npz, DONE}
    (two sheets for a model with a 'state' sheet)."""
    import numpy as np
    import torch
    assert torch.cuda.is_available()
    t0 = time.time()
    gc.collect()                                                         # drop file handles a failed input left open
    vol.reload()
    mods = _models(cfg)
    m, names = mods[net], list(mods)
    sheet2 = m.get('state')
    d, d2 = _root(lmrun) / 'embed' / net / roster, (_root(lmrun) / 'embed' / sheet2 / roster if sheet2 else None)
    if all((x / 'DONE').exists() and (x / 'unit.json').exists() for x in (d, d2) if x):          # resumed run
        return json.loads((d / 'unit.json').read_text())
    T, N, S = int(cfg['T']), int(cfg['N']), int(cfg.get('sites', 17))
    kind = _kind(roster)[0]
    with np.load(_root(lmrun) / 'rosters' / f'{roster}.npz') as f:               # eager: an open file blocks the next reload
        z = {k: f[k] for k in f.files}
    rec = json.loads((_root(lmrun) / 'rosters' / f'{roster}.json').read_text())
    start, like = int(rec['start'][net]), bool(rec['ref_like'][net])
    ref, tok = _tok(mods[names[0]]['repo']), _tok(m['repo'])
    sstr = tok.decode([start], **DEC)
    model = _load(m['repo'])
    mamba = model.config.model_type == 'mamba'
    assert mamba or not sheet2
    blocks = _blocks(model.config.num_hidden_layers, S)
    batch = int(m.get('batch', 128))
    P = S * T
    gram, norms, dup = np.zeros((P, N, N), np.float32), np.zeros((P, N), np.float32), np.zeros((P, N), np.int32)
    if sheet2:
        gram2, norms2, dup2, ratio = np.zeros((P, N, N), np.float32), np.zeros((P, N), np.float32), np.zeros((P, N), np.int32), np.full(P, np.nan)
    means = [None] * P
    checks = dict(blocks=blocks)

    def put(l, t, X, St):
        i = l * T + t - 1
        C, nr = _gram_t(X)
        gram[i], norms[i], dup[i] = _pack(C, nr)
        means[i] = X.double().mean(0)
        if sheet2 and St is None:                                                 # site 0: no state
            gram2[i], norms2[i], dup2[i] = gram[i], norms[i], dup[i]
        elif sheet2:                                                              # both parts at equal total centred energy
            Cs, ns = _gram_t(St)
            G = nr[:, None] * C * nr[None, :] / nr.square().sum() + ns[:, None] * Cs * ns[None, :] / ns.square().sum()
            dd = G.diagonal().clamp_min(1e-300).sqrt()
            C2 = (G / dd[:, None] / dd[None, :]).clamp(-1, 1)
            C2.fill_diagonal_(1.0)
            gram2[i], norms2[i], dup2[i] = _pack(C2, dd)
            ratio[i] = float(ns.square().sum() / nr.square().sum())

    def rel(a, b):
        return float((a - b).norm() / b.norm().clamp_min(1e-30))

    tf = time.time()
    if kind == 'doc':
        ids, keep, lens, differs = z['ids'], {}, [], 0
        for t in range(1, T + 1):
            enc = _enc(tok, ref.batch_decode(ids[:, :t].tolist(), **DEC))
            differs += sum(e != r for e, r in zip(enc, ids[:, :t].tolist())) if like else 0
            lens.append(float(np.mean([len(e) for e in enc])))
            acts, sts = _read_rows(model, [[start] + e for e in enc], blocks, mamba, batch, start)
            keep[t] = [a[:8].clone() for a in acts]
            for l in range(S):
                put(l, t, acts[l], sts[l] if sts else None)
        assert differs == 0, differs
        checks.update(mean_tokens_at_last_position=lens[-1], mean_tokens=float(np.mean(lens)))
        if like:                                                                  # each prefix pass against one pass over the document
            seq = torch.cat([torch.full((8, 1), start), torch.from_numpy(ids[:8])], 1)
            err = 0.0
            for t in ([T] if mamba else range(1, T + 1)):
                one, _ = _read(model, seq[:, :t + 1] if mamba else seq, torch.full((8,), t), blocks, mamba, 1 if mamba else 8)
                err = max(err, max(rel(a, b) for a, b in zip(keep[t], one)))
            checks['single_pass_rel_err'] = err
            assert err < 1e-3, checks
    else:
        doc, probe, cid, strs = z['doc'], z['probe'], torch.from_numpy(z['cid'][names.index(net)]), rec['probe_pieces']
        pref = rec['prefixes']                                                    # pref[t]: text of the first t reference tokens
        enc = _enc(tok, pref)
        assert tok.batch_decode(enc, **DEC) == pref
        emb = model.get_input_embeddings()(cid.cuda()).float()
        own_err = site0_err = 0.0
        own_n = bad_text = 0
        canon = []
        for t in range(1, T + 1):
            pre = [start] + enc[t - 1]
            rows = torch.cat([torch.tensor(pre).expand(N, -1), cid[:, None]], 1)   # true prefix, then each candidate
            acts, sts = _read(model, rows, torch.full((N,), rows.shape[1] - 1), blocks, mamba, batch)
            bad_text += sum(x != sstr + pref[t - 1] + s for x, s in zip(tok.batch_decode(rows.tolist(), **DEC), strs))
            nat = _enc(tok, [pref[t - 1] + s for s in strs])                       # the tokenizer's own reading of the same text
            canon.append(float(np.mean([c == enc[t - 1] + [int(j)] for c, j in zip(nat, cid)])))
            hit = (probe == doc[t - 1]).nonzero()[0]
            if len(hit) and enc[t] == enc[t - 1] + [int(cid[hit[0]])]:             # the candidate that is the true token
                true, _ = _read_rows(model, [[start] + enc[t]], blocks, mamba, 1, start)
                own_err, own_n = max(own_err, max(rel(a[int(hit[0])], b[0]) for a, b in zip(acts, true))), own_n + 1
            s0 = (acts[0] * emb).sum() / (emb * emb).sum()
            site0_err = max(site0_err, rel(s0 * emb, acts[0]))
            for l in range(S):
                put(l, t, acts[l], sts[l] if sts else None)
        checks.update(own_token_rel_err=own_err, own_token_positions=own_n, site0_embedding_rel_err=site0_err,
                      inputs_with_wrong_text=bad_text, natural_tokenization_share=canon)
        assert own_err < 1e-3 and site0_err < 1e-3 and bad_text == 0, checks      # the batch reproduces the plain forward pass
        assert own_n > 0 or not like, checks
    tf = time.time() - tf
    if mamba:                                              # a batch against single rows; and the cache as the carried state
        rows = torch.tensor([[start] + (z['doc'] if kind == 'tok' else z['ids'][i]).tolist()[:T] for i in range(3)])
        last = torch.full((3,), rows.shape[1] - 1)
        a3, s3 = _read(model, rows, last, blocks, True, 3)
        a1, s1 = _read(model, rows, last, blocks, True, 1)
        checks['mamba_batch_vs_single_rel_err'] = max([rel(x, y) for x, y in zip(a3, a1)] + [rel(x, y) for x, y in zip(s3[1:], s1[1:])])
        try:
            x = rows[:1].cuda()
            with torch.no_grad():
                o1 = model(input_ids=x[:, :-1], use_cache=True)
                o2 = model(input_ids=x[:, -1:], cache_params=o1.cache_params, use_cache=True,
                           cache_position=torch.tensor([x.shape[1] - 1], device='cuda'))
                full = model(input_ids=x).logits[0, -1]
            checks['mamba_step_from_cache_rel_err'] = rel(o2.logits[0, -1], full)
        except Exception as e:                                                    # recorded, not required
            checks['mamba_step_from_cache_rel_err'] = repr(e)[:300]
    if cfg.get('bench'):                                   # seconds per row and peak GPU memory at full-run lengths
        bench = {}
        torch.cuda.reset_peak_memory_stats()
        for L in cfg['bench']:
            rows = torch.randint(1000, 20000, (2 * batch, int(L)))
            rows[:, 0] = start
            t1 = time.time()
            _read(model, rows, torch.full((len(rows),), int(L) - 1), blocks, mamba, batch)
            torch.cuda.synchronize()
            bench[str(L)] = (time.time() - t1) / len(rows)
        checks.update(bench_s_per_row=bench, bench_peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    # companion to the centred geometry: how far the probe mean moves, in units of the within-probe RMS spread
    mu = torch.stack(means).reshape(S, T, -1)
    rms = torch.from_numpy(norms).double().square().mean(1).sqrt().reshape(S, T).cuda()
    mean_tok = ((mu[:, 1:] - mu[:, :-1]).norm(dim=2) / ((rms[:, 1:] + rms[:, :-1]) / 2)).cpu().numpy()
    mean_lay = ((mu[1:] - mu[:-1]).norm(dim=2) / ((rms[1:] + rms[:-1]) / 2)).cpu().numpy()
    sites = np.array([f'l{l}:t{t}' for l in range(S) for t in range(1, T + 1)])
    out = dict(roster=roster, net=net, n_points=P, seconds=0.0, forward_s=tf, checks=checks,
               dup_rows_share=float((dup > 0).mean()), zero_norm_rows=int((norms < 1e-9).sum()))
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / 'gram.npy', gram)
    np.savez(d / 'meta.npz', labels=np.zeros(N, np.int64), norms=norms, dup=dup, mean_tok=mean_tok, mean_lay=mean_lay,
             rms=rms.cpu().numpy(), sites=sites)
    if sheet2:                                             # the probe mean of a joined sheet is not compared: no companions
        d2.mkdir(parents=True, exist_ok=True)
        np.save(d2 / 'gram.npy', gram2)
        np.savez(d2 / 'meta.npz', labels=np.zeros(N, np.int64), norms=norms2, dup=dup2, mean_tok=np.full_like(mean_tok, np.nan),
                 mean_lay=np.full_like(mean_lay, np.nan), rms=np.full((S, T), np.nan), sites=sites, state_to_stream_energy=ratio.reshape(S, T))
        out.update(state_sheet=sheet2, state_dup_rows_share=float((dup2 > 0).mean()),
                   state_to_stream_energy_median=float(np.nanmedian(ratio)))
    out['seconds'] = time.time() - t0
    for x in (d, d2):
        if x:
            (x / 'unit.json').write_text(json.dumps(out))
            (x / 'DONE').write_text('ok')
    vol.commit()
    return out


def _half(C, nrm, idx):
    """space.half_gram, also returning the norms centred on the subset."""
    import torch
    C, dd = C.to(torch.float64), nrm.to(torch.float64)[idx]
    G = dd[:, None] * C[idx][:, idx] * dd[None, :]
    G = G - G.mean(0, keepdim=True) - G.mean(1, keepdim=True) + G.mean()
    s = G.diagonal().clamp_min(1e-300).sqrt()
    return (G / s[:, None] / s[None, :]).clamp(-1, 1), s


def _unit(name, C, nrm, cfg, half=False):
    """The unit vector of one point under geometry `name`.  half: the probe is half as large, so the walk's
    perplexity is halved and mutual nearest neighbours use k = 8 instead of 15."""
    import torch
    from layerspace import space
    n = len(C)
    if name in cfg['variants']:
        rule, power = cfg['variants'][name]
        assert int(power) == 1 and rule.startswith('ea')
        Pw, info = space.walk(C, 'ea%g' % (float(rule[2:]) / 2) if half else rule)
        assert info['finite'] and info['row_err'] < 1e-8, (name, info)
        return space.layer_vector(Pw)
    if name == 'knnov':
        k = 8 if half else 15
        ind = torch.zeros((n, n), dtype=torch.float32, device=C.device)
        ind[torch.arange(n, device=C.device)[:, None], space.knn_sets(C, k)] = 1
        return (ind / (k * n) ** 0.5).flatten()
    assert name in ('cka', 'cka_raw'), name
    G = space.centre(C) if name == 'cka' else nrm[:, None] * C * nrm[None, :]     # the latter is already doubly centred
    return (G / G.norm()).flatten().float()


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=32768, timeout=3 * 3600, volumes=VOLS, max_containers=6)
def lm_null(lmrun: str, roster: str, run_id: str, cfg: dict) -> dict:
    """Permutation null on a subsample of points (every sheet and site, a few positions), every geometry.

    For K shared permutations pi of the probe items, A_pi[i, j] = <z_i, pi z_j> over all point pairs: the same pi
    for every point, so a statistic that takes a maximum over sites is recomputed whole under each pi (Groger et
    al. 2026, aggregation-aware calibration).  Entry 0 of every per-permutation array is the identity (observed).
    Also the split-half rebuild: every geometry rebuilt on each half of the probe (SPEC_LM2 K3)."""
    import numpy as np
    import torch
    from layerspace import space
    t0 = time.time()
    gc.collect()
    vol.reload()
    T, S = int(cfg['T']), int(cfg.get('sites', 17))
    nc = cfg.get('null', {})
    K, splits = int(nc.get('K', 200)), int(nc.get('splits', 2))
    J = min(int(nc.get('positions', 8)), T)
    pos = sorted({int(round((j + 1) * T / J)) for j in range(J)})                 # 1-based positions
    J = len(pos)
    sheets = _sheets(cfg)
    Sh = len(sheets)
    Cs, Ns = [], []
    for k in sheets:
        g = np.load(_root(lmrun) / 'embed' / k / roster / 'gram.npy', mmap_mode='r')
        with np.load(_root(lmrun) / 'embed' / k / roster / 'meta.npz') as meta:
            nr = meta['norms']
        for l in range(S):
            for t in pos:
                Cs.append(np.array(g[l * T + t - 1]))
                Ns.append(nr[l * T + t - 1])
        del g
    P, n = len(Cs), Cs[0].shape[0]
    rng = np.random.default_rng(int(cfg.get('seed', 0)) + 1)
    perms = [np.arange(n)] + [rng.permutation(n) for _ in range(K)]
    halves = [np.sort(x) for _ in range(splits) for x in np.array_split(rng.permutation(n), 2)]
    kth = int(np.ceil((1 - 0.05) * (K + 1)))                                      # 191st of 201: Groger et al., alpha = 0.05
    out = Path(OUT) / run_id / 'null'
    out.mkdir(parents=True, exist_ok=True)
    names = list(cfg['variants']) + list(cfg.get('baselines', []))
    timing = {}
    for name in names:
        t1 = time.time()
        Z = torch.zeros((P, n * n), dtype=torch.float32, device='cuda')
        H = [torch.zeros((P, len(h) ** 2), dtype=torch.float32, device='cuda') for h in halves]
        for i in range(P):
            C, nr = torch.from_numpy(Cs[i]).cuda().double(), torch.from_numpy(Ns[i]).cuda().double()
            Z[i] = _unit(name, C, nr, cfg)
            for hh, idx in zip(H, halves):
                hh[i] = _unit(name, *_half(C, nr, torch.from_numpy(idx).cuda()), cfg, half=True)
        Zs = Z.view(P, n, n)
        s_diag = Zs.diagonal(dim1=1, dim2=2).double().sum(1)
        s_off = Z.double().sum(1) - s_diag
        half = torch.stack([space.gram_affinity(hh, 'cuda') for hh in H]).float().numpy().reshape(splits, 2, P, P)
        m_h = [len(h) for h in halves]                        # each half's own sums: its exact permutation mean (K3 corrected)
        hd = torch.stack([hh.view(P, m, m).diagonal(dim1=1, dim2=2).double().sum(1) for hh, m in zip(H, m_h)])
        ho = torch.stack([hh.double().sum(1) for hh in H]) - hd
        del H
        E = (s_off[:, None] * s_off[None] / (n * (n - 1)) + s_diag[:, None] * s_diag[None] / n).float()   # unchanged by a permutation
        null = torch.zeros((K + 1, P, P), dtype=torch.float32, device='cuda')
        near = np.zeros((K + 1, Sh, S, Sh, J), np.int8)       # [a, l, b, j]: site of sheet b nearest to (a, l) at the same position
        agg = np.zeros((K + 1, Sh, Sh, J), np.float32)        # [a, b, j]: the largest affinity over all site pairs at that position
        ret = np.zeros((K + 1, Sh, S, J, Sh), np.int16)       # [a, l, j, b]: nearest point of sheet b to (a, l, j), as l' * J + j'
        near_c, agg_c, ret_c = np.zeros_like(near), np.zeros_like(agg), np.zeros_like(ret)   # the same on corrected affinities
        lo = 1          # site 0 is never an answer: one point at every position (token probe), mostly repeated rows (documents)

        def stats(A):
            A6 = A.view(Sh, S, J, Sh, S, J)[:, :, :, :, lo:, :]
            D = A6.diagonal(dim1=2, dim2=5)                                       # (a, l, b, l', j)
            R = A6.reshape(Sh, S, J, Sh, (S - lo) * J).argmax(4) + lo * J
            return (D.argmax(3) + lo).cpu().numpy(), D[:, lo:].amax(dim=(1, 3)), R.cpu().numpy()

        for k, perm in enumerate(perms):
            pt = torch.from_numpy(perm).cuda()
            A = Z @ Z[:, (pt[:, None] * n + pt[None, :]).flatten()].T
            null[k] = A
            near[k], ag, ret[k] = stats(A)
            agg[k] = ag.cpu().numpy()
            # corrected, unclipped for the argmax (clipping would tie the permuted values at 0), clipped for the maximum
            near_c[k], ag, ret_c[k] = stats((A - E) / (1 - E).clamp_min(1e-12))
            agg_c[k] = ag.clamp_min(0).cpu().numpy()
        np.savez(out / f'{name}.npz', obs=null[0].cpu().numpy(), mean=null[1:].mean(0).cpu().numpy(), sd=null[1:].std(0).cpu().numpy(),
                 tau=null.kthvalue(kth, dim=0).values.cpu().numpy(), near=near, agg=agg, ret=ret, half=half,
                 near_cal=near_c, agg_cal=agg_c, ret_cal=ret_c, half_s_off=ho.cpu().numpy().reshape(splits, 2, P),
                 half_s_diag=hd.cpu().numpy().reshape(splits, 2, P),
                 s_off=s_off.cpu().numpy(), s_diag=s_diag.cpu().numpy(), sheets=np.array(sheets), S=S, pos=np.array(pos), K=K, kth=kth,
                 n=n, first_site=lo, half_items=np.stack(halves).reshape(splits, 2, -1))
        del Z, null
        torch.cuda.empty_cache()
        timing[name] = time.time() - t1
    vol.commit()
    return dict(roster=roster, seconds=time.time() - t0, points=P, by_geometry=timing)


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
    nets = _sheets(cfg)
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


@app.function(image=IMAGE, gpu=GPU, cpu=4, memory=65536, timeout=3600, volumes=VOLS)
def bench_bank(L: int, n: int = 1024) -> dict:
    """Pilot only: can the space stage hold and multiply a bank of L unit vectors of length n * n?"""
    import resource
    import torch
    from layerspace import space
    t0 = time.time()
    bank = torch.zeros((L, n * n), dtype=torch.float32)
    row = torch.rand(n * n)
    for i in range(L):
        bank[i] = torch.roll(row, i)
    t1 = time.time()
    a = space.gram_affinity(bank, 'cuda')
    return dict(L=L, fill_s=t1 - t0, affinity_s=time.time() - t1, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20,
                peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30, shape=list(a.shape))


@app.function(image=AIMAGE, cpu=8, memory=32768, timeout=4 * 3600, volumes=VOLS, max_containers=6)
def lm_analyse(lmrun: str, roster: str, opts: dict | None = None) -> dict:
    """analyse_lm.py on one roster's full matrices -> lm/<lmrun>/view/ (the files the site ships)."""
    import analyse_lm
    t0 = time.time()
    gc.collect()
    vol.reload()
    out = _root(lmrun) / 'view'
    out.mkdir(parents=True, exist_ok=True)
    res = analyse_lm.main(Path(OUT) / _run_id(roster, lmrun), out, **(opts or {}))
    vol.commit()
    return dict(roster=roster, seconds=time.time() - t0, result=res if isinstance(res, dict) else None)


def _run_id(roster, lmrun):
    return f'lm-{roster}-{lmrun}'


def _main_cfg(roster, lmrun, cfg):
    return dict(probe=roster, nets=_sheets(cfg), src_root=str(_root(lmrun) / 'embed'), class_ref=False, store_walks=False,
                variants=cfg['variants'], baselines=cfg.get('baselines', ['cka']), fid=[], fid_exact=False, half=None)


@app.function(image=IMAGE, timeout=16 * 3600, volumes=VOLS)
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
    bank = bench_bank.spawn(int(cfg['bench_bank'])) if cfg.get('bench_bank') else None
    try:
        gc.collect()
        vol.reload()
        prev = _root(lmrun) / 'setup.json'
        man['stages']['setup'] = dict(result=json.loads(prev.read_text()) if prev.exists() else lm_setup.remote(lmrun, cfg), wall_s=time.time() - t1)
    except Exception as e:                                               # nothing downstream can run
        man['failed'].append(dict(stage='setup', error=repr(e)))
        save()
        return dict(lmrun=lmrun, failed=1)
    save()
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
        small[r] = dict(roster=(_root(lmrun) / 'rosters' / f'{r}.json').read_text(), points={},
                        units={k: json.loads((_root(lmrun) / 'embed' / k / r / 'unit.json').read_text()) for k in cfg['models']})
        for k in _sheets(cfg):
            with np.load(_root(lmrun) / 'embed' / k / r / 'meta.npz') as meta:
                small[r]['points'][k] = {x: meta[x] for x in meta.files if x not in ('labels', 'norms')}
        if _kind(r)[0] == 'tok':
            with np.load(_root(lmrun) / 'rosters' / f'{r}.npz') as f:
                small[r]['rank'] = f['rank']
    done = {r: Path(OUT) / _run_id(r, lmrun) / 'MANIFEST.json' for r in ok}
    done = {r: json.loads(p.read_text()) for r, p in done.items() if p.exists()}          # resumed run
    calls = {r: coord.spawn(_run_id(r, lmrun), _main_cfg(r, lmrun, cfg)) for r in ok if r not in done}
    for r in ok:
        d = Path(OUT) / _run_id(r, lmrun)
        d.mkdir(parents=True, exist_ok=True)
        (d / 'roster.json').write_text(small[r]['roster'])
        (d / 'units.json').write_text(json.dumps(small[r]['units']))
        for k, v in small[r]['points'].items():
            np.savez(d / f'points_{k}.npz', **v)
        if 'rank' in small[r]:
            np.save(d / 'rank.npy', small[r]['rank'])
    vol.commit()
    side = {}
    if cfg.get('null'):
        side.update({('null', r): lm_null.spawn(lmrun, r, _run_id(r, lmrun), cfg) for r in ok
                     if not (Path(OUT) / _run_id(r, lmrun) / 'null' / f"{(list(cfg['variants']) + list(cfg.get('baselines', [])))[-1]}.npz").exists()})
    if cfg.get('local'):
        side.update({('local', r): lm_local.spawn(lmrun, r, _run_id(r, lmrun), cfg) for r in ok if _kind(r)[0] == 'tok'})
    for (stage, r), c in side.items():
        try:
            man['stages'].setdefault(stage, dict(units=[]))['units'].append(c.get())
        except Exception as e:
            man['failed'].append(dict(stage=stage, args=[r], error=repr(e)))
    save()
    space = {r: dict(resumed=True, failed=len(m.get('failed', [])) if isinstance(m.get('failed'), list) else m.get('failed', 0)) for r, m in done.items()}
    for r, c in calls.items():
        try:
            space[r] = c.get()
            if space[r].get('failed'):
                man['failed'].append(dict(stage='space', args=[r], error=f"{space[r]['failed']} failed units; see its MANIFEST"))
        except Exception as e:
            man['failed'].append(dict(stage='space', args=[r], error=repr(e)))
    man['stages']['space'] = dict(wall_s=time.time() - t1, runs=space)
    if bank is not None:
        try:
            man['stages']['bench_bank'] = bank.get()
        except Exception as e:
            man['failed'].append(dict(stage='bench_bank', error=repr(e)))
    save()
    return dict(lmrun=lmrun, failed=len(man['failed']), wall_s=man['wall_s'])


# ------------------------------------------------------------------ local CLI

def _runs():
    d = Path(__file__).parent / 'runs'
    d.mkdir(exist_ok=True)
    return d


def cmd_launch(cfg_path, lmrun=None):
    """A second argument resumes that run: finished setup, Gram units, null units and space runs are kept."""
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
              count(f'/lm/{lmrun}/embed', lambda p: p.endswith('DONE')), 'gram sheets,',
              {r: (count(f'/{i}/space', lambda p: True), count(f'/{i}/null', lambda p: True)) for r, i in rec['runs'].items()}, '(space, null) files')
    except Exception as e:
        print('coordinator FAILED:', repr(e))


def cmd_analyse(lmrun, *rosters):
    rec = json.loads((_runs() / f'{lmrun}.json').read_text())
    fn = modal.Function.from_name(APP_NAME, 'lm_analyse')
    for r, x in zip(rosters or rec['runs'], fn.starmap([(lmrun, r) for r in (rosters or rec['runs'])], return_exceptions=True)):
        print(r, x if isinstance(x, Exception) else round(x['seconds']), flush=True)


def cmd_fetch(lmrun, out='data', *flags):
    """The view files, manifests and roster descriptions; with --all also every small file of each roster's run
    (space, null, walks statistics: a pilot's are small, a full run's are several GB)."""
    rec = json.loads((_runs() / f'{lmrun}.json').read_text())
    n = 0
    paths = [f'lm/{lmrun}/MANIFEST.json', f'lm/{lmrun}/setup.json', f'lm/{lmrun}/view', f'lm/{lmrun}/rosters']
    for path in paths + (list(rec['runs'].values()) if '--all' in flags else [f'{i}/MANIFEST.json' for i in rec['runs'].values()]):
        try:
            entries = vol.listdir('/' + path, recursive=True) if not path.endswith('.json') else [None]
        except Exception:
            continue
        for e in entries:
            p = path if e is None else e.path
            if e is not None and (e.type != modal.volume.FileEntryType.FILE or p.endswith('.npy') and not p.endswith('rank.npy')
                                  or '/rosters/' in p and p.endswith('.npz')):
                continue
            target = Path(out) / p
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.write_bytes(b''.join(vol.read_file(p)))
                n += 1
            except Exception as err:
                print('missing', p, repr(err)[:80])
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
    elif a[0] == 'analyse':
        cmd_analyse(*a[1:])
    elif a[0] == 'fetch':
        cmd_fetch(*a[1:])
    else:
        sys.exit(__doc__)
