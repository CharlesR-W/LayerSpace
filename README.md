# LayerSpace

One inner-product space for the layers of many networks. Each (network, site) is turned into a unit vector built
from that site's walk on a shared set of probe images; the inner product between two layers is the overlap of
their walks. Networks are built separately and only compared afterwards.

- Spec of the pilot: [SPEC.md](SPEC.md). Review record: [reviews/README.md](reviews/README.md).
- Sister projects: [CoherentModes](https://github.com/CharlesR-W/CoherentModes) (the construction of the walks),
  [DepthEmbedding](https://github.com/CharlesR-W/DepthEmbedding) (embeds images through depth; LayerSpace reads its
  stored Grams and adds no forward passes of its own).

## Status

| Date | Runs | Status |
|---|---|---|
| 2026-12-03 | `pilot-20261203-051800` (timing pilot, 2 networks) | finished, no failed units |
| 2026-12-03 | Stage 1: `c10-23-20261203-053910` (headline), six `c10-23-half*`, `c10-18`, `c100-18`, `svhn-18`, `in32-18` | finished, no failed units |
| 2026-12-03 | Stage 2: `s2-inval-20261203-064914`, `s2-c10up-20261203-064915`, `s2-inval-pooled-20261203-064915`, `s2-joint-20261203-064916` | finished, no failed units |
| 2026-12-14 | Stage 3 (two language models, `SPEC_LM.md`): pilot `lm-pilot-20261214-130138`, full run `lm-20261214-131136` (6 rosters, 17 layers x 64 positions x 2 models) | finished, no failed units; the full run's first Gram stage failed (GPU out of memory) and was resumed after a fix, see Deviations in `SPEC_LM.md`. Follow-up from saved per-input lengths (`analyse_lm.py --long-inputs`, no extra GPU): in OLMo-1B layers 2 to 15 one candidate token holds a median 19% to 95% of the activation length, which is why raw-activation CKA disagrees with the walk there |
| 2026-12-14 | CKA baselines (unit-length and raw-activation) added to the four layer-map rosters: five `space_unit` calls, `runs/vision-cka-calls.json` | finished |
| 2026-12-14 | Per-input readings, language models: `lm-pilot-2` (plumbing), `lm-a-1` (probe A, exploratory), `lm-b-1` (probe B, confirmation) | finished, no failed units |
| 2026-12-14 | Per-input readings, image models: `ptv-20261214-161112` | finished |
| 2026-12-14 | Per-input readings, fine-tune comparison: `lm-ft-4` (CPU; lr 1e-5 and 3e-5 with warmup) | finished, no failed units; the fine-tunes did not lower loss on their own source, so the planned test is reported as a description only |
| 2026-12-14 | Not used: `lm-pilot-1`, `lm-b-2`, `lm-ft-3` (cancelled), `lm-ft-1` (deployed code had no fine-tune stage), `lm-ft-2` (lr 1e-4 without warmup damaged the model; kept as `results/pointwise-lm-ft-first.json`) | see SPEC_POINTWISE.md, Deviations |
| 2026-12-14 | Stage 3b (six language-model sheets, `SPEC_LM2.md`): pilot `lm6-pilot-20261214-154258`, full run `lm6-20261214-161421` (6 rosters; Pythia-1B, OLMo-1B, Gemma-3-1B, Qwen3-1.7B, Mamba-1.4B stream, Mamba-1.4B stream plus recurrent state; 17 layers x 64 positions each) | finished, no failed units. Analysis runs on Modal (`modal_lm.py analyse`) with pinned library versions; after a redeploy two rosters were served by containers still holding the old image and had to be analysed again. Gemma was loaded from the ungated mirror `unsloth/gemma-3-1b-pt` |

Spend on Modal for all of the above: $32.03 (billing report for app `crw-layerspace`, 2026-12-03: A10G $14.20,
CPU $8.81, memory $9.01). Projected about $15; see the Deviations section of SPEC.md for why it was double.

Spend on Modal on 2026-12-14 (Stage 3 pilot, failed first attempt, resumed run, and the vision CKA units): $7.17
(billing report at 22:43 UTC: app `crw-layerspace-lm` $4.29, app `crw-layerspace` $2.88; A10G $4.64 of it).
Projected $8 to $10.

Spend on Modal for Stage 3b (pilot, full run, analysis): $24.09 (billing report, apps `crw-layerspace-lm` and
`crw-layerspace`, 23:00 UTC on 2026-12-14 to 03:00 UTC on 2026-12-15). Projected $18 to $23, agreed limit $25;
the full run took 112 minutes. Its results replace Stage 3's in `results/lm/` (`<roster>.json`, `setup.json`;
keys in `results/README.md`), written by `modal_lm.py analyse` and copied down by `modal_lm.py fetch`. The Grams
of both language-model runs are still on the volume `crw-layerspace-results` (about 55 GB and 164 GB).

Results: `results/c10-23.json` (Stage 1 headline), `results/c10-23-half*.json`, `results/*-18.json`,
`results/s2-*.json` (Stage 2; keys in `results/README.md`). Regenerate with `analyse.py` and `analyse2.py` from
runs fetched by `modal_run.py fetch`.

Per-input readings (2026-12-14; spec `SPEC_POINTWISE.md`, code `pointwise/`, page `docs/experiments/pointwise.html`): Modal
spend $8.81 (billing report for 2026-12-14: apps `crw-layerspace-pt` $3.98, `crw-layerspace-pt-cpu` $4.04,
`crw-layerspace-ptv` $0.78), against $2 to $3 expected and a $6 upper bound in the spec; the excess is the fine-tune
comparison, run three times and on CPU while the workspace's GPUs were held by other apps. Results:
`results/pointwise-*.json` (keys in `results/README.md`).

## Layout

- `layerspace/kernel.py`: walk rules, copied unchanged from DepthEmbedding `xp/dm.py`.
- `layerspace/space.py`: torch port of the walk rules, layer vectors, affinities, references, fidelities.
- `layerspace/measure.py`: the measured quantities and the joint readout.
- `modal_run.py`: the Modal job (reads `crw-depth-xp-results` read-only, writes `crw-layerspace-results`).
- `analyse.py` (Stage 1) and `analyse2.py` (Stage 2): turn fetched runs into `results/*.json`.
- `modal_lm.py` (Stage 3, 3b): the language-model job, app `crw-layerspace-lm` (forward passes and Grams; walks and
  geometries run in `modal_run.py`'s functions; `analyse` runs `analyse_lm.py` on the volume). `cfg/lm.json`,
  `cfg/lm6.json` and their pilots; protocols in `SPEC_LM.md` and `SPEC_LM2.md`.
- `analyse_lm.py` (Stage 3b): turns a roster into `results/lm/<roster>.json` and the viewer's data files.
- `analyse_embed.py`: the layer map's data (`results/embed.json`), including the CKA geometries.
- `site/`: the site generator (`build_site.py`, `lm_page.py`, `static/`), output in `docs/`; `verify_site.py` checks the build in a browser.
- `tests/`: correctness checks on synthetic data (`uv run --group dev pytest`).
