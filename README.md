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

Spend on Modal for all of the above: $32.03 (billing report for app `crw-layerspace`, 2026-12-03: A10G $14.20,
CPU $8.81, memory $9.01). Projected about $15; see the Deviations section of SPEC.md for why it was double.

Spend on Modal on 2026-12-14 (Stage 3 pilot, failed first attempt, resumed run, and the vision CKA units): $7.17
(billing report at 22:43 UTC: app `crw-layerspace-lm` $4.29, app `crw-layerspace` $2.88; A10G $4.64 of it).
Projected $8 to $10. Stage 3 results: `results/lm/<roster>.json` (keys in `results/README.md`), from
`analyse_lm.py` on runs fetched by `modal_lm.py fetch`.

Results: `results/c10-23.json` (Stage 1 headline), `results/c10-23-half*.json`, `results/*-18.json`,
`results/s2-*.json` (Stage 2; keys in `results/README.md`). Regenerate with `analyse.py` and `analyse2.py` from
runs fetched by `modal_run.py fetch`.

## Layout

- `layerspace/kernel.py`: walk rules, copied unchanged from DepthEmbedding `xp/dm.py`.
- `layerspace/space.py`: torch port of the walk rules, layer vectors, affinities, references, fidelities.
- `layerspace/measure.py`: the measured quantities and the joint readout.
- `modal_run.py`: the Modal job (reads `crw-depth-xp-results` read-only, writes `crw-layerspace-results`).
- `analyse.py` (Stage 1) and `analyse2.py` (Stage 2): turn fetched runs into `results/*.json`.
- `modal_lm.py` (Stage 3): the language-model job, app `crw-layerspace-lm` (forward passes and Grams; walks and
  geometries run in `modal_run.py`'s functions). `cfg/lm.json`, `cfg/lm-pilot.json`; protocol in `SPEC_LM.md`.
- `analyse_lm.py` (Stage 3): turns a fetched roster into `results/lm/<roster>.json` and its angle matrices.
- `analyse_embed.py`: the layer map's data (`results/embed.json`), including the CKA geometries.
- `site/`: the site generator (`build_site.py`, `lm_page.py`, `static/`), output in `docs/`; `verify_site.py` checks the build in a browser.
- `tests/`: correctness checks on synthetic data (`uv run --group dev pytest`).
