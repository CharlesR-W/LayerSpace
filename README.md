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

Spend on Modal for all of the above: $32.03 (billing report for app `crw-layerspace`, 2026-12-03: A10G $14.20,
CPU $8.81, memory $9.01). Projected about $15; see the Deviations section of SPEC.md for why it was double.

Results: `results/c10-23.json` (Stage 1 headline), `results/c10-23-half*.json`, `results/*-18.json`,
`results/s2-*.json` (Stage 2; keys in `results/README.md`). Regenerate with `analyse.py` and `analyse2.py` from
runs fetched by `modal_run.py fetch`.

## Layout

- `layerspace/kernel.py`: walk rules, copied unchanged from DepthEmbedding `xp/dm.py`.
- `layerspace/space.py`: torch port of the walk rules, layer vectors, affinities, references, fidelities.
- `layerspace/measure.py`: the measured quantities and the joint readout.
- `modal_run.py`: the Modal job (reads `crw-depth-xp-results` read-only, writes `crw-layerspace-results`).
- `analyse.py` (Stage 1) and `analyse2.py` (Stage 2): turn fetched runs into `results/*.json`.
- `tests/`: correctness checks on synthetic data (`uv run --group dev pytest`).
