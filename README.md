# LayerSpace

One inner-product space for the layers of many networks. Each (network, site) is turned into a unit vector built
from that site's walk on a shared set of probe images; the inner product between two layers is the overlap of
their walks. Networks are built separately and only compared afterwards.

- Spec of the pilot: [SPEC.md](SPEC.md). Review record: [reviews/README.md](reviews/README.md).
- Sister projects: [CoherentModes](https://github.com/CharlesR-W/CoherentModes) (the construction of the walks),
  [DepthEmbedding](https://github.com/CharlesR-W/DepthEmbedding) (embeds images through depth; LayerSpace reads its
  stored Grams and adds no forward passes of its own).

## Status

| Date | Run | Status | Spend |
|---|---|---|---|
| 2026-12-03 | `pilot-20261203-051800` (timing pilot, 2 networks) | running | |

## Layout

- `layerspace/kernel.py`: walk rules, copied unchanged from DepthEmbedding `xp/dm.py`.
- `layerspace/space.py`: torch port of the walk rules, layer vectors, affinities, references, fidelities.
- `layerspace/measure.py`: the measured quantities and the joint readout.
- `modal_run.py`: the Modal job (reads `crw-depth-xp-results` read-only, writes `crw-layerspace-results`).
- `analyse.py`: turns a fetched run into `results/<run>.json`.
- `tests/`: correctness checks on synthetic data (`uv run --group dev pytest`).
