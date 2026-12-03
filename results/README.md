# Stage 2 results

All angles are in radians. Site indices are zero-based. Depths, shares, ratios, correlations and affinities are dimensionless. `null` means unavailable or undefined, not zero.

| File | Top-level keys |
|---|---|
| `s2-inval.json` | `run`, `probe`, `inputs`, `availability`, `nets`, `sites`, `sizes`, `attrs`, `layers`, `gap`, `variants` |
| `s2-c10up.json` | Same keys, on the upsampled CIFAR-10 probe. |
| `s2-pooled.json` | Same keys, on the channel-mean / mean-patch rule. This file keeps all stored sites; the common-site comparison is in `s2-checks.json`. |
| `s2-joint.json` | `run`, `probe`, `inputs`, `availability`, `nets`, `sites`, `sizes`, `attrs`, `layers`, `gap`, `stage1_link` |
| `s2-checks.json` | `runs`, `missing_runs`, `rule_check`, `probe_check` |

The full layer matrices in `variants.primary` follow `layers` (spec table order); `theta` and the reference angle matrices are in radians, while `excess` is affinity minus the exact permutation reference. These full matrices are rounded to four decimal places only on export. The MDS coordinates use chords, not radians; the retained shares refer to the positive centered Gram spectrum. For each 23 × 23 panel use its `matrix_nets` order, with rows as queries for directed matrices. Angle diagonals are structural zeros where available; self maps and the directed order/share diagonals are not reported. Map indices refer to the grid for that panel; the gap-filtered maps retain the original indices, depths, halves and adjacent-step denominators. Density subpanels have their own reduced chains and no endpoint matrix. Pair-type medians pool the defined site ratios over the pairs of that type; the per-pair ratios and medians are also included.

`inputs` distinguishes producer-verified checks from checks that can be repeated locally. The stored GPU matrices miss the spec's self-affinity tolerance at some sites; the JSON reports the actual errors rather than normalizing the stored values. `--audit-walks` additionally reads one saved walk slice from each of two networks, checks their norms and common-permutation invariance, and compares the affinity with the produced matrix. `availability.procrustes` records part coverage; the baseline is included only with complete exact coverage. The legacy Stage 1 input metadata lack per-network IDs, probe hashes, site names and boundary tie counts. The joint result records this explicitly and checks ordered labels across c10 and c10up; no Stage 1 ties are imputed.

## Regenerate from the repository root

```sh
uv run --group dev pytest -q
for id in s2-inval-20261203-064914 s2-c10up-20261203-064915 s2-inval-pooled-20261203-064915 s2-joint-20261203-064916; do
  uv run --with modal python modal_run.py fetch "$id" data
done
OPENBLAS_NUM_THREADS=1 uv run --with modal python analyse2.py data/s2-inval-20261203-064914 --cfg cfg/s2-inval.json --audit-walks --out results/s2-inval.json
OPENBLAS_NUM_THREADS=1 uv run --with modal python analyse2.py data/s2-c10up-20261203-064915 --cfg cfg/s2-c10up.json --audit-walks --out results/s2-c10up.json
OPENBLAS_NUM_THREADS=1 uv run --with modal python analyse2.py data/s2-inval-pooled-20261203-064915 --cfg cfg/s2-inval-pooled.json --fetch-pooled-ties --audit-walks --out results/s2-pooled.json
OPENBLAS_NUM_THREADS=1 uv run --with modal python analyse2.py data/s2-joint-20261203-064916 --cfg cfg/s2-joint.json --audit-walks --out results/s2-joint.json
OPENBLAS_NUM_THREADS=1 uv run python analyse2.py data --checks --out results/s2-checks.json
```

Once the small files and pooled tie cache (`data/pre_ties.json`) exist, the analyses also run offline without `--with modal`, `--fetch-pooled-ties` or `--audit-walks`. Only the optional real-walk checks are omitted in that case. Fetch the headline run again before recomputing its result if it had unfinished Procrustes parts at the previous fetch.
