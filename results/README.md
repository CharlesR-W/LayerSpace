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

# Stage 3 results (`lm/`)

One file per roster: `tok-prose-a`, `tok-prose-b`, `tok-code-a`, `tok-code-b` (candidate-token probe on one document each) and
`doc-prose`, `doc-code` (document probe). A point is a reading (model `m`, site `l`, position `t`), at index
`m*S*T + l*T + t` with `t` zero-based; models in the order of `nets`; site 0 is the embedding. Angles are in radians.

| Key | Content |
|---|---|
| `roster`, `kind`, `type`, `T`, `N`, `S`, `nets`, `models`, `run` | What was run: probe kind (`tok` / `doc`), text type, positions, probe size, sites, model names, Modal run id. |
| `checks` | Producer checks: own-token and site-0 reconstruction errors, largest angle among site-0 positions, off-target point count. |
| `geoms` | The geometries: walks with 15, 50 (primary, `ea50`) and 150 neighbours, `cka` (linear CKA of centred, unit-length activations), `cka_raw` (linear CKA of centred activations). |
| `off_target`, `dup_share`, `collapsed` | Per reading `[m][l][t]`: more than 5% duplicate probe inputs; the duplicate share; per `[m][l]`, whether all positions coincide (site 0 of the token probe). |
| `grids[geom]` | `layer_step[m][l][t]` (site `l` to `l+1`), `token_step[m][l][t]` (position `t` to `t+1`), `step_cos`, `cross[l][t]` (the two models at the same cell), `cross_perm` (exact permutation reference, walks only), `cross_ratio` (cross over the mean adjacent layer step), `near_site` / `near_angle` (nearest reading of the other model at the same position), and `summary` (medians over on-target readings, Kendall `tau` of depth correspondence, offsets against chance). |
| `compare[geom]` | Against the primary walk: `spearman` per kind of pair (same site other position, same position other site, other model), `nn_overlap[m][l][t]` (share of the 10 nearest readings in common) and its mean. |
| `scatter` | A sample of pairs per kind with their angle under every geometry. |
| `local` | Token rosters: the position-specific probe check (top-ranked 128 candidates per position against random subsets and the fixed pool). |
| `view[geom]` | For `ea50`, `cka`, `cka_raw`: 2-D and 3-D layouts (`pca`, `mds`, `umap`) with their fidelity (`rho` Spearman of distances, `nn` share of 10 nearest kept), and `participation` (effective dimensions of the angle matrix's spectrum). |
| `mean_step` | Step of the probe-mean activation over the probe's spread, per layer step and token step (what centring removes). |
| `text`, `pieces`, `doc_rank`, `coverage`, `n_own`, `worst_rank`, `probe_sample` | Token rosters: the document, its token strings, the rank and probability mass of the candidate pool per position. |

`lm/<roster>.<geom>.u8` (git-ignored here; the published copies are in `docs/data/lm/`) is the strict upper triangle of the full
angle matrix in `numpy.triu_indices(n, 1)` order, one byte per pair: angle = byte / 255 * pi / 2.

```sh
uv run --with modal python modal_lm.py fetch lm-20261214-131136 data/
for r in tok-prose-a tok-prose-b tok-code-a tok-code-b doc-prose doc-code; do
  uv run --group embed python analyse_lm.py data/lm-$r-lm-20261214-131136
done
```

`lm/long_inputs.json`: per document set and model, `top1` (per layer, the median over positions of the share of the summed squared
length of the centred activations held by the single longest probe input), `mid` (the median of that share over layers 2 to 15 and
all positions), `even` (1/N), and for token probes `piece` (the candidate most often the longest in those layers) with `piece_share`.
Regenerate from the per-input lengths on the results volume:

```sh
for n in pythia-1b olmo-1b; do for r in tok-prose-a tok-prose-b tok-code-a tok-code-b doc-prose doc-code; do
  modal volume get crw-layerspace-results /lm/lm-20261214-131136/embed/$n/$r/meta.npz meta/$n.$r.npz; done; done
uv run python analyse_lm.py --long-inputs meta
```


## Pointwise image-model results (`pointwise-vision.json`)

Made by `pointwise/analyse_vision.py` from the Modal run `ptv-20261214-161112` (`pointwise/modal_vision.py`); per-image arrays are in `data/pointwise/vision/` (gitignored). Angles are in radians, J in nats, values rounded to four significant figures. Per-site lists are columnar: one list per quantity, indexed by site.

| Key | Contents |
|---|---|
| `run`, `measures`, `n_images`, `notes` | Run id; the five measures (`ea100`, `ea30`, `knn15`, `knn100`, `cka`); probe sizes; definitions. |
| `checks` | Recomputed logits against the stored logits Grams; mean b against the stored affinities. |
| `stage1.pairs[]` | V1 twin pairs (same site in both): `L1` (Spearman of phi with J, partial given mean entropy, top-decile lift, \|Δloss\| Spearman, top-class AUC, mismatched, B-permuted and untrained controls) and `L2` (Spearman with C's loss for each C, loss quintiles with the adjacent-step yardstick). |
| `stage2.pairs[]` | V2 supervised ImageNet pairs: `group`, `theta_ea100`, `rho_all_sites`, `endpoint_L1`, `map_ab`, `map_ba`, `endpoint_L2`, `map_ab_L2`. |
| `stage2.groups` | The same per group (same family, convnet vs convnet, ViT vs ViT, convnet vs ViT). |
| `loo[net][measure]` | Per site: walk-predicted loss against loss (`Ploss`: R² and Spearman), the permuted reference, and same-class walk mass against loss. |

Regenerate: `uv run --with modal python pointwise/modal_vision.py fetch ptv-20261214-161112`, then `uv run python pointwise/analyse_vision.py data/pointwise/vision/ptv-20261214-161112`.

## Pointwise language-model results (`pointwise-lm-{a,b}.json`, `pointwise-lm-posthoc-{a,b}.json`)

Made by `pointwise/analyse_lm.py` (frozen before probe A was computed) and `pointwise/posthoc_lm.py` (written after) from the Modal runs `lm-a-1` (probe A, exploratory) and `lm-b-1` (probe B, confirmation; disjoint documents). Per-token arrays are in `data/pointwise/` (gitignored). Scores are oriented so that larger means more different; sites are 0 = embedding, 1..11 = after that block, 12 = after the final layer norm, 13 = the next-token distribution.

| Key | Contents |
|---|---|
| `run`, `n`, `probe`, `labels`, `scores`, `midpoint` | Run id; probe size and how it was drawn; the eight per-token scores; the headline site fixed in advance. |
| `models[m]` | Mean loss on the probe (`info`), number of sites, per-site walk statistics. |
| `l1[pair][site][score]` | Seed pairs of the 160M model: Spearman of the score with the pair's prediction difference J (`rho_js`), the same given entropy (`partial_js`), hits in the top tenth (`hits_js`), and the shuffled and mismatched-pair references. |
| `double_difference[]` | For each of the three pairings of four seeds: Spearman of x_AB + x_CD - x_AC - x_BD between score and J, per site and score. |
| `l2`, `l3` | Score against a third seed's loss (quintiles); score against the other seed's loss. |
| `l4[m]` | Leave-one-out prediction of a token's loss from its walk neighbours' loss: R² per site and rule, the permuted reference, entropy's Pearson². |
| `other_pairs`, `init_vs_trained_js`, `between_sizes`, `cross`, `bootstrap_mid`, `examples`, `scatter` | 70M, 410M and untrained pairs; pairs across sizes; cross-pair check; bootstrap at the headline site; example tokens; one pair's per-token values. |
| posthoc `rows[site][score]` | Mean, min and max over the six seed pairs of the Spearman of the score with third-seed loss (`rho_loss`), the same at equal entropy (`partial_loss_entropy`), with entropy (`rho_entropy`) and with in-probe copies of the current token (`rho_multiplicity`). |

Regenerate: `uv run --with modal python pointwise/modal_lm.py fetch lm-b-1 data/pointwise`, then `uv run python pointwise/analyse_lm.py data/pointwise/lm-b-1 --out results/pointwise-lm-b.json` and `uv run python pointwise/posthoc_lm.py data/pointwise/lm-b-1 --out results/pointwise-lm-posthoc-b.json`.

## Image-model double difference (`pointwise-vision-dd.json`)

Made by `pointwise/vision_dd.py` from the per-image arrays of `ptv-20261214-161112`. `double_difference[measure]`: over all contrasts of four of the ten supervised ImageNet networks at their last layers, the Spearman of x_AB + x_CD - x_AC - x_BD between per-image score and J (mean, 5/50/95% quantiles, share positive). `paired_vs_ea100[measure]`: the walk's double difference minus that measure's, paired by contrast, with the range when each network is left out. `raw[measure]`: the uncorrected pairwise Spearman.

## Fine-tune comparison (`pointwise-lm-ft.json`, `pointwise-lm-ft-first.json`)

Made by `pointwise/analyse_ft.py` from `lm-ft-4` (and, for `-first`, from the unused run `lm-ft-2`). AUCs are the share of (member, non-member) token pairs ordered correctly, with scores oriented so that larger means more different.

| Key | Contents |
|---|---|
| `base`, `ref`, `subsets`, `scores` | The model the copies started from, the other seed, probe tokens per Pile source, the scores. |
| `finetunes[name]` | `spec` (source, learning rate, steps); `members`; `train_loss` (mean of the first and last 20 steps); `loss_gain` (base loss minus copy loss, on and off the source, so negative means the copy is worse); `js` (prediction change on and off the source, and its AUC); per site, the AUC of each score for source tokens against all others, with the base as reference (`direct`) and with the other seed (`via_ref`). |
| `contrast[]` | For two copies at one learning rate: per site, the AUC of score(reference, plus) - score(reference, minus) for the plus copy's source tokens against the minus copy's; `js_auc` and `gain_auc` are the same for prediction change and loss gain. |
| `seed_pair[source]` | The same AUC for the two seeds with no fine-tuning (a reference for how a source's tokens differ between seeds anyway). |

Regenerate: `PT_DEVICE=cpu uv run --with modal python pointwise/modal_lm.py fetch lm-ft-4 data/pointwise`, then `uv run python pointwise/analyse_ft.py data/pointwise/lm-ft-4 --out results/pointwise-lm-ft.json`.
