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

# Language-model results (`lm/`), Stage 3b

From run `lm6-20261214-161421` (`SPEC_LM2.md`): six sheets (`pythia-1b`, `olmo-1b`, `gemma-1b`, `qwen-1.7b`, `mamba-1.4b`,
`mamba-1.4b-state`), 17 sites x 64 positions, six rosters: `tok-prose-a`, `tok-prose-b`, `tok-code-a`, `tok-code-b`
(candidate-token probe on one document each) and `doc-prose`, `doc-code` (document probe). The two-model Stage 3 files these
replace are in git history (commit `616e86b`). A point is (sheet `a`, site `l`, position `t`); site 0 is the embedding; angles
are in radians. The file formats are described at the top of `analyse_lm.py`.

| File | Content |
|---|---|
| `<roster>.json` | Everything the page's numbers come from. `crit[g][ver]['indep']`: the three checks (`k1` same position, `k2` depth order, `k3` repeatability) over the five independent sheets, `ver` = `raw` or `cor` (chance level subtracted), with `null` holding their place among 200 relabellings. `removed[g]`: what the correction takes. `mamba[g][ver]`: stream against stream with state. `nullcheck`: Monte Carlo against the exact permutation mean. `checks`, `off_target`, `dup_share`, `coverage`, `units`: producer checks and probe quality. Geometries `g`: `ea50` (primary walk), `ea15`, `ea150`, `knn` (shared 15 nearest neighbours), `cka` (unit-length), `cka_raw`. |
| `setup.json` | Tokenizers, shared candidate counts, document selection. |
| `<roster>.<g>.lay.json`, `<roster>.<a>~<b>.json`, `<roster>.<g>.<a>~<b>.u8` | Viewer data (layouts, per-pair nearest readings, angle blocks). Git-ignored here; the published copies are in `docs/data/lm/`. A build from a fresh clone needs them fetched into `results/lm/` first (below). |

```sh
uv run --with modal python modal_lm.py analyse lm6-20261214-161421        # on Modal, writes lm/<run>/view on the volume
uv run --with modal python modal_lm.py fetch lm6-20261214-161421 data/    # then copy data/lm/<run>/view/* and setup.json to results/lm/
```

The next file belongs to the earlier two-model run `lm-20261214-131136` and is no longer shown on the site.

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
