# LayerSpace pilot: one inner-product space for the layers of many networks (2026-12-03, revision 4)

Exploratory. Request (owner, 2026-12-03): take the per-layer graphs of the CoherentModes construction, "form an
inner product space on them directly, embedding each layer that way", do it for many networks and layers and see
what lines up; possibly "repeat at a meta-level our technique of knn-ifying the graph on layers"; work towards a
fairly universal embedding space on layers. Agreed in conversation: the first question is universality; one shared
probe per modality (vision only for now); every network is built entirely separately; the networks are the ones the
sister project DepthEmbedding has embedded or is embedding, read from its stored Grams; the owner's kernel is
perplexity-based on the dot product; square-root (Fisher-Rao) inner product as the main one and Bures as a check.
Everything else below was decided on the owner's behalf (table at the end).

Fixed commitments carried over from CoherentModes: nothing is trained on top of the networks under study; the only
geometric assumption is the dot product of centred, normalised activations; no labels, tasks or probes define a
kernel or a basis (labels and network metadata are used only to read results); no sparsity assumption; nothing
architecture-specific. CKA and Procrustes on Grams appear only as labelled baselines.

## Objects

- A **layer** is a (network, site) pair. Its data is the Gram C of centred, row-normalised activations on an
  ordered probe of N = 2,000 images (stored by DepthEmbedding:
  `crw-depth-xp-results:/embed/<net>/<probe>/gram.npy`, float32, with the centred norms in `meta.npz`).
- Its **walk** P is the symmetric doubly stochastic matrix with zero diagonal built from C by the per-point
  perplexity rule (`ea<p>`, DepthEmbedding `xp/dm.py::ea_kernel`: each row's conditional is calibrated to
  perplexity p, the conditional is averaged with its transpose, then symmetric Sinkhorn scaling). The target p
  applies to the conditional rows; the final walk's perplexity differs and is reported, not asserted.
- Its **layer vector** is z = sqrt(P / N), entrywise, flattened. P / N is the joint distribution of a uniformly
  chosen probe image and one step of the walk, so z is a unit vector in R^(N^2). Each layer vector is built from
  that layer alone. For a power, the vector is sqrt(P^t / N).
- **Affinity** of two layers on the same ordered probe: a(A, B) = <z_A, z_B> = sum_ij sqrt(P_ij Q_ij) / N, in
  [0, 1] (the Bhattacharyya coefficient). **Angle** theta = arccos a: half the Fisher-Rao distance in the ambient
  simplex of pair distributions (not a geodesic constrained to doubly stochastic matrices). **Chord**
  sqrt(2 - 2a). The affinity matrix over layers is positive semidefinite, so the layers sit in one inner-product
  space, and embedding one more network changes nothing already embedded.
- **Permutation reference** a_perm(A, B): the mean affinity when B's probe images are relabelled by a uniform
  random permutation (rows and columns together). It is exact: with S_off(P) = sum_{i != j} sqrt(P_ij) and
  S_diag(P) = sum_i sqrt(P_ii), a_perm = [S_off(P) S_off(Q) / (N (N - 1)) + S_diag(P) S_diag(Q) / N] / N. It is a
  reference level, not a bound; results are shown as a signed excess over it. Where a reference is drawn on an
  angle axis it is arccos of the mean affinity.
- **Within-class reference** (read with labels after construction; square-root affinities only; `c10` probe only):
  the mean affinity when B's images are relabelled by a uniform permutation within each class. Also exact: the sum
  over orbits O of ordered pairs (the diagonal of a class, distinct pairs within a class, ordered pairs of two
  different classes) of S_O(P) S_O(Q) / (N |O|), with S_O(P) the sum of sqrt(P_ij) over O. It is the agreement
  that survives when image identities are exchangeable within each class; it keeps each walk's class-block weight
  profile, so it is "agreement retained after within-class relabelling", not "what class membership alone gives".
- **Objects other than P** (variants): P^2 (two steps; positive semidefinite for any symmetric P; nonzero diagonal)
  and, for the kNN walk, P^8. A "square-root" variant on P^t means the matrix power, then sqrt(P^t / N) entrywise,
  again a unit vector.
- **Bures angle on P^2**: f(A, B) = ||P_A P_B||_* / (||P_A||_F ||P_B||_F), theta_B = arccos f. This is the root
  fidelity between the unit-trace states P^2 / tr(P^2). It is a different object from the one-step pair
  distribution (it forgets the signs of eigenvalues and keeps the common stationary mode), so disagreement with the
  primary is information, not a failed check.

## Networks and pair types (frozen)

Stage 1: the 23 ResNet-20s of DepthEmbedding, final weights, 12 sites each (stem, b1..b9, pool, then logits, or
code for autoencoders). **Trunk** = stem..b9; **head** = pool and the last site.

| Recipe | Networks | What it is |
|---|---|---|
| c10 | c10-s0, c10-s1 | CIFAR-10 classifier, ModelZoo trainer |
| c10x | c10x-s0, c10x-s1 | CIFAR-10 classifier, DepthEmbedding trainer |
| c100 / c100c | -s0, -s1 each | CIFAR-100 images, fine / coarse labels |
| svhn | svhn-s0, svhn-s1 | SVHN classifier |
| anim / veh | -s0, -s1 each | CIFAR-10 animals only / vehicles only |
| in32 | in32-s0, in32-s1 | ImageNet at 32 px |
| rand | rand-s0 | CIFAR-10 with shuffled labels |
| ae10 / ae64 | -s0, -s1 each | autoencoders, code width 10 / 64 |
| init | init-s0, init-s1 | untrained |

**Twins** are the two seeds of one recipe: 11 pairs (10 trained, 1 untrained). `rand-s0` has no twin; it is a
candidate in every retrieval but is not a twin-retrieval query. Every unordered pair of networks gets exactly one
type, by the first rule that applies: (1) untrained twin; (2) trained twin; (3) trained vs untrained; (4) involves
`rand-s0`; (5) autoencoder vs autoencoder of the other width; (6) autoencoder vs classifier; (7) c10 vs c10x (same
data, other trainer); (8) other classifier recipe (different data or label set). Counts per type are printed with
every figure. Two annotations on a pair, shown wherever they change a reading: **verified same initial trunk**
(same seed number and both recipes among init, c10, c10x, ae10, ae64, for which DepthEmbedding checked that the
initial weights are equal; this includes a trained network against its own initialisation) and **same seed
number** otherwise (which does not imply equal initial weights: the output layer is drawn before the trunk, so
its width changes the trunk's draw).

Probes and rosters: `c10` with all 23 networks (276 layers) is the headline. The four autoencoders and `c10x-s1`
exist only on `c10`, so probe sensitivity uses the 18 networks present on all of `c10`, `c100`, `svhn`, `in32`
(216 layers), including a second `c10` readout on that roster; there `c10x-s0` also has no twin. Rates on different
rosters are never compared. Every reference level (uniform chance, expected shares) is computed from the actual
query and candidate lists of the panel it is drawn on, and the counts are printed. All probes of a network were
embedded by DepthEmbedding from one ordered array per probe (`probes.npz`), so the common image order rests on
that provenance; matching labels across networks is checked but would not detect a within-class reorder.

## Question and measured quantities

On these probes, at a fixed backbone, among these training recipes: are layers of separately built networks at the
same depth close in this space, measured against how far one network moves in a single site step? And does the
local-walk construction rank layers differently from Gram-level comparisons?

All distances are angles in the full space (no projection). Ties are broken by lowest index and counted. A ratio
with a zero denominator is undefined and listed, not plotted.

1. **Closeness (the universality reading).** For each unordered pair of networks and each site l: the same-site
   angle theta((A, l), (B, l)), shown against A's and B's own adjacent steps (for site l, the mean of the steps to
   l-1 and l+1; one step at the two ends) and against the two permutation references. Summary: the ratio of the
   same-site angle to the mean of the two networks' adjacent steps, by pair type and site.
2. **Nearest site (the "passes through" reading).** For each ordered pair (A, B) and site l: the angle from (A, l)
   to its nearest layer in B, and that layer's site index. Both directions are shown.
3. **Depth identification.** Whether the nearest layer in B to (A, l) is at site l (exact; within one), by pair
   type. All 12 sites of B are always candidates; the trunk/head split restricts the queries only. Uniform chance
   is 1/12 exact; within one it is the mean over the panel's query sites of (2 or 3)/12 (34/144 over all sites,
   29/120 for trunk queries, 5/24 for head queries). This shows that depth is identifiable, not that networks are
   close.
4. **Recipe identification.** For each query layer whose network has a twin on the roster: whether its nearest
   layer outside its own network belongs to its twin; by query recipe. Networks without a twin are candidates
   only. References, from the actual lists: uniform choice among the other networks' layers (12/264 on the
   headline roster) and a shuffled twin mapping (the winners held fixed; 1,000 uniform perfect matchings of the
   twin-eligible networks). If all networks coincided the twin could not be told from any other network, so a
   high rate reads as recipe identification, not as universality.
5. **Neighbour composition.** Of a layer's 5 nearest layers (itself excluded): the share in each category (own
   network, and each pair type of the neighbour's network relative to the query's), by site, against that
   category's share of the candidates (own network 11/275 on the headline roster).
6. **Joint readout (secondary; depends on the roster).** The affinity matrix treated as a site's data is treated in
   the base construction: centre it (H a H, the Gram of layer vectors centred on the roster mean), normalise to a
   cosine (layers with centred norm below 1e-6 of the median are dropped and listed), build the `ea10` walk over
   layers, take the lazy walk M = (I + P) / 2, drop the constant mode, order the rest by eigenvalue. Modes are
   grouped into blocks: consecutive modes whose eigenvalues differ by less than 0.02 form one block, and the
   blocks covering modes 2-9 are reported whole. Reported: eigenvalues and gaps; per block, the share of its energy
   explained by site (projection of the block's orthonormal basis onto the span of the 12 centred site indicators,
   squared Frobenius norm over the block's dimension) and by recipe (12 groups), each marginal and not additive;
   for a block of one mode also the absolute Spearman correlation with site index. Diffusion coordinates are
   lambda_k psi_k (one step). Sensitivity: the uncentred version, a kNN-5 version, and leave-one-recipe-out: the
   readout is rebuilt without each recipe in turn, and for each block the leading subspace of the same total
   dimension (all modes up to the end of that block, so the statistic is cumulative through the block) is
   compared with the full-roster one on the common layers (both restricted, re-orthonormalised; mean squared
   cosine of the principal angles). It is marked unresolved if the reduced roster's cutoff falls inside one of its
   own eigenvalue blocks or a restricted basis loses rank.
7. **Head-to-head.** Quantities 1, 3 and 4 under every variant; per-query agreement of winners between each variant
   and the primary; Spearman correlation of distances over the strict upper triangle of the layer-by-layer matrix,
   in three strata (all pairs, cross-network pairs only, cross-network same-site pairs only).

Variants (each is a whole pipeline; the grid is arranged so single ingredients can be read off):

| Name | Walk rule | Object | Comparison | Isolates |
|---|---|---|---|---|
| **primary** | ea100 | P | square-root | |
| perp-30, perp-300 | ea30, ea300 | P | square-root | neighbourhood size |
| knn-1 | knn15 | P | square-root | union-kNN weighting (edge 1, non-edge 1e-6) vs perplexity weighting |
| knn-2, knn-8 | knn15 | P^2, P^8 | square-root | diffusing the sparse walk |
| two-step | ea100 | P^2 | square-root | one step vs two |
| bures | ea100 | P^2 | Bures angle | square-root vs Bures, on the same object as two-step |
| baseline: CKA | none | doubly centred C | arccos of linear CKA | |
| baseline: Procrustes | none | G = H C H | arccos of the root fidelity of G / tr G, i.e. ‖sqrt(G_A) sqrt(G_B)‖_* / sqrt(tr G_A tr G_B) | the path-space metric of Lange et al. on the Grams |
| baseline: neighbour overlap | none | directed 15 nearest by C | arccos o, o = sum_i |N_A(i) ∩ N_B(i)| / (15 N), the inner product of the unit-normalised neighbour indicator vectors | |

- Bures and Procrustes numerics: float64. G is symmetrised; negative eigenvalues are clipped to zero and their
  total reported as a share of the trace (a layer where it exceeds 1e-4 is flagged); every positive eigenvalue is
  kept. Rank truncation: keep the r largest eigenvalues (of G; of P in absolute value, i.e. the largest of P^2),
  renormalise the truncated state by its retained trace, and report each layer's retained share s (of tr G; of
  sum lambda_i(P)^2). The angle between a state and its truncation is delta = arccos sqrt(s), so a pair's truncated
  angle d_hat is within b = delta_A + delta_B of the exact one. Rank-256 truncations are computed for all pairs
  and shown against the exact values wherever both exist. If the budget rules out exact values somewhere, a
  retrieval winner w there counts as certified only if d_hat_w + b_w < min over the other candidates j of
  (d_hat_j - b_j); uncertified decisions are evaluated exactly if that fits the budget, and otherwise the rate is
  reported as an interval (certified hits to certified hits plus uncertified), never as exact. Where a complete
  exact matrix is not available, closeness ratios, Spearman correlations and split-half winner agreement use the
  complete rank-256 matrix and are labelled rank-256; exact and truncated distances are never mixed in one matrix.
- Varies: the network (recipe, seed), the site, the probe, the variant.
- Fixed: backbone (Stage 1), the ordered probe images within a probe, the walk rule within a variant.
- What repeats: each of the 11 paired recipes has two seeds and contributes one twin pair (`rand` has one network); the 11 twin pairs are 11
  different recipes, not replicates of one condition, and are shown individually. Site-level and pair-level
  numbers reuse the same 23 networks and are not independent. No significance tests; results are descriptive.
- **Split-half stability** (headline probe, primary and the three baselines only): three seeded partitions of the
  2,000 probe images into halves of 1,000. A half's Gram is rebuilt as an independent construction would build it:
  with D the stored centred norms, form K = D C D on the half, double-centre it, and take
  K_ij / sqrt(K_ii K_jj) (norms clamped at 1e-12 as upstream). Walk `ea50` for the primary; the neighbour-overlap
  baseline keeps 15 neighbours. Reported per partition: Spearman between the two halves' distance matrices (same strata as in
  7), both halves' rates for quantities 3 and 4, and the share of queries whose winner changes. This is stability
  under halving this probe, not an error bar for the full-probe numbers.

## Checks

Correctness (must pass before the full run; failures stop it):

1. Each base walk P: finite, symmetric to 1e-12, non-negative, zero diagonal, row sums 1 to 1e-8 (powers have a
   non-zero diagonal and are checked for row sums only). Reported, not asserted:
   final perplexity, share of entries that underflow to zero, whether every row reached its conditional target,
   count of tied or zero-norm rows.
2. Identity and invariance: a(A, A) = 1 and Bures f(A, A) = 1 to 1e-6; relabelling both layers by the same
   permutation changes nothing; the exact permutation reference matches the mean of 2,000 sampled permutations on a
   small case to sampling error, for P and for P^2.
3. Tiny cases (N = 4 to 6) against hand-computed affinities and against a dense eigen-solver for both fidelities.
4. The GPU port of the walk rule matches the copied numpy `ea_kernel` and `knn_kernel` to 1e-9 on random Grams.
5. Inputs: for each (network, probe), shape (12, 2000, 2000), unit diagonal, labels identical across networks on a
   probe (the probe order is common), site order from DepthEmbedding's `site_names`. The stored directed
   15-neighbour sets are compared with those recomputed from the float32 Gram as sets; differences are counted
   and expected only at float32 ties.
6. Planted fixture (synthetic, frozen in `tests/test_space.py`: 2,000 points, 20 groups of 100, group centres
   N(0, 1.5^2) and unit Gaussian noise in 30 dimensions, seed 5): two Grams with the same grouping and independent
   centres and noise have `ea100` affinity above the permutation reference and above that of a Gram whose grouping
   is a random relabelling. A regression test of this fixture, not a general claim. The permutation-mean formula
   is checked separately by enumerating all 720 permutations of a 6-point case.

Hypotheses, reported whichever way they come out: the one-step `knn-1` variant separates same-site layers less
clearly than the primary; twins are nearer than other-data pairs at every site; trained-vs-untrained pairs are
the farthest type (expected from DepthEmbedding's neighbour-overlap results, which are a different quantity).

## Figures (captions state what was observed; the sentences here are what a reader should be able to say)

1. Affinity matrix, 276 x 276, ordered by site then network, `c10` probe, as excess over the permutation
   reference. "Layers at the same depth of different networks are / are not more alike than different depths of
   one network."
2. Closeness: x = site, y = same-site angle; one panel per pair type with every network pair as a thin line; on each
   panel the adjacent-step band of the networks involved and the permutation and within-class references. "Twin networks at one
   site are / are not closer than one network's neighbouring sites; this holds until site X."
3. Nearest site: for each pair type, a 12 x 12 heat map (query site by nearest site, pooled over pairs and both
   directions) with the median nearest angle per query site beside it.
4. Bars: depth identification by pair type and recipe identification by query recipe (trunk and head queries
   separately), each with its own references and each split half's value as a dot.
5. Head-to-head: quantities 1 (ratio), 3 and 4 for every variant and baseline, plus winner agreement with the
   primary. "The local walk identifies depth and recipe more / less reliably than CKA or Procrustes on the Grams."
6. Matrix: Spearman between variants in the three strata. "The picture does / does not depend on neighbourhood
   size, sparse vs dense walk, one vs two steps, square-root vs Bures."
7. Path picture: all layers in 2-D, one polyline per network, coloured by recipe; panels = classical MDS of the
   chords (share of squared distance retained printed on the panel) and the joint readout's first two coordinates.
   Any separation named in the caption is backed by full-space angles from figure 2.
8. Joint readout: eigenvalues with gaps; modes over (site, network); the table of quantity 6 with its sensitivity
   columns.
9. Neighbour composition by site: observed against the uniform-mixing share.
10. Probe sensitivity (18-network roster): quantities 1, 3 and 4 per probe, and Spearman between probes of the
    layer-by-layer angle matrices (relations between named layers; the layer vectors on different image sets are
    not comparable entry by entry).

## Stage 2 (outline; frozen in a revision of this file when the data lands, and reviewed again)

DepthEmbedding's pretrained set at 224 px (ResNet-18/50/101, ConvNeXt, ViT-S/B/L; supervised, DINO, SwAV, VICReg,
MAE, DINOv2, DINOv3, CLIP; untrained floors) on probes `c10up` and `inval`, same pipeline, sites and primary site
rule from its `pre_manifest.json`. Across architectures: quantity 2 in both directions with its angles, the target
depth range covered, and a tie-aware Kendall tau-b of the nearest-site map (undefined for a constant map, and shown
as such); special sites (pool, post-norm output, logits) handled by a rule frozen from the manifest. `c10up` has
the image ids and order of `c10`, so the 32 px ResNet-20s and the pretrained networks can be put in one space; that
comparison mixes architecture, resolution, preprocessing and training and is labelled so. Site-rule checks use the
stored check-rule Grams (channel means; mean patch token; all tokens).

## Decisions made on the owner's behalf

| Decision | Alternative |
|---|---|
| Walk = `ea100` on the centred cosine (dot product of the normalised view) | Centred but not row-normalised activations (D C D from the stored norms): a later variant |
| Stage 1 = DepthEmbedding's 23 ResNet-20s (twins, tasks, untrained, autoencoders at a fixed backbone) | CoherentModes' ResNet-20/32/56 + VGG-16 at 8 checkpoints (depth and training time): a later stage |
| "Same place" is read against the networks' own adjacent site steps | An absolute threshold on the angle; none is principled |
| Neighbourhood size as the scale (30, 100, 300) | Diffusion time on the kNN walk (kept as variants knn-2, knn-8) |
| Bures check on P^2 (positive semidefinite for any symmetric P) | On a power of the lazy walk, which adds a laziness parameter |
| The joint readout is a secondary, roster-dependent view; primary numbers never use it | Make the meta-level walk the main embedding |
| Each network built separately; no depth matching of any kind | DTW or fractional-depth alignment (not needed for these quantities) |
| Stability from seeded split halves of the probe | Bootstrap over images (needs duplicate-point handling in the kernel) |

## Work and cost

- Code: `layerspace/kernel.py` (walk rules copied from DepthEmbedding `xp/dm.py`, plus a torch port checked against
  them), `layerspace/space.py` (layer vectors, affinities, references, fidelities, baselines, joint readout),
  `layerspace/measure.py` (quantities 1-7), `tests/` (checks 1-4, 6 on synthetic data), `modal_run.py` (reads
  `crw-depth-xp-results` read-only; writes only to a new volume `crw-layerspace-results`), `site/` (static site
  with an Experiments tab, GitHub Pages).
- Launch is in two steps. **Timing pilot**: two networks (24 layers) on `c10`, every variant and baseline, exact
  fidelities, on one A10G; records seconds per walk, per 1,000 square-root affinities, per exact fidelity, peak
  memory. The full-run projection is computed from those numbers and written here before the full run.
- Known cost drivers: walks (276 layers x 4 rules on the headline; GPU port); square-root affinities (a bank of
  276 x 4M float32 = 4.4 GB per variant, one variant at a time, 38k pairs each: cheap); exact fidelities (37,950
  pairs x one 2,000 x 2,000 symmetric eigenvalue problem each, for Bures and for Procrustes: the dominant cost,
  fanned out over containers by row blocks).
- Budget: the full run goes ahead if the projection is at most $12 with exact fidelities on the headline probe and
  the split halves; if not, fidelities are rank-truncated (r = 256, with the error bound and exact recomputation of
  low-margin decisions above) to fit $12. Probe-sensitivity runs use the primary and the cheap baselines (CKA,
  neighbour overlap) only. Hard stop at $20 total including the pilot.
- Nothing on `crw-depth-xp-results` is written.
