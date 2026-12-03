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

## Stage 2: pretrained networks at 224 px (frozen 2026-12-03 after the data landed; revision 2 after review)

Inputs: DepthEmbedding's 23 pretrained networks (its `pre_manifest.json`), embedded on two probes of 2,000 images:
`inval` (a balanced 40-class subset of an ImageNet-1k validation mirror, 50 images per class: the common
ImageNet-domain probe and the headline; it is the training domain of the ImageNet-1k networks only) and `c10up`
(the CIFAR-10 probe of Stage 1 upsampled to 224 px, same image ids and order). Layers are the head-free sites of
`gram.npy` (classifier logits and CLIP's projection are stored apart and not used). Site rule as stored: flattened
activations for convnets, class token for ViTs. Site counts differ by network (10 to 39), 399 layers per probe.
The comparisons are between published training pipelines, not isolated effects of their objectives.

| Family (manifest `family`) | Networks |
|---|---|
| ResNet-50 (18 sites) | labels: `r50-sup-tv1`, `r50-sup-tv2`, `r50-sup-a1`; label-free: `r50-dino`, `r50-swav`, `r50-vicreg`; untrained: `r50-init` |
| ViT-B/16 (13 sites) | labels: `vitb-sup-deit`, `vitb-sup-augreg`; label-free on ImageNet-1k: `vitb-dino`, `vitb-mae`; other data: `vitb-clip`, `vitb-dinov3`; untrained: `vitb-init` |
| ViT-S/16 (13 sites) | `vits-sup-deit`, `vits-dino` |
| One network each | `r18-sup-tv1`, `r101-sup-tv1`, `cnxt-t-sup`, `cnxt-b-sup`, `vits-dinov2` (patch 14), `vitb-dinov2` (patch 14), `vitl-dinov2` |

There are no seed twins. ResNet-50 and ViT-B/16 are the only families with several label recipes (three pairs;
one pair) and an untrained network; those are shown as references per family, and a family without one has none.
An untrained network is a reference, not a bound. Attributes used to read results: family, architecture class
(convnet or ViT), training signal (labels, label-free, image-text, none), training data.

Readout sites: a ResNet's and a ConvNeXt's `pool` is the spatial mean of the last block; a ViT's and a ConvNeXt's
`out` is taken after the final norm. They are kept as layers and marked on every map.

Question: on these probes, do networks of different architecture, size and training pipeline pass near each other
in this space, at which depths and in the same order, and how does that compare with networks of one family
trained by different recipes?

Everything is the Stage 1 construction, unchanged: walk `ea100`, layer vector sqrt(P / N), affinity, angle, the
exact permutation reference, the exact within-class reference (on `inval`, 40 classes). Quantities:

1. **Same-site closeness within a family** (ResNet-50, ViT-B/16, ViT-S/16: the places a common site index
   exists): as Stage 1's quantity 1, per pair. Pair types, first match: untrained involved; both labels; labels vs
   label-free on ImageNet-1k; both label-free on ImageNet-1k; other data involved.
2. **Nearest-site map, every ordered pair of networks (A, B).** For each layer of A: the angle to its nearest layer
   in B, that layer's index and fractional depth (index / (sites - 1)). Per ordered pair: the map; the mean nearest
   angle; the mean of (nearest angle / A's adjacent step at that layer); tie-aware Kendall tau-b between query
   index and matched index (undefined for a constant map, shown as such); the share of B's sites that are hit, and
   the range of B's fractional depth hit. Nearness (the angle) and order (tau-b, share hit) are separate readings:
   a network visiting the same places in reverse order would have small angles and tau-b of -1.
3. **Network-level summaries (23 x 23).** (a) Symmetric mean nearest-site angle: the mean nearest angle from A to B
   averaged with that from B to A. (b) The directed versions of the mean nearest angle, tau-b and share of sites
   hit. (c) Early and late: the mean nearest angle for the queries in the first half of A's sites (index below
   sites / 2) and for those in the second half, the target unrestricted, each averaged over the two directions;
   labelled "early queries, any target depth" and "late queries, any target depth". (d) Endpoint angle: between
   the two networks' endpoints, where a network's endpoint is the site the manifest names (`pool` for ResNets,
   `out` for ViTs and ConvNeXts), always looked up by name and never by position in a filtered list; where a
   sensitivity analysis removes or lacks it, the endpoint entry is marked unavailable. Matrices are ordered by
   family and training signal.
4. **Neighbour composition**: of a layer's 5 nearest layers outside its own network, the share from the same
   family, from the same architecture class but another family, and from the other class, by fractional depth
   (five bins), against each category's share of the candidates; and the number of distinct networks among the
   five.
5. **Site-density check.** Networks have 10 to 39 sites, which changes both how near a nearest site can be and the
   adjacent-step yardstick. Quantities 2 to 4 (without the endpoint panel) are computed on all block outputs
   (stem and readouts excluded) and again on 8 block outputs per network (block indices
   round(linspace(0, blocks - 1, 8)); ResNet-18 has exactly 8 blocks), with adjacent steps recomputed on each
   chain. The density contrast is all blocks against 8 blocks; all sites against all blocks shows the effect of
   stems and readouts. Where they disagree, the all-sites result is described as a property of the stored site
   lists.
6. **Head-to-head**: quantities 1 to 3 under the baselines (arccos linear CKA; neighbour-overlap angle; exact
   Procrustes angle on `inval` only), with Spearman correlation of the 399 x 399 angle matrices in the strata all
   pairs / cross-network / cross-family, and of the 23 x 23 symmetric mean nearest-site matrices.
7. **Site-rule check**: the primary recomputed on the pooled rule (channel means for convnets, mean patch token
   for ViTs), the one rule defined for both classes. Under channel means `pool` duplicates the last block (ResNets
   and ConvNeXts), so `pool` is removed from both the stored-rule and the pooled-rule matrices for this
   comparison, leaving one common site list for the Spearman and the nearest-site summaries; the endpoint angle of
   the rule check is computed separately from each rule's stored endpoint (`pool` or `out`, which for `pool` is the
   same vector under both rules). Reported: Spearman in the same strata, quantity 3 under both rules,
   and for the pair `vitb-sup-deit` and `vitb-mae` the map under the class-token rule beside the map under the
   mean-patch rule (MAE's class token receives no direct loss in pretraining).
8. **Probe check**: quantities 1 to 3 on `c10up`; Spearman between the two probes' angle matrices and symmetric
   mean nearest-site matrices.
9. **One space with Stage 1** (labelled as mixing architecture, resolution, preprocessing and training): each of
   the 23 ResNet-20s on `c10` (sites stem to pool, the head site left out) against each pretrained network on
   `c10up`, which shares its images: the directed mean nearest angles in both directions, per network, then
   summarised by ResNet-20 recipe with both seeds' values shown. Example maps, fixed in advance: `c10-s0` to
   `r50-sup-tv1`, `c10-s0` to `vitb-sup-deit`, `in32-s0` to `r50-sup-tv1`.

**15-NN boundary-gap flag.** DepthEmbedding records, per site, the number of probe images whose 15th and 16th
nearest neighbours are within 1e-9 in cosine (`ties15`, and `ties15_<rule>` for the pooled rule). A site with any
such image is flagged and its affected share (count / 2,000) listed. The flag concerns the 15-neighbour baseline
directly and may or may not matter for the `ea100` walk, so one filtered sensitivity is always shown: quantities 2
and 3 with flagged sites removed from both queries and candidates; depth coordinates, early/late membership and
each query's adjacent-step denominator stay as in the unfiltered analysis; nearest matches, shares of sites hit
and candidate shares are recomputed over the surviving sites; an empty query half or candidate set is marked
unavailable.

Checks: Stage 1's correctness checks 1 and 2 on these inputs; per network and rule, `DONE` present and Gram shape
(number of manifest sites, 2000, 2000); probe ids and hash identical across networks on a probe; site names in
`meta.npz` equal to the manifest's. Expected, reported either way: within a family, label-recipe pairs are closer
than any pair involving the untrained network.

Figures: (1) the 399 x 399 affinity-excess matrix, networks in table order, block boundaries drawn; (2) the
23 x 23 matrices of quantity 3: symmetric and directed mean nearest-site angle, directed tau-b, directed share of
sites hit, early and late, endpoint; (3) depth-by-depth angle heat maps with both nearest paths overlaid, for these pairs,
fixed in advance: `r50-sup-tv1` with `r50-dino`; `vitb-sup-deit` with `vitb-dino`; `vitb-sup-deit` with
`vitb-mae`; `r50-sup-tv1` with `vitb-sup-deit`; `r50-sup-tv1` with `cnxt-t-sup`; `vitb-dino` with `vitb-dinov2`;
`r18-sup-tv1` with `r101-sup-tv1`; `vits-dinov2` with `vitl-dinov2`; `r50-sup-tv1` with `r50-init`; (4) same-site
closeness lines per family with that family's references; (5) neighbour composition by depth bin and distinct
networks; (6) site-density check; (7) head-to-head table and Spearman matrix; (8) rule and probe checks, with the
two MAE maps; (9) the Stage 1 link table and its three maps; (10) path picture by classical MDS with its retained
share, as an aid only.

Cost: walks for 399 layers x 2 probes x 2 rules, about 15 GPU-minutes; square-root, CKA and overlap matrices,
minutes; exact Procrustes on `inval`, 79,401 pairs, on CPU containers. Projected total about $7, hard stop $12.
Bures and kernel variants are not part of Stage 2; adding one needs a named comparison and a revised projection.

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

### Timing pilot (`pilot-20261203-051800`, 2026-12-03) and the projection for the full run

Two networks, 24 layers, one A10G per unit, no failed units. 13 s per network for 48 walks plus 12 square roots of
G; 3-5 s per square-root matrix; 45 s per rank-256 matrix. One exact fidelity took 5.0 s with a float64 SVD on the
GPU and 0.22 s from the eigenvalues of M^T M in float64, equal to 1e-8 relative; the full run uses the latter. The
rank-256 truncations keep only about half the trace (median retained share 0.51 for P^2, 0.65 for G) and differ
from the exact angles by a median of 0.25 and 0.14 rad, so truncation is not a usable shortcut here and is kept
only as a labelled comparison. Pilot spend about $0.9 (A10 at $0.000275 per second, modal.com/pricing).

Projection: headline exact fidelities 2 x 37,950 pairs x 0.25 s = 5.3 GPU-hours, about $5.2; six half-probe runs
(Procrustes only, 1,000 images) about $1; walks, matrices and the four probe-sensitivity runs about $1. Total about
$7 to $8, under the $12 rule, so every fidelity in the full run is exact.

## Deviations from the spec above (recorded as they happen)

- **Joint readout statistics (2026-12-03).** Triggered by run `c10-18-20261203-053917` (18 networks, `c10`
  probe), the first full run analysed. Numbering modes without the stationary one, its eigenvalues fall from 0.982
  (mode 1) to 0.910 (mode 11) with no gap of 0.02 (the largest is 0.0199), so the block rule of quantity 6 puts
  modes 1 to 22 in one block and does not resolve structure within it; other runs differ (on the `svhn` probe the
  rule gives blocks 1-2, 3-4 and 5-9). Block boundaries are reported per run, and each block's site and recipe
  energies are reported as specified. Added after seeing that spectrum, and labelled so on the page: post hoc
  fixed-rank diagnostics, the span of the first k non-stationary modes for k = 1, 2, 3, 5, 8. These are not
  resolved spectral blocks: a prefix that cuts a block can change by an exchange of modes k and k + 1. For each k
  the page gives its site and recipe energies, the eigengap after mode k in both operators being compared, and
  both the mean and the smallest squared cosine of the principal angles against the same-rank prefix under
  leave-one-recipe-out, the uncentred version and the kNN-5 version. The whole-block leave-one-recipe-out overlap
  of quantity 6 is reported where the block boundary exists in both rosters and recorded as unresolved otherwise.
  A prefix comparison is also marked unresolved when either operator's gap after mode k is below 1e-8 (eigensolver
  tolerance) or a restricted basis loses rank.
  Per-mode numbers are descriptive only.
- **Self-affinity tolerance (2026-12-03).** Check 2 asks for a(A, A) = 1 to 1e-6. The stored layer-by-layer
  matrices are accumulated from float32 layer vectors and miss it: the largest diagonal error is 3.7e-6 for the
  Stage 1 primary (1.7e-5 for the kNN variants) and 2.3e-5 in Stage 2. In float64 on saved walks the same check
  holds to 1e-10. The stored values are used as they are; an error of this size moves an angle by at most about
  0.007 rad near zero and far less at the angles reported.
- **How the Stage 1 headline fidelities were run (2026-12-03).** The two rank-256 comparison units were preempted
  and restarted and held up the coordinator for almost two hours, so the 46 exact-fidelity units were started
  directly, on GPU, and the 23 Procrustes units a second time on CPU containers to get around the workspace's GPU
  limit. Parts are written once and identical in definition; some pairs were computed twice.
- **Spend (2026-12-03).** Modal's billing report gives $32.03 for the app that day (A10G $14.20, CPU $8.81,
  memory $9.01), covering the pilot, Stage 1 and Stage 2. The projections above ($7 to $8 for Stage 1, $7 for
  Stage 2) counted GPU seconds only and left out the CPU and memory reserved with each container (4 to 8 cores,
  24 to 48 GiB), the restarted and duplicated units, and the eleven coordinators waiting on queued GPUs. Stage 1
  therefore went past its $12 rule and the two stages together reached their combined hard stops ($20 and $12).
