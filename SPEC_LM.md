# LayerSpace Stage 3: language models over layers and token positions (2026-12-14, revision 2 after review)

Exploratory. Request (owner, 2026-12-14): compare sequence models "using this same perspective", with token
position as a second variable beside depth; take Pythia and OLMo, feed two types of document, and build the
present embedding "over token-time and over layers simultaneously"; a viewer that shows one layer over token
positions, one token position through the layers, and ideally both at once. Probe choice left to the author; the
owner's guess was the top-k predictions of both models. Separately: the viewer should compare the local
construction (walks) with CKA-like analysis of the activations (global), for these runs and for the image runs.

Everything in SPEC.md's "Objects" carries over unchanged: Gram of centred, row-normalised activations on an
ordered probe, walk by the per-point perplexity rule, layer vector sqrt(P / N), affinity, angle, exact permutation
reference. Nothing is trained; labels and metadata are used only to read results.

**What the object can and cannot see.** At each point the activations are centred on the mean over the probe
items and each row is scaled to unit length. A change that adds the same vector to every probe item, or rescales
them all, is invisible. Every angle here is therefore a change in the *relative arrangement of the probe items*,
not the total motion of the hidden state; the companion quantity 1b reports the part that centring removes.

## Objects

- **Models**: `EleutherAI/pythia-1b` and `allenai/OLMo-1B-0724-hf`. Both have 16 blocks and width 2,048, and the
  same tokenizer on every ordinary token (50,276 of the first 50,277 vocabulary entries are identical; every
  probe and document token is asserted identical in both). The exception is the start token: `<|endoftext|>` is
  id 0 in Pythia and id 50279 in OLMo, so each model gets its own start id and only the body ids are shared.
  Float32, eval mode, no sampling.
- **Sites**: the 17 residual-stream states returned by `output_hidden_states` (site 0 = token embedding, sites
  1 to 15 = after blocks 1 to 15, site 16 = after block 16 and the final layer norm).
- **Sequence**: the model's own `<|endoftext|>` followed by the first T = 64 tokens of a document. Positions t = 1..64 are
  analysed (position 0 is the same for every input).
- **Point**: (model, site l, position t). 2 x 17 x 64 = 2,176 points per roster, all on one ordered probe, so
  all of them sit in one inner-product space and any two can be compared: across models, depth and position.
- **Two probes** (two rosters per construction; what a "probe item" is differs):
  1. **Token probe (primary, the owner's framing).** One document. The probe is N = 1,024 candidate tokens c. The
     activation of item c at (l, t) is the site-l state at position t when the model reads the true prefix
     x_<t followed by c. So the object at (l, t) is how the model arranges candidate current tokens given the
     context so far. Probe selection (the owner's top-k idea, pooled over the document so that the probe is the
     same at every position): rank every vocabulary token by min over models and positions t of its rank in the
     model's next-token distribution for position t given x_<t; take the document's own tokens first, then the
     best-ranked tokens until N = 1,024 (ties by larger maximum probability, then token id). Special tokens and
     any token not identical in both vocabularies are excluded. This is a *document-conditioned, uniformly
     weighted pool*: a token enters because one model ranked it highly at one position and then counts equally at
     every position and for both models. It is not either model's likely continuations at a given position; the
     share of each model's top-10 and top-50 and of its probability mass that the pool covers is stored per
     position and shown. No forward pass with a candidate uses a cache: each is a plain forward pass of prefix
     plus candidate, and the candidate equal to the true token is asserted to reproduce the document's own
     forward pass.
  2. **Document probe (secondary).** The probe is N = 1,024 documents of one type. The activation of item d at
     (l, t) is the site-l state at position t of document d. The object at (l, t) is how the model arranges the
     documents after reading t tokens of each.
- **Document types**: prose (English Wikipedia, `wikimedia/wikipedia` 20231101.en, article text from its start)
  and code (Python functions, `Nan-Do/code-search-net-python`, field `code`). Documents shorter than 64 tokens
  are skipped; selection is the first N passing documents of a seeded shuffle.
- **Rosters**: token probe on two prose and two code documents (`tok-prose-a`, `tok-prose-b`, `tok-code-a`,
  `tok-code-b`); document probe on prose and on code (`doc-prose`, `doc-code`). Six rosters, never pooled.
- **Geometries** (each a full pipeline giving a 2,176 x 2,176 angle matrix; ordered from local to global):
  `ea15`, `ea50` (**primary**; 5% of the probe, as `ea100` of 2,000 in Stages 1 and 2), `ea150`; then two global
  baselines: `cka` ("CKA on normalised activations": the baseline of SPEC.md, linear CKA of the centred,
  row-normalised activations, i.e. the cosine Gram doubly centred again) and `cka_raw` (conventional linear CKA of
  the centred activations, from their Gram D C D with D the stored centred norms). Angle = arccos CKA. Each CKA
  matrix is also a Gram of unit vectors, so every layout applies to it unchanged. `cka_raw` is added to the image
  rosters too (and `cka` to the joint roster, which had none).

## Question and measured quantities

How do two separately trained language models move through this space along depth and along token position,
and does the answer depend on whether layers are compared by local walks or by whole Grams?

1. **Steps.** For every model and cell: the layer step theta((l, t), (l+1, t)) and the token step
   theta((l, t), (l, t+1)). Read: where the arrangement of the probe items changes with depth, where with
   position. Also the cosine, in the full space, between the two step chords at each cell
   (z(l+1, t) - z(l, t) against z(l, t+1) - z(l, t), from affinities alone; undefined where a step is zero):
   whether depth and position are separate directions is read from this, not from a layout.
   **1b (companion).** The same two steps for the probe mean that centring removes: the norm of the change in the
   mean activation over probe items, divided by the within-probe RMS spread.
2. **Cross-model angle.** theta((A, l, t), (B, l, t)) for every cell, against the two models' own steps at that
   cell and the exact permutation reference. Summary: its ratio to the mean adjacent layer step, as in Stage 1.
3. **Depth correspondence.** For each (A, l, t): the site of the nearest B point at the same t (and tau-b of that
   map with l); the same with t free (does the nearest B point sit at the same position?). Points that coincide
   (angle below 1e-3; site 0 of the token probe by construction) are one state: they are collapsed before any
   nearest-point search or layout, and a winner that is a collapsed group has no position ("unresolved").
4. **Position versus depth.** For each point, of its 10 nearest points in the other model: the mean absolute
   offset in site and in position, against the offsets of a uniform draw.
5. **Local versus global.** For each pair of geometries: Spearman of the angle matrices over point pairs, in
   strata (same model same site; same model same position; cross-model); per point, the overlap of its 10 nearest
   points under the two geometries; quantities 1 to 4 under each geometry side by side.
6. **Layouts** for the viewer, per roster and geometry: PCA (exact), stress MDS, UMAP, in 2 and 3 dimensions,
   scored against the full-space angles as in `analyse_embed.py`.
7. **Position-specific probe (check on the owner's suggestion).** Token-probe rosters only. At each t, restrict
   the probe to the 128 candidates *of the pool* best ranked at that t (min over the two models), rebuild every
   Gram on that subset (re-centred from the stored norms, as the split-half rule of SPEC.md), walks `ea13`, and
   take the 34 x 34 angle matrix at fixed t. The same is done for two random 128-subsets of the pool under the
   same rule, so that selection is separated from subset size and perplexity: reported are Spearman over pairs of
   top-subset against random-subset, random against random, and each against the fixed-probe block. Cross-position
   comparisons do not exist under this probe. A locally top-ranked token outside the pool is not in the subset;
   coverage is reported with the result.

Varies: model, site, position, document (token probe), document type, geometry. Fixed: tokenizer, T, N, the
ordered probe within a roster. Replicates: two documents per type for the token probe, shown separately; one
probe sample per type for the document probe (no replicate; stated on the page). No significance tests.

## Controls with known answers

- **Site 0 of the token probe is context-free** in both models (rotary positions, no additive position
  embedding): the activation of candidate c is its embedding at every t, so all 64 points of a model at site 0
  must coincide (angle 0 up to float error). Asserted to 1e-3 rad before anything is published, and the site-0
  activations are compared with the raw embedding lookup.
- **Self-affinity** a(X, X) = 1; the permutation reference is exact; cross-model affinities are shown as a signed
  excess over it.
- **Document probe, early positions**: documents sharing their first tokens are exact duplicates at small t, so
  walks there have rows that cannot reach the target perplexity, or reach it by ordering float noise among
  duplicates. This can happen at site 0 at any position (documents sharing the current token). The share of rows
  with an exact duplicate is stored per point; points above 5% are marked **off target** in every figure and
  left out of summaries. Nothing is silently dropped.
- The existing walk checks (finite, symmetric, zero diagonal, rows sum to 1) are asserted for every point.

## Figures (the sentence is what a reader should be able to say)

1. **The sheet map** (interactive, the page's main figure): each model's 17 x 64 grid drawn as a sheet in the
   chosen layout, grid lines along depth and along position; modes "one site over positions", "one position
   through depth", "whole sheet"; site and position sliders per model; colour by site, position, model or
   cross-model angle; geometry switch (walk / CKA) and a side-by-side mode. "Each model sweeps a sheet, and the
   two models' sheets (do or do not) lie together." A visual guide only: claims about directions come from
   quantity 1.
2. **Step heatmaps**: site x position, layer step, token step and the cosine between them, per model. "The
   arrangement of the candidates changes more per block than per added prefix token" (or the reverse, and where).
3. **Cross-model heatmap**: site x position, angle and ratio to the adjacent layer step. "The two models are
   closest at these depths and positions."
4. **Depth-correspondence map**: for each site of A, the distribution over t of the nearest site in B.
5. **Local versus global**: the same heatmaps under walk and under CKA side by side; scatter of walk angle
   against CKA angle over point pairs by stratum; per-point neighbour overlap on the grid. "CKA and the walk agree
   here and disagree there."
6. **Image runs**: the existing layer map gains the geometry switch (walk / CKA / the other stored variants),
   side-by-side mode, a neighbour-agreement colouring and the same scatter.

## Decisions made on the owner's behalf

| Decision | Alternative |
|---|---|
| Probe fixed along the document (pooled top-k), so positions are comparable | A different top-k probe at each position: only same-position comparisons exist; run as check 7 |
| Token probe primary, document probe secondary | Document probe only (the direct analogue of image probes, but the object is about documents, not about the current token) |
| OLMo-1B-0724 (same tokenizer as Pythia) | OLMo 2 (different tokenizer: positions would not align) |
| N = 1,024, T = 64, `ea50` | N = 2,000 as in Stages 1 and 2: 4x the memory per point for 2,176 points |
| Prose versus code | Two registers of prose |
| No untrained model | A random-init Pythia as a third sheet (+50% compute); a follow-up if the scale of the cross-model angle is unclear |

## Work and cost

Modal app `crw-layerspace`, A10G. Units: `lm_grams` (roster x model: 12; forward passes and 1,088 Grams each),
`walks` (roster x model: 12; statistics of 3 rules x 1,088 walks, the walks themselves are not stored),
`space_unit` (roster x geometry: 30; rebuilds each walk from the Gram), `lm_local` (token-probe roster: 4). Pilot
first at full probe size (T = 4, N = 1,024, one roster of each probe kind) to time every stage; the full launch
is gated on the cost projected from it. Prior projection: about 6 GPU-hours, $8 to $10. Grams are stored on
`crw-layerspace-results:/lm/<run>/embed/` (about 9 GB per roster) so later variants need no forward passes.

Comparisons between prose and code rosters are descriptive: both the context and the probe differ.

## Deviations (2026-12-14, run `lm-20261214-131136`)

- **Backbone-only forward passes.** The first Gram stage failed on all 12 units: 9 ran out of GPU memory (the
  language-model head computed vocabulary logits for every batch, and the document branch kept all hidden states on the
  GPU) and 3 hit a volume reload with the roster file still open. `modal_lm.py` now runs `model.base_model` only, in
  batches of 128, moves the document branch's hidden states to the CPU per batch, and loads roster files eagerly. The
  run was resumed under the same id (the pipeline skips finished units); no unit of the published run failed.
- **Three geometries have layouts and stored angle matrices**, not two: the primary walk, unit-length CKA and
  raw-activation CKA. Unit-length CKA shares the walk's cosine table and drops only the neighbour graph, so it is the
  comparison that isolates local against global; raw-activation CKA also keeps activation lengths.
- **Cost.** $7.17 on Modal for the day (pilot, failed attempt, resumed run and five CKA units for the image rosters),
  against a projection of $8 to $10. Setup queued 25 minutes behind another app's GPU jobs in the same workspace.
- **Not run:** an untrained-model control, and more than one checkpoint or seed per model.
- Added after the run (not in the plan): `analyse_lm.py --long-inputs`, the share of each reading's summed squared activation
  length held by its longest probe input. It was added to explain flat bands in the raw-activation CKA angles: in OLMo-1B's layers
  2 to 15 one candidate token holds a median 19% to 95% of that length (Pythia-1B at most 0.2%), so raw-activation CKA there
  compares mostly one input. The walk and unit-length CKA divide lengths out and are not affected in this way.
