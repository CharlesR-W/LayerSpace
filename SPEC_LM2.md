# LayerSpace Stage 3b: six sheets, a cross-tokenizer probe, and calibration (2026-12-14)

Exploratory extension of `SPEC_LM.md` (Stage 3), which stays the definition of the objects. Requests (owner, 2026-12-14):
"can we add a comparable Gemma and/or qwen model?"; "did you do the debiasing things like suggested in the Groger paper on the
Aristotelian representation hypothesis? You can make this a checkbox"; "I do expect that local geometry should matter more ...
willing to poke about a bit to figure out when the graph outperforms CKA ... within the bounds of what is sensible and honest and
exploratory, not misrepresentative"; "Also Mamba while we're at it (separately do one including the hidden state vs solely the
activations)"; and the page becomes a second viewer tab, "Viewer (LLMs)", beside "Viewer (Image models)".

## Sheets (a sheet = one model read one way; 17 sites x 64 positions each)

| key | model | blocks, width | tokenizer | start token |
|---|---|---|---|---|
| `pythia-1b` | `EleutherAI/pythia-1b` | 16, 2,048 | GPT-NeoX BPE | `<\|endoftext\|>` |
| `olmo-1b` | `allenai/OLMo-1B-0724-hf` | 16, 2,048 | same strings, own start id | `<\|endoftext\|>` |
| `gemma-1b` | `google/gemma-3-1b-pt` (pretrained, not chat-tuned; loaded from the ungated copy `unsloth/gemma-3-1b-pt`) | 26, 1,152 | SentencePiece, 262k | `<bos>` |
| `qwen-1.7b` | `Qwen/Qwen3-1.7B-Base` | 28, 2,048 | Qwen BPE, 152k | `<\|endoftext\|>`, prepended by us (its tokenizer adds none) |
| `mamba-1.4b` | `state-spaces/mamba-1.4b-hf`, residual stream | 48, 2,048 | GPT-NeoX BPE | `<\|endoftext\|>` |
| `mamba-1.4b-state` | the same forward passes, residual stream joined with the block's recurrent state | | | |

- **Sites.** Every model is read at 17 sites at equal fractions of its depth: site l is after block round(l * B / 16) of B blocks
  (round half up), site 0 the token embedding, site 16 after the last block and the final norm. For the two 16-block models this is
  every block, as in Stage 3. A "layer step" is therefore 1/16 of the depth: 1 block (Pythia, OLMo), 1 or 2 (Gemma, Qwen), 3 (Mamba).
- **Mamba's recurrent state.** In a Mamba block the only thing carried from one token to the next is the selective state-space state
  h_t (4,096 x 16 numbers per block in this model) and a 3-token convolution buffer. `mamba-1.4b-state` at site l >= 1 is the
  concatenation of the residual stream after block b_l with h_t of block b_l, each part divided by its root-mean-square centred length
  over the probe at that point, so both parts weigh the same (equivalently: Gram = G_act / tr G_act + G_state / tr G_state, then
  cosine-normalised). Site 0 has no state and equals `mamba-1.4b` site 0. The convolution buffer is left out (it is a copy of
  recent activations). Alternative not run: the state alone.

## The probe across tokenizers

Positions are positions in the text, defined by the reference tokenizer (Pythia's): position t ends where the document's t-th
reference token ends. Prefix_t is the text of the first t - 1 reference tokens.

- **Shared candidates.** A reference token c with string s is *usable* if s is a single token in every tokenizer and appending that
  token after an ordinary token decodes to the same text in every tokenizer (checked by decoding). Only usable tokens can be
  candidates. Measured before the run: 39,730 of the reference tokenizer's 49,767 distinct token strings are shared by all five
  tokenizers (Gemma has 45,218 of them, Qwen 40,360). Not shared: most numbers (Qwen splits digits) and runs of spaces used for
  code indentation.
- **Token probe.** For model M, candidate c, position t: input = start_M + tokenize_M(prefix_t) + [token_M(s_c)], read at the last
  position. For the three reference-tokenizer models this is exactly Stage 3's input. The token-probe documents are the first two
  accepted documents of the seeded shuffle, as in Stage 3; a document token that is not a shared candidate is simply not in the
  pool (counted per roster). The pool of N = 1,024 candidates: the
  document's own tokens, then usable tokens by best rank (minimum over the five models and 64 positions of the token's rank among
  usable tokens in the model's next-token distribution after start_M + tokenize_M(prefix_t)); ties as in Stage 3.
- **Document probe.** Item d at (l, t) = site l at the last position of start_M + tokenize_M(text of d's first t reference tokens).
  Computed as 64 prefix passes for every model. Attention models: padding on the right under a mask, read at the last real token.
  Mamba: never padded (padding would enter the recurrent state); rows are grouped by exact length and each batch starts from a
  fresh state. A document is accepted if every prefix is valid text, survives encoding and decoding in every tokenizer, and is
  tokenized identically by the tokenizers that share the reference vocabulary; acceptance counts by reason are stored.
- All six sheets of a roster share one ordered probe, so any two points compare. New run, new documents and pool: Stage 3's numbers
  for Pythia and OLMo are replaced by this run's, not mixed with it.
- Checks: for reference-tokenizer models the candidate equal to the true token reproduces the plain forward pass (asserted, as
  before); site 0 equals the embedding lookup up to one scalar (asserted); decoded input text equals prefix + candidate string for
  every model (asserted on every position for a sample of candidates); number of usable tokens and each model's coverage stored.

## Geometries

`ea15`, `ea50` (primary), `ea150`; `knn` (new: mutual 15-nearest-neighbour overlap, the local measure of Groger et al., who use
k = 10; here 15 because the pipeline stores 15); `cka` (unit-length CKA); `cka_raw`. All are inner products of unit vectors.

## Calibration against the permutation null (the "checkbox")

Groger, Wen and Brbic (2026, arXiv 2602.14486): a similarity s(X, Y) on n samples has a positive value even for unrelated
representations, growing with dimension over n; and a maximum over many layer pairs grows with the number of layers. Their fix:
permute the rows of Y (K = 200 times), take tau = the 95th percentile of the permuted scores, and report
s_cal = max((s - tau) / (1 - tau), 0); for a maximum over layer pairs, apply one permutation to all layers of B and calibrate the
maximum against the permuted maxima.

What Stage 3 had: the exact permutation mean of the walk affinity, shown only on the cross-model grid. No calibration of CKA, of the
maps, of nearest-neighbour lists, or of any maximum over layers.

What this stage does:
1. **Exact null mean for every pair, every geometry.** Walks: `perm_reference` (SPEC.md). CKA of centred Grams:
   E_perm = tr(G_A) tr(G_B) / ((n - 1) |G_A| |G_B|). Mutual k-NN: k / (n - 1). Calibrated score
   s_cal = max((s - E) / (1 - E), 0), calibrated angle = arccos s_cal. This is the paper's "ARI-style" variant (its Appendix E.3),
   chosen because it is exact for all 21 million point pairs per roster; the paper's main variant uses the 95th percentile.
2. **Monte Carlo check of the paper's variant** (unit `lm_null`, per roster and geometry): on a subsample of points (every sheet,
   all 17 sites, 8 positions: 816 points), K = 200 shared permutations. Stored: per pair the Monte Carlo mean (must agree with the
   exact mean), standard deviation and tau_0.05; the aggregation-aware threshold for "nearest site of B at the same position"
   (maximum over 17 sites). Reported: how far tau_0.05 sits above the exact mean, and how many nearest-site answers change. If the
   gap is not negligible the percentile variant becomes the default and the page says so.
3. **Viewer.** A "calibrated" checkbox switches every angle (map colouring, nearest lists, grids, scatter) between raw and
   calibrated; layouts are recomputed on calibrated angles. Calibration does not address one input dominating a Gram (the
   OLMo finding): that is stated.

## When does the graph do better than CKA? (criteria fixed here, before the run)

No ground truth exists for "the right similarity", so three checks with known or near-known answers, each reported for every
geometry, raw and calibrated, per roster and per ordered sheet pair, with nothing selected after the fact:

- **K1 same-position retrieval.** For a point (A, l, t), its nearest point among all points of sheet B: share with t' = t (and
  with |t' - t| <= 1). Both models read the same text up to t, so the same position is the known match. Chance 1/64. Site 0 of the
  token probe (context-free by construction) and off-target points are excluded as queries and as answers.
- **K2 depth order.** Kendall tau-b between l and the site of B's nearest point at the same t (Stage 3's quantity 3), and the
  aggregation-aware calibrated version from the null unit.
- **K3 probe reliability.** The 1,024 probe items split into two random halves; the geometry rebuilt on each half (walk
  perplexity halved; mutual k-NN with k = 8); Spearman between the two halves' angle matrices over point pairs of the null unit's
  subsample. A measure that changes when the probe sample changes is measuring the sample.
- Read with: where (probe kind, document type, sheet pair, depth) each geometry does better, and by how much. Reported as found,
  including if CKA wins.

## Outputs for the viewer (`analyse_lm.py`)

Per roster: `<roster>.json` (sheets, per-sheet step grids per geometry and calibration, criteria K1 to K3, null-check summary,
per-point null statistics), `<roster>.<geom>.lay.json` (joint layouts of all six sheets, raw and calibrated, for `ea50`, `cka`,
`cka_raw`), `<roster>.<a>~<b>.json` (per unordered sheet pair: cross-model grids, nearest sites, neighbour agreement, in Stage 3's
two-model format), `<roster>.<geom>.<a>~<b>.u8` (exact angle blocks, fetched for the chosen sheets only). The viewer draws any
subset of the six sheets and compares a chosen pair.

## Decisions made on the owner's behalf

| Decision | Alternative |
|---|---|
| Gemma 3 1B and Qwen3 1.7B base models, Mamba 1.4B | Gemma 2 2B (2.6B parameters); Qwen2.5 1.5B; Mamba 790M (closer in parameters, narrower) |
| Gemma weights from the ungated `unsloth` copy (the account has not accepted Google's licence gate) | Accept the gate on the owner's account and load `google/gemma-3-1b-pt` |
| 17 sites at equal depth fractions for deeper models | Every block: 27 to 49 sites per model, about 3x the points and storage |
| Mamba "+state" = balanced concatenation with the residual stream | The state alone; the state plus the convolution buffer |
| Candidates restricted to strings that are one token in every tokenizer | Per-model candidate sets (probe items would no longer be the same objects) |
| `<\|endoftext\|>` prepended for Qwen | No start token (the first document token would have no left context in Qwen only) |
| Exact-mean calibration everywhere, percentile variant checked on a subsample | Percentile calibration for all pairs: about 200 times the geometry stage |
| Re-run Pythia and OLMo on the new probe | Subset Stage 3's Grams to the usable candidates (unequal N per roster) |

## Work and cost

Units per roster: Gram units for 5 models (Mamba writes two sheets), walks for 6 sheets, 6 geometry units over 6,528 points, one
null unit, one local unit (token rosters). Pilot at T = 4 on two rosters first, to time stages and check every model loads and the
checks pass. Projection from Stage 3 ($7.17 for two sheets including a failed attempt): $15 to $25, 2 to 3 hours of wall-clock.
Launch of the full run is gated on the pilot's projection staying under $25.

## Revisions after review (2026-12-14, before any GPU work)

Review by GPT-6.3 Astra (`reviews/README.md`); verdict "revise before launch". Changes made:

- **Mamba reading.** The library's hidden-state list for Mamba has no embedding entry: site 0 is the embedding lookup, the site after
  block b is entry b - 1, site 16 is the output after the final norm, and the state of block b is the cache's entry b - 1 after a
  pass with a fresh cache. Library pinned (`transformers` 4.57.3). Checked in every Mamba unit: a batch against single rows, and
  one step from the cache against the plain pass (recorded).
- **Memory and time.** Models are loaded one at a time; Mamba runs at batch 64; the geometry unit holds its 6,528 unit vectors in
  main memory (25.5 GiB) and is benchmarked at full size in the pilot, with forward passes at lengths 5, 33 and 65. The analysis
  runs on Modal, not on the 8 GB machine.
- **Forced continuation.** Appending the candidate's token is not always how the tokenizer would read "prefix + candidate". The
  forced input stays the definition; per model and position the share of candidates for which the two agree is stored and shown.
  Start tokens are prepended by hand, special tokens are never added by the tokenizer, decoding uses no clean-up, and the decoded
  text of every input is asserted to equal start + prefix + candidate.
- **Calibration wording.** The checkbox is the *clipped permutation-mean correction*, max((s - E) / (1 - E), 0); the paper's
  Appendix E.3 form is the same without the clip. The percentile form (tau_0.05) is reported separately, from the null unit, and
  is never mixed into the exact-mean numbers.
- **Aggregation.** A calibration applied to a maximum cannot change which site attains it. So under each shared permutation the
  whole statistic is recomputed: the nearest-site map and its Kendall tau (K2), same-position retrieval (K1), and the largest
  affinity over all site pairs of two sheets. The observed statistic is then placed in its permutation distribution.
- **Calibrated angles are not a metric.** Negative eigenvalue mass of the calibrated affinity matrix is reported; calibrated layouts
  use the dissimilarities directly (UMAP, MDS), never PCA; no claim about directions of steps is made on calibrated values.
- **Reading K1 to K3.** The three checks measure different things and are not combined into a winner. The two Mamba sheets share
  their forward passes and are left out of summaries over independent models. Chance levels are computed from the eligible
  answers. Results are stratified by sheet pair and depth band. The primary comparison is `ea50` against unit-length CKA. K1 is
  also reported within one position either side.
- **State sheet.** Described as "residual stream and recurrent state at equal total centred energy, convolution memory left out".
  Deviation kept: in the split-half rebuild the two parts keep the weights estimated on the full probe.
- **Viewer data.** Exact angle blocks for every second position (32 of 64) in three geometries, to keep the site's data near
  100 MB; grids and K1 to K3 use all 64 positions.

## Revisions after the pilot (2026-12-14, before the full run)

- **Site 0 is never an answer in the null unit**, in every roster. In the token probe it is one point repeated at every position;
  in the document probe it is the token embedding, where most rows repeat. Before the pilot this exclusion applied to token
  rosters only.
- **The null unit also stores the three per-permutation statistics on corrected affinities** (correction applied before the
  nearest point is taken, because the permutation mean depends on the candidate and can change which point is nearest), and each
  half's own sums, so the split-half check can be corrected with the half's own permutation mean.
- **Tokenizers.** OLMo and Mamba hold nearly every Pythia vocabulary string (49,766 and 49,767 of 49,767) but a few ids differ, so
  they are re-tokenized like Gemma and Qwen; the single-pass check on document rosters therefore runs for Pythia only.
- **Raw-activation CKA and the Monte Carlo null.** Where one probe item holds most of a layer's length, 200 permutations rarely
  sample the permutations that matter, and the Monte Carlo mean and the 95th percentile sit far below the exact mean. The exact
  mean is the one used for the correction; the page reports the gap.
