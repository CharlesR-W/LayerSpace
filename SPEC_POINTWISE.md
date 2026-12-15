# LayerSpace, pointwise: does the affinity say anything about loss and output disagreement? (2026-12-14)

Exploratory. Request (owner, 2026-12-14): connect the construction to something empirical that matters without
buying into its geometry, "for example loss on a given token, high-loss tokens"; language or image models; no
made-up measurements, no p-hacking. Everything below was decided on the owner's behalf. The quantities, baselines and
controls in this file were fixed before any of them was computed.

## The one new fact used

The affinity of two layers is an average over probe points. Rows of a walk sum to 1, so

    a(A, B) = (1/N) sum_i b_i(A, B),      b_i(A, B) = sum_j sqrt(P^A_ij P^B_ij)  in [0, 1].

b_i is the Bhattacharyya coefficient between point i's one-step distributions in the two layers: how far the two
layers agree about which probe points are near i. **Point angle** phi_i = arccos b_i. Nothing is added to the
construction; the layer-level angle of Stage 1 and 2 is arccos of the mean of b_i.

Three readings of b_i, all of which a per-example behavioural quantity can be compared with:

- **Disagreement between networks** d_i^l(A, B) = phi_i((A, l), (B, l)): two networks, same site.
- **Motion within a network**: step m_i^l = phi_i((A, l), (A, l+1)); distance to the output site
  f_i^l = phi_i((A, l), (A, out)).
- **Reading a function off the walk**: P has a zero diagonal, so (P g)_i = sum_j P_ij g_j is a leave-one-out
  neighbour average of any per-point quantity g (loss; indicator of sharing i's next token).

## Language models (new activations)

- **Probe**: N = 4,000 token positions, one per document, from 4,000 documents of the Pile validation split
  (`monology/pile-uncopyrighted`, `val.jsonl.zst`; held out from Pythia's training). Documents with at least 66
  tokens, in stream order. Position t uniform in [32, min(len, 256) - 2]; the context is `<|endoftext|>` + tokens
  0..t; the target is token t+1. One point per document, so no two points share a context.
- **Networks** (one tokenizer): `EleutherAI/pythia-160m-seed{1,2,3,4}` (headline: 6 seed pairs),
  `pythia-70m-seed{1,2}`, `pythia-410m-seed{1,2}`, and two untrained `pythia-160m` (random weights).
- **Sites**: residual stream after the embedding and after each block at position t (`hidden_states`, 13 for 160m),
  plus `out`: the vector sqrt(p_i) of the next-token distribution (its dot product is the Bhattacharyya coefficient
  of two predictions). Every site goes through the unchanged construction: centre over the probe, normalise rows,
  Gram, walk `ea100` (sensitivity: `ea30`).
- **Behaviour per token**: loss l_i = -log p_i(target); entropy H_i; for two networks the Jensen-Shannon divergence
  J_i(A, B) of their next-token distributions (nats) and |l_i^A - l_i^B|.

Pointwise baselines for b_i (same Grams, no walk): overlap of directed k nearest neighbours, k = 15 (the project's
baseline) and k = 100 (matched to the walk's neighbourhood size); row cosine of the doubly centred Grams (pointwise
linear CKA, the centred form of PNKA, Kolling et al. 2023). In a shared basis one would simply subtract activations;
seeds and sizes do not share one, which is the case these are for.

### Fixed analyses

L1. **Disagreement predicts disagreement.** Per seed pair and site l: Spearman over tokens of d_i^l(A, B) with
    J_i(A, B); the same for each baseline. Also partial Spearman given the pair's mean entropy and the log count of
    the current token in the probe documents; and the lift of the top decile (share of the 400 tokens with largest
    J among the 400 with largest d, over 0.1).
    *Control (generic vs pair-specific)*: d from pair (A, B) against J from the disjoint pair (C, D). If hard
    tokens are simply unstable everywhere, the mismatched correlation equals the matched one; the excess of matched
    over mismatched is what is specific to the two networks compared.
    *Control (known answers)*: B's points permuted (expected 0); untrained pair.
L2. **Disagreement and loss.** Spearman of d_i^l(A, B) with a third seed's loss l_i^C (third seed so that the
    stratifying variable is not computed from the networks compared). Mean point angle by quintile of l^C against
    site, with each quintile's own mean adjacent step as the yardstick: are seeds nearer each other on low-loss
    tokens?
L3. **Motion and loss.** Per site: Spearman of m_i^l and of f_i^l with the network's own loss and, separately, with
    another seed's loss; mean f_i^l by loss quintile against site.
L4. **Loss as a function on the walk.** Per site: R^2 and Spearman of (P l)_i against l_i (leave-one-out by
    construction). References: the untrained network's walks; a permuted loss (expected R^2 about 0); the `out`
    site (an upper reference: it is built from the prediction itself); the network's entropy H_i as a direct
    predictor of l_i; the mean loss of other points with the same current token. Cross-network: walks of A
    predicting the loss of B and J_i(A, B). Also the walk mass on points that share i's current token, next token
    and previous token, by site (a training-free reading of what the layer groups by).
L5. **The output as a place in the space.** Layer-level angle from each site to the network's own `out`, to its
    twin's `out` and to a larger network's `out`, against the permutation reference.
L6. **Sizes.** L1 on the 70m and 410m seed pairs; between sizes (70m, 160m, 410m, seed 1) with every pair of sites,
    read at the best-matching site.

Replicates: the six 160m seed pairs are shown individually; they share networks and are not independent. Tokens
are the unit for correlations; intervals are bootstrap over tokens for one pair, and the spread over pairs is shown
beside it. No significance tests. Every analysis above is reported whichever way it comes out.

## Revision after review (GPT-6.3 Astra, 2026-12-14, before any number was computed)

Adopted:

- **Two probes.** Probe A (documents from the start of the validation stream) is where anything may be looked at.
  Probe B (the next documents, disjoint) is run once with the same code; the headline numbers are quoted from B.
  The site for the headline is fixed in advance as the midpoint block (site 6 of 12 for 160m).
- **Headline in a practitioner's unit.** At the midpoint block, with an inspection budget of 400 tokens (the top
  decile by the score): how many of the 400 tokens with the largest J(A, B) each score retrieves, the walk against
  each baseline; and the same for the 400 tokens of highest third-seed loss.
- **Double difference (pair-specific control).** With four seeds A, B, C, D and a per-token quantity x of a pair:
  x_AB + x_CD - x_AC - x_BD cancels any additive effect of the token and of each single seed. Spearman of this
  contrast of d with the same contrast of J, for the three ways of pairing four seeds. This replaces
  "matched minus mismatched" as the test of pair-specificity (the mismatched correlation is still shown).
- **Null and concentration-only reference.** The zero reference shuffles the behaviour vector over tokens. The
  permuted-points control is kept but not read as a null: its expected value for row i is
  c_i = s_i^A s_i^B / (N - 1) with s_i = sum_j sqrt(P_ij), which depends on how concentrated the two rows are, and
  concentration can itself track difficulty. c_i is reported as a score in its own right ("concentration only":
  the agreement expected from the two rows' weight profiles with neighbour identities matched at random), and the
  walk's partial Spearman given c_i is reported.
- **Baselines.** PNKA on centred un-normalised activations (the published form) beside the row cosine of the doubly
  centred cosine Gram; neither averages to CKA and they are named "PNKA", not "pointwise CKA". Added: orthogonal
  Procrustes fitted on half the probe, per-token cosine on the other half (two folds; residual sites only; the
  narrower network zero-padded), the thing one would do with a linear alignment. All scores are oriented as
  dissimilarities.
- **Wording.** Partial correlations are descriptive (entropy is downstream of the representation). The last
  residual site of GPT-NeoX `hidden_states` is after the final layer norm and is labelled so. The `out` site is
  circular with respect to loss and is a reference, not a bound. A permuted loss gives negative leave-one-out R^2.
  Intervals from a bootstrap over tokens hold the walks fixed. Site 0 has identical vectors for equal current
  tokens; rows off the perplexity target and row perplexities are reported per site.
- **Probe.** Documents whose first 64 tokens repeat an earlier document's are skipped.
- **Dropped from the argument**: L5 (output as a place) and reading L6 at the best-matching site. Between sizes the
  midpoint blocks are compared; other depth curves are descriptive.

## Image models (stored Grams, no new forward passes if logits are stored)

V1. Stage 1 twins (ResNet-20, `c10` probe, 10 trained twin pairs): L1 and L2 with per-image softmax outputs
    (J_i, loss, whether the two networks' top classes differ), all 12 sites.
V2. Stage 2 supervised ImageNet networks (`inval` probe, stored classifier logits): L1 across architectures
    (ResNet-50s, ViTs, ConvNeXts), sites matched by the nearest-site map of Stage 2 or read at every pair of
    sites. Here no shared basis exists even in principle.

## Figures (reader sentences)

1. Schematic: the affinity as a mean over probe points; one token's two neighbourhoods.
2. L1: site on x, Spearman(d, J) on y, one thin line per seed pair, walk and three baselines in colour, the
   mismatched-pair control dashed. "Tokens whose neighbourhoods differ between two seeds are / are not the tokens
   on which their predictions differ, from site X on; the walk does / does not beat pointwise CKA."
3. L2: point angle against site by loss quintile. "Seeds agree more / no more on low-loss tokens."
4. L3: distance to output against site by loss quintile. "High-loss tokens settle later / no later."
5. L4: R^2 of walk-smoothed loss against site, with the references. "Loss is / is not a smooth function on the
   layer's graph, from site X."
6. L5/L6 and V1/V2 as supporting panels.

## Cost

Modal, A10G: 10 extraction units (about 2 min each), 10 walk units (14 sites, two rules, N = 4,000), about 25 pair
units (about 1 min each). Expected $2 to $3, upper bound $6 with CPU and memory billing included. Image track: reads
of stored volumes plus at most a few GPU-minutes.

## Deviations and additions after the first numbers (2026-12-14)

Everything above was fixed, and `pointwise/analyse_lm.py` frozen, before probe A was computed.  Added afterwards, and
labelled so on the page:

- `pointwise/posthoc_lm.py`: what the between-seed walk angle tracks (third-seed loss, the same at equal prediction
  entropy, entropy, in-probe copies of the current token).  Chosen after seeing L1 on probe A; descriptive only.
- `pointwise/vision_dd.py`: the double difference of L1 on the ten supervised ImageNet networks' last layers (the
  vision brief predated the review that introduced it).
- Fine-tune known-answer test (`finetune` stage of `pointwise/modal_lm.py`, `pointwise/analyse_ft.py`): fine-tune
  `pythia-160m-seed1` for 200 steps on one Pile subset and ask whether per-token scores pick out that subset's probe
  tokens.  The contrast of two fine-tunes (score(o, F1) - score(o, F2), AUC of F1's subset against F2's) was written
  before any fine-tune output existed.  `actcos` (cosine of centred residual vectors, same-basis pairs only) is a
  baseline for this test.
- Compute: another app held all 10 of the workspace's GPUs from about 16:27 to 17:00.  The confirmation probe ran in
  full on GPU once they freed (`lm-b-1`, `cfg_lm_b.json`, same models and pairs as probe A); a reduced CPU duplicate
  (`lm-b-2`) was cancelled.  The first fine-tune run (`lm-ft-1`) is invalid: the deployed coordinator predated the
  `finetune` stage, so nothing was fine-tuned.  The fine-tune test was rerun on CPU containers (`PT_DEVICE=cpu`, app
  `crw-layerspace-pt-cpu`) as `lm-ft-2` with the reduced config `cfg_lm_ft_core.json`: GitHub and PubMed fine-tunes
  at lr 1e-4 only.
- Fine-tune test, second attempt (written before it ran): `lm-ft-2` is not a valid test.  At lr 1e-4 with no
  warmup the first optimiser step raised the training loss (GitHub 1.61 to 2.00, PubMed 2.88 to 3.63) and it never
  recovered; on the probe the fine-tuned copies lost 0.6 nats on their own subset and 1.2 elsewhere.  `lm-ft-4`
  (`cfg_lm_ft_warm.json`; on CPU, since `lm-ft-3` on GPU was cancelled in the queue) repeats it with a 20-step linear warmup at lr 1e-5 and 3e-5.  A fine-tune counts as valid
  if its loss on its own subset's probe tokens falls and falls by more than on the other tokens.  The headline is
  the lower learning rate if valid, otherwise the higher; both are reported.
- Outcome of the second attempt: neither learning rate passed the rule (loss on the copy's own source rose by 0.05
  to 0.07 nats at 1e-5 and about 0.2 at 3e-5, less than on other tokens).  The models were already trained on these
  sources.  The page therefore reports the comparison as a description of where two copies with known training data
  differ (lr 1e-5 shown, 3e-5 quoted), and says the planned test did not run.
