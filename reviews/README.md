# Reviews

## 2026-12-03: pilot spec, three rounds, GPT-6.2 Astra (high effort)

Author: Claude Fable 5.2. Reviewer: one GPT-6.2 Astra agent, resumed for each round, told the owner's fixed
commitments and not steered.

- Round 1 (revision 1): 18 material objections, 2 minor. The main ones: the Bures angle as written exceeded 1 on
  identical inputs (missing normalisation); the permutation "floor" is a mean, not a bound, and has an exact
  formula; site and twin retrieval measure identifiability, not closeness; pair types overlapped; chance levels
  were wrong (within-one is 34/144; uniform mixing puts 264 of 275 neighbours in other networks); half-probe Grams
  must be re-centred from the stored norms; 15 network-probe cells assumed by the spec do not exist upstream; the
  exact Procrustes baseline dominates compute and was not costed. All taken.
- Round 2 (revision 2): 8 material, 3 minor, all definitional: same seed does not imply the same initial trunk;
  references must come from each panel's actual lists; shuffled-twin reference by perfect matchings; within-class
  reference renamed and made exact; a correct certification rule for retrieval under rank truncation; clip only
  negative eigenvalues; overlap baseline as an angle; eigenspace statistics per block. All taken.
- Round 3 (revision 3): 1 material (a must-pass test asserted that one random relabelling sits at an expectation),
  3 minor. All taken in revision 4 with the reviewer's own smallest fixes; revision 4 was not sent for a fourth
  read. The reviewer's closing line on revision 3: "No material objection remains to the primary estimator or the
  revised retrieval certification rule."

Two choices the reviewer flagged as the owner's: what separation counts as "the same place" (the spec uses the
networks' own adjacent site steps as the yardstick) and whether a jointly built meta-level map is acceptable as a
secondary readout (the spec labels it secondary and roster-dependent).

## 2026-12-03: Stage 2 protocol and the joint-readout deviation, two rounds, same reviewer

- Round 1: 9 material, 2 minor. The mean nearest-site angle measures nearness, not order, so tau-b and the share
  of target sites hit are reported for every pair; unequal site density biases both the nearest angle and its
  yardstick (a density check was added); early/late and the pooled-rule comparison were not well defined
  (ConvNeXt `pool` is also a duplicate under channel means); ViT-S/16 is a family of two; the Stage 1 link is per
  network and head-free; the fragility flag is a 15-NN boundary-gap flag; the deviation overstated one run's
  spectrum as a property of the method. All taken.
- Round 2: 1 material (the endpoint must be looked up by name so a sensitivity analysis cannot silently replace
  it), 4 minor. All taken with the reviewer's own fixes; not sent for a third read. The Stage 2 matrices were
  already computing during both rounds; the reviewer confirmed its points change summaries, not matrices.

## 2026-12-14: Stage 3 (language models over sites and token positions), one round, GPT-6.2 Sol

Sent `SPEC_LM.md` revision 1 and `modal_lm.py` before any run. Verdict: needs revision, not redesign. Six
findings, all taken in revision 2:

- The start token was one shared id, but `<|endoftext|>` is id 0 in Pythia and 50279 in OLMo (id 0 in OLMo is
  another token). Each model now prepends its own.
- The pooled token probe is a document-conditioned, uniformly weighted pool, not either model's next-token
  distribution at a position; it is now described as such, its probability coverage is reported per position, and a
  position-specific subset is compared with random subsets of the same size (quantity 7).
- Centring and row normalisation remove the probe-mean shift and the activation scale from both the walk and the
  unit-length CKA; a conventional raw-activation CKA (`cka_raw`) and a mean-shift companion were added.
- Site 0 of the token probe is 64 coincident points; they are collapsed to one state before nearest-point searches
  and layouts, and a neighbour that is a site-0 state has no position.
- A 2-D or 3-D sheet cannot show that the depth step and the token step are different directions; the cosine
  between the two step chords is measured in the full space instead.
- Document-probe points with many duplicate rows (shared prefixes) are flagged off target rather than read.

Also taken: walks are not stored (27 GB per roster otherwise) and the pilot runs at full probe size. Revision 2 was
not sent for a second read (projected spend under $10).

## Stage 3b: six sheets, cross-tokenizer probe, calibration (`SPEC_LM2.md`), 2026-12-14

Sent before any code (projected spend $15 to $25) to GPT-6.3 Astra. Verdict: revise before launch. Three blockers, all taken:
Mamba's hidden-state list has no embedding entry (indexing fixed, library pinned, checks added); right padding changes
Mamba's cached state (rows grouped by exact length, fresh cache per batch); loading every model at once and holding the
geometry bank on the GPU do not fit (sequential loading, bank in main memory, full-size benchmark in the pilot, analysis
on Modal). Should-fix items taken: forced-token continuation measured against natural tokenization; the checkbox named a
clipped permutation-mean correction with the percentile form kept separate; statistics over a maximum recomputed under
each shared permutation; calibrated layouts by dissimilarity only; K1 to K3 reported separately with the Mamba pair left
out of independent-model summaries. Not taken: re-estimating the state sheet's two weights on each half probe (kept at
the full-probe weights, stated in the spec). The spec's "Revisions after review" section lists each change.
