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
