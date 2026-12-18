# Short-horizon AIA predictions

All six frozen models used their own horizon’s training normalisation. A check on 16 model-validation cases per horizon reproduced the cached tensors and all 96 saved logits exactly. Prediction used batches of up to 16. Every source image was checked against the transfer digest when read. The ensemble is the arithmetic mean of the three uncalibrated sigmoid probabilities. No labels entered the model.

| V2 role | 3 h cases | 24 h cases |
|---|---:|---:|
| probability_calibration | 3,904 | 3,417 |
| conformal_calibration | 4,732 | 4,531 |
| policy_validation | 13,485 | 13,320 |
| retrospective_cycle25 | 44,735 | 41,101 |
| supplementary_2026 | 12,097 | 11,808 |
| **Total** | **78,953** | **74,177** |

Case IDs, source tensor rows, issue times, last observation times, roles and provisional labels were checked against both V2 manifests. All seed probabilities and ensemble means were independently recomputed from stored logits. See [the verification record](inference.json) for hashes. Individual predictions remain private.

The later SHARP inputs matched their frozen digests. All 45,403 primary and 12,159 supplementary source cases matched each horizon by sample ID, region component, issue time and all three history image paths before exclusions. Matching source records does not establish temporal independence. Keep supplementary cases separate pending boundary review.

This step generated predictions only. Calibration, policy selection, SHARP refitting, fusion and performance comparisons are outside this result.
