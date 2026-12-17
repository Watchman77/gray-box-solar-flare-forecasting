# Gray-Box short-horizon training and replay

University workstation run, 17 December 2026. Training used source revision `b6bf633`, the V2 case splits and separate training-only normalisation for each horizon. All six saved models passed replay on their own model-selection cases.

## Model selection

| Horizon | Seed | Epochs | Best epoch | Selection log loss | Exact logits | Maximum absolute difference |
|---|---:|---:|---:|---:|---:|---:|
| 24h | 17 | 6 | 2 | 0.21490547 | 4,441 / 4,441 | 0 |
| 24h | 29 | 5 | 1 | 0.22251924 | 4,441 / 4,441 | 0 |
| 24h | 43 | 5 | 1 | 0.22506837 | 4,441 / 4,441 | 0 |
| 3h | 17 | 12 | 8 | 0.06514920 | 4,729 / 4,729 | 0 |
| 3h | 29 | 12 | 8 | 0.06015681 | 4,729 / 4,729 | 0 |
| 3h | 43 | 8 | 4 | 0.06414253 | 4,729 / 4,729 | 0 |

Replay compared 27,510 predictions across six models. Each seed used the same ordered cases within its horizon. The comparison required identical case IDs and labels, unchanged model buffers, and an absolute logit difference no greater than 1e-6 plus 1e-5 times the absolute saved logit. Training used seeds 17, 29 and 43, batches of 16, patience of four epochs and a cap of 20 epochs. Local float32 tensors used the same training-fit transformations as the raw-image loader.

## Image integrity

All 92,157 unique images (506,600,014,506 bytes) matched their transfer SHA-256 digests and passed sample identity, channel order, shape and finite-value checks. The later evaluation periods use 65,970 unique images. The combined count includes calibration and policy validation. Image sets can overlap between roles and horizons.

## Interpretation

These are retrospective selection losses from provisional labels. They do not measure performance on later periods. Image integrity does not establish operational availability, event completeness or independence across active regions. The supplementary 2026 boundary requires a separate overlap check. No fusion, calibration, threshold fitting or later-period scoring was performed in this step.

## Reproduction

The companion JSON records hashes, counts and replay differences. With the private V2 manifests restored under `outputs/short_v2`, run `python scripts/verify_short_v2_replay.py PATH_TO_SCHOOL_OUTPUTS` from the repository root. The verifier checks stored comparisons without rerunning the neural networks. The private recovery package includes the original run scripts, notebook and per-case comparisons.
