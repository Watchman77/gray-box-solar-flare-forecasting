# Adaptive fusion, image checks and magnetic-state monitoring

**Keep SHARP as the reference model for both horizons.** The 3h adaptive blend showed a small Cycle 25 improvement that reversed in supplementary 2026. The 24h fit gave AIA zero weight throughout. Use timestamps and frame identity to block stale inputs. Keep magnetic distance and image distribution warnings visible for review.

This is an exploratory replay with provisional regional M/X labels. Later outcomes had already been inspected. A case is a forecast window. Several windows can refer to one flare. All comparisons use identical cases within each period and horizon. The supplementary sample ends on 17 August 2026.

## 1. Adaptive fusion

Lower Brier scores are better. Equal fusion averages raw probabilities and then applies its earlier calibration. Adaptive fusion mixes the separately calibrated branches. Checked fusion falls back to SHARP on a failed image check. The last column repeats the adaptive weight fit after excluding flagged policy cases, with the same checks at evaluation.

| Period | Horizon | Cases | SHARP | Equal fusion | Adaptive | Checked adaptive | Refit after exclusions |
|---|---|---|---|---|---|---|---|
| Cycle 25 | 3h | 44,735 | 0.00737416 | 0.00775858 | 0.00735444 | 0.00735484 | 0.00736942 |
| Cycle 25 | 24h | 41,101 | 0.03666685 | 0.03879467 | 0.03666685 | 0.03666685 | 0.03666685 |
| 2026 | 3h | 12,097 | 0.01141230 | 0.01147133 | 0.01144386 | 0.01144386 | 0.01141791 |
| 2026 | 24h | 11,808 | 0.03948000 | 0.04046649 | 0.03948000 | 0.03948000 | 0.03948000 |

| Period | Horizon | Mean AIA weight before checks | Checked minus SHARP | Paired 95% interval | Checked hits / false alerts | SHARP hits / false alerts |
|---|---|---|---|---|---|---|
| Cycle 25 | 3h | 1.60% | -0.00001932 | [-0.00003719, +0.00000006] | 267 / 6911 | 268 / 6995 |
| Cycle 25 | 24h | 0.00% | +0.00000000 | [+0.00000000, +0.00000000] | 1288 / 5121 | 1288 / 5121 |
| 2026 | 3h | 2.37% | +0.00003156 | [-0.00003909, +0.00011558] | 75 / 846 | 77 / 903 |
| 2026 | 24h | 0.00% | +0.00000000 | [+0.00000000, +0.00000000] | 206 / 688 | 206 / 688 |

Intervals resample region components together in 2,000 paired draws with seed 2718. They condition on fitted models and rules. They omit model selection uncertainty, temporal dependence across regions and multiple testing. Alarm thresholds maximise true skill on the earlier policy role, preferring the higher threshold on ties. No operating cost ratio was assumed.

### Weight stability

Two median splits on July 2015 through December 2019 policy cases define four groups per horizon. The first split uses absolute calibrated branch disagreement. The second uses the population standard deviation of the three raw AIA seed probabilities. Within a group the fit minimises summed squared error plus 0.25 times the squared AIA weight, constrained to [0,1]. This exploratory penalty favours SHARP when evidence is sparse. A separate constant-weight fit without the penalty selected SHARP alone for both horizons.

| Horizon | Gap / AIA spread | Policy windows | Positive | AIA weight | Refit weight | Region resampling interval |
|---|---|---|---|---|---|---|
| 3h | Low / low | 6,113 | 2 | 0.768% | 0.771% | [0.0%, 2.5%] |
| 3h | Low / high | 630 | 0 | 0.012% | 0.012% | [0.0%, 0.1%] |
| 3h | High / low | 630 | 2 | 12.963% | 2.679% | [0.0%, 41.6%] |
| 3h | High / high | 6,112 | 43 | 0.000% | 0.000% | [0.0%, 22.9%] |
| 24h | Low / low | 5,578 | 7 | 0.000% | 0.000% | [0.0%, 15.7%] |
| 24h | Low / high | 1,083 | 5 | 0.000% | 0.000% | [0.0%, 11.0%] |
| 24h | High / low | 1,083 | 33 | 0.000% | 0.000% | [0.0%, 73.7%] |
| 24h | High / high | 5,576 | 126 | 0.000% | 0.000% | [0.0%, 23.7%] |

The 3h high-disagreement, low-spread group contained only two positive windows in two regions. Its weight fell sharply after exclusions. Each interval holds the median splits fixed and resamples policy regions 2,000 times. The evidence does not support promoting the blend.

## 2. Image quality and freshness

All 92,157 unique images matched transfer receipts and passed identity, channel order, shape and finite-value checks. No constant channels or out-of-range pixels were observed. No repeated frame content appeared within a three-slot history. Of 67,872 single-timestamp frames, 295 differed from their nominal time by over five minutes, with offsets up to one hour. The 24,285 per-channel records had a one-second offset.

The five-minute tolerance is an exploratory quality rule. We also checked for repeated images, flat channels, pixels outside [0,1], non-chronological observations and times at or after issue. One policy history per horizon had overlapping or reversed observation times. Both policy splits excluded 240 cases in the refit. The earlier probability and conformal fits remain unchanged, including 18 flagged probability-calibration cases per horizon and 63 and 62 flagged conformal cases for 3h and 24h respectively.

| Period | Horizon | Hard checks failed | Predictions changed | Distribution warnings | Warning rate | Stale substitutions detected |
|---|---|---|---|---|---|---|
| Cycle 25 | 3h | 263 | 167 | 4,952 | 11.1% | 32,645 |
| Cycle 25 | 24h | 244 | 0 | 4,522 | 11.0% | 29,116 |
| 2026 | 3h | 0 | 0 | 2,473 | 20.4% | 10,449 |
| 2026 | 24h | 0 | 0 | 2,354 | 19.9% | 10,144 |

The stale test used the latest eligible prior record from the same patch and region 24–48 hours earlier. All 82,354 horizon-specific substitutions were distinguishable from the expected latest frame by ID or time. These tests assume honest metadata. They do not establish detection of stale pixels carrying plausible replacement metadata. The original images were unchanged.

Offsets were applied to the frozen UTC histories after verifying 35–37 second differences between the native record clock and UTC. The minimum lead was 36 minutes. A second calculation reading recorded observation clocks directly as UTC still left at least 35 minutes 23 seconds. Neither clock interpretation establishes historical delivery or latency.

Warnings mark very low minimum channel contrast or a high fraction of pixels at exactly 0 or 1. Thresholds use the policy role's 1st and 99th percentiles. Channel contrast uses a four-pixel stride. The 3h warning rate rose from 5.5% through 2024 to 32.8% in 2025. The archive format also changed. Treat this as a distribution warning. The sensitivity replay that also blocked warnings did not consistently improve Brier score.

## 3. Magnetic consistency

The diagnostic uses the exact aligned three-slot SHARP tensor. For each horizon, training rows alone determine log-magnitude feature medians and interquartile ranges. Five families summarise flux, energy and shear, current and helicity, gradients and inclination. Their medians supply the latest value, net change and second difference. A logistic model estimates a magnetic-state probability. A Ledoit–Wolf covariance estimate supplies squared Mahalanobis distance. Removing gradients means refitting the reference without that family.

| Period | Horizon | Cases | Beyond training p99 | Without gradients | Median latest gradient in robust units |
|---|---|---|---|---|---|
| Cycle 25 | 3h | 44,735 | 1.45% | 1.41% | +0.003 |
| Jan–Mar 2026 | 3h | 1,940 | 1.19% | 1.08% | -0.019 |
| Apr–Aug 2026 | 3h | 10,157 | 3.09% | 1.16% | -0.886 |
| Cycle 25 | 24h | 41,101 | 1.58% | 1.49% | +0.002 |
| Jan–Mar 2026 | 24h | 1,836 | 1.25% | 1.14% | -0.026 |
| Apr–Aug 2026 | 24h | 9,972 | 3.28% | 1.17% | -0.887 |

The April–August 2026 rise largely disappears when gradients are removed. The two horizons share many records. This does not identify the solar or processing origin of the shift.

A second flag marks an absolute log-odds difference above the policy 99th percentile between the magnetic model and calibrated equal fusion, clipping probabilities at 0.000001 and 0.999999. The table shows equal-fusion Brier scores in each subset.

| Period | Horizon | Distance flag | Flagged | Other | Gap flag | High gap | Other |
|---|---|---|---|---|---|---|---|
| Cycle 25 | 3h | 1.45% | 0.000000 | 0.007873 | 5.02% | 0.000890 | 0.008122 |
| Cycle 25 | 24h | 1.58% | 0.007097 | 0.039304 | 1.13% | 0.017265 | 0.039041 |
| 2026 | 3h | 2.79% | 0.008902 | 0.011545 | 6.25% | 0.001323 | 0.012148 |
| 2026 | 24h | 2.96% | 0.042851 | 0.040394 | 0.68% | 0.012500 | 0.040657 |

Large physical distances did not consistently identify larger forecast errors. The monitor does not change forecast issuance. The magnetic model shares input features with SHARP and provides a diagnostic rather than independent physical ground truth.

## Reproduction

Each horizon uses its own V2 membership, earlier calibration, training reference and cutoffs. The 3h training and model-selection sets shared two region components. Probability and conformal calibration shared two regions at 3h and one at 24h. No primary event IDs overlapped across included roles in the prior audit. Previous forecast and trust results remain unchanged.

In the private restored workspace, use the recorded Python environment with NumPy 2.3.5, pandas 2.2.3, SciPy 1.16.3 and scikit-learn 1.7.2. Put the analysis modules in work alongside trust_short.py. Use frame_quality.py to rebuild the inventory from the pinned Seagate mirror if needed, then quality_controls.py, the executed Adaptive_and_physical.ipynb notebook and verify_adaptive.py. The private package includes the inventory, case tables, fitted parameters and checks. The public aggregate JSON files include results and sensitivity tests. No deployment or live alert changes were made.

The portable scripts use AIA_BUCKET_ROOT for the image mirror and derive the object path from the frozen URI. Set that environment variable before running them. The private backup preserves the exact workstation scripts. Use the matching scripts and inventory together because the scan binds its source digest. For portable reproduction, start with a fresh adaptive_v1 output directory. The earlier trust_short.py module is available in the sibling trust_v1 folder.
