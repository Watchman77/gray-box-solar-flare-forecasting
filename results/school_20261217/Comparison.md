# Matched short-horizon forecasts

This exploratory study uses provisional regional M/X flare labels. The primary comparison is retrospective Cycle 25. Supplementary 2026 is reported separately. All three systems use identical cases within each period and horizon.

## Performance after calibration selection

Lower Brier score and log loss are better. Average precision (AP) measures ranking on the raw probabilities. The table also gives empirical coverage of the selected-probability class-conditional conformal sets at a nominal 90% level.

| Period | Horizon | Cases | Positive | Model | Map | Brier | Log loss | Raw AP | Coverage | Mean set size |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| Cycle 25 | 3h | 44,735 | 341 | SHARP | platt | 0.007374 | 0.03645 | 0.1011 | 86.8% | 1.028 |
| Cycle 25 | 3h | 44,735 | 341 | AIA | raw | 0.007551 | 0.04553 | 0.0182 | 94.3% | 1.218 |
| Cycle 25 | 3h | 44,735 | 341 | Fusion | platt | 0.007759 | 0.04237 | 0.0967 | 89.9% | 1.113 |
| Cycle 25 | 24h | 41,101 | 1,825 | SHARP | raw | 0.036667 | 0.13474 | 0.3030 | 85.8% | 0.994 |
| Cycle 25 | 24h | 41,101 | 1,825 | AIA | raw | 0.042168 | 0.18468 | 0.0814 | 92.1% | 1.255 |
| Cycle 25 | 24h | 41,101 | 1,825 | Fusion | platt | 0.038795 | 0.16050 | 0.2802 | 87.5% | 1.024 |
| 2026 | 3h | 12,097 | 146 | SHARP | platt | 0.011412 | 0.06241 | 0.1254 | 93.6% | 1.019 |
| 2026 | 3h | 12,097 | 146 | AIA | raw | 0.012041 | 0.08569 | 0.0580 | 98.8% | 1.006 |
| 2026 | 3h | 12,097 | 146 | Fusion | platt | 0.011471 | 0.08997 | 0.1284 | 96.4% | 1.021 |
| 2026 | 24h | 11,808 | 544 | SHARP | raw | 0.039480 | 0.17686 | 0.2652 | 91.1% | 0.996 |
| 2026 | 24h | 11,808 | 544 | AIA | raw | 0.045135 | 0.22414 | 0.0517 | 96.2% | 1.154 |
| 2026 | 24h | 11,808 | 544 | Fusion | platt | 0.040466 | 0.26045 | 0.2469 | 94.0% | 1.005 |

## Does fusion improve on SHARP?

Negative differences favour fusion. Intervals are paired 95% percentile intervals from 2,000 region-component bootstrap samples with seed 2718. Cases in a sampled region stay together. The sensitivity analysis removes rows whose outcome plus reporting delay reaches the next period and rows sharing earlier regions or primary events.

| Period | Horizon | Brier difference | Interval | Sensitivity cases | Sensitivity difference |
|---|---|---:|---|---:|---:|
| Cycle 25 | 3h | +0.000384 | [+0.000144, +0.000635] | 44,735 | +0.000384 |
| Cycle 25 | 24h | +0.002128 | [+0.000951, +0.003302] | 41,101 | +0.002128 |
| 2026 | 3h | +0.000059 | [-0.000084, +0.000238] | 12,097 | +0.000059 |
| 2026 | 24h | +0.000986 | [+0.000100, +0.002104] | 11,808 | +0.000986 |

## How the comparison was made

- Each model branch averaged probabilities from seeds 17, 29 and 43. Fusion averaged the two branch probabilities with equal weights before calibration. The SHARP and AIA branches used identical V2 training and model-selection memberships per horizon.
- Each horizon and branch compared raw probabilities, Platt scaling and isotonic regression. We fitted candidates using July through November 2014 cases whose outcomes plus 24 hours matured before December. December Brier score selected the map, with log loss and method order breaking ties. We refitted the selected map on the eligible July to December block. Raw means the original probabilities were retained.
- Separate January to June 2015 data set pooled and class-conditional conformal thresholds at 90% and 95%. Policy validation remained reserved. No later-period outcome entered fitting or selection.
- The audit found no shared primary event IDs across included roles. Two region components crossed the 3h training and selection boundary. Two region components for 3h and one for 24h crossed the probability and conformal calibration boundary. Calendar splits do not guarantee independence.
- The paired intervals describe regional sampling uncertainty conditional on the fitted models. Temporal dependence and provisional event coverage limit interpretation. The results do not establish operational readiness, prospective coverage or the effect of a deployment policy.

The companion comparison.json includes unadjusted scores, uncertainty diagnostics, overlap counts and input hashes. The private archive contains the full prediction tables and calibration parameters.
