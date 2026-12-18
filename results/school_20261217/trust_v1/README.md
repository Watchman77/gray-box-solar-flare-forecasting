# Short-horizon trust and outage replay

**Keep SHARP as the reference forecast.** The three-state rule reduced false alerts at the selected thresholds but missed more positive windows than SHARP alone. It improved Brier score over unconditional equal-weight fusion on Cycle 25, yet SHARP alone still had the lowest score. The supplementary 2026 sample also favoured SHARP on Brier score.

These are exploratory replays with provisional M/X labels on matched V2 cases. The previous results were already known. Each row is a forecast window, and several windows may refer to the same flare. Lower Brier scores are better.

## Alerts and missed windows

| Period | Horizon | Model | Cases | Brier | Hits | Misses | False alerts | Recall | Precision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cycle 25 | 3h | SHARP | 44,735 | 0.007374 | 268 | 73 | 6,995 | 78.6% | 3.7% |
| Cycle 25 | 3h | AIA | 44,735 | 0.007551 | 203 | 138 | 13,602 | 59.5% | 1.5% |
| Cycle 25 | 3h | Fusion | 44,735 | 0.007759 | 223 | 118 | 5,371 | 65.4% | 4.0% |
| Cycle 25 | 3h | Routed | 44,735 | 0.007387 | 245 | 96 | 6,293 | 71.8% | 3.7% |
| 2026 | 3h | SHARP | 12,097 | 0.011412 | 77 | 69 | 903 | 52.7% | 7.9% |
| 2026 | 3h | AIA | 12,097 | 0.012041 | 11 | 135 | 100 | 7.5% | 9.9% |
| 2026 | 3h | Fusion | 12,097 | 0.011471 | 53 | 93 | 412 | 36.3% | 11.4% |
| 2026 | 3h | Routed | 12,097 | 0.011446 | 66 | 80 | 632 | 45.2% | 9.5% |
| Cycle 25 | 24h | SHARP | 41,101 | 0.036667 | 1,288 | 537 | 5,121 | 70.6% | 20.1% |
| Cycle 25 | 24h | AIA | 41,101 | 0.042168 | 1,190 | 635 | 15,055 | 65.2% | 7.3% |
| Cycle 25 | 24h | Fusion | 41,101 | 0.038795 | 1,183 | 642 | 5,574 | 64.8% | 17.5% |
| Cycle 25 | 24h | Routed | 41,101 | 0.037094 | 1,215 | 610 | 4,675 | 66.6% | 20.6% |
| 2026 | 24h | SHARP | 11,808 | 0.039480 | 206 | 338 | 688 | 37.9% | 23.0% |
| 2026 | 24h | AIA | 11,808 | 0.045135 | 136 | 408 | 2,465 | 25.0% | 5.2% |
| 2026 | 24h | Fusion | 11,808 | 0.040466 | 179 | 365 | 400 | 32.9% | 30.9% |
| 2026 | 24h | Routed | 11,808 | 0.040120 | 194 | 350 | 549 | 35.7% | 26.1% |

## Where the error comes from

Average precision (AP) measures ranking before calibration. On Cycle 25, every individual AIA seed ranked positive windows below every SHARP seed by AP at both horizons. That points to a ranking gap before calibration. The saved forecasts cannot distinguish image quality, preprocessing, architecture or information content as its cause.

The last four columns compare unconditional fusion with SHARP. Positive differences mean higher fusion error. The two class contributions sum to the calibrated gap before rounding.

| Period | Horizon | SHARP AP | AIA AP | Raw gap | Calibrated gap | Positive windows | Negative windows |
|---|---|---:|---:|---:|---:|---:|---:|
| Cycle 25 | 3h | 0.1011 | 0.0182 | +0.000030 | +0.000384 | -0.000265 | +0.000650 |
| 2026 | 3h | 0.1254 | 0.0580 | +0.000227 | +0.000059 | +0.000012 | +0.000047 |
| Cycle 25 | 24h | 0.3030 | 0.0814 | +0.000633 | +0.002128 | +0.000594 | +0.001534 |
| 2026 | 24h | 0.2652 | 0.0517 | +0.001696 | +0.000986 | +0.001385 | -0.000398 |

At 3h on Cycle 25, fusion improved squared error on positive windows but lost more on negative windows. At 24h it lost on both. The separate earlier calibration choices widened the raw gap in both primary comparisons. The direction of this calibration effect reversed in 2026.

## When the rule trusts fusion

| Period | Horizon | Normal | SHARP fallback | Positives routed to fusion | Routed minus SHARP Brier | 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Cycle 25 | 3h | 75.9% | 24.1% | 23.8% | +0.000013 | [+0.000006, +0.000020] |
| 2026 | 3h | 94.1% | 5.9% | 54.8% | +0.000034 | [+0.000004, +0.000074] |
| Cycle 25 | 24h | 77.8% | 22.2% | 27.0% | +0.000427 | [+0.000242, +0.000628] |
| 2026 | 24h | 93.7% | 6.3% | 64.3% | +0.000640 | [+0.000273, +0.001095] |

The paired percentile intervals resample whole region components 2,000 times with seed 2718, conditional on the fitted models. Temporal dependence and prior inspection limit interpretation. The curves below vary the gate percentile while keeping alarm cutoffs fixed.

| Period | Horizon | Gate | Normal | Brier | Hits | False alerts |
|---|---|---|---:|---:|---:|---:|
| Cycle 25 | 3h | q80 | 70.1% | 0.007380 | 261 | 6,758 |
| Cycle 25 | 3h | q90 | 75.9% | 0.007387 | 245 | 6,293 |
| Cycle 25 | 3h | q95 | 77.6% | 0.007386 | 245 | 6,189 |
| 2026 | 3h | q80 | 92.2% | 0.011434 | 74 | 806 |
| 2026 | 3h | q90 | 94.1% | 0.011446 | 66 | 632 |
| 2026 | 3h | q95 | 94.4% | 0.011448 | 65 | 615 |
| Cycle 25 | 24h | q80 | 67.3% | 0.036833 | 1,288 | 5,121 |
| Cycle 25 | 24h | q90 | 77.8% | 0.037094 | 1,215 | 4,675 |
| Cycle 25 | 24h | q95 | 83.1% | 0.037297 | 1,139 | 4,294 |
| 2026 | 24h | q80 | 84.4% | 0.039857 | 206 | 688 |
| 2026 | 24h | q90 | 93.7% | 0.040120 | 194 | 549 |
| 2026 | 24h | q95 | 95.2% | 0.040183 | 180 | 403 |

## Availability and stale data

With all AIA inputs suppressed, every case used SHARP and reproduced its Brier score. With SHARP suppressed, the rule withheld every forecast, including all positive windows. AIA-only fallback remains disabled. Withheld windows are excluded from issued-case scores and never counted as correct negatives.

**Recorded AIA incidents.** We matched 6,461 acquisition and recovery inventory IDs against the three historical image filenames per case. We simulated an outage whenever any matched, even for recovered images. Zero matches in the 2026 histories do not imply uninterrupted service. The 2025–26 inventories provide no evidence of earlier delivery.

| Period | Horizon | Exposed | Extra fallbacks | Issued | Brier |
|---|---|---:|---:|---:|---:|
| Cycle 25 | 3h | 2,742 | 2,504 | 44,735 | 0.007384 |
| 2026 | 3h | 0 | 0 | 12,097 | 0.011446 |
| Cycle 25 | 24h | 2,587 | 2,344 | 41,101 | 0.037028 |
| 2026 | 24h | 0 | 0 | 11,808 | 0.040120 |

**Simulated day outages.** Each replay suppresses one modality for a whole UTC day every ten days. Ranges cover all ten starting offsets.

| Period | Horizon | Hits with AIA outages | Withheld with SHARP outages | Positive windows withheld |
|---|---|---:|---:|---:|
| Cycle 25 | 3h | 245–250 | 4,298–4,735 | 17–47 |
| 2026 | 3h | 66–70 | 1,155–1,279 | 4–31 |
| Cycle 25 | 24h | 1,218–1,229 | 3,838–4,365 | 95–239 |
| 2026 | 24h | 194–199 | 1,096–1,279 | 22–88 |

**Stale AIA stress test.** We substituted the most recent 24–48 hour old AIA seed probabilities from the same patch, region component and period, keeping current SHARP. Only eligible pairs are compared. A freshness warning forced SHARP fallback. Without that warning, many stale pairs still passed the gates. Brier changes were small and mixed. Check timestamps and identities explicitly before routing.

| Period | Horizon | Pairs | Silent stale accepted for fusion | Alert changes | Clean Brier | Silent Brier | Flagged Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Cycle 25 | 3h | 32,645 | 74.1% | 153 | 0.007396 | 0.007399 | 0.007389 |
| 2026 | 3h | 10,449 | 93.9% | 16 | 0.011885 | 0.011882 | 0.011846 |
| Cycle 25 | 24h | 29,116 | 76.4% | 111 | 0.037324 | 0.037306 | 0.036914 |
| 2026 | 24h | 10,144 | 93.3% | 29 | 0.039664 | 0.039712 | 0.038969 |

## Method and limits

- The design adapts the prior three-state rule. All numerical cutoffs were derived separately for 3h and 24h. The July 2015 through December 2019 policy role had 13,485 windows at 3h and 13,320 at 24h. Only 47 of those 3h windows were positive. We retained the earlier probability and class-conditional conformal calibration fits.
- NORMAL requires both modalities, a singleton 90% class-conditional fusion set, and three diagnostics at or below their 90th percentiles on the earlier policy role. In order, these are the population standard deviation of the three paired seed averages, the absolute raw branch probability gap, and binary entropy of calibrated fusion in nats. DEGRADED uses SHARP if any fusion check fails. ABSTAIN applies whenever SHARP is unavailable.
- Each branch uses its own alarm threshold maximising the true skill statistic on the earlier policy role, breaking ties toward the higher threshold. The selected source supplies both forecast and alarm threshold. False-alert and miss counts depend on that choice. No stakeholder cost ratio was assumed.
- The 3h fitting and model-validation roles shared two region components. The probability and conformal calibration roles shared two for 3h and one for 24h. No shared primary event IDs were found across included roles. Availability here refers only to matched cases. This is a retrospective stress test, not evidence of real-time performance.

The aggregate files rules.json, metrics.json and stale.json contain the cutoffs, confusion counts and scenario results. For reproduction, restore the private V2 workspace and its recorded Python environment, place trust_short.py and stale_short.py in work, then run them in that order. The scripts verify source hashes and refuse to replace differing results.
