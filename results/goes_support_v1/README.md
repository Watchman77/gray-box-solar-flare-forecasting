# GOES coverage, region separation and spatial sensitivity

Post-hoc audit on frozen forecasts, 18 December 2026. No fitting or changes to existing labels. All three horizons use the same rules. The thresholds below are exploratory choices.

## Files and execution

Use the repository root with the original private files and the previous GOES audit. V6 denotes a new directory beside goes/v4 and outputs. The latter contains the extracted matched_v2 and trust_v1 records. Use Python 3 with NumPy, pandas and h5py. Run with assertions enabled.

    python scripts/goes_minute_audit.py AIA_PROJECT V6
    python scripts/goes_spatial_review.py V6
    python scripts/goes_window_checks.py V6

Place the SRS files in V6/srs. The archive is https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/solar_region_summaries/YYYY/MM/YYYYMMDDSRS.txt with dates in days.txt. See reports.csv for the 473 file digests and missing.txt for the four missing dates. NOAA documentation is at https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/solar_region_summaries/docs/SolarRegionSummary.pdf

## Coverage

The calendar spans May 2010 through 17 August 2026 inclusive. Earlier minutes reuse the reviewed 205-file union for both bands on one satellite with quality zero, positive counts and valid positive flux. From December 2019 the check uses primary XRS-B, finite flux in (0, 0.003], zero quality and invalid flags and at least 54 distinct integer seconds per UTC minute from the same satellite. The threshold was chosen to tolerate short sampling gaps. Each minute may use a different satellite. All 6,591 modern file hashes matched the original inventory. Files predating the transition were omitted from the modern quality calculation. File times use the stored epoch. Coverage is diagnostic and the eras have different screens. A minute with a timestamp can lack usable measurements. No continuous physical detection or live availability guarantee follows.

Of 8,572,320 minutes, 8,569,440 had a timestamp and 8,466,884 passed the quality screen. Every minute intersecting a window must pass, including both partly touched boundary minutes. Windows beyond coverage fail. In 2026 the archive ends before the outcome closes on 12, 90 and 284 evaluation windows at 3, 24 and 72 hours. The primary retrospective labels still use the longer event catalogue.

## Disagreements and spatial review

The 14 flagged negative training records span six event dates. Keep the science definition and flag the competing records. On 2 August 2011 and 14 June 2012 onset definitions crossed forecast boundaries. On 7 March 2012 the daily X1.3 attribution conflicts with a reference. On 20 November 2012 the daily X-ray peak lacks a region and the science onset preceded issue. On 17 August 2013 the science onset preceded issue by 25 seconds, while the daily report separated two events. On 21 November 2013 the science and daily records support region 11893 over the competing 11895. This does not establish that every archived negative is correct. No alternative model was trained.

For the 373 unresolved cases, 159 have at least one usable heliographic position. At the science peak, linearly interpolate latitude and longitude of the same NOAA region across consecutive midnight summaries. Include spot groups and plages. Compute great-circle distance. Require exactly one bracketed region inside each angular tolerance. Regions missing on either date can bias matches. Controls are exact onset, peak and region agreements on covered dates. They share catalogue sources, so control agreement is descriptive. X-ray and SWPC candidates overlap. Do not add the counts or assign labels. Source records have no adequate physical confirmation for an automatic change.

## Region checks and uncertainty

Use transitive connections among all NOAA region numbers on each patch, HARP IDs and the earlier component IDs across the complete inventory. Within each horizon, exclude later windows sharing any connected group with earlier roles. This stricter grouping can merge original components. No evaluation window was removed by that rule alone. Some development cases share earlier groups. The region screen does not undo their influence on fitting, validation or model choice.

The coverage subset requires full minute support. Joint also requires the region check and the previous catalogue agreement screen. Nominal routing is used. For each contrast sample whole connected groups with replacement 2,000 times (seed 2718). Sum paired window loss differences and divide by sampled window counts. The percentile interval conditions on fitted models and does not correct for multiple comparisons. The 2026 joint estimates all include zero in their intervals for fusion minus magnetic Brier score. At 72 h the point estimate changes sign and the positive window count falls from 992 to 438. A comparison across these subsets is not an estimate of causal improvement.
