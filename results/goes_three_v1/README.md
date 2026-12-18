# GOES event and outcome audit for 3, 24 and 72 hours

18 December 2026. Post-hoc audit of the frozen research cohorts. The revised catalogue is a candidate analysis layer. No saved prediction, model, split or original label was overwritten.

## Findings

The 17 annual NOAA science files contain 44,016 events, including 3,412 M/X events. Event times, class, active region and irradiance matched the archived science columns. The M/X flags agreed with the long-channel peak threshold of 0.00001 W per square metre. Checksums verify the archived files, not continuous instrument coverage.

Both historical readers required four digits in the event-number field. They missed 570 X-ray rows with space-padded numbers across the original 696 reports. Two additional reports for 30 and 31 December 2025 were recovered from NASA CDAW. Revised readers agreed on identifiers, groups, event types and regions across 33,217 rows in 698 targeted reports. These reports cover the dates needed for the 651-event review queue. They do not cover every day of the study.

The original criteria require a unique science peak, one exact quality-5 X-ray group, a consistent region and direct or qualifying overlapping optical evidence. A missing-region fill must have no conflicting known reference region. Of 651 reviewed events, 222 original assignments now have daily support and 56 missing assignments qualify for direct X-ray fills. Relative to the previous catalogue, 29 previously quarantined original assignments are restored and one missing assignment is added. The 29 retain conflicting reference evidence and are excluded from the stricter comparison where relevant. For the 31 December 2025 M7.1 flare the science onset was 13:11 UTC, the daily onset 13:12 and both peaks 13:51. The direct report identifies region 14324. We retained the science onset. This one-minute difference affects a 3 h window issued at 10:11:23 UTC.

373 events remain unassigned. Of these, 208 lack an exact X-ray peak, 145 lack qualifying region evidence, 15 have conflicting group regions, three have multiple groups and two have conflicting reference evidence. No nearest-time or majority-vote fills were made. A separate check of 278 accepted decisions used token-based raw parsing. Of the entire M/X catalogue, 1,774 events have an exact onset, peak and region match to a reference M/X record without a conflicting peak region. HEK extracts and annual lists share GOES data and may overlap each other.

## Forecast windows

The outcome is an associated onset in (issue, issue + horizon], with elapsed time in TAI. Primary refers to one NOAA region. Patch includes all regions recorded in the patch. The two definitions are distinct estimands. The audit matched the stored primary, patch and unassigned event links and both labels across 153,366 windows per horizon. A separate forward join checked the proposed primary labels. A known hit takes precedence over an unrelated unassigned event. Otherwise unassigned M/X onsets censor negatives. Minus one means unknown. Zero indicates no associated event in the catalogue under that rule. It does not certify uninterrupted observation.

| Hours | Newly positive | Newly negative | Still unknown | Revised positive | Revised negative |
|---|---:|---:|---:|---:|---:|
| 3 | 9 | 121 | 1,431 | 1,046 | 150,889 |
| 24 | 35 | 686 | 8,855 | 5,195 | 139,316 |
| 72 | 74 | 1,482 | 20,215 | 10,589 | 122,562 |

All 2,407 revisions were unknown or outside the saved schedules. No previously known binary label changed. No shared assigned primary event ID was found between recorded roles within each horizon. Windows can overlap and active regions can recur. This does not prove complete event independence.

## Reverse check and sensitivity

The reference lists contain a same-region M/X onset in 60, 189 and 430 originally negative windows respectively. The corresponding counts in training are 5, 2 and 7. These are disagreements, not proven errors. The private negative review lists reference hits by role and can contain multiple hits per window. Counts of windows use distinct case IDs per horizon. For example, the 21 November 2013 daily X-ray report supports 11893 rather than the conflicting annual assignment 11895. Historical and science event onsets also differ. Preserve the declared science target pending further observation-level review.

The all rows in comparison.csv use the original nominal evaluation cases. The exclude_conflicts rows omit windows with a conflicting region assignment affecting the primary region or a reference onset contradicting a negative. The screen rows also require a corroborated positive event at the exact onset, peak and region for positive windows. Negatives have no identified competing reference hit. Missing reference coverage is possible. Scores use fixed branch probabilities and thresholds without refitting. The comparison is between methods on identical retained windows. Selection alters prevalence, so changes in absolute scores across subsets are not gains from correction. Results are descriptive without new significance testing.

Across both periods and all three horizons, the screened SHARP Brier score remained below equal fusion. Routing avoided false alerts and missed additional positive windows relative to SHARP. The supplementary 72 h routed true skill statistic changed from 0.296 to 0.221 on the screened subset, retaining 791 of 992 positive windows. Report this sensitivity alongside the original estimates. The evidence supports a catalogue-defined retrospective evaluation. Continuous detection, physical attribution and live input availability remain unverified.

## Reproduction

From the repository root with the original private inputs, run the following with Python 3.12, pandas and NumPy. SCHOOL is the extracted school outputs folder, OUT is a new output directory and MIRROR contains the two December text files from https://cdaw.gsfc.nasa.gov/CME_list/NOAA/org_events_text/2025/ . Their expected checksums are in the audit code. The three additional historical NOAA reports in the private package are supplementary spot checks only.

    python -m scripts.audit_goes_three SCHOOL OUT --mirror MIRROR
    python -m scripts.verify_goes_three OUT MIRROR
    python -m scripts.goes_review_queue OUT
    python -m unittest discover -s tests -p test_region_adjudication.py

The aggregate tables are versioned here. The private package contains the event ledger, outcome overlays, case-level changes, reverse checks and input digests. The older verification receipt checks the original four-digit parser only.
