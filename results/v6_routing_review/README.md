# Retrospective routing diagnostics

Run from repository root with NumPy and pandas and the private study archive available. Use Python with assertions enabled.

    python scripts/review_v6_routing.py /path/to/dec18

The supplied directory must contain V6/support_{3,24,72}h.csv.gz from the GOES audit and outputs/{matched_v2,trust_v1,sharp_refit_v2,short_inference_v1}. The repository-local archived 72 h SHARP and recovered VM predictions are also required (see script). Output goes to the supplied directory under reviewer/. No fitting. The public aggregates alone cannot reproduce individual decisions.

paired.csv compares routed minus magnetic mean squared error on full matched windows. Bounds are 2.5 and 97.5 percentiles of 2000 paired linked-component resamples, seed 2718, conditional on saved fits. FP saved and additional misses bounds are per window. Normal denotes fusion selection. Switches use magnetic-only alarms as reference.

ablations.csv gives window counts. descriptive_same_count selects top magnetic scores in each evaluation period using the realised routed alert count, a hindsight control. validation_budget fixes the magnetic threshold earlier to match the policy-validation alert count. Omission variants remove one gate with other thresholds held fixed. No claim of independent validation or superiority.
