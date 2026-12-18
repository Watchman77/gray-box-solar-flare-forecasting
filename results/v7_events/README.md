# Version 7 retrospective event and workload analysis

Execute from the repository with Python, NumPy and pandas, assertions enabled, using the private December archive described in results/v6_routing_review/README.md. Also supply goes/v4/events.csv and windows_{3,24,72}h.csv.gz under goes/v4 from the three-horizon catalogue audit. Keep the private event lists off GitHub.

    python scripts/audit_v7_events.py /path/to/dec18
    python scripts/v7_model_manifest.py /path/to/dec18

Outputs go to dec18/V7. Hashing additionally requires Seagate_archive/GrayBox_project.zip and the local recovered 72 h inference and SHARP snapshots. Digests identify archived snapshots and do not verify fresh inference. equal_fusion_intervals.csv is the separate V6 connected-component audit export used in Table 3 and Figure 3.

Events are distinct original region and UTC onset pairs with at least one matched window, open left and closed right. Each alert counts for all qualifying onsets in the region. Repeat counts events with multiple routed alert links. The exact subset requires unchanged assignment and catalogue agreement on onset, peak, region and M/X status. Event differences are routed minus original SHARP detection fractions. same_count_sharp is a separate descriptive comparison using the realised routed workload.

Workload differences are routed minus matched-count magnetic hits per window. The main percentile bounds recalculate the top-score cutoff within each draw. Fixed bounds hold observed alarm assignments fixed. Event and workload estimates use 2000 draws of linked groups with replacement and seed 2718. No multiplicity adjustment or refitting. Other CSV definitions follow results/v6_routing_review. All checks are post hoc and conditional on saved models and matched data.
