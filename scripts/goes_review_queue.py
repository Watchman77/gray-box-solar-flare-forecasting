"""Prioritise reverse disagreements by event and actual model role."""

import sys
from pathlib import Path
import pandas as pd

d = Path(sys.argv[1])
events = pd.read_csv(d / "events.csv", low_memory=False).set_index("time")
rows = []
for h in [3, 24, 72]:
    w = pd.read_csv(d / f"windows_{h}h.csv.gz", low_memory=False)
    w = w[w.reference_positive & w.original.eq(0)].copy()
    w.issue_utc = pd.to_datetime(w.issue_utc, utc=True)
    touched = set()
    for r in pd.read_csv(d / f"reverse_{h}h.csv").itertuples():
        t = pd.Timestamp(r.onset)
        z = w[
            w.region.eq(r.region)
            & (w.issue_utc < t)
            & (w.issue_utc + pd.Timedelta(hours=h) >= t)
        ]
        assert len(z) == r.negative_windows
        touched.update(z.index)
        v = events.loc[r.peak] if r.peak in events.index else None
        reason = (
            "no_MX_science_peak"
            if v is None
            else ("region_disagreement" if v.revised != r.region else "onset_boundary")
        )
        for role, g in z.groupby(z.role.fillna("outside")):
            rows.append(
                [
                    h,
                    role,
                    r.example_reference,
                    r.onset,
                    r.peak,
                    int(r.region),
                    r[5],
                    reason,
                    None if v is None else v.revised,
                    None if v is None else v.start_time,
                    len(g),
                ]
            )
    assert touched == set(w.index)
x = pd.DataFrame(
    rows,
    columns="hours role example_reference reference_start peak reference_region reference_class reason science_region science_start windows".split(),
)
x.to_csv(d / "negative_review.csv", index=False)
print(x[x.role == "train"].to_string(index=False))
print(x.groupby(["hours", "reason"]).windows.sum())
