"""Independently check daily support and revised labels via a forward time join."""

from scripts.verify_adjudicated_outcomes import raw_report
import pandas as pd, sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions required")
d, mirror = map(Path, sys.argv[1:])
files = list(Path("data/raw/swpc_region_adjudication_v1").glob("*events.txt")) + [
    mirror / f"202512{n}events.txt" for n in [30, 31]
]
rows = pd.DataFrame(r for f in files for r in raw_report(f))
daily = pd.read_csv(d / "daily_evidence.csv")
x = rows[rows.usable_xra]
accepted = daily.dropna(subset=["candidate_region"])
for r in accepted.itertuples():
    a = x[x.peak == pd.Timestamp(r.science_peak_utc)]
    assert a.group.nunique() == 1
    b = rows[rows.group == a.group.iloc[0]]
    assert set(b.region.dropna()) == {r.candidate_region}
    if not a.region.notna().any():
        optical = b[
            b.type.eq("FLA")
            & b.quality.isin(["3", "4", "5"])
            & b.region.notna()
            & ~b.time_problem
        ]
        assert any(
            (a.start.le(o.end) & a.end.ge(o.start)).any() for o in optical.itertuples()
        )
    if pd.notna(r.original_region):
        assert r.original_region == r.candidate_region
events = pd.read_csv(d / "events.csv")
events["start"] = pd.to_datetime(events.start_time, utc=True)
events = events.sort_values("start")
events["region"] = events.revised.fillna(-1).astype(int)
print("Accepted", len(accepted), "daily reports", len(files), "rows", len(rows))
new = events[events.noaa_full_id_candidate.isna() & events.revised.notna()]
new.to_csv(d / "recovered_events.csv", index=False)
for h in [3, 24, 72]:
    w = pd.read_csv(d / f"windows_{h}h.csv.gz", low_memory=False)
    w["t"] = pd.to_datetime(w.issue_utc, utc=True)
    end = w.t + pd.Timedelta(hours=h)
    for leap in ["2012-07-01", "2015-07-01", "2017-01-01"]:
        t = pd.Timestamp(leap, tz="UTC")
        end.loc[(w.t < t) & (end >= t)] -= pd.Timedelta(seconds=1)

    def match(e, by=None):
        return pd.merge_asof(
            w[["t", "region"]],
            e[["start", "region"]],
            left_on="t",
            right_on="start",
            by=by,
            direction="forward",
            allow_exact_matches=False,
        ).start.le(end)

    pos = match(events[events.region > 0], "region")
    missing = match(events[events.region < 0]) | end.gt(
        pd.Timestamp("2026-10-01", tz="UTC")
    )
    assert pos.astype(int).mask(~pos & missing, -1).eq(w.proposed).all()
    changed = w[w.original != w.proposed]
    assert (
        changed.original.eq(-1).all()
        and changed.role.fillna("unknown").eq("unknown").all()
    )
    print(h, len(w), len(changed), w.proposed.value_counts().to_dict())
