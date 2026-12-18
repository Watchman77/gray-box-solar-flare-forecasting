"""Retrospective prioritisation only. No region assignments written."""

import pandas as pd, numpy as np, re, sys, hashlib
from pathlib import Path

out = Path(sys.argv[1])
events = pd.read_csv(out.parent / "goes/v4/events.csv")
dates = {}
meta = []
for path in sorted((out / "srs").glob("*SRS.txt")):
    t = pd.to_datetime(path.name[:8], utc=True)
    text = path.read_text()
    valid = t - pd.Timedelta(days=1)
    if (
        not re.search("Valid at 0?" + str(valid.day) + "/2400Z", text, re.I)
        or t.strftime("%Y %b %d") not in text
    ):
        print("Check date", path.name)
        continue
    coords = {}
    for line in text.splitlines():
        if line.startswith("II."):
            break
        m = re.match(r"^\s*(\d{4,5})\s+([NS])(\d{2})([EW])(\d{2})\b", line)
        if not m:
            continue
        n, s, lat, w, lon = m.groups()
        coords[int(n) % 10000 + 10000] = np.array(
            [float(lat) * (1 if s == "N" else -1), float(lon) * (1 if w == "W" else -1)]
        )
    dates[t] = coords
    meta.append([path.name, len(coords), hashlib.sha256(path.read_bytes()).hexdigest()])
pd.DataFrame(meta, columns=["name", "regions", "sha256"]).to_csv(
    out / "reports.csv", index=False
)
rows = []
for r in events.itertuples():
    ts = pd.Timestamp(r.time)
    t = ts.normalize()
    end = t + pd.Timedelta(days=1)
    if r.support != "unresolved" and not (t in dates and end in dates):
        continue
    for sensor in ["xrs", "swpc"]:
        la, lo = [
            getattr(r, "flare_loc_" + sensor + "_hgs_" + k) for k in ["lat", "lon"]
        ]
        if not np.isfinite([la, lo]).all():
            continue
        dist = []
        for n in dates.get(t, {}).keys() & dates.get(end, {}).keys():
            left, right = dates[t][n], dates[end][n]
            lat, lon = left + (right - left) * (ts - t).total_seconds() / 86400
            u, v, z = np.deg2rad([la, lat, lo - lon])
            angle = np.rad2deg(
                np.arccos(
                    np.clip(
                        np.sin(u) * np.sin(v) + np.cos(u) * np.cos(v) * np.cos(z), -1, 1
                    )
                )
            )
            dist.append((angle, n))
        dist.sort()
        closest = dist[0] if dist else (np.nan, None)
        runner = dist[1][0] if len(dist) > 1 else np.nan
        rows.append(
            [
                r.event_id,
                r.support,
                sensor,
                r.revised,
                len(dist),
                closest[1],
                closest[0],
                runner,
                t in dates and end in dates,
            ]
        )
x = pd.DataFrame(
    rows,
    columns="event_id support sensor accepted candidates nearest degrees second_degrees both_days".split(),
)
x.to_csv(out / "spatial.csv", index=False)
results = []
for sensor, g in x.groupby("sensor"):
    for cutoff in [3, 5, 10]:
        trial = g[
            (g.degrees <= cutoff)
            & (g.second_degrees.isna() | g.second_degrees.gt(cutoff))
        ]
        control = trial[trial.support.eq("onset_peak_region_MX")]
        results.append(
            [
                sensor,
                cutoff,
                len(control),
                control.nearest.eq(control.accepted).sum(),
                trial.support.eq("unresolved").sum(),
            ]
        )
pd.DataFrame(
    results, columns="sensor degrees controls correct unresolved_candidates".split()
).to_csv(out / "spatial_summary.csv", index=False)
u = events[events.support.eq("unresolved")].copy()
for sensor, g in x.groupby("sensor"):
    g = g.set_index("event_id")
    for k in ["nearest", "degrees", "second_degrees", "both_days"]:
        u[sensor + "_" + k] = u.event_id.map(g[k])
u.to_csv(out / "unresolved_373.csv", index=False)
print(len(meta), len(u), x[x.support.eq("unresolved")].event_id.nunique(), results)
