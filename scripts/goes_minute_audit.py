"""Run with AIA project and private output directory as arguments."""

import sys, json, hashlib, io
from pathlib import Path
import numpy as np, pandas as pd, h5py

if not __debug__:
    raise RuntimeError("Enable checks")
root, out = map(Path, sys.argv[1:])
legacy = root / "outputs/goes_legacy_union_20261002"
modern = root / "inputs/goes_modern_native_inventory_20261002"
state = json.loads((modern / "state.json").read_text())["records"]
assert len(state) == len({r["filename"] for r in state}) == 6591
A = np.load(legacy / "minute_masks.npz")
start = int(A["origin_minute"])
stop = int(pd.Timestamp("2026-08-18").timestamp() / 60)
cut = int(pd.Timestamp("2019-12-01").timestamp() / 60)
good = np.zeros(stop - start, bool)
present = good.copy()
assert cut - start == len(A["quality"])
good[: cut - start] = A["quality"] != 0
present[: cut - start] = A["presence"] != 0
assert good.sum() == 5001906
epoch = int(pd.Timestamp("2000-01-01 12:00").timestamp())
stats = []
for i, r in enumerate(state):
    path = root / r["file"]
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == r["sha256"]
    if i % 500 == 0:
        print(i, r["date"], flush=True)
    if r["date"] < "2019-12-01":
        continue
    with h5py.File(io.BytesIO(data)) as f:
        t = f["time"][:]
        assert (
            f["time"]
            .attrs["units"]
            .decode()
            .startswith("seconds since 2000-01-01 12:00:00")
        )
        valid = np.isfinite(t) & (t > 0)
        sec = np.floor(t[valid]).astype("int64") + epoch
        day = int(pd.Timestamp(r["date"]).timestamp())
        assert np.all((sec >= day - 60) & (sec < day + 86460)), path
        ch = f["primary_xrsb"][:]
        flux = np.where(ch == 0, f["irradiance_xrsb1"][:], f["irradiance_xrsb2"][:])
        ok = (
            (ch <= 1)
            & np.isfinite(flux)
            & (flux > 0)
            & (flux <= 0.003)
            & (f["quality_flags"][:] == 0)
            & (f["invalid_flags"][:] == 0)
        )[valid]
        for dst, seconds, n in [(present, sec, 1), (good, sec[ok], 54)]:
            minutes = np.unique(seconds) // 60
            ix, num = np.unique(minutes, return_counts=True)
            dst[ix[(num >= n) & (ix >= cut) & (ix < stop)] - start] = True
        stats.append([r["date"], r["satellite"], len(sec), int(ok.sum())])
pd.DataFrame(stats, columns=["day", "satellite", "timestamps", "screened"]).to_csv(
    out / "file_checks.csv", index=False
)
np.savez_compressed(
    out / "coverage.npz", start=start, stop=stop, good=good, present=present
)
print(good.sum(), present.sum(), stop - start)
