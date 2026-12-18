"""Hash local model snapshots without deserializing model objects."""

import csv, hashlib, sys, zipfile
from pathlib import Path

base = Path(sys.argv[1])
rows = []
with zipfile.ZipFile(base / "Seagate_archive/GrayBox_project.zip") as archive:
    for h, sharp, aia in [
        (3, "sharp_refit_v2/3h", "university/aia_3h_v2"),
        (24, "sharp_refit_v2/24h", "accelerated_24h_v1/aia_24h_v2"),
        (
            72,
            "sharp72_notebook_v1_20261002T080801721986Z",
            "recovered_vm72/graybox_aia72_inference_v1_20261004/inputs",
        ),
    ]:
        for branch, path in [("SHARP", sharp), ("AIA", aia)]:
            for seed in (17, 29, 43):
                key = (
                    f"outputs/{path}/seed_{seed}"
                    + ("_best" if branch == "AIA" else "")
                    + ".pt"
                )
                data = Path(key).read_bytes() if h == 72 else archive.read(key)
                assert data
                rows.append(
                    [h, branch, seed, key, len(data), hashlib.sha256(data).hexdigest()]
                )
assert len(set(r[-1] for r in rows)) == 18
with (base / "V7/checkpoints.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("h branch seed artifact bytes sha256".split())
    w.writerows(rows)
