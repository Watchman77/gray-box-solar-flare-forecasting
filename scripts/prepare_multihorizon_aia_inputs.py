"""Build horizon-specific AIA case manifests from the aligned Gray-Box package.

This preparation step does not download pixels or fit a model.  It creates the
exact case/label/role and AIA-object request tables needed by the horizon
specific AIA training notebooks.  Object generation, byte size and checksum
metadata are resolved separately against the pinned GCS bucket before training.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


BLOCKS = [
    ("train", "2010-01-01", "2014-01-01"),
    ("model_validation", "2014-01-01", "2014-07-01"),
    ("probability_calibration", "2014-07-01", "2015-01-01"),
    ("conformal_calibration", "2015-01-01", "2015-07-01"),
    ("policy_validation", "2015-07-01", "2020-01-01"),
    ("retrospective_cycle25", "2021-01-01", "2026-01-01"),
    ("supplementary_2026", "2026-01-01", "2027-01-01"),
]
LAGS = (288, 192, 96)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_roles(frame: pd.DataFrame) -> pd.Series:
    issue = pd.to_datetime(frame["issue_utc"], utc=True, format="ISO8601")
    roles = pd.Series("outside_blocks", index=frame.index, dtype="string")
    for role, start, end in BLOCKS:
        mask = (issue >= pd.Timestamp(start, tz="UTC")) & (issue < pd.Timestamp(end, tz="UTC"))
        roles.loc[mask] = role
    roles.loc[frame["candidate_primary_label"].isna()] = "unknown_label_excluded"
    roles.loc[frame["tensor_row"].lt(0)] = "missing_input_excluded"
    return roles


def prepare(root: Path, horizon: int, output: Path) -> dict:
    if horizon not in (3, 24):
        raise ValueError("horizon must be 3 or 24")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output already contains files; choose a new directory: {output}")

    data_root = root / "data/processed/gray_box_aligned_v1"
    labels_path = root / f"data/processed/gray_box_multihorizon_labels_{horizon}h_v1/candidate_labels_{horizon}h.csv.gz"
    index_path = data_root / "input_index.csv.gz"
    index = pd.read_csv(index_path, low_memory=False)
    labels = pd.read_csv(labels_path, low_memory=False)
    required_index = {"forecast_case_id", "tensor_row", "issue_utc", "region_component_id"}
    required_labels = {"forecast_case_id", "candidate_primary_label", "label_status"}
    if not required_index.issubset(index.columns):
        raise ValueError(f"Input index missing columns: {required_index - set(index.columns)}")
    if not required_labels.issubset(labels.columns):
        raise ValueError(f"Label table missing columns: {required_labels - set(labels.columns)}")
    uri_cols = [f"history_uri_tminus{x}" for x in LAGS]
    time_cols = [f"history_{x}_UTC" for x in LAGS]
    missing = set(uri_cols + time_cols) - set(index.columns)
    if missing:
        raise ValueError(f"Input index missing AIA history columns: {missing}")
    if index["forecast_case_id"].duplicated().any() or labels["forecast_case_id"].duplicated().any():
        raise ValueError("Case IDs must be unique in both input index and labels")

    frame = index.merge(
        labels[
            [
                "forecast_case_id",
                "horizon_hours",
                "outcome_end_utc",
                "candidate_primary_label",
                "candidate_patch_label",
                "label_status",
                "unknown_mx_event_ids",
            ]
        ],
        on="forecast_case_id",
        how="inner",
        validate="one_to_one",
    )
    if len(frame) != len(index):
        raise ValueError("Labels do not cover every aligned input case")
    if not frame["horizon_hours"].eq(horizon).all():
        raise ValueError("Mixed horizon labels detected")
    frame["role"] = assign_roles(frame)
    frame["label"] = frame["candidate_primary_label"]
    frame["label_known"] = frame["label"].notna()
    frame["aia_references_present"] = frame[uri_cols].notna().all(axis=1)
    frame["aia_history_ordered_and_past"] = True
    issue = pd.to_datetime(frame["issue_utc"], utc=True, format="ISO8601")
    history = []
    for uri_col, time_col in zip(uri_cols, time_cols):
        observed = pd.to_datetime(frame[time_col], utc=True, format="ISO8601")
        frame["aia_history_ordered_and_past"] &= observed.notna() & observed.lt(issue)
        history.append(observed)
    for earlier, later in zip(history[:-1], history[1:]):
        frame["aia_history_ordered_and_past"] &= earlier.lt(later)
    frame["fit_eligible"] = (
        frame["role"].isin(["train", "model_validation"])
        & frame["label_known"]
        & frame["aia_references_present"]
        & frame["aia_history_ordered_and_past"]
    )
    fit = frame.loc[frame["fit_eligible"]].copy()
    expected_roles = {"train", "model_validation"}
    if set(fit["role"]) != expected_roles:
        raise ValueError("Both training and model-validation roles are required")
    if fit["forecast_case_id"].duplicated().any() or not fit["label"].isin([0, 1]).all():
        raise ValueError("Fit manifest contains invalid or duplicate cases")

    requested = []
    for lag in LAGS:
        part = fit[["forecast_case_id", "role", f"history_uri_tminus{lag}", f"history_{lag}_UTC"]].copy()
        part.columns = ["forecast_case_id", "role", "uri", "observation_utc"]
        part["lag_native_minutes"] = lag
        requested.append(part)
    requests = pd.concat(requested, ignore_index=True)
    if requests["uri"].isna().any() or not requests["uri"].str.startswith("gs://").all():
        raise ValueError("Every fit case must have a GCS AIA reference")
    object_requests = (
        requests.groupby("uri", as_index=False, sort=True)
        .agg(
            observation_utc=("observation_utc", "first"),
            case_uses=("forecast_case_id", "size"),
            roles=("role", lambda x: "|".join(sorted(set(x)))),
            lags=("lag_native_minutes", lambda x: "|".join(str(v) for v in sorted(set(x)))),
        )
    )
    object_requests["metadata_status"] = "pending_gcs_generation_size_md5"

    output.mkdir(parents=True, exist_ok=True)
    compression = {"method": "gzip", "mtime": 0}
    frame.to_csv(output / "case_manifest.csv.gz", index=False, compression=compression)
    fit.to_csv(output / "fit_cases.csv.gz", index=False, compression=compression)
    object_requests.to_csv(output / "aia_object_requests.csv.gz", index=False, compression=compression)
    receipt = {
        "status": "prepared_horizon_aia_manifest_metadata_pending",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "horizon_hours": horizon,
        "population_cases": int(len(frame)),
        "known_labels": int(frame["label_known"].sum()),
        "unknown_labels": int((~frame["label_known"]).sum()),
        "fit_cases": int(len(fit)),
        "train_cases": int((fit["role"] == "train").sum()),
        "model_validation_cases": int((fit["role"] == "model_validation").sum()),
        "train_positive": int(fit.loc[fit["role"] == "train", "label"].sum()),
        "model_validation_positive": int(fit.loc[fit["role"] == "model_validation", "label"].sum()),
        "unique_aia_objects": int(len(object_requests)),
        "candidate_labels_sha256": sha256(labels_path),
        "input_index_sha256": sha256(index_path),
        "label_statuses": frame["label_status"].value_counts(dropna=False).to_dict(),
        "limitations": [
            "Candidate labels are provisional and are not confirmatory truth.",
            "GCS object generation, byte size and MD5 metadata must be pinned before training.",
            "This step does not verify pixel availability, quality or historical delivery latency.",
        ],
    }
    (output / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, choices=[3, 24], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(prepare(root, args.horizon, args.output), indent=2))


if __name__ == "__main__":
    main()
