"""Verify the private short-horizon run and export only aggregate evidence.

Run from the repository root with the original short_v2 manifests under
outputs/short_v2. Pass the directory containing the school output folders.
This check does not train, run inference or score future-period cases.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_seed(folder, seed, support, config, replay_dir, info):
    prefix = f"seed_{seed}"
    receipt = read(folder / f"{prefix}_complete.json")
    weights = folder / f"{prefix}_best.pt"
    require(receipt["seed"] == seed and receipt["status"] == "seed_fit_complete_pending_replay", "seed receipt")
    require(receipt["contract_sha256"] == digest(folder / "contract.json") == info["contract"], "contract hash")
    require(receipt["best_checkpoint_sha256"] == digest(weights) == info["checkpoint"], "weight hash")
    history = pd.read_csv(folder / f"{prefix}_history.csv", float_precision="round_trip")
    require(history.seed.eq(seed).all() and len(history) == receipt["epochs_completed"], "seed history")
    best = float("inf")
    best_epoch = 0
    for i, row in enumerate(history.itertuples(), 1):
        require(row.epoch == i and np.isfinite(row.selection_log_loss), "invalid loss history")
        if row.selection_log_loss < best:
            best, best_epoch = row.selection_log_loss, i
        require(row.best_epoch == best_epoch, "selection history")
        if i - best_epoch == config["patience"] or i == config["max_epochs"]:
            require(i == len(history), "extra epochs after stopping")
            break
    else:
        raise ValueError("premature stop")
    require(best_epoch == receipt["best_epoch"] == info["epoch"], "best epoch")
    require(best == receipt["selection_log_loss"], "selected loss")
    ref = folder / f"{prefix}_epoch_{best_epoch:02d}_selection.csv.gz"
    require(digest(ref) == info["reference"], "reference hash")
    table = replay_dir / f"{info['horizon']}h_seed{seed}.csv.gz"
    require(digest(table) == info["comparison_sha256"], "comparison hash")
    saved = pd.read_csv(ref, float_precision="round_trip")
    actual = pd.read_csv(table, float_precision="round_trip")
    for frame in (saved, actual):
        require(frame.forecast_case_id.tolist() == support.forecast_case_id.tolist(), "case order")
        require(np.array_equal(frame.label.to_numpy(), support.label.to_numpy()), "labels")
    y = support.label.to_numpy()
    original = saved.logit.to_numpy()
    replay = actual.replayed_logit.to_numpy()
    require(np.array_equal(original, actual.saved_logit.to_numpy()), "saved logits")
    require(np.isfinite(original).all() and np.isfinite(replay).all(), "nonfinite logits")
    delta = np.abs(replay - original)
    require((delta <= 1e-6 + 1e-5 * np.abs(original)).all(), "replay mismatch")
    loss = float(np.mean(np.logaddexp(0.0, original) - y * original))
    require(abs(loss - best) < 1e-12, "recomputed loss")
    return dict(seed=seed, epochs=len(history), best_epoch=best_epoch,
                selection_log_loss=loss, cases=len(y), exact_logits=int((delta == 0).sum()),
                max_abs_logit_difference=float(delta.max()), best_sha256=digest(weights),
                contract_sha256=receipt["contract_sha256"], comparison_sha256=digest(table))


def verify(root):
    replay = root / "short_replay_v1"
    results = read(replay / "results.json")
    require(results["status"] == "passed" and len(results["results"]) == 6, "incomplete replay")
    evidence = {}
    for h, branch in [(24, "accelerated_24h_v1"), (3, "university")]:
        folder = root / branch / f"aia_{h}h_v2"
        config = read(folder / "contract.json")
        pinned = read(Path(f"results/{h}h_graybox/aia_preflight_v2.json"))
        require(config["report"] == pinned and pinned["horizon"] == h, "horizon contract")
        require(config["normalization"] == digest(folder / "normalization.json"), "normalization digest")
        fit = Path(f"outputs/short_v2/{h}h/fit.csv.gz")
        require(digest(fit) == pinned["hashes"][fit.name], "fit manifest")
        frame = pd.read_csv(fit, low_memory=False)
        selected = frame.loc[frame.role.eq("model_validation")]
        require(selected.forecast_case_id.is_unique and len(selected) == pinned["roles"]["model_validation"], "support")
        require(config["settings"]["seeds"] == [17, 29, 43], "seed list")
        rows = []
        for seed in config["settings"]["seeds"]:
            info = results["results"][f"{h}h_seed{seed}"]
            require(info["horizon"] == h and info["seed"] == seed, "seed mapping")
            rows.append(check_seed(folder, seed, selected, config["settings"], replay, info))
        evidence[f"{h}h"] = dict(normalization_sha256=config["normalization"], seeds=rows)
    audit = read(root / "evaluation_images.json")
    require(audit["status"] == "passed" and audit["errors"] == 0, "incomplete image audit")
    require(audit["verified"] == audit["requested"] == audit["size_and_transfer_match"], "image count")
    require(audit["verified_bytes"] == audit["expected_bytes"], "byte count")
    return dict(scope="V2 retrospective model validation and image integrity only",
                replay=evidence, atol=1e-6, rtol=1e-5, image_audit=audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("school_outputs", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.school_outputs), indent=2, allow_nan=False))
