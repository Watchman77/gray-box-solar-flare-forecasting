from pathlib import Path
import pandas as pd, numpy as np, json, hashlib

D = Path(__file__).resolve().parent
import argparse

if not __debug__:
    raise RuntimeError("Run without -O to retain checks")
parser = argparse.ArgumentParser(
    description="Reproduce aggregate calibration and routing tables using private archived forecasts"
)
parser.add_argument("repository", type=Path)
parser.add_argument("school_outputs", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
R, T, D = args.repository, args.school_outputs, args.destination
D.mkdir(parents=True, exist_ok=True)
B = R / "results/72h_graybox"
F = B / "20261005/fallback_v3"
read = lambda p: pd.read_csv(
    p, index_col="forecast_case_id", float_precision="round_trip"
)
js = lambda p: json.loads(p.read_text())
rows = []
cal = []


def record(h, q, g, n, p, a):
    for role in g.role.unique():
        idx = g.role.eq(role).values
        y = g.label.values[idx]
        b = a[idx]
        rows.append(
            [
                h,
                role,
                q,
                len(y),
                int(y.sum()),
                100 * (~n[idx]).mean(),
                np.mean((p[idx] - y) ** 2),
                int((b & (y == 0)).sum()),
                int((~b & (y == 1)).sum()),
            ]
        )


for h in [3, 24]:
    k = js(T / "trust_v1/rules.json")[str(h)]
    u = read(T / f"trust_v1/routes_{h}h.csv.gz")
    x = read(T / f"matched_v2/matched_{h}h.csv.gz").loc[u.index]
    assert (
        x.index.is_unique
        and x.label.equals(u.label.astype(x.label.dtype))
        and x.role.equals(u.role)
    )
    for q, limits in k["limits"].items():
        n = (
            u.singleton & (u[["spread", "gap", "entropy"]] <= limits).all(axis=1)
        ).values
        p = np.where(n, x.Fusion_cal, x.SHARP_cal)
        a = p >= np.where(n, k["alarms"]["Fusion"], k["alarms"]["SHARP"])
        if q == "90":
            assert np.array_equal(a, u.alert) and np.array_equal(n, u.state == "NORMAL")
            np.testing.assert_allclose(p, u.probability, atol=1e-12)
        record(h, q, u, n, p, a)
    for name, j in js(T / f"matched_v2/calibration_{h}h.json").items():
        cal.append(
            [
                h,
                name,
                j["selection"],
                *[j["scores"][m]["brier"] for m in ["raw", "platt", "isotonic"]],
                j["choice"],
            ]
        )
c = pd.read_csv(
    R / "results/multimodal72_calibration_20261005/inner_selection_scores.csv"
)
for name, d in c.groupby("branch", sort=False):
    cal.append(
        [
            72,
            dict(sharp="SHARP", aia="AIA", sharp_aia="Fusion")[name],
            d.cases.iloc[0],
            *d.set_index("method").loc[["raw", "platt", "isotonic"], "brier"],
            "raw",
        ]
    )
pd.DataFrame(
    cal, columns=["h", "branch", "n", "raw", "platt", "isotonic", "selected"]
).to_csv(D / "calibration.csv", index=False)


def pinned(path, key):
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == js(F / "protocol.json")["source_sha256"][key]
    )
    return read(path)


s = pinned(
    R / "outputs/sharp72_notebook_v1_20261002T080801721986Z/predictions.csv.gz",
    "sharp_predictions",
)
i = pinned(
    next(R.glob("outputs/recovered_vm72/*master*/*master*.csv.gz")),
    "master_predictions",
)
assert i.index.is_unique and s.index.is_unique
g = read(next(B.glob("20261006/rolling*/operational_replay_log.csv.gz")))
g = g[g.scenario == "nominal_frozen_inputs"]
assert g.index.is_unique and len(g) == 46964


def alarm(p, y):
    t = np.unique(np.r_[0, p, 1])
    P = y.sum()
    N = len(y) - P
    tp = P - np.searchsorted(np.sort(p[y == 1]), t)
    fp = N - np.searchsorted(np.sort(p[y == 0]), t)
    return t[
        np.lexsort(
            (
                t,
                -tp,
                -2 * (tp * N - fp * P) / (P * (N - fp + P - tp) + N * (tp + fp)),
                -(tp * N - fp * P),
            )
        )[0]
    ]


v = i[i.role == "model_validation"]
assert len(v) == 3905
m = s.loc[v.index].probability_gru_mean
ts = alarm(m.values, v.label.values)
tf = alarm((m.values + v.probability.values) / 2, v.label.values)
print("72 h SHARP and fusion alarms", ts, tf)
m = s.loc[g.index].probability_gru_mean.values
f = (m + i.loc[g.index].probability.values) / 2
for frame in [s, i]:
    assert np.array_equal(frame.loc[g.index].label, g.label)
sup = read(next(B.glob("20261005/supplementary2026_v3/*policy_cases.csv.gz")))
for rule in js(F / "policy_family_v3.json")["candidates"]:
    q = rule["policy_id"][-2:]
    n = g.fusion_mondrian_state.str.startswith("singleton").values
    for expr in rule["normal_rule"]["all"][2:]:
        key, val = expr.split(" <= ")
        n &= g[key].values <= float(val)
    p = np.where(n, f, m)
    a = p >= np.where(n, tf, ts)
    if q == "90":
        print(
            "diff",
            sum(n != (g.state == "NORMAL")),
            sum(a != g.issued_alarm),
            max(abs(p - g.issued_probability)),
        )
        assert np.array_equal(n, g.state == "NORMAL") and np.array_equal(
            a, g.issued_alarm
        )
        np.testing.assert_allclose(p, g.issued_probability, atol=1e-12)
    ix = g.index.get_indexer(sup.index)
    assert (
        min(ix) >= 0
        and np.array_equal(n[ix], sup[rule["policy_id"] + "_state"] == "NORMAL")
        and np.array_equal(a[ix], sup[rule["policy_id"] + "_prediction"])
    )
    record(72, q, g, n, p, a)
pd.DataFrame(
    rows,
    columns="hours role percentile windows positives fallback_pct brier false_alerts missed".split(),
).to_csv(D / "sensitivity.csv", index=False)
