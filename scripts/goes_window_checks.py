"""Coverage, chronological region exclusions and training disagreements. Run from repo root."""

import pandas as pd, numpy as np, sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable checks")
out = Path(sys.argv[1])
base = out.parent / "goes/v4"


def load(p, **kw):
    return pd.read_csv(p, index_col="forecast_case_id", low_memory=False, **kw)


inv = load(
    "data/processed/gray_box_inventory_v2/forecast_case_inventory.csv.gz",
    usecols=[
        "forecast_case_id",
        "region_component_id",
        "NOAA_ARS",
        "HARPNUM",
        "issue_utc",
    ],
)
assert inv.index.is_unique and inv.notna().all().all()
keys = [
    {"C" + str(x), "H" + str(y)} | {"R" + s for s in str(z).split(",")}
    for x, y, z in zip(inv.region_component_id, inv.HARPNUM, inv.NOAA_ARS)
]
# Transitive closure across HARP, archived components and every NOAA ID in the patch.
parent = {}


def root(k):
    parent.setdefault(k, k)
    while parent[k] != k:
        parent[k] = parent[parent[k]]
        k = parent[k]
    return k


for group in keys:
    k = min(group)
    for v in sorted(group):
        parent[root(v)] = root(k)
inv["component"] = [root(min(g)) for g in keys]
roles = [
    "train",
    "model_validation",
    "probability_calibration",
    "conformal_calibration",
    "policy_validation",
    "retrospective_cycle25",
    "supplementary_2026",
]
intervals = []
stats = []
scores = []
train = []
cov = np.load(out / "coverage.npz")
origin = int(cov["start"])
stop = int(cov["stop"])
totals = {k: np.r_[0, np.cumsum(~cov[k])] for k in ("present", "good")}
dates = pd.date_range("2010-05-01", periods=len(cov["good"]) // 1440, freq="D")
pd.DataFrame({k: cov[k].reshape(-1, 1440).sum(1) for k in totals}, index=dates).to_csv(
    out / "daily_coverage.csv"
)
for h in (3, 24, 72):
    w = load(base / f"windows_{h}h.csv.gz")
    w["component"] = inv.component
    assert w.index.is_unique and w.component.notna().all()
    times = pd.to_datetime(w.issue_utc, utc=True)
    end = times + pd.Timedelta(hours=h)
    for d in ["2012-07-01", "2015-07-01", "2017-01-01"]:
        t = pd.Timestamp(d, tz="UTC")
        end.loc[(times < t) & (end >= t)] -= pd.Timedelta(seconds=1)
    start = times.astype("int64") // 60000000000
    finish = (end.astype("int64") // 60000000000) + 1
    inside = (start >= origin) & (finish <= stop)
    w["inside"] = inside
    for k, c in totals.items():
        w[k] = inside & (
            (
                c[(finish - origin).clip(0, len(c) - 1)]
                - c[(start - origin).clip(0, len(c) - 1)]
            )
            == 0
        )
    w["flag"] = w.reference_positive & w.original.eq(0)
    w["prior"] = False
    prior = set()
    for role in roles:
        subset = w.role.eq(role)
        w.loc[subset, "prior"] = w.loc[subset, "component"].isin(prior)
        z = w[subset]
        stats.append(
            [
                h,
                role,
                len(z),
                z.component.nunique(),
                z[z.prior].component.nunique(),
                z.prior.sum(),
                z.inside.sum(),
                z.present.sum(),
                z.good.sum(),
                z.flag.sum(),
                z.region_conflict.sum(),
            ]
        )
        prior.update(z.component)
    train.append(w[w.role.eq("train") & w.flag].assign(hours=h))
    if h == 72:
        pred = load(
            next(
                Path("results/72h_graybox/20261006").glob(
                    "rolling*/operational_replay_log.csv.gz"
                )
            )
        )
        pred = pred[pred.scenario == "nominal_frozen_inputs"].rename(
            columns={"issued_probability": "probability", "issued_alarm": "alert"}
        )
        pred["mag"] = load(
            "outputs/sharp72_notebook_v1_20261002T080801721986Z/predictions.csv.gz"
        ).probability_gru_mean
        pred["fusion"] = (
            pred.mag
            + load(
                next(Path("outputs/recovered_vm72").glob("*master*/*master*.csv.gz"))
            ).probability
        ) / 2
    else:
        pred = load(out.parent / f"outputs/trust_v1/routes_{h}h.csv.gz")
        m = load(out.parent / f"outputs/matched_v2/matched_{h}h.csv.gz")
        pred["mag"] = m.SHARP_cal
        pred["fusion"] = m.Fusion_cal
    assert (
        pred.index.is_unique
        and np.array_equal(pred.label, w.loc[pred.index].original)
        and set(pred.index) == set(w.index[w.role.isin(roles[-2:])])
    )
    for role, g in pred.groupby("role"):
        t = w.loc[g.index]
        for name, mask in [
            ("full", t.inside | ~t.inside),
            ("region", ~t.prior),
            ("coverage", t.good),
            ("joint", ~t.prior & t.good & t.screen),
        ]:
            y = g[mask]
            assert y[["mag", "fusion", "probability", "alert"]].notna().all().all()
            label = y.label.astype(bool)
            alert = y.alert.astype(bool)
            loss = (y.fusion - y.label) ** 2 - (y.mag - y.label) ** 2
            clusters = loss.groupby(t.loc[y.index, "component"]).agg(["sum", "size"])
            draws = np.random.default_rng(2718).integers(
                0, len(clusters), (2000, len(clusters))
            )
            dif = clusters["sum"].values[draws].sum(1) / clusters["size"].values[
                draws
            ].sum(1)
            intervals.append(
                [
                    h,
                    role,
                    name,
                    len(clusters),
                    loss.mean(),
                    *np.quantile(dif, [0.025, 0.975]),
                ]
            )
            scores.append(
                [
                    h,
                    role,
                    name,
                    len(y),
                    label.sum(),
                    *(
                        (y[k] - y.label).pow(2).mean()
                        for k in ["mag", "fusion", "probability"]
                    ),
                    alert[label].mean() - alert[~label].mean(),
                ]
            )
    w[["role", "component", "inside", "present", "good", "prior", "screen"]].to_csv(
        out / f"support_{h}h.csv.gz"
    )
tr = pd.concat(train)
reasons = {
    "2011-08-01": "onset definition: daily 05:19 vs science 05:56 on Aug 2",
    "2011-08-02": "onset definition: daily 05:19 vs science 05:56",
    "2012-03-07": "daily X1.3 lists 11430 vs reference 11429; no exact science peak",
    "2012-06-14": "daily onset 12:52 vs science 13:36; different peaks",
    "2012-11-20": "daily peak 12:41 lacks region; science onset before issue",
    "2013-08-17": "science onset 18:11 precedes issue by 25 seconds; daily also lists separate 18:49 onset",
    "2013-11-18": "daily and science support 11893 vs reference 11895",
    "2013-11-19": "daily and science support 11893 vs reference 11895 on Nov 21",
}
tr["evidence"] = tr.issue_utc.str[:10].map(reasons)
assert tr.evidence.notna().all() and len(tr) == 14
tr["action"] = "retain science definition; flag discordance"
tr.to_csv(out / "training_review.csv")
pd.DataFrame(
    intervals, columns="h role subset groups delta lower upper".split()
).to_csv(out / "intervals.csv", index=False)
pd.DataFrame(
    stats,
    columns="h role n components prior_components prior_windows in_span present quality flagged_negative conflict".split(),
).to_csv(out / "roles.csv", index=False)
pd.DataFrame(
    scores, columns="h role subset n positives SHARP fusion routed TSS".split()
).to_csv(out / "sensitivity.csv", index=False)
