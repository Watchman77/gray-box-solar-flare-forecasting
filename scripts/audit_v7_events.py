"""V7 retrospective window and event audit. Run from the repository with the review directory argument."""

from pathlib import Path
import sys, json
import numpy as np, pandas as pd

if not __debug__:
    raise RuntimeError("Assertions required")
b = Path(sys.argv[1])
o = b / "outputs"
out = b / "V7"
out.mkdir(exist_ok=True)


def read(p):
    return pd.read_csv(
        p, index_col="forecast_case_id", float_precision="round_trip", low_memory=False
    )


def entropy(p):
    p = p.clip(1e-12, 1 - 1e-12)
    return -p * np.log(p) - (1 - p) * np.log1p(-p)


result = []
workloads = []
ev = pd.read_csv(b / "goes/v4/events.csv", parse_dates=["start_time"]).dropna(
    subset=["region"]
)
by_region = {
    int(k): pd.DatetimeIndex(v.start_time.unique()).sort_values()
    for k, v in ev.groupby("region")
}
exact = {
    (int(x.region), x.start_time)
    for x in ev.itertuples()
    if x.region == x.revised and x.support == "onset_peak_region_MX"
}
rows = []
tests = []
for h in [3, 24, 72]:
    windows = read(b / f"goes/v4/windows_{h}h.csv.gz")
    windows["issue_utc"] = pd.to_datetime(windows.issue_utc, utc=True)
    support = read(b / f"V6/support_{h}h.csv.gz")
    if h != 72:
        k = json.loads((o / "trust_v1/rules.json").read_text())[str(h)]
        ts, tf = k["alarms"]["SHARP"], k["alarms"]["Fusion"]
        l = k["limits"]["90"]
        m = read(o / f"matched_v2/matched_{h}h.csv.gz")
        r = read(o / f"trust_v1/routes_{h}h.csv.gz")
        cols = [f"probability_seed_{j}" for j in [17, 29, 43]]
        s = read(o / f"sharp_refit_v2/{h}h/predictions.csv.gz").loc[m.index]
        a = read(o / f"short_inference_v1/predictions_{h}h.csv.gz").loc[m.index]
        for x, key in [(s, "SHARP"), (a, "AIA")]:
            assert np.array_equal(x.label, m.label) and x.index.is_unique
            np.testing.assert_allclose(x[cols].mean(axis=1), m[key], atol=1e-14)
        q = json.loads((o / f"matched_v2/calibration_{h}h.json").read_text())["Fusion"][
            "thresholds"
        ]["class_conditional_0.1"]["thresholds"]
        z = m.Fusion_cal
        single = (z <= q["0"]["threshold"]) ^ (1 - z <= q["1"]["threshold"])
        spread = ((s[cols].values + a[cols].values) / 2).std(axis=1)
        lim = l[2]
        gates = pd.DataFrame(
            {
                "single": single,
                "spread": spread <= l[0],
                "gap": (m.SHARP - m.AIA).abs() <= l[1],
                "entropy": entropy(z) <= lim,
            }
        )
        normal = gates.all(axis=1)
        train = m.role.eq("policy_validation")
        n = int(np.where(normal, z >= tf, m.SHARP_cal >= ts)[train].sum())
        cutoff = m.loc[train, "SHARP_cal"].nlargest(n).min()
        nt = int((m.loc[train, "SHARP_cal"] >= cutoff).sum())
        assert nt == n
        r["mag"] = m.SHARP_cal
        r["fusion"] = z
        assert np.array_equal(r.label, m.loc[r.index].label)
        assert np.array_equal(normal.loc[r.index], r.state.eq("NORMAL"))
        for key in gates:
            r["omit_" + key] = gates.drop(columns=key).all(axis=1)
    else:
        ts, tf, lim = 0.07520002375046413, 0.09059926483541847, 0.51239445112168314
        r = read(
            next(
                Path("results/72h_graybox/20261006").glob(
                    "rolling*/operational_replay_log.csv.gz"
                )
            )
        )
        r = (
            r[r.scenario == "nominal_frozen_inputs"]
            .rename(
                columns={"issued_probability": "probability", "issued_alarm": "alert"}
            )
            .copy()
        )
        r["mag"] = read(
            "outputs/sharp72_notebook_v1_20261002T080801721986Z/predictions.csv.gz"
        ).probability_gru_mean
        r["fusion"] = (
            r.mag
            + read(
                next(Path("outputs/recovered_vm72").glob("*master*/*master*.csv.gz"))
            ).probability
        ) / 2
        cutoff = n = np.nan
    assert r.index.is_unique and r[["mag", "fusion", "alert"]].notna().all().all()
    for role, g in r.groupby("role"):
        y = g.label.astype(bool)
        normal = g.state.eq("NORMAL")
        A = g.alert.astype(bool)
        M = g.mag >= ts
        assert np.array_equal(A, np.where(normal, g.fusion >= tf, M))
        np.testing.assert_allclose(
            g.probability, np.where(normal, g.fusion, g.mag), atol=1e-12
        )
        table = pd.DataFrame(
            dict(
                loss=(g.probability - y.astype(int)) ** 2
                - (g.mag - y.astype(int)) ** 2,
                fp=(M.astype(int) - A.astype(int)) * (~y),
                miss=(M.astype(int) - A.astype(int)) * y,
                n=1,
            )
        )
        c = table.groupby(support.loc[g.index, "component"]).sum().values
        assert c[:, 3].sum() == len(g)
        samples = np.random.default_rng(2718).integers(0, len(c), (2000, len(c)))
        sims = c[samples].sum(1)
        sims[:, :3] /= sims[:, 3, None]
        rows.append(
            [
                h,
                role,
                len(g),
                int(y.sum()),
                int(normal.sum()),
                int((normal & A).sum()),
                int(A.sum()),
                int((normal & y).sum()),
                g.loc[normal, "fusion"].max(),
                tf,
                lim,
                int((A & ~M).sum()),
                int((~A & M).sum()),
                table.loss.mean(),
                *np.quantile(sims[:, 0], [0.025, 0.975]),
                *np.quantile(sims[:, 1], [0.025, 0.975]),
                *np.quantile(sims[:, 2], [0.025, 0.975]),
                cutoff,
                n,
            ]
        )
        top = g.mag.nlargest(int(A.sum())).min()
        assert (g.mag >= top).sum() == A.sum()
        variants = {
            "descriptive_same_count": g.mag >= top,
            "SHARP": M,
            "routed": A,
            "fusion": g.fusion >= tf,
        }
        if h != 72:
            variants["validation_budget"] = g.mag >= cutoff
            variants["common_SHARP_threshold"] = g.probability >= ts
            for key in gates:
                variants["omit_" + key] = np.where(g["omit_" + key], g.fusion >= tf, M)
        w = windows.loc[g.index]
        assert (w.original.values == y.values).all()
        comp = support.loc[g.index, "component"]
        assert comp.notna().all()
        events = []
        for idx, row in w[y].iterrows():
            times = by_region[int(row.region)]
            start = row.issue_utc
            for stamp in times[
                times.searchsorted(start, side="right") : times.searchsorted(
                    start + pd.Timedelta(hours=h), side="right"
                )
            ]:
                events.append((idx, int(row.region), stamp))
        links = pd.DataFrame(events, columns=["case", "region", "onset"]).set_index(
            "case"
        )
        assert set(links.index) == set(g.index[y])
        links["component"] = comp.reindex(links.index)
        for key, v in variants.items():
            links[key] = pd.Series(v, index=g.index).reindex(links.index)
        links["exact"] = [
            (reg, t) in exact for reg, t in zip(links.region, links.onset)
        ]
        groups = links.groupby(["region", "onset"])
        assert groups.component.nunique().max() == 1
        unique = groups.max()
        unique["opportunities"] = groups.size()
        unique["alert_links"] = groups.routed.sum()
        unique.to_csv(out / f"private_{h}_{role}.csv")

        def ci(frame):
            matrix = frame.groupby("component").sum().values
            rng = np.random.default_rng(2718)
            draws = matrix[rng.integers(len(matrix), size=(2000, len(matrix)))].sum(1)
            return np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])

        for name, u in [("all", unique), ("exact", unique[unique.exact])]:
            diff = u.routed.astype(int) - u.SHARP.astype(int)
            intervals = ci(pd.DataFrame(dict(component=u.component, d=diff, n=1)))
            result.append(
                [
                    h,
                    role,
                    name,
                    len(u),
                    u.component.nunique(),
                    u.SHARP.sum(),
                    u.routed.sum(),
                    u.fusion.sum(),
                    u.descriptive_same_count.sum(),
                    (diff > 0).sum(),
                    (diff < 0).sum(),
                    (u.alert_links > 1).sum(),
                    u.alert_links.sum(),
                    diff.mean(),
                    *intervals,
                ]
            )
        k = variants["descriptive_same_count"]
        diff = (A.astype(int) - k.astype(int)) * y
        fixed = ci(pd.DataFrame(dict(component=comp, d=diff, n=1)))
        # Reselect the same-count comparator within each component bootstrap draw.
        order = np.argsort(-g.mag.to_numpy(), kind="stable")
        codes, keys = pd.factorize(comp)
        counts = np.bincount(codes, weights=A)
        hits = np.bincount(codes, weights=A & y)
        pos = y.values[order].astype(int)
        codes = codes[order]
        rng = np.random.default_rng(2718)
        boot = []
        for i in range(2000):
            weights = np.bincount(
                rng.integers(len(keys), size=len(keys)), minlength=len(keys)
            )
            budget = int(weights @ counts)
            if not budget:
                boot.append(0.0)
                continue
            mass = weights[codes]
            cum = mass.cumsum()
            j = cum.searchsorted(budget)
            if (
                j + 1 < len(pos)
                and g.mag.values[order[j]] == g.mag.values[order[j + 1]]
            ):
                assert not mass[j + 1] or cum[j + 1] <= budget
            matched = mass[:j] @ pos[:j] + (mass[j] - (cum[j] - budget)) * pos[j]
            boot.append((weights @ hits - matched) / cum[-1])
        workloads.append(
            [
                h,
                role,
                int(diff.sum()),
                diff.mean(),
                *np.quantile(boot, [0.025, 0.975]),
                *fixed,
            ]
        )
        for key, v in variants.items():
            tests.append(
                [
                    h,
                    role,
                    key,
                    int(v.sum()),
                    int((v & y).sum()),
                    int((v & ~y).sum()),
                    int((~v & y).sum()),
                ]
            )
pd.DataFrame(
    rows,
    columns="h role n positive normal normal_alarms alarms normal_positive max_normal_fusion fusion_threshold entropy_limit new_alarms suppressed_alarms delta_brier lo hi fp_saved_lo fp_saved_hi missed_lo missed_hi budget_cutoff budget_count".split(),
).to_csv(out / "paired.csv", index=False)
pd.DataFrame(
    tests, columns="h role strategy alerts hits false_alarms misses".split()
).to_csv(out / "ablations.csv", index=False)

pd.DataFrame(
    result,
    columns="h role subset events groups sharp routed fusion same_count_sharp gained lost repeated alert_links delta lo hi".split(),
).to_csv(out / "events.csv", index=False)
pd.DataFrame(
    workloads,
    columns="h role hit_difference delta_per_window lo hi fixed_lo fixed_hi".split(),
).to_csv(out / "workload.csv", index=False)
