"""Offline, versioned GOES comparison. Run from repository root with python -m scripts.audit_goes_three."""

import argparse, hashlib, json
from pathlib import Path
from collections import defaultdict
import pandas as pd, numpy as np
from scripts.adjudicate_swpc_regions import parse_report, adjudicate

if not __debug__:
    raise RuntimeError("Assertions required")
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("school", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--mirror", type=Path, required=True)
a = ap.parse_args()
out = a.out
out.mkdir(parents=True, exist_ok=False)
D = Path("data/processed")
R = Path("data/raw")
hashes = {}


def pin(p, expected=None):
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if expected:
        assert digest == expected, p
    hashes[p.name + ":" + digest[:10]] = digest
    return p


def csv(p, **kw):
    return pd.read_csv(pin(p), low_memory=False, **kw)


def js(p):
    return json.loads(pin(p).read_text())


def utc(t):
    return pd.to_datetime(t, utc=True)


raw = R / "gray_box_inventory_v1"
parts = []
for item in js(raw / "outcome_source_receipt.json")["files"]:
    if item["filename"].endswith(".csv"):
        f = pin(raw / "noaa_flare_report_v1_0_1" / item["filename"], item["sha256"])
        parts.append(csv(f))
assert len(parts) == 17
rawcat = pd.concat(parts).set_index("flare_id").sort_index()
e = (
    csv(D / "gray_box_outcomes_v2/adjudicated_events.csv.gz")
    .set_index("flare_id")
    .sort_index()
)
assert e.index.is_unique and rawcat.index.equals(e.index)
for k in ["time", "start_time", "end_time"]:
    e[k] = utc(e[k])
    pd.testing.assert_series_equal(e[k], utc(rawcat[k]))
for k in ["flare_class", "active_region", "xrsb_irrad"]:
    pd.testing.assert_series_equal(e[k], rawcat[k])
assert (
    e.is_mx.eq(e.xrsb_irrad.ge(1e-5)).all()
    and e.is_mx.eq(e.flare_class.str.startswith(("M", "X"))).all()
)
mult = e.time.value_counts()
e = e[e.is_mx].copy().set_index("event_id")
assert e.index.is_unique and e.time.is_unique
e["region"] = e.noaa_full_id_candidate.astype("Int64")
e["revised"] = e.region.copy()
e["decision"] = e.region_decision
sw = D / "swpc_region_adjudication_v1"
q = csv(Path("results/event_reconciliation_20261001/event_review_queue.csv"))
assert len(q) == 651
sources = js(R / "swpc_region_adjudication_v1/receipt.json")["sources"]
daily = [
    pin(R / "swpc_region_adjudication_v1" / r["file"], r["sha256"]) for r in sources
]
if a.mirror:
    for day in ["20251230", "20251231"]:
        p = a.mirror / (day + "events.txt")
        if p.exists():
            assert p.read_text().startswith(":Product: " + p.name)
            daily.append(
                pin(
                    p,
                    {
                        "20251230": "f57d2dd085e8f706d65df367d8362385253284a03373d5833177ce7af1d71f48",
                        "20251231": "e60800f552345a3f1be9e60c9f8afdc1dc0ddba6dfeaf468689c09b7e16b2e44",
                    }[day],
                )
            )
assert len(daily) == 698
from scripts.verify_adjudicated_outcomes import raw_report

ind = [
    r
    for f in daily[-2:]
    for r in raw_report(f)
    if r["usable_xra"] and r["peak"] == pd.Timestamp("2025-12-31 13:51", tz="UTC")
]
assert len(ind) == 1 and ind[0]["region"] == 14324 and ind[0]["class"] == "M7.1"
reports = pd.concat([parse_report(f) for f in daily])
rawrows = [r for f in daily for r in raw_report(f)]
assert len(rawrows) == len(reports)
for z, m in zip(rawrows, reports.itertuples()):
    assert (
        z["id"] == m.row_id
        and z["group"] == m.group_id
        and z["type"] == m.type
        and z["region"] == (None if pd.isna(m.region) else m.region)
    )
print("Reports", len(daily), len(reports), flush=True)
adj = adjudicate(q, reports, {p.name[:8] for p in daily}).set_index("event_id")
adj.to_csv(out / "daily_evidence.csv")
e.loc[adj.index, "decision"] = adj.status
e.loc[adj.index, "revised"] = adj.candidate_region
assert (
    e.loc[~e.index.isin(adj.index), "region"]
    .eq(e.active_region.reindex(e.index[~e.index.isin(adj.index)]) % 10000 + 10000)
    .fillna(False)
    .all()
)
b = D / "event_reconciliation_v1"
receipt = js(b / "reconciliation_summary.json")
for item in receipt["reference_sources"]:
    pin(R / "event_reconciliation_v1" / item["filename"], item["sha256"])
ref = csv(
    pin(
        b / "reference_events.csv.gz",
        receipt["output_sha256"]["reference_events.csv.gz"],
    )
)
ref = ref[~ref.source_time_problem & ref.peak_utc.notna()].copy()
ref["peak"] = utc(ref.peak_utc)
ref["onset"] = utc(ref.start_utc)
ref = ref[ref.noaa_region.gt(0)]
mx = ref[ref.is_mx & ref.onset.notna()].copy()
peaks = ref.groupby("peak").noaa_region.agg(lambda x: sorted(set(x.astype(int))))
exact = set(zip(mx.peak, mx.onset, mx.noaa_region))
peakreg = set(zip(mx.peak, mx.noaa_region))


def status(x):
    if pd.isna(x.revised):
        return "unresolved"
    if mult[x.time] != 1:
        return "ambiguous_peak"
    if x.time not in peaks:
        return "no_region_reference"
    if peaks[x.time] != [x.revised]:
        return "region_conflict"
    if (x.time, x.start_time, x.revised) in exact:
        return "onset_peak_region_MX"
    if (x.time, x.revised) in peakreg:
        return "peak_region_MX_only"
    return "class_or_timing_review"


e["support"] = [status(x) for x in e.itertuples()]
e["reference_regions"] = e.time.map(peaks)
e["families"] = e.time.map(
    ref.groupby("peak").source_family.agg(lambda x: ";".join(sorted(set(x))))
)
print(e.support.value_counts(), flush=True)
cases = (
    csv(
        D / "gray_box_inventory_v2/forecast_case_inventory.csv.gz",
        usecols=[
            "forecast_case_id",
            "issue_utc",
            "NOAA_AR_clean",
            "NOAA_ARS",
            "issue_tai",
        ],
    )
    .sort_values("issue_utc")
    .set_index("forecast_case_id")
)
assert cases.index.is_unique
starts = utc(cases.issue_utc).astype("int64").to_numpy()
ar = cases.NOAA_AR_clean.to_numpy()
patch = [set(map(int, x.split(","))) for x in cases.NOAA_ARS.astype(str)]
native = pd.to_datetime(cases.issue_tai, format="%Y.%m.%d_%H:%M:%S_TAI")
leaps = np.loadtxt(pin(raw / "Leap_Second.dat"))


def tai(t):
    offset = np.zeros(len(t))
    for _, day, month, year, sec in leaps:
        offset[
            t
            >= pd.Timestamp(int(year), int(month), int(day)) + pd.Timedelta(seconds=sec)
        ] = sec
    return utc(t - pd.to_timedelta(offset, unit="s"))


assert tai(native).eq(utc(cases.issue_utc)).all()
comparison = []
summary = []
scores = []
overlap = []


def links(series):
    return [set(str(x).split(";")) if pd.notna(x) else set() for x in series]


def serial(ids):
    return [";".join(sorted(v)) for v in ids]


def times(t):
    return np.searchsorted(ends, t.value, "left"), np.searchsorted(
        starts, t.value, "left"
    )


for h in [3, 24, 72]:
    long = h == 72
    tag = "_72h" if long else ""
    path = (
        D / "gray_box_aligned_v1/master_cases.csv.gz"
        if long
        else D / f"gray_box_multihorizon_labels_{h}h_v1/candidate_labels_{h}h.csv.gz"
    )
    x = csv(path, index_col="forecast_case_id").loc[cases.index]
    ends = utc(x["outcome_end_utc" + tag]).astype("int64").to_numpy()
    assert np.array_equal(
        ends, tai(native + pd.Timedelta(hours=h)).astype("int64").to_numpy()
    )
    assert np.array_equal(starts, utc(x.issue_utc).astype("int64"))
    valid = x["nominal_span_contains_window" + tag].values
    N = len(cases)
    assert len(x) == N == 153366
    primary, allpatch, unknown, updated, postunknown = [
        defaultdict(set) for _ in range(5)
    ]
    ambiguous = np.zeros(N, dtype=bool)
    for ev, r in e.iterrows():
        l, u = times(r.start_time)
        if pd.isna(r.revised):
            e.loc[ev, f"uncertain_windows_{h}h"] = u - l
        for j in range(l, u):
            if pd.isna(r.region):
                unknown[j].add(ev)
            else:
                if ar[j] == r.region:
                    primary[j].add(ev)
                if r.region in patch[j]:
                    allpatch[j].add(ev)
            if pd.isna(r.revised):
                postunknown[j].add(ev)
            elif ar[j] == r.revised:
                updated[j].add(ev)
            if r.support == "region_conflict" and (
                ar[j] == r.revised or ar[j] in r.reference_regions
            ):
                ambiguous[j] = True
    refhit = np.zeros(N, dtype=bool)
    reverse = []
    for r in mx.drop_duplicates(["onset", "peak", "noaa_region"]).itertuples():
        l, u = times(r.onset)
        js_idx = np.where(ar[l:u] == r.noaa_region)[0] + l
        refhit[js_idx] = True
        neg = int((x["candidate_primary_label" + tag].values[js_idx] == 0).sum())
        if neg:
            reverse.append(
                [r.reference_id, r.onset, r.peak, r.noaa_region, r.flare_class, neg]
            )
    pd.DataFrame(
        reverse,
        columns=[
            "example_reference",
            "onset",
            "peak",
            "region",
            "class",
            "negative_windows",
        ],
    ).to_csv(out / f"reverse_{h}h.csv", index=False)
    assert len(reverse) == 0 or refhit.any()
    for ids, col in [
        (primary, "primary_event_ids"),
        (allpatch, "patch_event_ids"),
        (unknown, "unassigned_region_mx_event_ids" if long else "unknown_mx_event_ids"),
    ]:
        saved = links(x[col + tag])
        assert all(ids.get(j, set()) == v for j, v in enumerate(saved)), (h, col)

    def labels(hits, missing):
        return np.array(
            [
                1 if j in hits else -1 if j in missing or not valid[j] else 0
                for j in range(N)
            ]
        )

    y = labels(primary, unknown)
    yp = labels(allpatch, unknown)
    yn = labels(updated, postunknown)
    for lab, k in [(y, "primary"), (yp, "patch")]:
        assert np.array_equal(lab, x["candidate_" + k + "_label" + tag].fillna(-1)), (
            h,
            k,
        )
    assert not ((y >= 0) & (yn != y)).any()
    ok = set(e.index[e.support == "onset_peak_region_MX"])
    strict = (
        np.array(
            [
                (
                    bool(updated.get(j, set()) & ok)
                    if yn[j] == 1
                    else yn[j] == 0 and not refhit[j] and j not in postunknown
                )
                for j in range(N)
            ]
        )
        & ~ambiguous
    )
    ledger = pd.DataFrame(
        dict(
            issue_utc=cases.issue_utc,
            region=ar,
            original=y,
            patch=yp,
            proposed=yn,
            reference_positive=refhit,
            region_conflict=ambiguous,
            screen=strict,
            proposed_events=serial(updated.get(j, set()) for j in range(N)),
            unresolved_events=serial(postunknown.get(j, set()) for j in range(N)),
        ),
        index=cases.index,
    )
    schedule = csv(
        (
            next(Path("outputs/recovered_vm72").glob("*v1*/inputs/cases.csv.gz"))
            if long
            else Path(f"outputs/short_v2/{h}h/all.csv.gz")
        ),
        index_col="forecast_case_id",
    )
    assert schedule.index.is_unique
    ledger["role"] = schedule.role
    use = schedule[schedule.label.isin([0, 1])]
    assert np.array_equal(ledger.loc[use.index].original, use.label), (
        h,
        "training labels",
    )
    past = {}
    for role, part in use.groupby("role"):
        ids = set().union(
            *(z.split(";") for z in ledger.loc[part.index].proposed_events if z)
        )
        for oldrole, oldids in past.items():
            overlap.append([h, oldrole, role, len(oldids & ids)])
        past[role] = ids
    ledger.to_csv(out / f"windows_{h}h.csv.gz")
    ledger[y != yn].to_csv(out / f"changes_{h}h.csv")
    summary.append(
        [
            h,
            N,
            int((y == 1).sum()),
            int((y == 0).sum()),
            int((y == -1).sum()),
            int((y != yp).sum()),
            int(((y == -1) & (yn == 1)).sum()),
            int(((y == -1) & (yn == 0)).sum()),
            int(((y == 0) & refhit).sum()),
            len(use),
        ]
    )
    print(summary[-1], flush=True)
    if long:
        pred = csv(
            next(
                Path("results/72h_graybox/20261006").glob(
                    "rolling*/operational_replay_log.csv.gz"
                )
            ),
            index_col="forecast_case_id",
        )
        pred = pred[pred.scenario == "nominal_frozen_inputs"].rename(
            columns={"issued_probability": "probability", "issued_alarm": "alert"}
        )
    else:
        pred = csv(
            a.school / f"trust_v1/routes_{h}h.csv.gz", index_col="forecast_case_id"
        )
    assert pred.index.is_unique and np.array_equal(
        ledger.loc[pred.index].original, pred.label
    )
    if long:
        magnetic = csv(
            Path(
                "outputs/sharp72_notebook_v1_20261002T080801721986Z/predictions.csv.gz"
            ),
            index_col="forecast_case_id",
        ).loc[pred.index]
        image = csv(
            next(Path("outputs/recovered_vm72").glob("*master*/*master*.csv.gz")),
            index_col="forecast_case_id",
        ).loc[pred.index]
        assert np.array_equal(magnetic.label, pred.label) and np.array_equal(
            image.label, pred.label
        )
        pred["mag"] = magnetic.probability_gru_mean
        pred["fusion"] = (pred.mag + image.probability) / 2
        threshold = 0.07520002375046413
    else:
        m = csv(
            a.school / f"matched_v2/matched_{h}h.csv.gz", index_col="forecast_case_id"
        ).loc[pred.index]
        assert np.array_equal(m.label, pred.label)
        pred["mag"] = m.SHARP_cal
        pred["fusion"] = m.Fusion_cal
        threshold = js(a.school / "trust_v1/rules.json")[str(h)]["alarms"]["SHARP"]
    for role, g in pred.groupby("role"):
        t = ledger.loc[g.index]
        for label, keep in [
            ("all", np.ones(len(t), bool)),
            ("screen", t.screen),
            (
                "exclude_conflicts",
                ~t.region_conflict & ~(t.reference_positive & t.original.eq(0)),
            ),
        ]:
            b = g[keep]
            Y = b.label.astype(bool)
            A = b.alert.astype(bool)
            ma = b.mag >= threshold
            comparison.append(
                [
                    h,
                    role,
                    label,
                    len(b),
                    int(Y.sum()),
                    *(
                        (b[k] - b.label).pow(2).mean()
                        for k in ["mag", "fusion", "probability"]
                    ),
                    int((ma & ~Y).sum() - (A & ~Y).sum()),
                    int((~A & Y).sum() - (~ma & Y).sum()),
                ]
            )
            scores.append(
                [
                    h,
                    role,
                    label,
                    len(b),
                    int(Y.sum()),
                    int((t.original.eq(0) & t.reference_positive).sum()),
                    int((~Y & A).sum()),
                    int((Y & ~A).sum()),
                    float(((b.probability - b.label) ** 2).mean()),
                    float(A[Y].mean() - A[~Y].mean()),
                ]
            )
e.to_csv(out / "events.csv")
e[e.support != "onset_peak_region_MX"].to_csv(out / "review_queue.csv")
pd.DataFrame(
    summary,
    columns="hours windows positive negative unknown patch_difference new_positive new_negative reference_alert_on_negative scheduled_checked".split(),
).to_csv(out / "windows.csv", index=False)
pd.DataFrame(
    scores,
    columns="hours role subset n positive full_reference_alert_on_negative false_alerts misses brier tss".split(),
).to_csv(out / "scores.csv", index=False)
pd.DataFrame(overlap, columns="hours role_a role_b shared_events".split()).to_csv(
    out / "overlap.csv", index=False
)
e.groupby([e.start_time.dt.year, "support"]).size().to_csv(out / "support.csv")
(out / "hashes.json").write_text(json.dumps(hashes, indent=2))

pd.DataFrame(
    comparison,
    columns="hours role subset n positive SHARP Fusion Routed false_alerts_avoided_vs_SHARP extra_misses_vs_SHARP".split(),
).to_csv(out / "comparison.csv", index=False)
