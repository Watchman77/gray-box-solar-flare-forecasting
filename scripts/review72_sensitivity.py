"""Post hoc descriptive replication of 72 h monitoring and routing sensitivities."""
from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1] / 'results/72h_graybox'
base = root / '20261006'
replay = base / 'rolling_operational_replay_v1'
policy = root / '20261005/supplementary2026_v3'
out = root / 'review_sensitivity_v1'
inc = pd.read_csv(base / 'real_outage_structure_v1/incident_episode_assignments.csv')
keys = ['year','HARPNUM','recovery_class']
inc['time'] = pd.to_datetime(inc.T_REC_dt, utc=True)
inc = inc.sort_values(keys + ['time','sample_id'])
gap = inc.groupby(keys, dropna=False).time.diff().dt.total_seconds()/60
episodes = []
for minutes in (96,192,288):
    group = (gap.isna() | gap.gt(minutes)).cumsum()
    if minutes == 192:
        assert np.array_equal(group, inc.empirical_episode_id.str[1:].astype(int))
    sizes = group.value_counts()
    episodes.append(dict(minutes=minutes, incidents=len(inc), episodes=len(sizes),
                         multi_incidents=int(sizes[sizes>1].sum()), longest=int(sizes.max())))

log = pd.read_csv(replay/'operational_replay_log.csv.gz')
log = log[log.scenario.eq('nominal_frozen_inputs')]
assert log.forecast_case_id.is_unique and log.label.isin([0,1]).all()
ref = pd.read_csv(replay/'past_only_uq_monitor.csv')
issue = pd.to_datetime(log.issue_utc,utc=True)
assert (issue+pd.Timedelta(hours=96)).equals(pd.to_datetime(log.outcome_available_utc,utc=True))
covered = log.fusion_mondrian_state.isin(['singleton_flare','doubleton'])
rows = []
for delay in (12,24,48):
    ready = issue + pd.Timedelta(hours=72+delay)
    for r in ref.itertuples():
        mask = ready.le(pd.Timestamp(r.monitor_time_utc))
        pos = mask & log.label.eq(1)
        rate = covered[pos].mean()
        if delay == 24:
            assert (mask.sum(),pos.sum()) == (r.matured_cases,r.matured_positives)
            np.testing.assert_allclose(rate,r.fusion_flare_conformal_coverage_to_date)
        rows.append(dict(delay=delay,time=r.monitor_time_utc,n=mask.sum(),positive=pos.sum(),coverage=rate))
q = pd.read_csv(policy/'supplementary2026_policy_cases.csv.gz')
summary = pd.read_csv(policy/'supplementary2026_policy_results.csv').set_index('policy_id')
assert q.forecast_case_id.is_unique and len(q)==11118 and q.label.sum()==992
for percentile in (80,90,95):
    key = f'fallback_v3_q{percentile}'
    pred = q[key+'_prediction']
    assert pred.isin([0,1]).all()
    s = summary.loc[key]
    assert (pred*q.label).sum()==s.issued_tp and (pred*(1-q.label)).sum()==s.issued_fp
    assert q[key+'_state'].eq('NORMAL').sum()==s.normal_cases
    print(key,s.issued_tp,s.issued_fp,s.issued_tss)
df = pd.DataFrame(rows)
wide = df.pivot(index='time',columns='delay',values='coverage')
print(episodes,len(wide),wide.count(),wide.sub(wide[24],axis=0).abs().max())
out.mkdir(exist_ok=True)
df.to_csv(out/'delay.csv',index=False)
pd.DataFrame(episodes).to_csv(out/'gap.csv',index=False)

# Fit a convex combination by least squares on model validation only.
artifacts = root.parents[1]/'outputs'
a = pd.read_csv(artifacts/'aia72_inference_v3_20261004/inputs/three_seed_selection_predictions.csv.gz')
s = pd.read_csv(artifacts/'sharp72_notebook_v1_20261002T080801721986Z/predictions.csv.gz')
v = s[s.role.eq('model_validation')].merge(a,on=['forecast_case_id','label'],validate='one_to_one')
assert len(v)==len(a)==3905 and v.label.sum()==416
assert v.issue_utc.str.startswith('2014-0').all()
delta = v.probability_gru_mean - v.probability
weight = np.clip(delta.dot(v.label-v.probability)/delta.dot(delta),0,1)
matched = s[s.role.eq('supplementary_2026')].merge(q,on=['forecast_case_id','label'],validate='one_to_one')
assert len(matched)==len(q)
np.testing.assert_allclose(matched.probability_gru_mean,matched.sharp_probability,atol=1e-7)
scores = []
for name,w in [('equal',.5),('validation',weight),('magnetic',1.)]:
    p = w*q.sharp_probability+(1-w)*q.aia_probability
    assert p.between(0,1).all()
    scores.append(dict(method=name,sharp_weight=w,brier_2026=((q.label-p)**2).mean()))
print(scores)
pd.DataFrame(scores).to_csv(out/'weight.csv',index=False)
