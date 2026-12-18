"""Exploratory matched short-horizon routing, using only earlier roles for cutoffs.
Run from the private workstation work folder with the original V2 study restored.
"""
import json, hashlib, zipfile
from pathlib import Path as P
import pandas as pd
import numpy as np
from scripts.conformal_sharp import fit_thresholds,predict_sets

O=P('../outputs')
M=O/'matched_v2'
D=O/'trust_v1'
R=P('results/72h_graybox/20261006/real_outage_replay_v1')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(x):
 if not x:raise ValueError('Input or consistency check failed')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,x):
 s=json.dumps(x,indent=2,allow_nan=False)+chr(10)
 if p.exists():check(p.read_text()==s)
 else:p.write_text(s,encoding='utf8',newline=chr(10))
def mean(x):return float(np.mean(x)) if len(x) else None
def ap(y,p):
 order=np.argsort(-p)
 ranks=np.flatnonzero(np.r_[np.diff(p[order])!=0,True])
 tp=y[order].cumsum()[ranks]
 return float((np.diff(np.r_[0,tp])*tp/(ranks+1)).sum()/y.sum())
def alarm(y,p):
 order=np.argsort(-p)
 ix=np.flatnonzero(np.r_[np.diff(p[order])!=0,True])
 tp=y[order].cumsum()[ix]
 tss=tp/y.sum()-(ix+1-tp)/(len(y)-y.sum())
 return float(p[order[ix[tss.argmax()]]])
def sources():
 archive=O/'GrayBox_Matched_V2_20261218_001420.zip'
 check(digest(archive)=='9fcdcf5f09dc599dcaf8d40f317c0aa527401dfde998804ba4fd6b786ccf259c')
 with zipfile.ZipFile(archive) as z:
  for k in ('calibration_3h.json','calibration_24h.json','comparison.json'):
   check(z.read('outputs/matched_v2/'+k)==(M/k).read_bytes())
 ids=set()
 for r in read(R/'protocol.json')['upstream_sources']:
  file=R/'upstream_aia_metadata'/P(r['path']).name
  if file.name.startswith('recovery_inventory'):
   check(digest(file)==r['sha256'])
   ids.update(pd.read_csv(file).sample_id)
 check(len(ids)==6461 and ids==set(pd.read_csv(R/'real_acquisition_incidents.csv').sample_id))
 return ids
def load(h,ids):
 ref=read(M/'comparison.json')[h]
 p=M/f'matched_{h}h.csv.gz'
 a=P(f'outputs/short_v2/{h}h/all.csv.gz')
 check(digest(p)==ref['table_sha256'] and digest(a)==ref['audit']['manifest'])
 t=pd.read_csv(p,float_precision='round_trip')
 f=pd.read_csv(a,low_memory=False)
 g=f[f.role.isin(['probability_calibration','conformal_calibration','policy_validation','retrospective_cycle25','supplementary_2026'])].reset_index(drop=True)
 check(g.forecast_case_id.is_unique and t.label.isin([0,1]).all())
 keys=['forecast_case_id','tensor_row','role','label','issue_utc','horizon_hours','history_96_UTC']
 check(t[keys].equals(g[keys]))
 t['region']=g.region_component_id
 t['when']=pd.to_datetime(t.issue_utc,utc=True,format='ISO8601')
 t['mature']=pd.to_datetime(g.outcome_end_utc,utc=True,format='ISO8601')+pd.Timedelta(hours=24)
 t['incident']=False
 for lag in (288,192,96):
  names=g[f'history_uri_tminus{lag}'].str.rsplit('/',n=1).str[-1].str.removesuffix('.npz')
  t['incident'] |= names.isin(ids)
 seeds={}
 for k,path in [('SHARP',O/f'sharp_refit_v2/{h}h/predictions.csv.gz'),('AIA',O/f'short_inference_v1/predictions_{h}h.csv.gz')]:
  check(digest(path)==ref['inputs'][k])
  x=pd.read_csv(path,float_precision='round_trip')
  check(t[keys].equals(x[keys]))
  seeds[k]=x[[f'probability_seed_{s}' for s in (17,29,43)]].values
  check(np.allclose(seeds[k].mean(1),t[k],atol=1e-15,rtol=0))
  for j in range(3):t[k+str(j)]=seeds[k][:,j]
 check(np.array_equal(t.Fusion,(t.SHARP+t.AIA)/2))
 t['spread']=((seeds['SHARP']+seeds['AIA'])/2).std(axis=1)
 t['gap']=(t.SHARP-t.AIA).abs()
 p=t.Fusion_cal.clip(1e-12,1-1e-12)
 t['entropy']=-p*np.log(p)-(1-p)*np.log1p(-p)
 threshold=read(M/f'calibration_{h}h.json')['Fusion']['thresholds']['class_conditional_0.1']
 u=t[t.role=='conformal_calibration']
 check(threshold==fit_thresholds(u.Fusion_cal.values,u.label.values,'class_conditional',.1))
 t['singleton']=predict_sets(t.Fusion_cal.values,threshold).sum(1)==1
 return t
features=['spread','gap','entropy']
branches=['SHARP','AIA','Fusion']
def lock(t):
 check(t.role.eq('policy_validation').all() and t.mature.lt(pd.Timestamp('2020-01-01',tz='UTC')).all() and t.when.ge(pd.Timestamp('2015-07-01',tz='UTC')).all())
 y=t.label.to_numpy(int)
 check(set(y)=={0,1})
 return dict(n=len(y),positives=int(y.sum()),limits={str(q):np.quantile(t[features].values,q/100,axis=0,method='higher').tolist() for q in (80,90,95)},alarms={k:alarm(y,t[k+'_cal'].values) for k in branches})
def measure(y,p,yes):
 valid=np.isfinite(p)
 yy=y.astype(bool)
 tp=int((yes&yy&valid).sum());fp=int((yes&~yy&valid).sum())
 fn=int((~yes&yy&valid).sum());tn=int((~yes&~yy&valid).sum())
 check(tp+fp+fn+tn==valid.sum())
 return dict(issued=int(valid.sum()),withheld_positive=int(yy[~valid].sum()),tp=tp,fp=fp,fn=fn,tn=tn,recall_all=tp/int(yy.sum()),recall_issued=tp/(tp+fn) if tp+fn else None,precision=tp/(tp+fp) if tp+fp else None,brier_issued=mean((y[valid]-p[valid])**2))
def evaluate(g,c):
 y=g.label.to_numpy(int);n=len(y);s=g.SHARP_cal.values;f=g.Fusion_cal.values
 result=dict(n=n,positive=int(y.sum()),branches={},scenarios={})
 for k in branches:
  p=g[k+'_cal'].values
  raw=g[k].values
  result['branches'][k]=dict(measure(y,p,p>=c['alarms'][k]),raw_AP=ap(y,raw),raw_brier=mean((raw-y)**2),positive_mean=mean(p[y==1]),negative_mean=mean(p[y==0]),positive_error_contribution=float(((1-p)**2*y).mean()),negative_error_contribution=float((p**2*(1-y)).mean()),seed_AP=[ap(y,g[k+str(j)].values) for j in range(3)] if k!='Fusion' else [])
 raw=(g.Fusion.values-y)**2-(g.SHARP.values-y)**2
 adjusted=(f-y)**2-(s-y)**2
 result['diagnosis']=dict(raw_difference=mean(raw),calibration_change=mean(adjusted-raw),positive_difference=mean(adjusted*y),negative_difference=mean(adjusted*(1-y)))
 none=np.zeros(n,bool);allrows=~none
 def route(name,q=90,aia_off=none,sharp_off=none):
  trusted=g.singleton.values&(g[features].values<=c['limits'][str(q)]).all(1)
  normal=trusted&~aia_off&~sharp_off
  degraded=~normal&~sharp_off
  p=np.where(sharp_off,np.nan,np.where(normal,f,s))
  yes=p>=np.where(normal,c['alarms']['Fusion'],c['alarms']['SHARP'])
  check(np.isnan(p).sum()==sharp_off.sum() and np.array_equal(p[degraded],s[degraded]))
  result['scenarios'][name]=dict(measure(y,p,yes),normal=int(normal.sum()),degraded=int(degraded.sum()),abstain=int(sharp_off.sum()),normal_positive=int(y[normal].sum()),masked_AIA=int(aia_off.sum()),normal_brier_delta=mean(adjusted[normal]))
  return normal,p,yes
 normal,p,yes=route('q90')
 route('q80',80);route('q95',95)
 route('recorded_history_incidents',aia_off=g.incident.values)
 route('AIA_off',aia_off=allrows)
 route('SHARP_off',sharp_off=allrows)
 route('both_off',aia_off=allrows,sharp_off=allrows)
 check(result['scenarios']['AIA_off']['brier_issued']==result['branches']['SHARP']['brier_issued'])
 days=(g.when.dt.floor('D')-pd.Timestamp('2020-01-01',tz='UTC')).dt.days.values
 for phase in range(10):
  off=days%10==phase
  route('AIA_day_'+str(phase),aia_off=off)
  route('SHARP_day_'+str(phase),sharp_off=off)
 check(sum(result['scenarios']['SHARP_day_'+str(i)]['withheld_positive'] for i in range(10))==y.sum())
 diff=(p-y)**2-(s-y)**2
 ix=pd.factorize(g.region)[0]
 counts=np.bincount(ix);weights=np.bincount(ix,weights=diff)
 draws=np.random.default_rng(2718).integers(0,len(counts),size=(2000,len(counts)))
 result['q90_minus_SHARP']=dict(delta=mean(diff),paired_region_interval=np.quantile(weights[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist())
 export=g[['forecast_case_id','tensor_row','role','label','when','incident','singleton']+features].copy()
 export['state']=np.where(normal,'NORMAL','DEGRADED')
 export['probability']=p;export['alert']=yes
 return result,export
def run():
 D.mkdir(exist_ok=True)
 ids=sources()
 tables={h:load(h,ids) for h in ('3','24')}
 rules={h:lock(t[t.role=='policy_validation']) for h,t in tables.items()}
 save(D/'rules.json',rules)
 summary={}
 for h,t in tables.items():
  parts=[]
  for role in ['retrospective_cycle25','supplementary_2026']:
   r,g=evaluate(t[t.role==role],rules[h])
   summary[h+'h_'+role]=r
   parts.append(g)
   print(h,role,r['scenarios']['q90'],r['q90_minus_SHARP'],r['diagnosis'])
  p=D/f'routes_{h}h.csv.gz'
  x=pd.concat(parts,ignore_index=True)
  if not p.exists():x.to_csv(p,index=False,compression=dict(method='gzip',mtime=0))
  z=pd.read_csv(p,float_precision='round_trip')
  check(z.forecast_case_id.equals(x.forecast_case_id) and z.probability.equals(x.probability) and z.state.equals(x.state))
 save(D/'metrics.json',summary)
if __name__=='__main__':run()
