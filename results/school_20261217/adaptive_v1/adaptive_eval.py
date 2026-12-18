"""Quality-aware retrospective routing. Keep physical-state diagnostics independent."""
import json
from adaptive_fit import *
from trust_short import measure
from frame_quality import ledger
def frames():
 done=read(D/'scan_done.json')
 check(done['sha256']==digest(D/'frames.jsonl'))
 pins={k:h for k,h,_ in map(json.loads,ledger.open())}
 a=pd.DataFrame.from_records(map(json.loads,(D/'frames.jsonl').open()),columns='key sha schema stamp low_dt high_dt minval maxval flat edge contrast pixel'.split()).set_index('key')
 check(len(a)==done['images']==len(pins)==92157 and a.sha.to_dict()==pins and a.index.is_unique and a.notna().all().all())
 a['offset']=np.maximum(a.low_dt.abs(),a.high_dt.abs())
 a['sid']=a.index.str.split('/').str[-1].str.removesuffix('.npz')
 check(a.sid.is_unique)
 a['stamp']=pd.to_datetime(a.stamp,format='ISO8601')
 a['invalid']=(a.minval<0)|(a.maxval>1)|(a.flat>0)|(a.offset>300)
 summary={}
 for schema,v in a.groupby('schema'):
  summary[schema]=dict(n=len(v),flat=int((v.flat>0).sum()),out_of_range=int(((v.minval<0)|(v.maxval>1)).sum()),late_or_early=int((v.offset>300).sum()),max_offset=float(v.offset.max()),min_signed_offset=float(v.low_dt.min()),max_signed_offset=float(v.high_dt.max()),median_edge=float(v.edge.median()),median_contrast=float(v.contrast.median()),repeated_pixels=int(v.pixel.duplicated(False).sum()),invalid=int(v.invalid.sum()))
 return a,summary
def history(t,h,a):
 g=pd.read_csv(f'outputs/short_v2/{h}h/all.csv.gz',low_memory=False).iloc[t.tensor_row].reset_index(drop=True)
 check(g.forecast_case_id.equals(t.forecast_case_id))
 records=[]
 for lag in (288,192,96):
  k=g[f'history_uri_tminus{lag}'].str.split('/',n=3).str[-1]
  r=a.loc[k].reset_index(drop=True)
  utc=pd.to_datetime(g[f'history_{lag}_UTC'],utc=True,format='ISO8601')
  check(((t.when-utc-pd.Timedelta(minutes=lag)).abs()<=pd.Timedelta(seconds=1)).all())
  # Original frame ID times are nominal native times. UTC history is supplied by the manifest.
  shift=(r.stamp-utc.dt.tz_localize(None)).dt.total_seconds()
  check(shift.between(35,37).all())
  check((r.sid.str.extract(r'_HARP([0-9]+)_',expand=False)==g.source_sample_id.str.extract(r'_HARP([0-9]+)_',expand=False)).all())
  r['early']=utc+pd.to_timedelta(r.low_dt,unit='s')
  r['late']=utc+pd.to_timedelta(r.high_dt,unit='s')
  records.append(r)
 t['offset']=np.maximum.reduce([r.offset.values for r in records])
 t['future']=np.logical_or.reduce([(r.late>=t.when).values for r in records])
 t['reordered']=np.logical_or.reduce([(r.late>=n.early).values for r,n in zip(records[:-1],records[1:])])
 t['lead_seconds']=(t.when-pd.concat([r.late for r in records],axis=1).max(axis=1)).dt.total_seconds()
 t['repeat']=pd.concat([r.pixel for r in records],axis=1).nunique(axis=1)<3
 t['block']=np.logical_or.reduce([r.invalid.values for r in records])|t.repeat|t.future|t.reordered
 t['edge']=np.maximum.reduce([r.edge.values for r in records])
 t['contrast']=np.minimum.reduce([r.contrast.values for r in records])
 policy=t.role=='policy_validation'
 cut=dict(edge=q(t.edge[policy],.99),contrast=q(t.contrast[policy],.01))
 t['warn']=(t.edge>cut['edge'])|(t.contrast<cut['contrast'])
 t['strict']=np.where(t.block,t.SHARP_cal,t.adaptive)
 t['sensitivity']=np.where(t.block|t.warn,t.SHARP_cal,t.adaptive)
 t['checked_equal']=np.where(t.block,t.SHARP_cal,t.Fusion_cal)
 t['warn_equal']=np.where(t.block|t.warn,t.SHARP_cal,t.Fusion_cal)
 t['patch']=g.source_sample_id.str.extract(r'_HARP([0-9]+)_',expand=False)
 t['latest_id']=records[-1].sid
 t['latest_stamp']=records[-1].stamp
 return cut
def stale(g):
 left=g[['when','patch','region']].copy()
 left['t']=left.when-pd.Timedelta(hours=24)
 left['i']=np.arange(len(g))
 right=g[['when','patch','region']].rename(columns={'when':'prior'})
 right['j']=np.arange(len(g))
 pairs=pd.merge_asof(left.sort_values('t'),right.sort_values('prior'),left_on='t',right_on='prior',by=['region','patch'],tolerance=pd.Timedelta(hours=24),direction='backward').dropna()
 i=pairs.i.to_numpy(int);j=pairs.j.to_numpy(int)
 sid=g.latest_id.to_numpy();stamp=g.latest_stamp.to_numpy()
 detected=(sid[i]!=sid[j])|((stamp[i]-stamp[j])>np.timedelta64(300,'s'))
 check(detected.all())
 return dict(tested=len(i),rejected=int(detected.sum()))
def bootstrap(t,c):
 # Region resampling conditional on the earlier fixed median splits.
 group=strata(t,c)
 d=(t.AIA_cal-t.SHARP_cal).values
 e=(t.label-t.SHARP_cal).values
 idx=pd.factorize(t.region)[0];n=idx.max()+1
 draws=np.random.default_rng(2718).integers(0,n,size=(2000,n))
 report=[]
 for j in range(4):
  m=group==j
  a=np.bincount(idx,weights=d*e*m)
  b=np.bincount(idx,weights=d*d*m)
  w=np.clip(a[draws].sum(1)/(.25+b[draws].sum(1)),0,1)
  report.append(dict(interval=np.quantile(w,[.025,.975]).tolist(),positive_regions=len(set(idx[m&(t.label.values==1)])),zero_fraction=mean(w==0)))
 return report
def assess(g,methods,thresholds):
 y=g.label.to_numpy(int)
 reference=(g.SHARP_cal.values-y)**2
 idx=pd.factorize(g.region)[0]
 counts=np.bincount(idx)
 draws=np.random.default_rng(2718).integers(0,len(counts),size=(2000,len(counts)))
 den=counts[draws].sum(1)
 stats={}
 for k in methods:
  p=g[k].values
  diff=(p-y)**2-reference
  samples=np.bincount(idx,weights=diff)[draws].sum(1)/den
  stats[k]=dict(measure(y,p,p>=thresholds[k]),AP=ap(y,p),delta=mean(diff),interval=np.quantile(samples,[.025,.975]).tolist())
 return dict(n=len(g),positives=int(y.sum()),regions=len(counts),positive_outside=int(g.label[g.outside].sum()),flagged=int(g.outside.sum()),inconsistent=int(g.inconsistent.sum()),mean_weight=mean(g.w),stats=stats)
def run_eval(complete):
 ids=sources();res={};params={};tables={}
 summary=read(D/'monitor_summary.json')
 if complete:a,scan=frames()
 for h in ('3','24'):
  t=load(h,ids)
  p=D/f'monitor_{h}h.csv.gz'
  check(digest(p)==summary[h]['table'])
  extra=pd.read_csv(p,float_precision='round_trip')
  keys=['forecast_case_id','role','tensor_row']
  check(t[keys].equals(extra[keys]))
  t=t.join(extra.drop(columns=keys))
  policy=t[t.role=='policy_validation']
  c=summary[h]['adaptive']
  check(fit(policy)==c and np.array_equal(t.w,blend(t,c)))
  methods=['SHARP_cal','AIA_cal','Fusion_cal','fixed','adaptive']
  par=dict(stability=bootstrap(policy,c))
  if complete:
   par['quality']=history(t,h,a)
   methods+=['strict','sensitivity','checked_equal','warn_equal']
  policy=t[t.role=='policy_validation']
  par['alarms']={k:alarm(policy.label.to_numpy(int),policy[k].values) for k in methods}
  params[h]=par
  tables[h]=t
 save(D/('policy.json' if complete else 'precheck.json'),params)
 for h,t in tables.items():
  records={}
  for k,mask in regimes(t).items():
   g=t[mask]
   row=assess(g,methods,params[h]['alarms'])
   if complete:
    row['quality']=dict(offset_cases=int((g.offset>300).sum()),future=int(g.future.sum()),reordered=int(g.reordered.sum()),min_lead_seconds=float(g.lead_seconds.min()),fallback_changed=int((g.strict!=g.adaptive).sum()),blocked=int(g.block.sum()),repeat=int(g.repeat.sum()),warnings=int(g.warn.sum()),edge=int((g.edge>params[h]['quality']['edge']).sum()),contrast=int((g.contrast<params[h]['quality']['contrast']).sum()))
    if k in ('cycle25','supplementary_2026'):row['stale']=stale(g)
   records[k]=row
   if k in ('cycle25','supplementary_2026'):print(h,k,row['stats']['adaptive'],row.get('quality'),flush=True)
  if complete:
   p=D/f'quality_route_{h}h.csv.gz'
   x=t[['forecast_case_id','role','offset','lead_seconds','future','reordered','block','repeat','edge','contrast','warn','strict','sensitivity','checked_equal','warn_equal']]
   if not p.exists():x.to_csv(p,index=False,compression=dict(method='gzip',mtime=0))
   check(pd.read_csv(p,float_precision='round_trip').equals(x))
  res[h]=records
 if complete:
  save(D/'image_summary.json',scan)
  save(D/'evaluation.json',res)
 else:save(D/'adaptive_check.json',res)
if __name__=='__main__':run_eval('--precheck' not in sys.argv)
