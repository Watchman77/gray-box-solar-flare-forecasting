"""Independent audit of stored outputs and exclusion sensitivity."""
from adaptive_eval import *
from sklearn.metrics import average_precision_score
def verify():
 ids=sources();result={}
 check(read(D/'scan_contract.json')['script']==digest(P('frame_quality.py')))
 check(all(read(D/'controls.json').values()))
 check(read(D/'scan_done.json')['sha256']==digest(D/'frames.jsonl'))
 spec=read(D/'fit.json')
 idx,raw,config=inputs()
 lines=[json.loads(x) for x in (D/'frames.jsonl').open()]
 times={x[0]:pd.Timestamp(x[3])+pd.to_timedelta(x[5],unit='s') for x in lines}
 for h in ['3','24']:
  t=load(h,ids)
  qc=pd.read_csv(D/f'quality_route_{h}h.csv.gz',float_precision='round_trip')
  mon=pd.read_csv(D/f'monitor_{h}h.csv.gz',float_precision='round_trip')
  for x in [qc,mon]:check(x.forecast_case_id.equals(t.forecast_case_id) and x.role.equals(t.role))
  t['block']=qc.block
  p=spec[h]['physical']
  rr=raw[t.tensor_row.values]
  z=(np.log1p(abs(rr))-np.array(p['median']))/np.array(p['iqr'])
  columns=[]
  for group in p['families'].values():
   w=np.median(z[:,:,[config['feature_order'].index(x) for x in group]],axis=2)
   columns.append(w)
  u=np.stack(columns,axis=-1)
  v=np.hstack([u[:,-1],np.diff(u[:,[0,2]],axis=1)[:,0],np.diff(u,n=2,axis=1)[:,0]])
  prob=1/(1+np.exp(-(v@p['logistic_coef']+p['intercept'])))
  a=v-p['full']['location']
  distance=np.einsum('ij,ij->i',a@p['full']['precision'],a)
  check(np.allclose(prob,mon.physical,atol=1e-13,rtol=0) and np.allclose(distance,mon.distance,atol=1e-9,rtol=1e-10))
  check(np.array_equal(distance>p['full']['threshold'],mon.outside))
  # Sensitivity when reading recorded observation clocks directly as UTC.
  g=idx.iloc[t.tensor_row].reset_index(drop=True)
  dates=[pd.to_datetime(g[f'history_uri_tminus{lag}'].str.split('/',n=3).str[-1].map(times),utc=True) for lag in [288,192,96]]
  check(all(x.notna().all() for x in dates))
  lead=(t.when-pd.concat(dates,axis=1).max(axis=1)).dt.total_seconds()
  check((lead>0).all())
  mask=t.role.eq('policy_validation')&~qc.block
  c=fit(t[mask])
  w=blend(t,c)
  new=np.where(qc.block,t.SHARP_cal,t.SHARP_cal+w*(t.AIA_cal-t.SHARP_cal))
  check(np.allclose(qc.strict,np.where(qc.block,t.SHARP_cal,mon.w*t.AIA_cal+(1-mon.w)*t.SHARP_cal),rtol=0,atol=1e-15))
  t['cleanfit']=new
  t['w']=w
  t['outside']=mon.outside
  t['inconsistent']=mon.inconsistent
  limit=alarm(t.loc[mask,'label'].to_numpy(int),new[mask])
  par=read(D/'policy.json')[h]
  x=dict(min_lead_if_utc=float(lead.min()),blocked_by_role=qc.groupby('role').block.sum().to_dict(),order_issues=int(qc.reordered.sum()),clean_settings=c,eligible=int(mask.sum()),results={})
  for role in ['cycle25','supplementary_2026']:
   keep=regimes(t)[role]
   r=read(D/'evaluation.json')[h][role]
   check(r['stale']['tested']==read(D.parent/'trust_v1/stale.json')[h+'h_'+('retrospective_cycle25' if role=='cycle25' else role)]['eligible'])
   for k,series in [('adaptive',mon.adaptive),('strict',qc.strict),('sensitivity',qc.sensitivity),('SHARP_cal',t.SHARP_cal)]:
    y=t.label[keep].values
    b=series[keep].values
    saved=r['stats'][k]
    check(abs(saved['brier_issued']-np.mean((y-b)**2))<1e-14 and abs(average_precision_score(y,b)-saved['AP'])<1e-12)
   x['results'][role]=assess(t[keep],['cleanfit'],dict(cleanfit=limit))['stats']['cleanfit']
  result[h]=x
  print(h,x['min_lead_if_utc'],x['clean_settings']['weights'],[(k,v['delta']) for k,v in x['results'].items()])
 save(D/'verification.json',result)
if __name__=='__main__':verify()
