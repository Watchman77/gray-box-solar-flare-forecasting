"""Same-patch stale AIA stress test and independent verification of the routing rows."""
from trust_short import *
def stale(h):
 ids=sources()
 t=load(h,ids)
 c=read(D/'rules.json')[h]
 f=pd.read_csv(P(f'outputs/short_v2/{h}h/all.csv.gz'),low_memory=False)
 t['patch']=f.set_index('forecast_case_id').loc[t.forecast_case_id,'source_sample_id'].str.extract(r'_HARP([0-9]+)_',expand=False).values
 check(t.patch.notna().all())
 recorded=pd.read_csv(D/f'routes_{h}h.csv.gz',float_precision='round_trip').set_index('forecast_case_id')
 params=read(M/f'calibration_{h}h.json')['Fusion']
 par=params['parameters']
 check(par['method']=='platt')
 cut=params['thresholds']['class_conditional_0.1']['thresholds']
 result={}
 for role in ['retrospective_cycle25','supplementary_2026']:
  g=t[t.role==role].reset_index(drop=True)
  base=recorded.loc[g.forecast_case_id]
  check(np.array_equal(base.label,g.label))
  left=g[['when','patch','region']].copy()
  left['t']=left.when-pd.Timedelta(hours=24)
  left['i']=g.index
  right=g[['when','patch','region']].rename(columns={'when':'prior'})
  right['j']=g.index
  pairs=pd.merge_asof(left.sort_values('t'),right.sort_values('prior'),left_on='t',right_on='prior',by=['region','patch'],tolerance=pd.Timedelta(hours=24),direction='backward').dropna().sort_values('i')
  check((pairs.prior<=pairs.t).all() and pairs.i.is_unique)
  i=pairs.i.to_numpy(int);j=pairs.j.to_numpy(int)
  y=g.label.to_numpy(int)
  a=g[['AIA0','AIA1','AIA2']].values
  s=g[['SHARP0','SHARP1','SHARP2']].values
  fallback=g.SHARP_cal.values
  def response(a,detected):
   fused=(s+a)*.5
   p=fused.mean(1).clip(par['epsilon'],1-par['epsilon'])
   p=1/(1+np.exp(-par['intercept']-par['slope']*np.log(p/(1-p))))
   one=(p<=cut['0']['threshold'])^((1-p)<=cut['1']['threshold'])
   amax,bmax,cmax=c['limits']['90']
   normal=one&(fused.std(axis=1)<=amax)&(abs(a.mean(1)-s.mean(1))<=bmax)&(-p*np.log(p)-(1-p)*np.log1p(-p)<=cmax)
   if detected:normal[i]=False
   issued=np.where(normal,p,fallback)
   yes=issued>=np.where(normal,c['alarms']['Fusion'],c['alarms']['SHARP'])
   return normal,issued,yes
  clean=response(a,False)
  check(np.array_equal(clean[0],base.state.eq('NORMAL')) and np.allclose(clean[1],base.probability,rtol=0,atol=1e-14) and np.array_equal(clean[2],base.alert))
  bad=a.copy();bad[i]=a[j]
  x={'eligible':len(i),'positive':int(y[i].sum()),'total':len(g)}
  for name,(norm,prob,alarm_flags) in [('clean',clean),('flagged',response(bad,True)),('silent',response(bad,False))]:
   x[name]=dict(measure(y[i],prob[i],alarm_flags[i]),normal=int(norm[i].sum()),alert_flips=int((alarm_flags[i]!=clean[2][i]).sum()))
  result[h+'h_'+role]=x
  print(h,role,len(i),x['silent']['normal'],x['silent']['alert_flips'],x['clean']['brier_issued'],x['silent']['brier_issued'])
 return result
if __name__=='__main__':save(D/'stale.json',stale('3')|stale('24'))
