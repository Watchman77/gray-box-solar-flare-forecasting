"""Earlier-only magnetic-state monitor and adaptive combinations for short V2."""
import os,sys,io,zipfile,hashlib
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,str(__import__('pathlib').Path('analysis_deps').resolve()))
from trust_short import P,read,check,digest,save,load,sources,alarm,ap,mean,np,pd,M
import sklearn,scipy
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from threadpoolctl import threadpool_limits
from frame_quality import D
def inputs():
 meta=read(P('results/dataset_package_20261002/manifest.json'))
 root=P('outputs/verified_sharp_v2')
 ix=root/'input_index.csv.gz'
 check(digest(ix)==meta['outputs'][ix.name]['sha256'])
 with zipfile.ZipFile(root/'SHARP_Cycle24_and_GrayBox_20261217.zip') as z:
  b=z.read('graybox/sharp.npy')
  check(hashlib.sha256(b).hexdigest()==meta['outputs']['sharp.npy']['sha256'])
  x=np.load(io.BytesIO(b),allow_pickle=False)
 cfg=read(P('configs/graybox72_physical_state_v1.json'))
 check(meta['feature_order']==cfg['feature_order'] and x.shape==(113433,3,16) and np.isfinite(x).all())
 return pd.read_csv(ix,low_memory=False),x,cfg
def q(a,p):return float(np.quantile(a,p,method='higher'))
def covfit(z,tr):
 lw=LedoitWolf().fit(z[tr])
 score=lw.mahalanobis(z)
 return score,dict(location=lw.location_.tolist(),precision=lw.precision_.tolist(),threshold=q(score[tr],.99))
def monitor(h,t,ix,raw,cfg):
 f=pd.read_csv(f'outputs/short_v2/{h}h/all.csv.gz',low_memory=False)
 check(f[list(ix)].equals(ix) and np.array_equal(ix.tensor_row,np.arange(len(f))))
 tr=f.role.eq('train').values
 check(f.loc[tr,'source_cohort'].eq('cycle24').all() and int(tr.sum())=={'3':28469,'24':27437}[h])
 check((pd.to_datetime(f.outcome_end_utc[tr],utc=True,format='ISO8601')+pd.Timedelta(hours=24)<pd.Timestamp('2014-01-01',tz='UTC')).all())
 names=cfg['feature_order'];families=cfg['feature_families']
 v=raw.copy()
 for name in cfg['signed_magnitude_features']:
  j=names.index(name);v[:,:,j]=np.abs(v[:,:,j])
 check((v>=0).all())
 v=np.log1p(v)
 lo,med,hi=np.quantile(v[tr],[.25,.5,.75],axis=(0,1))
 scale=hi-lo
 check((scale>0).all())
 v=(v-med)/scale
 s=np.stack([np.median(v[:,:,[names.index(n) for n in group]],axis=2) for group in families.values()],axis=2)
 z=np.concatenate([s[:,2],s[:,2]-s[:,0],s[:,2]-2*s[:,1]+s[:,0]],axis=1)
 m=LogisticRegression(C=1.,max_iter=3000,tol=1e-10).fit(z[tr],f.label[tr].values)
 check(m.n_iter_[0]<3000)
 rows=t.tensor_row.values
 t['physical']=m.predict_proba(z[rows])[:,1]
 t['logit_gap']=np.abs(logit(t.physical.clip(1e-6,1-1e-6))-logit(t.Fusion_cal.clip(1e-6,1-1e-6)))
 dist,main=covfit(z,tr)
 keep=np.arange(z.shape[1])%len(families)!=list(families).index('gradients')
 smaller,reduced=covfit(z[:,keep],tr)
 t['distance']=dist[rows]
 t['outside']=t.distance>main['threshold']
 t['outside_no_gradient']=smaller[rows]>reduced['threshold']
 t['gradient']=s[rows,2,list(families).index('gradients')]
 gap=q(t.loc[t.role=='policy_validation','logit_gap'],.99)
 t['inconsistent']=t.logit_gap>gap
 return dict(median=med.tolist(),iqr=scale.tolist(),families=families,logistic_coef=m.coef_[0].tolist(),intercept=float(m.intercept_[0]),full=main,no_gradient=reduced,gap_threshold=gap)
def reasons(t):
 return np.abs(t.SHARP_cal-t.AIA_cal).values,t[['AIA0','AIA1','AIA2']].values.std(1)
def strata(t,c):
 gap,sd=reasons(t)
 return (gap>c['gap']).astype(int)*2+(sd>c['sd']).astype(int)
def fit(t):
 check(t.role.eq('policy_validation').all() and t.mature.lt(pd.Timestamp('2020-01-01',tz='UTC')).all())
 gap,sd=reasons(t)
 c=dict(gap=q(gap,.5),sd=q(sd,.5))
 g=strata(t,c)
 delta=(t.AIA_cal-t.SHARP_cal).values
 residual=(t.label-t.SHARP_cal).values
 def weight(mask,ridge=0):
  x=delta[mask]
  denominator=x@x+ridge
  return float(np.clip((x@residual[mask])/denominator,0,1)) if denominator else 0.
 c['constant']=weight(np.ones(len(g),bool))
 c['weights']=[];c['groups']=[]
 for j in range(4):
  mask=g==j
  c['groups'].append([int(mask.sum()),int(t.label.values[mask].sum())])
  c['weights'].append(weight(mask,0.25))
 return c
def blend(t,c):
 return np.array(c['weights'])[strata(t,c)]
def regimes(t):
 a=t.role.eq('retrospective_cycle25');b=t.role.eq('supplementary_2026')
 return {'cycle25':a,'through_2024':a&(t.when.dt.year<2025),'year_2025':a&(t.when.dt.year==2025),'supplementary_2026':b,'early_2026':b&(t.when.dt.month<4),'april_onward_2026':b&(t.when.dt.month>=4)}
def monitor_stats(g):
 err=(g.Fusion_cal-g.label)**2
 return dict(n=len(g),positive=int(g.label.sum()),outside=mean(g.outside),outside_no_gradient=mean(g.outside_no_gradient),median_gradient=float(g.gradient.median()),gap_flag=mean(g.inconsistent),median_gap=float(g.logit_gap.median()),error_outside=mean(err[g.outside]),error_inside=mean(err[~g.outside]),error_high_gap=mean(err[g.inconsistent]),error_other=mean(err[~g.inconsistent]),physical_AP=ap(g.label.to_numpy(int),g.physical.values))
def run():
 ix,x,cfg=inputs();ids=sources()
 specs={};tables={}
 for h in ('3','24'):
  t=load(h,ids)
  params=monitor(h,t,ix,x,cfg)
  policy=t[t.role=='policy_validation']
  fitparams=fit(policy)
  specs[h]=dict(physical=params,adaptive=fitparams)
  tables[h]=t
 save(D/'fit.json',specs)
 results={}
 for h,t in tables.items():
  t['w']=blend(t,specs[h]['adaptive'])
  t['adaptive']=t.SHARP_cal+t.w*(t.AIA_cal-t.SHARP_cal)
  t['fixed']=t.SHARP_cal+specs[h]['adaptive']['constant']*(t.AIA_cal-t.SHARP_cal)
  summary={k:monitor_stats(t[mask]) for k,mask in regimes(t).items()}
  p=D/f'monitor_{h}h.csv.gz'
  export=t[['forecast_case_id','tensor_row','role','physical','distance','outside','outside_no_gradient','gradient','logit_gap','inconsistent','w','adaptive','fixed']]
  if not p.exists():export.to_csv(p,index=False,compression=dict(method='gzip',mtime=0))
  check(pd.read_csv(p,float_precision='round_trip').equals(export))
  results[h]=dict(monitor=summary,table=digest(p),adaptive=specs[h]['adaptive'])
  print(h,specs[h]['adaptive'])
  print([(k,round(v['outside'],4),round(v['outside_no_gradient'],4)) for k,v in summary.items()])
 save(D/'monitor_summary.json',results)
 return results
if __name__=='__main__':
 with threadpool_limits(1):run()
