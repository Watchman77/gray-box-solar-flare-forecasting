"""Read only pinned AIA frames. No target fields are read."""
import collections,concurrent.futures as cf,datetime as dt,io,json,hashlib,time
from pathlib import Path as P
import numpy as np
from scripts.aia_io import load_aia_frame,WAVELENGTHS
from trust_short import check,digest,save,read
D=P('../outputs/adaptive_v1')
ledger=P('outputs/seagate_eval_v1.jsonl')
import os
base=P(os.environ['AIA_BUCKET_ROOT'])
def instant(s):
 x=dt.datetime.fromisoformat(str(s))
 return x if x.tzinfo is None else x.astimezone(dt.timezone.utc).replace(tzinfo=None)
def extract(k,b,h):
 check(hashlib.sha256(b).hexdigest()==h)
 x,_=load_aia_frame(io.BytesIO(b))
 with np.load(io.BytesIO(b),allow_pickle=False) as z:
  sid=str(z['sample_id'])
  check(sid==P(k).stem)
  t=instant(z['T_REC_dt'])
  schema='channels' if 'channel_metadata' in z else 'single'
  if schema=='channels':
   m=json.loads(str(z['channel_metadata']))
   used=[instant(m[str(w)]['used_time']) for w in WAVELENGTHS]
  else:used=[instant(z['used_timestamp'])]
 check(t.strftime('%Y%m%d_%H%M')==sid[:13])
 delta=[(a-t).total_seconds() for a in used]
 y=np.ascontiguousarray(x.transpose(2,0,1)).reshape(6,-1)
 low=y.min(1);high=y.max(1)
 edge=((y==0)|(y==1)).mean(1)
 contrast=x[::4,::4].reshape(-1,6).std(0,dtype=np.float64)
 return [k,h,schema,t.isoformat(),min(delta),max(delta),float(low.min()),float(high.max()),int((high==low).sum()),float(edge.max()),float(contrast.min()),hashlib.sha256(np.ascontiguousarray(x)).hexdigest()]
def scan():
 D.mkdir(exist_ok=True)
 check(digest(ledger)=='33f9e399e5a6a03cc31801d68efc918946da82da65133b43967fb7aae1f64252')
 pins={k:h for k,h,_ in map(json.loads,ledger.open())}
 check(len(pins)==92157)
 save(D/'scan_contract.json',dict(script=digest(P(__file__)),ledger=digest(ledger),numpy=np.__version__,loader=digest(P('scripts/aia_io.py'))))
 out=D/'frames.jsonl'
 done=set()
 if out.exists():
  for line in out.open():
   r=json.loads(line)
   check(pins[r[0]]==r[1] and len(r)==12 and r[0] not in done)
   done.add(r[0])
 start=time.monotonic();first=len(done)
 q=collections.deque()
 with cf.ThreadPoolExecutor(5) as pool,out.open('a') as file:
  def emit():
   k,f=q.popleft()
   try:r=f.result()
   except Exception:print(k,flush=True);raise
   file.write(json.dumps(r,allow_nan=False)+chr(10))
   done.add(k)
   if len(done)%500==0 or len(done)==len(pins):
    file.flush()
    print(len(done),len(pins),round((len(pins)-len(done))*(time.monotonic()-start)/(len(done)-first)),flush=True)
  for k,h in pins.items():
   if k in done:continue
   q.append((k,pool.submit(extract,k,(base/k).read_bytes(),h)))
   if len(q)>=10:emit()
  while q:emit()
 check(done==pins.keys())
 save(D/'scan_done.json',dict(images=len(done),sha256=digest(out)))
if __name__=='__main__':scan()
