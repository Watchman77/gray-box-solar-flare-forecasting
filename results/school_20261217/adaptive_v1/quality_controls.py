"""Generate controlled corruptions in RAM only. The source image is untouched."""
from frame_quality import *
k,h,_=json.loads(ledger.open().readline())
b=(base/k).read_bytes()
row=extract(k,b,h)
z=np.load(io.BytesIO(b),allow_pickle=False)
fields={key:z[key] for key in ['x','wavelengths','sample_id','T_REC_dt','channel_metadata']}
def test(changes,mode):
 buf=io.BytesIO();np.savez(buf,**(fields|changes))
 data=buf.getvalue()
 try:
  a=extract(k,data,h if mode=='digest' else hashlib.sha256(data).hexdigest())
 except (ValueError,KeyError):
  return mode in ('digest','invalid')
 return {'contrast':a[8]>0,'range':a[7]>1,'early':a[4]<-300,'same':a[-1]==row[-1]}.get(mode,False)
x=fields['x'].copy()
x[:,:,0]=0
v=fields['x'].copy();v[0,0,0]=np.nan
u=fields['x'].copy();u[0,0,0]=1.1
meta=json.loads(str(fields['channel_metadata']))
meta['94']['used_time']='2024-12-31 00:00:00'
checks=dict(original=row[8]==0 and max(abs(row[4]),abs(row[5]))<=300,
 wrong_hash=test({},'digest'),pixel_replay=test({},'same'),
 invalid_channels=test({'wavelengths':fields['wavelengths'][::-1]},'invalid'),
 invalid_identity=test({'sample_id':'mismatch'},'invalid'),
 nonfinite=test({'x':v},'invalid'),flat_channel=test({'x':x},'contrast'),
 out_of_range=test({'x':u},'range'),stale_channel=test({'channel_metadata':json.dumps(meta)},'early'))
check(all(checks.values()))
print(checks)
save(D/'controls.json',checks)
