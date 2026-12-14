from pathlib import Path
import json,hashlib,gzip,io,pandas as pd
import sys, numpy as np
b=Path(sys.argv[1])
dest=Path(sys.argv[2])
idx={r['path']:r for r in map(json.loads,(b/'home_source_sha256.jsonl').open()) if 'path' in r and 'sha256' in r}
def read(k):
 r=idx[k]
 data=(b/'home_objects'/r['sha256']).read_bytes()
 assert len(data)==r['size'] and hashlib.sha256(data).hexdigest()==r['sha256']
 return data
m='graybox_aia72_master_predictions_v2_20261005/'
old='graybox_aia72_inference_v1_20261004/'
cont='graybox_aia72_inference_cont2_20261005/'

manifest=json.loads(read(m+'manifest.json'))
table=pd.read_csv(io.BytesIO(read(m+'source_artifacts.csv')))
master=m+'graybox_aia72_master_predictions.csv.gz'
def frame(k):
 df=pd.read_csv(io.BytesIO(read(k)),compression='gzip',low_memory=False).set_index('forecast_case_id')
 assert df.index.is_unique
 return df
d=frame(master)
assert idx[master]['sha256']==manifest['master_sha256']=='17300093b88b7c61ecadf5eb28acba0d6d023b340d7740807852dd4352b22b46'
cases=old+'inputs/cases.csv.gz'
blocks=old+'inputs/blocks.json'
c=frame(cases)
schedule={r['block_id']:r['case_ids'] for r in json.loads(read(blocks))}
assert idx[cases]['sha256']==manifest['frozen_cases_sha256'] and idx[blocks]['sha256']==manifest['frozen_blocks_sha256']
assert set(d.index)==set(c.index[c.role!='train']) and len(d)==71010
assert d.role.value_counts().to_dict()==manifest['roles']
for col in ['label','role']: assert d[col].eq(c.loc[d.index,col]).all()
receipt=cont+'execution_receipt.json'
result=cont+'predictions/result.json'
first=old+'execution/execution_receipt.json'
config=old+'bundle/configs/aia72_inference_v1.json'
cfg=read(config).decode()
assert idx[config]['sha256']==json.loads(read(first))['contract_sha256']=='95394d9f7db945c556e8600979e59837c26de6d28d910abbac11c725af3b4257'
rc=json.loads(read(receipt))
assert rc['returncode']==0 and rc['result_sha256']==idx[result]['sha256']
later={r['block_id']:r['predictions_sha256'] for r in json.loads(read(result))['blocks']}
files=[master,m+'manifest.json',m+'source_artifacts.csv',cases,blocks,receipt,result,first,config,cont+'worker.py','build_graybox_aia72_master_predictions_v2.py']
for name in ['seed_17_best.pt','seed_29_best.pt','seed_43_best.pt','normalization.json']:
 k=old+'inputs/'+name
 assert hashlib.sha256(read(k)).hexdigest() in cfg
 files.append(k)
proof=old+'execution/predictions/proofs/supplementary_2026_002048_002560.tar.gz'
assert hashlib.sha256(read(proof)).hexdigest()==manifest['recovered_block']['proof_archive_sha256']
selection=old+'inputs/three_seed_selection_predictions.csv.gz'
files.extend([proof,selection])
print('cleanup',json.loads(read(first))['cleanup_verified'])
seen=[]
cols=['probability_seed_17','probability_seed_29','probability_seed_43','probability']
for r in table.itertuples():
 k=r.path.removeprefix('/home/abmoses2000/')
 f=frame(k)
 assert idx[k]['sha256']==r.sha256 and len(f)==r.rows
 if r.source=='continuation_2':assert later[r.block_id]==r.sha256
 if r.role!='model_validation': assert list(f.index)==schedule[r.block_id]
 z=d.loc[f.index]
 assert z._prediction_source.eq(r.source).all() and z.role.eq(r.role).all()
 np.testing.assert_allclose(z[cols],f[cols],atol=1e-12,rtol=0)
 if r.role=='model_validation': np.testing.assert_allclose(z[cols],frame(selection).loc[z.index,cols],atol=1e-12,rtol=0)
 else:
  src=k.replace('_predictions.csv.gz','_sources.json')
  if src in idx: files.append(src)
 seen.extend(f.index)
 files.append(k)
assert len(seen)==len(set(seen))==len(d) and len(table)==135
assert d._prediction_source.value_counts().to_dict()==manifest['prediction_source_counts']
print(len(seen),len(later),d._prediction_source.value_counts().to_dict())
for k in files:
 assert k.startswith((old,cont,m,'build_graybox_aia72_master_predictions_v2.py')) and '..' not in Path(k).parts
 p=dest/k
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_bytes(read(k))
(dest/'SHA256SUMS').write_text(''.join(idx[k]['sha256']+'  '+k+'\n' for k in files))
