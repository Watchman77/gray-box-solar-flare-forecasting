"""Short-horizon exploratory cohorts and resumable single-GPU training."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch

from scripts.aia72_data import LAGS, validate_case_times
from scripts.aia72_vm_data import ExistingAIA72Dataset, prepare_normalization, write_json
from scripts.dataset_io import file_sha256
from scripts.prepare_multihorizon_aia_inputs import BLOCKS
from scripts.train_aia72_gpu import train_seed

URI = [f'history_uri_tminus{x}' for x in LAGS]
PREFIX = 'gs://suryabench-sharp-pipeline-bamidele/'
BASE = Path('outputs/short_v2')


def cohort(h):
    if h not in (3, 24):
        raise ValueError('Expected 3 or 24 hours')
    data = Path('data/processed')
    index = data/'gray_box_aligned_v1/input_index.csv.gz'
    labels = data/f'gray_box_multihorizon_labels_{h}h_v1/candidate_labels_{h}h.csv.gz'
    receipt = json.loads((Path(f'outputs/multihorizon_aia_inputs_v1/{h}h/preparation.json')).read_text())
    if (file_sha256(index), file_sha256(labels)) != (receipt['input_index_sha256'], receipt['candidate_labels_sha256']):
        raise ValueError('Input hash mismatch')
    idx = pd.read_csv(index, low_memory=False)
    lab = pd.read_csv(labels, low_memory=False)
    d = idx.merge(lab, on='forecast_case_id', how='left', validate='one_to_one', suffixes=('', '_label'))
    if not d.horizon_hours.eq(h).all() or not np.array_equal(d.tensor_row, np.arange(len(d))):
        raise ValueError('Horizon or tensor alignment mismatch')
    validate_case_times(d)
    issue = pd.to_datetime(d.issue_utc, utc=True)
    end = pd.to_datetime(d.outcome_end_utc, utc=True)
    if not issue.equals(pd.to_datetime(d.issue_utc_label, utc=True)) or not (
            end-issue-pd.Timedelta(hours=h)).abs().le(pd.Timedelta(seconds=1)).all():
        raise ValueError('Issue or elapsed horizon mismatch')
    d['label'] = d.candidate_primary_label
    if not d.label.dropna().isin([0, 1]).all():
        raise ValueError('Invalid candidate label')
    d['role'] = 'outside_blocks'
    for role, start, stop in BLOCKS:
        boundary = pd.Timestamp(stop, tz='UTC')
        mask = (issue >= pd.Timestamp(start, tz='UTC')) & (issue < boundary)
        d.loc[mask, 'role'] = role
        if role not in ('retrospective_cycle25', 'supplementary_2026'):
            d.loc[mask & (end + pd.Timedelta(hours=24) >= boundary), 'role'] = 'purged'
    d.loc[d.label.isna(), 'role'] = 'unknown'
    fit = d[d.role.isin(['train','model_validation'])].copy()
    if fit.groupby('role').label.nunique().to_dict() != {'train':2,'model_validation':2}:
        raise ValueError('Insufficient classes')
    return d, fit


def prepare():
    pins = {}
    with open('outputs/short_pins_v2.jsonl') as stream:
        for line in stream:
            uri, size, md5, archived = json.loads(line)
            pins[uri] = dict(uri=uri, bytes=size, md5_base64=md5, archived_match=archived)
    for h in (3,24):
        d, fit = cohort(h)
        folder = BASE/f'{h}h'
        folder.mkdir(parents=True, exist_ok=True)
        wanted = sorted(set(fit[URI].values.ravel()))
        records = {u:pins[u] for u in wanted}
        (folder/'objects.json').write_text(json.dumps(records,sort_keys=True))
        for name, data in [('fit',fit),('all',d)]:
            data.to_csv(folder/f'{name}.csv.gz', index=False, compression=dict(method='gzip',mtime=0))
        report = dict(horizon=h, delay_hours=24, provisional=True, trained=False,
                      aligned=len(d), roles=d.role.value_counts().to_dict(),
                      fit_positives=fit.groupby('role').label.sum().astype(int).to_dict(),
                      unique_images=len(records), archived_matches=sum(pins[u]['archived_match'] for u in wanted),
                      hashes={n:file_sha256(folder/n) for n in ['objects.json','fit.csv.gz','all.csv.gz']})
        write_json(Path(f'results/{h}h_graybox/aia_preflight_v2.json'),report)
        print(report)


def bind(h, images):
    folder = BASE/f'{h}h'
    report = json.loads(Path(f'results/{h}h_graybox/aia_preflight_v2.json').read_text())
    if report['horizon'] != h or any(file_sha256(folder/n)!=digest for n,digest in report['hashes'].items()):
        raise ValueError('Restore the matching short_v2 bundle')
    frame = pd.read_csv(folder/'fit.csv.gz',low_memory=False)
    records = json.loads((folder/'objects.json').read_text())
    if set(records)!=set(frame[URI].values.ravel()):
        raise ValueError('Image inventory mismatch')
    images = Path(images).resolve()
    for uri, rec in records.items():
        path = (images/uri.removeprefix(PREFIX)).resolve()
        if not uri.startswith(PREFIX) or not path.is_relative_to(images) or path.stat().st_size!=rec['bytes']:
            raise ValueError(uri)
        rec['path'] = str(path)
    return frame, records, report


def train(h, images, output, settings):
    if not torch.cuda.is_available():
        raise RuntimeError('Use the university CUDA workstation')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    frame, records, report = bind(h, images)
    output = Path(output)/f'aia_{h}h_v2'
    output.mkdir(parents=True,exist_ok=True)
    norm = prepare_normalization(frame, records, output)
    files = ['short_aia','aia72_model','aia72_vm_data','aia72_data','aia_io','train_aia72_gpu']
    contract = dict(report=report, settings=settings, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(), normalization=file_sha256(output/'normalization.json'),
                    scripts={n:file_sha256(Path('scripts')/(n+'.py')) for n in files})
    path = output/'contract.json'
    if path.exists() and json.loads(path.read_text())!=contract:
        raise ValueError('Run contract changed. Choose a fresh output folder.')
    write_json(path,contract)
    datasets = [ExistingAIA72Dataset(frame[frame.role.eq(role)],records,norm,32)
                for role in ('train','model_validation')]
    deadline = time.monotonic()+settings['hours']*3600
    for seed in settings['seeds']:
        status = train_seed(*datasets,settings,seed,output,file_sha256(path),'cuda',deadline)
        print(status,flush=True)
        if status['status']!='seed_fit_complete_pending_replay':
            return status['status']
    return 'all_seeds_fit_pending_replay'


if __name__ == '__main__':
    prepare()
