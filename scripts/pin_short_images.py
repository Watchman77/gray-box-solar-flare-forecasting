"""Recreate the local image reference list before running scripts.short_aia."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import base64
import hashlib
import json
import sys
import pandas as pd


def scan(directory):
    root = Path(directory).resolve()
    manifests = Path('outputs/multihorizon_aia_inputs_v1')
    wanted = set().union(*(pd.read_csv(manifests/f'{h}h/aia_object_requests.csv.gz').uri
                           for h in (3, 24)))
    archived = json.loads(Path('outputs/aia72_inference_v3_20261004/inputs/objects.json').read_text())

    def check(uri):
        path = (root/uri.split('/', 3)[3]).resolve()
        if not path.is_relative_to(root) or not uri.startswith('gs://suryabench-sharp-pipeline-bamidele/'):
            raise ValueError(uri)
        data = path.read_bytes()
        digest = base64.b64encode(hashlib.md5(data).digest()).decode()
        if not data or (uri in archived and digest != archived[uri]['md5_base64']):
            raise ValueError(uri)
        return uri, len(data), digest, uri in archived

    target = Path('outputs/short_pins_v2.jsonl')
    if target.exists():
        raise FileExistsError(target)
    temporary = target.with_suffix('.partial')
    with ThreadPoolExecutor(6) as pool, temporary.open('x') as stream:
        for record in pool.map(check, sorted(wanted)):
            print(json.dumps(record), file=stream)
    temporary.rename(target)


if __name__ == '__main__':
    scan(sys.argv[1])
