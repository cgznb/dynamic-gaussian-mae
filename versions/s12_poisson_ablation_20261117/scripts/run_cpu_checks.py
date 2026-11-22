#!/usr/bin/env python3
"""Collect reproducible CPU checks, source hashes, and exit codes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
CHECKS=('continuous_ablation_checks','ablation_runner_checks','four_gpu_ablation_checks',
        'continuous_density_checks','transport_model_checks','transport_runner_checks',
        'transport_launcher_checks','spatial_reader_checks','spatial_model_checks',
        'runner_checks','accumulation_checks','earlystop_dynamic_checks')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir',type=Path,required=True)
    args=parser.parse_args()
    args.outdir.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    started=datetime.now(timezone.utc).isoformat()
    def run(name):
        command=[sys.executable,str(ROOT/'tests'/f'{name}.py')]
        before=time.monotonic()
        with (args.outdir/f'{name}.log').open('w') as log:
            completed=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        return dict(name=name,command=command,returncode=completed.returncode,
                    duration_seconds=time.monotonic()-before,log=str((args.outdir/f'{name}.log').resolve()))
    with ThreadPoolExecutor(max_workers=2) as executor:results=list(executor.map(run,CHECKS))
    provenance=json.loads((ROOT/'source_origin.json').read_text())
    parent=Path(provenance['source_root'])
    parent_unchanged=all(hashlib.sha256((parent/name).read_bytes()).hexdigest()==digest
                         for name,digest in provenance['copied_files_sha256'].items())
    source_files=sorted(path for folder in ('src','training','repro','scripts','tests')
                        for path in (ROOT/folder).glob('*') if path.suffix in {'.py','.sh'})
    passed=all(row['returncode']==0 for row in results) and parent_unchanged
    receipt=dict(status='passed' if passed else 'failed',started_at=started,
        finished_at=datetime.now(timezone.utc).isoformat(),python=sys.executable,
        source_root=str(ROOT),environment_overrides={key:env[key] for key in
            ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
        checks=results,parent_source_unchanged=parent_unchanged,
        source_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
        scope='CPU math, legacy regression, tiny model integration, runner resume, launcher admission',
        cuda_rendering_tested=False,formal_pretraining_started=False)
    (args.outdir/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(status=receipt['status'],checks=len(results),
        failed=[r['name'] for r in results if r['returncode']],parent_source_unchanged=parent_unchanged,
        receipt=str((args.outdir/'receipt.json').resolve())),indent=2))
    raise SystemExit(0 if passed else 1)


if __name__=='__main__':main()
