#!/usr/bin/env python3
"""Replay small certificates in a new tree, never overwriting sealed inputs.

This helper does NOT run the large finite bridge or the 12.95M-segment core
FFT again. Those scopes are explicitly retained in the status ledger.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--work-dir', required=True,
                    help='A new empty directory outside the frozen package.')
args = parser.parse_args()
target = Path(args.work_dir).resolve()
if target == ROOT or ROOT in target.parents:
    parser.error('The replay directory must be outside the frozen package.')
if target.exists() and any(target.iterdir()):
    parser.error('The replay directory must be new or empty.')
target.mkdir(parents=True, exist_ok=True)
folders = ['dh_exact_tail', 'dh_exact_energy', 'dh_fast_math',
           'dh_afe_bridge_pilot']
for folder in folders:
    shutil.copytree(ROOT / folder, target / folder,
                    ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)

# Receipt hashes of earlier stages naturally change when a runtime field changes.
# All numerical predicates/data remain subject to an exact comparison.
volatile = {'runtime_seconds', 'elapsed_seconds', 'dependencies_sha256', 'dependency_sha256',
            'dependencies', 'source_and_receipt_pins'}
def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if k not in volatile}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value

jobs = [
 ('dh_exact_tail', 'certify_exact_target_afe.py', 'DH_Exact_Target_AFE_Receipt.json'),
 ('dh_exact_tail', 'certify_low_height_afe.py', 'DH_Low_Height_AFE_Receipt.json'),
 ('dh_exact_tail', 'certify_exact_target_tail.py', 'DH_Exact_Target_Tail_Receipt.json'),
 ('dh_exact_tail', 'certify_mobius_boundary.py', 'DH_Mobius_Boundary_Receipt.json'),
 ('dh_exact_tail', 'certify_upper_boundary.py', 'DH_Upper_Boundary_Receipt.json'),
 ('dh_exact_tail', 'certify_upper_boundary_low.py', 'DH_Upper_Boundary_Low_Receipt.json'),
 ('dh_exact_tail', 'certify_left_boundary.py', 'DH_Left_Boundary_Receipt.json'),
 ('dh_exact_tail', 'certify_improved_tail.py', 'DH_Exact_Target_Improved_Tail_Receipt.json'),
 ('dh_fast_math', 'certify_fast_elementary.py', 'Fast_Elementary_Receipt.json'),
 ('dh_afe_bridge_pilot', 'certify_afe_error.py', 'DH_Bridge_AFE_Error_Receipt.json'),
 ('dh_afe_bridge_pilot', 'certify_pilot.py', 'DH_AFE_Pilot_Receipt.json'),
 ('dh_afe_bridge_pilot', 'certify_right_half_plane_interface.py', 'DH_Right_Half_Plane_Interface_Receipt.json'),
 ('dh_exact_energy', 'certify_full_torus_obstruction.py', 'DH_Full_Torus_Obstruction_Receipt.json'),
]
env = dict(os.environ)
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    env[variable] = '1'
results = []
for folder, source, receipt in jobs:
    start = time.time()
    log = target / folder / (source + '.replay.log')
    with log.open('w') as stream:
        process = subprocess.run([sys.executable, str(target / folder / source)],
                                 cwd=target, env=env, stdout=stream,
                                 stderr=subprocess.STDOUT)
    item = {'source': f'{folder}/{source}', 'exit_code': process.returncode,
            'elapsed_seconds': time.time() - start, 'log': str(log)}
    if process.returncode == 0:
        before = json.loads((ROOT / folder / receipt).read_text())
        after = json.loads((target / folder / receipt).read_text())
        item['status'] = after.get('status')
        item['mathematical_receipt_identical'] = clean(before) == clean(after)
    else:
        item['mathematical_receipt_identical'] = False
    results.append(item)
    print(json.dumps(item), flush=True)
    if process.returncode or not item['mathematical_receipt_identical']:
        break

assets = [
 'dh_exact_tail/DH_Mobius_Boundary_Data.json',
 'dh_fast_math/Fast_Elementary_Coefficients.json',
 'dh_afe_bridge_pilot/Directed_Inputs.npz',
 'dh_afe_bridge_pilot/Contour_Values.npz',
]
asset_checks = {}
for name in assets:
    old, new = ROOT / name, target / name
    asset_checks[name] = hashlib.sha256(old.read_bytes()).hexdigest() == hashlib.sha256(new.read_bytes()).hexdigest()
passed = len(results) == len(jobs) and all(
    r['exit_code'] == 0 and r['mathematical_receipt_identical'] for r in results
) and all(asset_checks.values())
report = {'status': 'PASS_SMALL_REPLAYS' if passed else 'FAIL_SMALL_REPLAYS',
          'full_large_bridge_run': False, 'jobs': results,
          'retained_asset_bytes_identical': asset_checks,
          'scope': 'Isolated replay and numerical receipt comparison; no new independent analytic review.'}
(target / 'SMALL_REPLAY_RECEIPT.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'status': report['status'], 'work_dir': str(target),
                  'full_large_bridge_run': False}, indent=2))
raise SystemExit(not passed)
