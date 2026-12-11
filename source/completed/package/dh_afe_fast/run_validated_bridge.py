"""Run selected or all validated bridge blocks, checkpointing with source pins."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
from bridge_geometry import certify,join

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST_SHA = 'e9bb388dd11977f36e8335a34487cabe2da77a1c5aa1b68c0000147a3b6807a6'
PLAN=HERE/'PROPOSED_Full_Bridge_Plan.json'


def hashed(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def atomic(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',delete=False) as f:
        name = f.name
        try:
            f.write((json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            os.unlink(name)
            raise
    os.replace(name,path)
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def dependencies():
    manifest=ROOT/'MANIFEST.json'
    if hashed(manifest)!=MANIFEST_SHA:
        raise ValueError('unexpected frozen input manifest')
    frozen=json.loads(manifest.read_text())
    inputs={}
    for entry in frozen['files']:
        path=ROOT/entry['path']
        # Freeze each mathematical input, previously audited proof and helper.
        if entry['path'].split('/')[0] not in (
                'dh_afe_fast','dh_afe_bridge_pilot','dh_fast_math','dh_bridge_scaling',
                'dh_exact_tail','q15_audit'):
            continue
        got=hashed(path)
        if got!=entry['sha256']:
            raise ValueError(f'frozen source differs {path}')
        inputs[entry['path']]=got
    for name in ('production.py','model_bounds.py','bridge_geometry.py','run_validated_bridge.py'):
        if not (HERE/name).is_file():
            raise ValueError(f'missing production source {name}')
    # New integration helpers, exact tables, proof notes and audit reports can
    # be added beside the producer. Exclude ephemeral caches and output dirs.
    for path in HERE.iterdir():
        if path.is_file():
            inputs[str(path.relative_to(ROOT))]=hashed(path)
    packages={p:importlib.metadata.version(p) for p in ('numpy','python-flint','scipy','mpmath')}
    import flint, numpy
    # Bind executed native arithmetic libraries in addition to wheel versions.
    runtime={}
    for pkg in (flint,numpy):
        directory=Path(pkg.__file__).parent
        for base in (directory,directory.parent/(pkg.__name__+'.libs'),
                     directory.parent/'python_flint.libs' if pkg is flint else directory):
            if base.exists():
                for path in base.rglob('*.so*'):
                    if path.is_file():
                        runtime[str(path.relative_to(directory.parent))]=hashed(path)
    return dict(frozen_manifest=MANIFEST_SHA,inputs=inputs,platform=platform.platform(),
                python=sys.version,python_binary=hashed(Path(sys.executable)),
                packages=packages,runtime=runtime)


def get_blocks():
    rows=json.loads(PLAN.read_text())['blocks']
    left=407500
    for i,b in enumerate(rows):
        if (b['id']!=i or b['left_index']!=left or type(b['right_index'])!=int or
                not left<b['right_index']<=640000000):
            raise ValueError('invalid block plan')
        left=b['right_index']
    if len(rows)!=1828 or left!=640000000:
        raise ValueError('incorrect full coverage')
    return rows


def record_path(out,block):
    return out/f"block-{block['id']:04d}.json"


def read_record(path,b,key):
    doc=json.loads(path.read_text())
    r=doc['receipt']
    if digest(r)!=doc['sha256'] or r['dependency_sha256']!=key or r['block']!=b:
        raise ValueError(f'incompatible or damaged receipt {path}')
    return r


def check_pass(r):
    if r['status']!='PASS_GEOMETRY' or r['failed_cell_offsets']:
        raise ValueError('unaccepted geometry')
    n=r['cells']
    b=r['block']
    if (not isinstance(r['divisor'],int) or r['divisor']<=0 or
        n!=r['divisor']*(b['right_index']-b['left_index'])):
        raise ValueError('incorrect cell count')
    if (not all(math.isfinite(x) and x>=0 for x in
                (r['endpoint_radius'],r['d2_upper'],r['tube_upper'])) or
        not math.isfinite(r['min_margin_lower']) or r['min_margin_lower']<=0 or
        len(r['endpoints'])!=2 or not all(len(z)==2 and all(math.isfinite(x) for x in z)
                                          for z in r['endpoints'])):
        raise ValueError('invalid geometry summary')
    prev=-1
    total=0
    for idx,s in r['crossing_events']:
        if type(idx)!=int or not prev<idx<n or s not in (-1,1):
            raise ValueError('invalid crossing event')
        prev,total=idx,total+s
    if total!=r['increment'] or total!=r['independent_vertex_increment']:
        raise ValueError('inconsistent winding sum')


def process_one(b,key,out,resume,divisor):
    path=record_path(out,b)
    if path.exists() and resume:
        r=read_record(path,b,key)
        if r['status']=='PASS_GEOMETRY':
            check_pass(r)
            return (b['id'],'REUSED',r['increment'])
    start=time.monotonic()
    try:
        from independent_winding_audit import check_block
        from production import prepare
        evaluator=prepare(b)
        attempted=[]
        for mesh in (1,2,4):
            if mesh>divisor:
                break
            attempted.append(mesh)
            values=evaluator.values(mesh)
            r=certify(b,values,evaluator.d2,evaluator.error,mesh,
                      refine_on_inconclusive=(mesh<divisor))
            if r is not None:
                if r['status']=='PASS_GEOMETRY':
                    r['independent_vertex_increment']=check_block(
                        b,r,lambda block,divisor:(values,evaluator.d2,evaluator.error,evaluator.budget))
                break
            del values
        r['budget']=evaluator.budget
        r['mesh_attempts']=attempted
    except Exception as e:
        r=dict(status='FAIL_PRODUCER',block=b,exception=type(e).__name__,reason=str(e))
    r.update(dependency_sha256=key,seconds=time.monotonic()-start,
             max_worker_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    atomic(path,dict(receipt=r,sha256=digest(r)))
    return (b['id'],r['status'],r.get('increment'))


def audit(blocks,key,out):
    total=join_total=cells=0
    minimum=math.inf
    prev=None
    receipt_hashes=[]
    for b in blocks:
        path=record_path(out,b)
        r=read_record(path,b,key)
        check_pass(r)
        receipt_hashes.append(hashed(path))
        if prev is None:
            if r['endpoints'][0][0]<=0:
                raise ValueError('left polygon endpoint outside right half-plane')
        else:
            join_total+=join(prev,r)
        cells+=r['cells']
        minimum=min(minimum,r['min_margin_lower'])
        total+=r['increment']
        prev=r
    if prev['endpoints'][1][0]<=0:
        raise ValueError('right polygon endpoint outside right half-plane')
    # All three RHP statements are bound to their frozen proof/receipt bytes.
    expected=[('dh_afe_bridge_pilot/DH_Right_Half_Plane_Interface_Receipt.json',
               'PASS_ACTUAL_RIGHT_HALF_PLANE_INTERFACE'),
              ('dh_exact_tail/DH_Upper_Boundary_Low_Receipt.json',
               'PASS_ACTUAL_UPPER_BOUNDARY_ALL_N_GE_250'),
              ('dh_exact_tail/DH_Left_Boundary_Receipt.json',
               'PASS_ACTUAL_LEFT_EDGE_RIGHT_HALF_PLANE')]
    for rel,status in expected:
        if json.loads((ROOT/rel).read_text())['status']!=status:
            raise ValueError('missing RHP interface certificate')
    return dict(status='PASS_BOTTOM_BRIDGE' if total+join_total==0 else 'FAIL_NONZERO_WINDING',
                dependency_sha256=key,endpoint_indices=[407500,640000000],blocks=len(blocks),
                subcells=cells,minimum_margin_lower=minimum,block_increment=total,
                join_increment=join_total,winding=total+join_total,receipt_hashes=receipt_hashes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--all',action='store_true')
    group.add_argument('--blocks',nargs='+',type=int)
    group.add_argument('--audit',action='store_true')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--divisor',type=int,choices=(1,2,4),default=4)
    parser.add_argument('--receipts-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    out=args.receipts_dir.resolve()
    if ROOT.is_relative_to(out) or out.is_relative_to(ROOT):
        parser.error('place receipts outside working package')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deps=dependencies()
        key=digest(deps)
        manifest=out/'dependencies.json'
        if manifest.exists() and digest(json.loads(manifest.read_text()))!=key:
            parser.error('output directory belongs to a different dependency snapshot')
        atomic(manifest,deps)
        blocks=get_blocks()
        selected=blocks
        if args.blocks:
            if any(i<0 or i>=len(blocks) for i in args.blocks):
                parser.error('block id outside plan')
            selected=[blocks[i] for i in sorted(set(args.blocks))]
        if not args.audit:
            if not args.resume and any(record_path(out,b).exists() for b in selected):
                parser.error('existing receipts require --resume')
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                jobs=[pool.submit(process_one,b,key,out,args.resume,args.divisor) for b in selected]
                ok=True
                for job in concurrent.futures.as_completed(jobs):
                    row=job.result()
                    print(json.dumps(row),flush=True)
                    ok &= row[1] in ('PASS_GEOMETRY','REUSED')
            if not ok:
                return 1
        if digest(dependencies())!=key:
            raise RuntimeError('dependencies changed during run')
        if args.all or args.audit:
            summary=audit(blocks,key,out)
            atomic(out/'coverage.json',summary)
            print(json.dumps({k:v for k,v in summary.items() if k!='receipt_hashes'}))
            return int(summary['status']!='PASS_BOTTOM_BRIDGE')
    return 0


if __name__=='__main__':
    sys.exit(main())
