"""Rebuild a failed quarter grid, check unchanged cells, replace only failed chords."""
import argparse
from pathlib import Path
import sys

REFINE=Path(__file__).resolve().parent
FAST=REFINE.parent/'dh_afe_fast'
sys.path.insert(0,str(FAST))
from run_validated_bridge import atomic,dependencies,digest,get_blocks,hashed,read_record,record_path
from bridge_geometry import certify,crossings
from independent_winding_audit import check_tubes,independent_increment
from production import prepare
from refine_direct import refine_quarter


def patch(b,out,source,max_depth):
    key=digest(dependencies())
    primary=record_path(source,b)
    initial=read_record(primary,b,key)
    if initial['status']!='FAIL_GEOMETRY' or initial['divisor']!=4:
        raise ValueError('needs failed quarter geometry')
    e=prepare(b)
    values=e.values(4)
    restored=certify(b,values,e.d2,e.error,4)
    if any(initial[k]!=v for k,v in restored.items()):
        raise ArithmeticError('failed receipt was not reproduced')
    failed=initial['failed_cell_offsets']
    n=initial['cells']
    if not failed or any(type(j)!=int or j<0 or j>=n for j in failed) or sorted(set(failed))!=failed:
        raise ValueError('invalid failed-quarter list')
    unchanged=[]
    replacements=[]
    left=0
    for j in failed+[n]:
        if left<j:
            inc=0
            events=[]
            for k in range(left,j,32768):
                stop=min(j,k+32768)
                seg=values[k:stop+1]
                check_tubes(seg,initial['tube_upper'])
                inc+=independent_increment(seg,events,k)
            direct=crossings(values[left:j],values[left+1:j+1],left)
            if direct!=events or inc!=sum(x[1] for x in events):
                raise ValueError('crossing disagreements on unchanged cells')
            unchanged.append({'cells':[left,j],'events':events,'increment':inc})
        if j<n:
            r=refine_quarter(b,j,e,values,max_depth)
            replacements.append(r)
        left=j+1
    if sum(c['cells'][1]-c['cells'][0] for c in unchanged)+len(replacements)!=n:
        raise ValueError('patch coverage')
    success=all(r['status']=='PASS_DIRECT_REFINEMENT' for r in replacements)
    total=None
    if success:
        total=sum(r['increment'] for r in replacements)+sum(r['increment'] for r in unchanged)
    pins={p.name:hashed(p) for p in sorted(REFINE.glob('*')) if p.is_file()}
    doc=dict(status='PASS_PATCHED_BLOCK' if success else 'FAIL_PATCHED_BLOCK',
             primary_sha256=hashed(primary),dependency_sha256=key,refinement_dependencies=pins,
             block=b,unchanged=unchanged,replacements=replacements,increment=total,
             endpoints=initial['endpoints'],endpoint_radius=initial['endpoint_radius'])
    out.mkdir(exist_ok=True,parents=True)
    path=out/f"patch-{b['id']:04}.json"
    if path.exists():
        raise FileExistsError(path)
    atomic(path,{'sha256':digest(doc),'receipt':doc})
    return success


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--primary',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--block',type=int,required=True)
    ap.add_argument('--max-depth',type=int,default=12)
    args=ap.parse_args()
    blocks=get_blocks()
    if not 0<=args.block<len(blocks):
        ap.error('invalid block')
    sys.exit(0 if patch(blocks[args.block],args.out,args.primary,args.max_depth) else 1)
