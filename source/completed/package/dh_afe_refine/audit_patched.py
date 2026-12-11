"""Combine original PASS receipts with independently checked replacement paths."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
HERE=Path(__file__).resolve().parent
FAST=HERE.parent/'dh_afe_fast'
sys.path.insert(0,str(FAST))
from run_validated_bridge import (atomic,check_pass,dependencies,digest,get_blocks,
                                  hashed,read_record,record_path)
from independent_winding_audit import (audited_plan,check_tubes,independent_increment,
                                       joined,require)


def audit_patch(original, raw_path,patch_path,key):
    doc=json.loads(patch_path.read_bytes())
    r=doc['receipt']
    require(digest(r)==doc['sha256'] and r['primary_sha256']==hashed(raw_path)
            and r['dependency_sha256']==key and r['block']==original['block']
            and r['endpoints']==original['endpoints'] and r['endpoint_radius']==original['endpoint_radius']
            and r['status']=='PASS_PATCHED_BLOCK','patch identity')
    for file,h in r['refinement_dependencies'].items():
        path=HERE/file
        require(path.resolve().parent==HERE and hashed(path)==h,'patch source identity')
    require(original['divisor']==4 and original['status']=='FAIL_GEOMETRY','unexpected patch target')
    swaps={s['quarter_offset']:s for s in r['replacements']}
    require(sorted(swaps)==original['failed_cell_offsets'] and len(swaps)==len(r['replacements']),
            'failed quarters do not match replacements')
    # Rebuild the original vertices once, independently count all retained
    # chords, and check every original tube except the replaced ones.
    from production import evaluate_block
    values,d2,error,_=evaluate_block(r['block'],4)
    radius=original['tube_upper']
    require(Fraction(radius)>=Fraction(error)+Fraction(d2)*Fraction(355,113*64)**2/8,
            'original cell tube')
    total=0
    covered=[]
    for u in r['unchanged']:
        lo,hi=u['cells']
        require(0<=lo<hi<=len(values)-1,'invalid retained cell range')
        covered.append((lo,hi))
        signed=0
        hits=[]
        for i in range(lo,hi,32768):
            v=values[i:min(i+32768,hi)+1]
            check_tubes(v,radius)
            signed+=independent_increment(v,hits,i)
        require(signed==u['increment'] and hits==u['events'],'retained trace mismatch')
        total+=signed
    for j,s in swaps.items():
        require(s['status']=='PASS_DIRECT_REFINEMENT' and s['block']==r['block'] and
                s['left_j4']==4*r['block']['left_index']+j and s['right_j4']==s['left_j4']+1 and
                s['unresolved']==[],'direct cell identity')
        for rel,h in s['hashes'].items():
            p=(HERE.parent/rel).resolve()
            require(p.is_relative_to(HERE.parent) and hashed(p)==h,'direct source hash')
        v=np.array([complex(*pair) for pair in s['vertices']],dtype=np.complex128)
        d=s['endpoint_radii']
        require(len(v)==len(s['leaves'])+3 and len(v)==len(d) and
                v[0]==values[j] and v[-1]==values[j+1] and d[0]==error and d[-1]==error,
                'replacement endpoints')
        offsets=list(map(Fraction,s['offsets']))
        require(offsets[:2]==[0,0] and offsets[-2:]==[1,1] and len(offsets)==len(v),
                'incorrect replacement grid')
        for i,leaf in enumerate(s['leaves'],1):
            a,b=map(Fraction,leaf['offsets'])
            require(a==offsets[i]<offsets[i+1]==b and leaf['margin_lower']>0,'leaf coverage')
            check_tubes(v[i:i+2],leaf['tube_upper'])
        for k in (0,len(v)-2):
            joined(v[k],v[k+1],d[k],d[k+1])
        hits=[]
        signed=independent_increment(v,hits)
        require(signed==s['increment'] and hits==s['crossing_events'],'replacement trace')
        total+=signed
        covered.append((j,j+1))
    end=0
    for lo,hi in sorted(covered):
        require(lo==end<hi,'missing or overlapping cells')
        end=hi
    require(end==original['cells'] and total==r['increment'],'patched block total')
    return total


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--primary',type=Path,required=True)
    a.add_argument('--patches',type=Path,required=True)
    a.add_argument('--output',type=Path,required=True)
    args=a.parse_args()
    require(not args.output.exists(),'output exists')
    deps=dependencies()
    key=digest(deps)
    require(digest(json.loads((args.primary/'dependencies.json').read_bytes()))==key,'source manifest')
    rows=audited_plan(FAST/'PROPOSED_Full_Bridge_Plan.json')
    require(rows==get_blocks(),'plan mismatch')
    total=joins=0
    used=[]
    chain=[]
    prev=None
    for b in rows:
        path=record_path(args.primary,b)
        r=read_record(path,b,key)
        chain.append(hashed(path))
        if r['status']=='PASS_GEOMETRY':
            check_pass(r)
            total+=r['increment']
        else:
            pp=args.patches/f"patch-{b['id']:04}.json"
            total+=audit_patch(r,path,pp,key)
            used.append([b['id'],hashed(pp)])
        p,z=map(lambda pair:complex(*pair),r['endpoints'])
        if prev is None:
            require(p.real>0,'left RHP endpoint')
        else:
            joins+=joined(prev[0],p,prev[1],r['endpoint_radius'])
        prev=(z,r['endpoint_radius'])
    require(prev[0].real>0,'right RHP endpoint')
    # Paths and statuses were checked in the frozen primary driver; bind those
    # same three actual-function closure theorems to this assembly too.
    rhp={'dh_afe_bridge_pilot/DH_Right_Half_Plane_Interface_Receipt.json':'PASS_ACTUAL_RIGHT_HALF_PLANE_INTERFACE',
         'dh_exact_tail/DH_Left_Boundary_Receipt.json':'PASS_ACTUAL_LEFT_EDGE_RIGHT_HALF_PLANE',
         'dh_exact_tail/DH_Upper_Boundary_Low_Receipt.json':'PASS_ACTUAL_UPPER_BOUNDARY_ALL_N_GE_250'}
    for rel,status in rhp.items():
        require(json.loads((HERE.parent/rel).read_bytes())['status']==status,'RHP status')
    summary=dict(status='PASS_PATCHED_BRIDGE' if total+joins==0 else 'FAIL_NONZERO_WINDING',
                 boundary_winding=total+joins,block_increment=total,connector_increment=joins,
                 endpoint_indices=[407500,640000000],blocks=len(rows),coarse_cells=639592500,
                 primary_sha256=chain,patch_sha256=used,dependencies=key)
    atomic(args.output,summary)
    return int(total+joins!=0)


if __name__=='__main__':
    sys.exit(main())
