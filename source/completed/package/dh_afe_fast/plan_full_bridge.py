#!/usr/bin/env python3
"""Write a deterministic full-bridge plan. NEVER executes a bridge block."""
from pathlib import Path
import argparse,json,hashlib


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=str(Path(__file__).with_name('PROPOSED_Full_Bridge_Plan.json')))
    args=parser.parse_args()
    left=407500;target=640000000;blocks=[]
    while left<target:
        allowed=min(1<<19,left//100)
        size=1<<(allowed.bit_length()-1)
        center=left+size//2-32
        right=min(target,left+size-65)
        blocks.append({'id':len(blocks),'left_index':left,'right_index':right,
                       'center_index':center,'FFT_size':size})
        left=right
    out={'status':'PLAN_ONLY_FULL_RUN_NOT_STARTED','global_T_grid_step':'pi/16',
         'wide_x_grid_step':'pi/8','left_index':407500,'right_index':640000000,
         'left_wide_x':'6520000*pi/128','right_wide_x':'80000000*pi',
         'recommended_workers':9,'blocks':blocks,'block_count':len(blocks),
         'total_coarse_FFT_nodes':sum(b['FFT_size'] for b in blocks),
         'gate':'Complete optimized integration and obtain independent uniform error/implementation review before running these blocks.'}
    Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='blocks'},indent=2))


if __name__=='__main__':main()
