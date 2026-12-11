#!/usr/bin/env python3
"""Independent unshifted-theta checks of the shifted FFT normalisation."""
import json,sys
from pathlib import Path
import numpy as np
from flint import arb,acb,ctx

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'dh_analytic'))
import dh_collision as d

def main():
    ctx.prec=650
    _,table=d.build_table();phi=arb.pi()/8-arb(1)/10000
    receipt=json.loads((ROOT/'DH_FFT_Bridge_Receipt.json').read_text())
    checks=[]
    for num,den in [(1,5),(11,10)]:
        values=np.load(ROOT/'fft_cache'/f'line_{num}_{den}.npy',mmap_mode='r')
        error=arb(receipt['curves'][f'y={num}/{den}']['sample_error_upper'])
        for k in [24000,24400]:
            z=acb(arb(k)*arb.pi()/128,arb(num)/den)
            # Far more conservative than the elementary unshifted alias
            # bound on x<=600,y<=1.1,t=.21; negligible after normalization.
            raw=d.evaluate(table,z,arb(21)/100,0,pad=False)[0]+acb(arb(0,'1e-120'),arb(0,'1e-120'))
            exact=raw*(phi*z).exp()
            point=values[k+6]
            discrepancy=abs(exact-acb(float(point.real),float(point.imag)))
            assert discrepancy<error
            checks.append({'index':k,'y':f'{num}/{den}','difference_upper':discrepancy.str(45),
              'allowed_FFT_error':error.str(30),'independent_value':exact.str(40)})
    result={'status':'PASS_DH_UNSHIFTED_THETA_CROSSCHECK','scope':'Four independent low-frequency representation checks; supplementary to analytic certification.',
      'checks':checks}
    (ROOT/'DH_FFT_Crosscheck_Receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
