#!/usr/bin/env python3
"""Directed modular-theta coefficients for the DH time21/100 Fourier bridge."""
import hashlib,json,math,time
from pathlib import Path
import numpy as np
from flint import arb,acb,ctx

ROOT=Path(__file__).resolve().parent
DEN=1<<17
J=7*DEN//2+1

def main():
    start=time.time();ctx.prec=160
    sq5=arb(5).sqrt();kap=((10-2*sq5).sqrt()-2)/(sq5-1)
    phi=arb.pi()/8-arb(1)/10000;t=arb(21)/100
    z1=acb(arb(1)/5);z2=acb(arb(2)/5)
    out=np.empty((J,4),dtype=np.float64)
    maxrad=0.;maxmag=0.
    for j in range(J):
        w=acb(arb(j)/DEN,phi);tau=acb(0,1)*(4*w).exp()/5
        th=z1.modular_theta(tau,1)[2]+kap*z2.modular_theta(tau,1)[2]
        K=-4*(t*w*w+3*w).exp()*th/(arb.pi()*sq5)
        vals=[]
        for v in [K.real,K.imag]:
            # One outward nextafter covers conversion of each already
            # directed Arb endpoint to the nearest binary64 value.
            lo=np.nextafter(float(v.lower()),-np.inf)
            hi=np.nextafter(float(v.upper()),np.inf)
            assert math.isfinite(lo) and math.isfinite(hi) and lo<=hi
            # Re-enter the binary64 bounds exactly in Arb to verify them.
            assert arb(lo)<=v.lower() and arb(hi)>=v.upper()
            vals.extend([lo,hi])
        out[j]=vals
        maxrad=max(maxrad,vals[1]-vals[0],vals[3]-vals[2])
        maxmag=max(maxmag,*map(abs,vals))
        if j and j%65536==0:print('kernel',j,J,'elapsed',round(time.time()-start,2),flush=True)
    assert out[0,2]<=0<=out[0,3]
    dest=ROOT/'DH_Kernel_Intervals.bin';out.tofile(dest)
    receipt={'status':'PASS_DH_MODULAR_KERNEL','time':'21/100','phi':'pi/8-1/10000',
      'step':'1/131072','endpoint':'7/2','nodes':J,'precision_bits':ctx.prec,
      'format':'little/native-endian binary64 quadruples real_lo,real_hi,imag_lo,imag_hi',
      'theta_identity':'Phi(w)=-4 exp(3w)/(pi sqrt5) [theta3_prime(1/5,tau)+kappa theta3_prime(2/5,tau)], tau=i exp(4w)/5',
      'kernel_identity':'K(u)=exp((21/100)(u+i phi)^2) Phi(u+i phi)',
      'max_component_interval_width':maxrad,'max_component_magnitude':maxmag,
      'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size,
      'elapsed_seconds':time.time()-start}
    (ROOT/'DH_Kernel_Receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
