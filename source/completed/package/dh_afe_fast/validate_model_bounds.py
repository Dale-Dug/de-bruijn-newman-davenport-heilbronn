"""Replay representative amplitude, variation and curvature sums in Arb."""
import hashlib
import json
from pathlib import Path
import sys
from flint import arb, ctx
from model_bounds import prepare_block

def check(mc, m):
    b = prepare_block(mc,m)
    t = arb(21)/100
    sqrt5 = arb(5).sqrt()
    kap = ((10-2*sqrt5).sqrt()-2)/(sqrt5-1)
    chars = [0,1,kap,-kap,-1]
    scale = 2*(arb(1)/10).sqrt()
    rootpi = arb.pi().sqrt()
    tmin = b.tc-b.half
    dr = (6+t*(b.lmax+1))/tmin
    drr = 4/tmin+4*t*(b.lmax+2)/tmin**2
    ell = (b.lc-b.lmin).max(b.lmax-b.lc)
    mass = [arb(0),arb(0)]
    error = [arb(0),arb(0)]
    variation = [arb(0),arb(0)]
    curvature = [arb(0),arb(0)]
    for n in range(1,b.k+1):
        if not n%5:
            continue
        v = arb(n).log()
        q = t*v/2
        f = ((v-b.lc)/scale).erfc()/2
        fmax = ((v-b.lmax)/scale).erfc()/2
        distance = max(arb(0),b.lmin-v,v-b.lmax)
        density = (-(distance/scale)**2).exp()/(scale*rootpi)
        for j,sigma in enumerate([arb(3)/5,arb(2)/5]):
            pref = chars[n%5]*(-sigma*v+t*v*v/4).exp()
            exact = pref*(-q*b.lc).exp()*f
            point = (b.coeff_plus if j == 0 else b.coeff_minus)[n-1]
            mass[j] += abs(exact)
            error[j] += abs(exact-arb(float(point)))
            variation[j] += abs(pref)*(-q*b.lmin).exp()*(q*fmax+density)
            curvature[j] += abs(exact)*(v*v if j == 0 else (2*b.lmax-v+dr)**2+drr)
    checks = {'plus_L1':(error[0],b.coeff_l1_error_plus),'minus_L1':(error[1],b.coeff_l1_error_minus),
              'plus_mass':(mass[0],b.mass_plus),'minus_mass':(mass[1],b.mass_minus),
              'freeze':(ell*(variation[0]+b.rho*variation[1]),b.freeze),
              'D2':(curvature[0]+b.rho*curvature[1],b.d2)}
    if not all(x<y for x,y in checks.values()):
        raise ArithmeticError('representative bound failed')
    return {'center_index':mc,'fft_size':m,'k':b.k,
            'bounds':{key:[str(x),str(y)] for key,(x,y) in checks.items()}}

if __name__ == '__main__':
    ctx.prec = 160
    cases = [(407500,4096),(57600000,2**19),(638720640,2**19)]
    result = {'status':'PASS_REPRESENTATIVE_MODEL_SUMS','blocks':[check(*case) for case in cases],
              'columns':['direct_arb','producer_majorant'],
              'hashes':{p:hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                        for p in ['model_bounds.py','local_afe.py','validate_model_bounds.py']}}
    print(json.dumps(result,indent=2))
