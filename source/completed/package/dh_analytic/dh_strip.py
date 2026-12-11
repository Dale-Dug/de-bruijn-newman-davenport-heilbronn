#!/usr/bin/env python3
"""DH Euler-ratio phase certificate, independently from its definition.

Reproduces the necessary half of Bombieri--Ghosh's abscissa theorem;
does not claim their zero-strip abscissa as new.
"""
import json
from pathlib import Path
from flint import arb,acb,ctx

ctx.prec=512
LIMIT=128

def kappa_coeff(n):
    r=1;p=3
    while p*p<=n:
        if n%p==0:
            a=0
            while n%p==0:n//=p;a+=1
            if p%4==1:return 0
            r*=2*((-1)**a)
        p+=2
    if n>1:
        if n%4==1:return 0
        r*=-2
    return r

def logarithmic_ratio(s):
    p5=(-s*arb(5).log()).exp()
    L0=s.zeta()*(1-p5)
    # All arguments are real; acb provides the rigorous Hurwitz evaluator.
    L2=sum((sign*acb(s).zeta(arb(a)/5).real for a,sign in [(1,1),(2,-1),(3,-1),(4,1)]),arb(0))*p5
    assert L0>0 and L2>0
    return L0.log()-L2.log()

def B(s):
    value=sum((arb(c)/n*logarithmic_ratio(n*s) for n in range(1,LIMIT+1,2) if (c:=kappa_coeff(n))),arb(0))/2
    # |kappa(n)|<=n; for n>128, log(L0/L2)<3*2^(-n*s).
    # Half the resulting geometric tail is <3*2^(-(LIMIT+1)*s).
    tail=3*(-(LIMIT+1)*s*arb(2).log()).exp()
    return value+arb(0,tail),tail

def main():
    sq5=arb(5).sqrt();kap=((10-2*sq5).sqrt()-2)/(sq5-1)
    target=arb.pi()/2-kap.atan()
    lo=arb('1.1203624981833250618014589222646378428150')
    hi=arb('1.1203624981833250618014589222646378428151')
    blo,tlo=B(lo);bhi,thi=B(hi)
    assert blo>target and bhi<target
    upper=2*(hi-arb(1)/2)**2
    receipt={'status':'PASS_DH_INITIAL_STRIP',
      'scope':'Initial completed-function zero strip and de Bruijn upper bound; reproduces known Bombieri-Ghosh abscissa.',
      'abscissa_bracket':[lo.str(50),hi.str(50)],
      'B_lo_minus_target':(blo-target).str(50),'B_hi_minus_target':(bhi-target).str(50),
      'series_tail':thi.str(50),'wide_Lambda_upper':upper.str(65),
      'wide_normalisation':'s=(1+i*z)/2; H_t=-H_zz',
      'limit':LIMIT,'precision_bits':ctx.prec,
      'formula':'B(sigma)=1/2 sum_{n odd} kappa(n)/n [log L(n*sigma,chi0)-log L(n*sigma,chi2)]'}
    Path(__file__).with_name('DH_Strip_Receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
