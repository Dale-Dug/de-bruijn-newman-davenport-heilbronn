"""Fresh, small directed recheck of the printed AFE endpoint formulas.

This imports no producer or earlier receipt.  It does not run a contour,
FFT, coefficient tail sweep, or finite-bridge calculation.
"""
from pathlib import Path
import json, hashlib
from flint import arb, ctx

ctx.prec = 224
t = arb(21)/100
a = t/4
lam = arb(1)/10
B = arb(1)/5
Y = arb(11)/10
ds = arb(1)/5
dm = arb(13)/10
c = arb(1001)/1000
pi = arb.pi()
beta = pi/4
h = 1-t*lam
root = arb(5).sqrt()
kap = ((10-2*root).sqrt()-2)/(root-1)
mu = 2*(1+kap)/5
assert arb(1)/4 < kap < arb(3)/10 and 7*mu < 4
assert arb(41)/40+arb(1)/2+pi/4 < 3
assert t < 2 and h > 0

def case(n):
    N = arb(n)
    L = N.log()
    T = 2*pi*N*N/5
    eta, delta = 1/T, 3/T
    assert L > delta
    b0, D = lam-eta, 1-t*eta
    assert b0 > 0 and D > 0
    K0 = (pi/b0).sqrt()*(delta*delta/(4*b0)).exp()
    V0 = 1/(2*b0)+delta*delta/(4*b0*b0)
    m = t*(L+delta+2*eta*ds)/(2*D)
    assert K0 < arb(561)/100 and V0 < arb(501)/100
    assert t/(2*D) < arb(11)/100
    assert t/(2*D)+V0 < 6
    assert m+ds < arb(11)/100*(L+2)
    assert t/(2*D)*(delta+2*eta*ds)+ds < arb(22)/100
    assert (arb(11)/100)**2 < arb(13)/1000
    beta0 = beta+delta
    Q0 = t*L*L/(T*D)+2*L/T*((3+2*ds)/D+3)+(3+2*ds)**2/(T*T*D)
    common = 4*K0/(2*pi*ds)*(a*beta0*beta0).exp()
    positive = common*(lam*ds*ds+delta*ds+eta*ds*ds+a*Q0).exp()/D.sqrt()
    negative = common*(dm*delta+2*a*L*delta+eta*dm*dm).exp()/h.sqrt()
    assert positive < 25 and negative < 25
    reflection_fudge = (Y*(3+t*(L+1)/2)/T).exp()
    assert reflection_fudge < c
    assert c*(-B*L).exp() < 1
    assert -L/2+dm/(arb(501)/100)+lam*dm/h < 0
    assert 2/(L+2) < arb(9)/5 and dm < 2
    P = 25/T*(L/5).exp()*(arb(13)/1000*(L+2)**2+6)
    def Q(d):
        return 25/T*(d*d+arb(501)/100)*(d*L-a*L*L+lam*d*d/h).exp()
    rho = c*(-B*L).exp()
    W = P*(1+rho)+Q(arb(3)/5)+rho*Q(arb(4)/5)
    Zp = (7+dm*dm/(2*(1-t/2))+lam*ds*ds).exp()/(1-t/2).sqrt()
    Zm = (7+(arb(6)/5)**2/2+lam*dm*dm/h).exp()/h.sqrt()
    linear_positive = (lam*ds*ds+delta*ds+a*beta0*beta0).exp()
    linear_negative = (dm*dm/t+lam*dm*dm/h+a*beta0*beta0).exp()/h.sqrt()
    assert Zp+Zm < 10000
    assert linear_positive < 2 and linear_negative < 10000
    assert (-a*beta0*beta0).exp() > arb(9)/10
    assert T > 10000
    threshold = arb(10000)
    assert threshold**2/160-pi*threshold-(arb(10)**8).log() > 0
    assert threshold/80-pi > 0
    assert threshold**2/160 > 1000*arb(10).log()
    A = t*h/4
    sigma = (1+B)/2
    eps0 = arb(1)/4
    density = 1/(2*(pi*lam).sqrt())
    def I(b):
        return pi.sqrt()/(2*A.sqrt())*(b*b/(4*A)).exp()*(-b/(2*A.sqrt())).erfc()
    def J(b):
        return t/(2*arb(1).exp()*eps0)*(1+I(b+eps0))+density*(1+I(b))
    bp = 1-sigma+t*delta
    bm = bp+lam*t*B
    assert sigma-t*delta-eps0 > 0
    assert sigma-t*delta-lam*t*B-eps0 > 0
    replacement = delta*(delta*delta/(4*lam)).exp()*(J(bp)+c*(lam*Y*Y+Y*delta).exp()*J(bm))
    total = W+replacement+arb('1e-1000')
    assert total < (arb(32)/1000 if n==250 else arb(202)/100000)
    return {key:value.str(60) for key,value in {
        'N':N,'T':T,'near_error':W,'alpha_replacement_error':replacement,
        'combined_error':total,'positive_near_prefactor':positive,
        'negative_near_prefactor':negative,'reflection_fudge':reflection_fudge,
        'actual_far_v_moment':Zp+Zm,
        'linear_positive_prefactor':linear_positive,'linear_negative_prefactor':linear_negative,
        'J_plus':J(bp),'J_minus':J(bm)
    }.items()}

if __name__ == '__main__':
    # Parenthesization is explicit for the logarithm of the far-bound prefactor.
    rows = [case(250),case(1000)]
    rootpath = Path(__file__).resolve().parents[1]
    paper = rootpath/'manuscript/sections/dh_afe.tex'
    out = {
        'status':'PASS_FRESH_AFE_ENDPOINT_FORMULAS',
        'precision_bits':ctx.prec,
        'scope':'Printed scalar formulas only; no broad numerical sweep.',
        'manuscript_sha256':hashlib.sha256(paper.read_bytes()).hexdigest(),
        'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'endpoints':rows
    }
    Path(__file__).with_name('AFE_Endpoint_Recheck.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
