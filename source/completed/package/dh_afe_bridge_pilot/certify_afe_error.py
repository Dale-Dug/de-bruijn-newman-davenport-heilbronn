"""Adapted scalar receipt at N>=250 for the actual DH AFE at t=.21.

Derived from dh_exact_tail/certify_exact_target_afe.py; all monotonicity
arguments remain valid for log N>=log250, and every endpoint check is rerun.

This proves an approximation error only. It does not prove the nominal model
is nonzero and is deliberately not a global zero-free certificate.
"""
import json,hashlib,time
from pathlib import Path
from flint import arb,ctx
ctx.prec=160;start=time.time()
pi=arb.pi();t=arb(21)/100;B=arb(1)/5;Y=arb(11)/10
N0=arb(250);L0=N0.log();T0=2*pi*N0*N0/5
lam=arb(1)/10;ds=arb(1)/5;a=t/4;eta=1/T0;delta=3/T0
dm=arb(13)/10;fudge=arb(1001)/1000
b0=lam-eta;D=1-t*eta
K0=(pi/b0).sqrt()*(delta*delta/(4*b0)).exp()
V=1/(2*b0)+delta*delta/(4*b0*b0)
beta0=pi/4+delta
assert K0<arb(561)/100 and V<arb(501)/100
assert t/(2*D)<arb(11)/100
assert t/(2*D)*(delta+2*eta*ds)+ds<arb(22)/100
assert (arb(11)/100)**2<arb(13)/1000
assert t/(2*D)+V<6
Q=t/(T0*D)*L0*L0+2*L0*((3+2*ds)/D+3)/T0+(3+2*ds)**2/(T0*T0*D)
pref=4*K0/(2*pi*ds)*(a*beta0*beta0).exp()
ep=(lam*ds*ds+delta*ds+eta*ds*ds+a*Q).exp()/D.sqrt()
em=(dm*delta+2*a*L0*delta+eta*dm*dm).exp()/(1-t*lam).sqrt()
assert pref*ep<25 and pref*em<25
assert (Y*(3+t*(L0+1)/2)/T0).exp()<fudge
assert -L0/2+lam*dm/(1-t*lam)+dm/(arb(501)/100)<0
def P(N):
 L=N.log();T=2*pi*N*N/5
 return 25/T*(L/5).exp()*(arb(13)/1000*(L+2)**2+6)
def R(N,d):
 L=N.log();T=2*pi*N*N/5
 return 25/T*(d*d+arb(501)/100)*(d*L-a*L*L+lam*d*d/(1-t*lam)).exp()
rho=fudge*(-B*L0).exp()
near=P(N0)*(1+rho)+R(N0,arb(3)/5)+rho*R(N0,arb(4)/5)
assert near<arb(31)/1000

# Real parts of gamma's argument are [.475,1.025], so the shifted reflection
# formula uses Gamma(2-z), whose real part lies [.975,1.525] subset [.5,2].
assert pi.sqrt()<2
Zp=(7+arb(1)/2*dm*dm/(1-t/2)+lam*ds*ds).exp()/(1-t/2).sqrt()
Zm=(7+arb(1)/2*(arb(6)/5)**2+lam*dm*dm/(1-t*lam)).exp()/(1-t*lam).sqrt()
assert Zp+Zm<10000
assert (-a*beta0*beta0).exp()>arb(9)/10
linear_negative=(dm*dm/t+lam*dm*dm/(1-t*lam)+a*beta0*beta0).exp()/(1-t*lam).sqrt()
assert linear_negative<10000
assert arb(10000)**2/160-pi*10000-arb('1e8').log()>0
assert T0>10000 and arb(10000)**2/160>1000*arb(10).log()
far=arb('1e-1000')

# Uniform replacement alpha -> log N +/- i*pi/4, keeping actual M ratio.
A=t*(1-lam*t)/4;sig=(1+B)/2;eps=arb(1)/4
c=1/(2*(pi*lam).sqrt())
def I0(beta):
 return pi.sqrt()/(2*A.sqrt())*(beta*beta/(4*A)).exp()*(-beta/(2*A.sqrt())).erfc()
def J(beta):
 return t/(2*arb(1).exp()*eps)*(1+I0(beta+eps))+c*(1+I0(beta))
betap=1-sig+t*delta;betam=betap+lam*t*B
assert sig-t*delta-eps>0 and sig-t*delta-lam*t*B-eps>0
Jp=J(betap);Jm=J(betam)
nominal=delta*(delta*delta/(4*lam)).exp()*(Jp+fudge*(lam*Y*Y+Y*delta).exp()*Jm)
assert nominal<arb(2)/1000
total=near+far+nominal
assert total<arb(33)/1000

out={'status':'PASS_ACTUAL_AFE_APPROXIMATION_ONLY',
 'not_proved':'The nominal oscillatory sum is not certified nonzero by this receipt.',
 'domain':'t=21/100, 1/5<=y<=11/10, N>=250, T=2*pi*N^2/5',
 'near_error':str(near),'far_error':'<1e-1000','alpha_replacement_error':str(nominal),
 'combined_nominal_model_error':str(total),'simple_uniform_bound':'<0.033',
 'reflection_ratio_bound':'|M(1-s)/M(s)| <= 1.001*N^(-y)',
 'wide_cutoff':str(2*T0),'positive_prefactor':str(pref*ep),'negative_prefactor':str(pref*em),
 'J_plus':str(Jp),'J_minus':str(Jm),'far_v_moment':str(Zp+Zm),
 'precision_bits':ctx.prec,'runtime_seconds':time.time()-start,
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
Path(__file__).with_name('DH_Bridge_AFE_Error_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
