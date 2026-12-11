"""Directed-ball arithmetic for the explicit DH t=2/5 tail theorem.

The analytic derivation is in DH_Upper_Tail_Theorem.md. This program verifies
the finite coefficient majorant, the analytic omitted-tail bounds, and scalar
allowances in the gamma error envelope. It does not certify the finite-height
bridge and does not by itself determine the Newman constant.
"""
import json, math, time, hashlib
from pathlib import Path
import numpy as np
from flint import arb, ctx

ctx.prec = 160
start=time.time()
pi=arb.pi();N0=arb(250);L0=N0.log();T0=2*pi*N0*N0/5
t=arb(2)/5;B=arb(1)/2;Y=arb(9)/10;lam=arb(1)/10
delta=arb(1)/10000;sig=(1+B)/2;heat=t/4;dstar=arb(1)/5
assert 3/T0<delta
assert pi/4+3/T0<1
assert 4/T0+pi/2<2
assert 1/T0+pi/4<1
kap=((10-2*arb(5).sqrt()).sqrt()-2)/(arb(5).sqrt()-1)
assert kap>arb(1)/4 and kap<arb(3)/10
mu=2*(1+kap)/5
assert 7*mu<4

K=100000;step=arb(1)/200
rg=[arb(j)/200 for j in range(-400,401)]
denom=2*(pi*lam).sqrt()
fg=[((-r/(2*lam.sqrt())).erfc())/2 for r in rg]
hg=[(-r*r/(4*lam)).exp()/(denom*f) for r,f in zip(rg,fg)]
hfloat=np.array([float(h.mid()) for h in hg])
root_checks=0;endpoint_checks=0

def envelope(q,rmin):
 global root_checks,endpoint_checks
 ix=int(np.searchsorted(-hfloat,-float(q.mid()),side='left'))
 assert 0<ix<len(rg)
 # Exact interval predicates certify the root lies in this grid cell.
 assert hg[ix-1]>q and q>hg[ix]
 root_checks+=1
 if rmin>rg[ix]:
  endpoint_checks+=1
  return (-q*rmin).exp()*(-rmin/(2*lam.sqrt())).erfc()/2
 return (-q*rg[ix-1]).exp()*fg[ix]

sp=arb(0);sm=arb(0)
for n in range(2,K+1):
 r=n%5
 if not r:continue
 an=arb(1) if r in (1,4) else kap
 v=arb(n).log();q=t*v/2;rmin=L0+delta-v
 base=an*(-sig*v-heat*v*v+t*delta*v).exp()
 sp+=base*envelope(q,rmin)
 sm+=base*envelope(q+B,rmin)
sm*=(B*delta).exp()

alpha=t*(1-lam*t)/4
def tail(ref):
 beta=1-sig+t*delta+(lam*B*t if ref else 0)
 const=(lam*B*B+B*delta if ref else 0)
 v=arb(K).log();slope=2*alpha*v-beta
 assert slope>0
 edge=(-alpha*v*v+beta*v+const).exp()
 return edge*(arb(1)/K+1/slope)

tp=tail(False);tm=tail(True)
fudge=arb(1001)/1000
ef=(delta*delta/(4*lam)).exp()
first_ref=fudge*(-B*L0).exp()*ef
first_defect=ef*((L0-delta)/(2*lam.sqrt())).erfc()/2
assert first_defect<arb('1e-30')

# For n>N^2 and y>=B, maximisation over L<=log(n)/2 gives this tail.
v=2*L0;ay=1/(16*lam)
by=arb(1)/2+delta/(4*lam)+t*delta/2
sy=2*ay*v-by
assert sy>0
assert v/(4*lam)-delta/(2*lam)-Y-t*v/2>0
ey=fudge/2*(-ay*v*v+by*v).exp()*(1/(N0*N0)+1/sy)
assert ey<arb('1e-30')
arith=ef*(sp+tp+fudge*(sm+tm))+first_ref+first_defect+ey
assert arith<arb(94)/100

# Near-contour envelope scalar allowances, uniform for N>=250.
eta0=1/T0;e0=3/T0;b0=lam-eta0;D0=1-t*eta0
K0=(pi/b0).sqrt()*(e0*e0/(4*b0)).exp()
V0=1/(2*b0)+e0*e0/(4*b0*b0)
assert K0<arb(561)/100
assert V0<arb(501)/100
assert t/(2*D0)+V0<6
assert D0>arb(9999)/10000
assert t/(2*D0)<arb(201)/1000
# m+d* <= .21(L+1), for L>=L0.
assert (t/(2*D0))*(e0+2*eta0*dstar)+dstar < arb(21)/100
assert (arb(21)/100)**2<arb(1)/20

# Bounding the difference of completed squares uniformly uses decreasing
# L/T and L^2/T on N>=250.
u0=(3+2*dstar)/T0
square_diff=(t/(T0*D0))*L0*L0+2*L0*((3+2*dstar)/D0+3)/T0+u0*u0/D0
positive_extra=(lam*dstar*dstar+e0*dstar+eta0*dstar*dstar+heat*square_diff).exp()/D0.sqrt()
B0=pi/4+e0
pref=4*K0/(2*pi*dstar)*(heat*B0*B0).exp()
assert pref*positive_extra<25
dm=arb(6)/5
negative_extra=(dm*e0+2*heat*L0*e0+eta0*dm*dm).exp()/(1-t*lam).sqrt()
assert pref*negative_extra<25

def P(N):
 L=N.log();T=2*pi*N*N/5
 return 25/T*(L/5).exp()*((L+1)**2/20+6)
def R(N,d):
 L=N.log();T=2*pi*N*N/5
 return 25/T*(d*d+arb(501)/100)*(lam*d*d/(1-t*lam)+d*L-heat*L*L).exp()
rho=fudge*(-B*L0).exp()
near=P(N0)*(1+rho)+R(N0,arb(9)/20)+rho*R(N0,arb(19)/20)
assert near<arb(12)/1000
# y-derivative of N^-y R(N,.7+y/2) is strictly negative.
# d/(d^2+5.01)<=d/5.01, and d<=1.15 throughout y<=.9.
assert -L0/2+lam*(arb(23)/20)/(1-t*lam)+(arb(23)/20)/(arb(501)/100)<0

# Gamma reflection/heat multiplier and far-contour rough allowances.
assert T0>10000
assert T0/2>2*(pi/4)/lam
reflection_exp=Y*(3+t*(L0+1)/2)/T0
assert reflection_exp.exp()<fudge
Zp=(7+arb(1)/2*(arb(6)/5)**2/(1-t/2)+lam*dstar*dstar).exp()/(1-t/2).sqrt()
Zm=(7+arb(1)/2*(arb(6)/5)**2+lam*(arb(6)/5)**2/(1-t*lam)).exp()/(1-t*lam).sqrt()
assert Zp+Zm<10000
assert (-heat*B0*B0).exp()>arb(9)/10
assert pi/41*arb(9)/10>arb(1)/16
assert arb(10000)**2/160-pi*10000-arb('1e8').log()>0
assert arb(10000)**2/160>1000*arb(10).log()
far=arb('1e-1000')
total=arith+near+far
assert total<arb(96)/100

out={
 'status':'PASS_UNIFORM_HIGH_HEIGHT_TAIL_ONLY',
 'claim':'C_(2/5)((1+y)/2+iT) != 0 for T >= 2*pi*250^2/5 and 1/2 <= y <= 9/10',
 'finite_height_bridge':'NOT CERTIFIED BY THIS PROGRAM',
 'parameters':{'t':'2/5','B':'1/2','Y':'9/10','N0':250,'lambda':'1/10','dstar':'1/5','sigma1':'6/5','delta':'1/10000','K':K,'root_grid_step':'1/200','precision_bits':ctx.prec},
 'arithmetic_bound':str(arith), 'near_error_bound':str(near), 'far_error_bound':'<1e-1000', 'total_bound':str(total),
 'threshold_T':str(T0),'threshold_wide_x':str(2*T0),
 'root_cell_checks':root_checks,'endpoint_checks':endpoint_checks,
 'arithmetic_parts':{'finite_plus':str(sp),'finite_reflected_without_fudge':str(sm),'tail_plus':str(tp),'tail_reflected':str(tm),'first_reflected':str(first_ref),'first_defect':str(first_defect),'moving_y_correction':str(ey)},
 'scalar_allowances':{'K0':str(K0),'V0':str(V0),'positive_prefactor':str(pref*positive_extra),'negative_prefactor':str(pref*negative_extra),'far_v_moment':str(Zp+Zm)},
 'runtime_seconds':time.time()-start,
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
}
target=Path(__file__).with_name('DH_Upper_Tail_Receipt.json')
target.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
