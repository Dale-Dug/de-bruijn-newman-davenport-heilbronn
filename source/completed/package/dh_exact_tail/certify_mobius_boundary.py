"""Actual-DH lower-boundary nonvanishing, 10000<=N<=100000.

Arb certifies all input coefficients, all scalar allowances, and every interval
of the damped coefficient-norm comparison. A direct binary64 convolution is
paid by an explicit standard gamma_k error bound. The candidate mollifier's
binary64 coefficients are treated as exact dyadic rationals.

This is a boundary theorem. The accompanying winding lemma and left-edge index
are required to infer a two-dimensional zero-free region.
"""
import json,time,hashlib,math
from pathlib import Path
import numpy as np
from flint import arb,ctx

ctx.prec=160;start=time.time();base=Path(__file__).parent
N0=10000;N1=100000;K=16*N0;P=10000000;M=512
t=arb(21)/100;B=arb(1)/5;lam=arb(1)/10;a=t/4;hh=1-t*lam
sig=arb(3)/5;dd=1-sig;cF=arb(1001)/1000;pi=arb.pi()
L0=arb(N0).log();Dend=arb(N1//N0).log();r0=cF*(-B*L0).exp();z0=r0*r0
kap=((10-2*arb(5).sqrt()).sqrt()-2)/(arb(5).sqrt()-1);mu=2*(1+kap)/5
pattern=[arb(0),arb(1),kap,-kap,arb(-1)]
uvec=np.zeros(K+1);vvec=np.zeros(K+1);ue=arb(0);ve=arb(0);uvnorm=arb(0)
sp=sig+t*L0/2
for n in range(1,K+1):
 if not n%5:continue
 vv=arb(n).log();nb=(B*vv).exp()
 bb=pattern[n%5]*(-sp*vv+a*vv*vv).exp()*(-(L0-vv)/(2*lam.sqrt())).erfc()/2
 uu=bb*(1-z0*nb)/(1-z0);ww=bb*r0*(nb-1)/(1-z0)
 uf=float(uu.mid());vf=float(ww.mid());uvec[n]=uf;vvec[n]=vf
 ue+=abs(uu-arb(uf));ve+=abs(ww-arb(vf));uvnorm+=abs(uu)+abs(ww)
assert ue+ve<arb('1e-12') and uvnorm<10

# These are candidate dyadic coefficients, not purported exact inverses.
c=np.zeros(M+1);work=np.zeros(M+1);c[1]=1/uvec[1]
work[1:]=c[1]*uvec[1:M+1]
for d in range(2,M+1):
 c[d]=-work[d]/uvec[1]
 if c[d]:work[2*d::d]+=c[d]*uvec[2:M//d+1]
assert np.all(np.isfinite(c)) and c[1]==1.
support=np.flatnonzero(c);ca=[abs(arb(float(c[d]))) for d in support]
Pnorm=sum(ca,arb(0));assert Pnorm<arb(1901)/1000
qds=[t*arb(int(d)).log()/2 for d in support]

cp=np.zeros(P+1);cm=np.zeros(P+1)
su=np.r_[np.cumsum(abs(uvec)[::-1])[::-1],0.]
sv=np.r_[np.cumsum(abs(vvec)[::-1])[::-1],0.]
tail_float=0.
for d in support:
 upto=min(P//d,K)
 cp[d:(upto+1)*d:d]+=c[d]*uvec[1:upto+1]
 cm[d:(upto+1)*d:d]+=c[d]*vvec[1:upto+1]
 tail_float+=abs(c[d])*(su[upto+1]+sv[upto+1])
cp[1]-=1.;mass=abs(cp)+abs(cm);del cp,cm

# Exact integer bin boundaries prove log(p)>=j/100 within every stored bin.
boundaries=[];j=0
while True:
 ee=(arb(j)/100).exp();proposal=math.ceil(float(ee.mid()))
 assert arb(proposal-1)<ee and ee<=arb(proposal)
 boundaries.append(proposal)
 if proposal>P:break
 j+=1
bands=[]
for j in range(len(boundaries)-1):
 lo=boundaries[j];hi=min(boundaries[j+1],P+1)
 bands.append(float(np.sum(mass[lo:hi])) if lo<hi else 0.)
del mass
point_stored=sum((arb(x) for x in bands),arb(0))+arb(tail_float)
assert point_stored<arb(93)/100 and tail_float>=0

# Pay every binary64 operation, allowing sequential rather than pairwise sums.
unit=arb(2)**(-53)
def gamma(nn):return nn*unit/(1-nn*unit)
round_bound=100*(gamma(2*M+4)+gamma(P+1)+gamma(K+M+4))+Pnorm*(ue+ve)+arb('1e-280')
round_allowance=arb('1e-6');assert round_bound<round_allowance
assert 2*M*K<10**9

def input_tail(exponent):
 V=arb(K).log();AA=1/(4*lam)-a;bb=1-exponent+L0/(2*lam);cc=-L0*L0/(4*lam)
 slope=2*AA*V-bb;assert slope>0
 return (-AA*V*V+bb*V+cc).exp()/2*(arb(1)/K+1/slope)
input_tail_uv=(input_tail(sp)+r0*input_tail(sp-B))/(1-r0)
global_error=round_allowance+Pnorm*input_tail_uv
assert global_error<arb('1.1e-6')

# Positive coefficient-mass comparison, verified on every closed Delta cell.
qb=[t*arb(j)/200 for j in range(len(bands))]
ba=[arb(x) for x in bands];qtail=t*arb(P+1).log()/2
def Jupper(cc,x):
 # exp((a*x^2-c*x)/h) is convex: trapezoids give an upper bound.
 steps=32;dx=x/steps
 vals=[((a*(dx*k)**2-cc*(dx*k))/hh).exp() for k in range(steps+1)]
 return dx*((vals[0]+vals[-1])/2+sum(vals[1:-1],arb(0)))
def comparison(left,right):
 LL=L0+left
 pp=sum((cv*(-q*left).exp() for cv,q in zip(ca,qds)),arb(0))
 old=sum((bv*(-q*left).exp() for bv,q in zip(ba,qb)),arb(0))+arb(tail_float)*(-qtail*left).exp()+global_error
 # Both prefactors decrease with Delta, while every J increases.
 cont=mu/hh.sqrt()*(dd*LL-a*LL*LL).exp()*((lam*dd*dd/hh).exp()*Jupper(dd,right)+cF*(lam*sig*sig/hh).exp()*Jupper(dd+lam*t*B,right))
 disc=mu/(pi*lam).sqrt()*(-sig*LL-a*LL*LL).exp()*((lam*sig*sig/hh).exp()*Jupper(-sig,right)+cF*(lam*dd*dd/hh).exp()*Jupper(-sig+lam*t*B,right))
 forced=pp*(cont+disc)/(1-r0)
 rr=cF*(-B*LL).exp();afe=pp*(arb(202)/100000)/(1-rr)
 return old+forced+afe,old,forced,afe
assert 2*a*L0>dd
cells=[];maximum=arb(0);imax=-1
for j in range(231):
 left=arb(j)/100;right=arb(j+1)/100
 if right>Dend:right=Dend
 value,old,forced,afe=comparison(left,right)
 assert value<arb(99)/100
 if value.upper()>maximum.upper():maximum=value;imax=j
 cells.append({'left':str(left),'right':str(right),'bound':str(value)})

data={'mollifier_coefficients_hex':[float(x).hex() for x in c],
 'band_step':'1/100','band_masses_hex':[float(x).hex() for x in bands],
 'band_integer_boundaries':boundaries,'product_tail_hex':float(tail_float).hex(),
 'scope':'Exact dyadic candidates with global directed proof allowances, consumed by damped norm flow.'}
data_path=base/'DH_Mobius_Boundary_Data.json';data_path.write_text(json.dumps(data,indent=2)+'\n')
out={'status':'PASS_ACTUAL_LOWER_BOUNDARY_10000_TO_100000',
 'theorem':'C_(21/100)(3/5+iT) != 0 for 10000 <= sqrt(5T/(2*pi)) <= 100000',
 'scope':'Boundary only; the top/right/left winding argument is a separate obligation.',
 'parameters':{'t':'21/100','y':'1/5','N0':N0,'N1':N1,'M':M,'K':K,'P':P,'precision_bits':ctx.prec,'Delta_cell_width':'1/100','trapezoid_steps':32},
 'starting_mass_with_stored_product_tail':str(point_stored),'Pnorm0':str(Pnorm),
 'input_l1_rounding_error':str(ue+ve),'input_uv_norm':str(uvnorm),
 'binary64_error_bound':str(round_bound),'binary64_allowance':str(round_allowance),
 'infinite_input_tail_uv':str(input_tail_uv),'global_initial_error':str(global_error),
 'max_uniform_comparison':str(maximum),'max_cell_index':imax,'certified_cells':len(cells),
 'principal_log_mollifier':'c1=1 and ||P_L-1||1 <= Pnorm0-1 < .901',
 'data_file':data_path.name,'data_sha256':hashlib.sha256(data_path.read_bytes()).hexdigest(),
 'dependencies':{name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in ['DH_Exact_Target_AFE.md','certify_exact_target_afe.py','DH_Exact_Target_AFE_Receipt.json']},
 'runtime_seconds':time.time()-start,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'cells':cells}
receipt=base/'DH_Mobius_Boundary_Receipt.json';receipt.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='cells'},indent=2))
