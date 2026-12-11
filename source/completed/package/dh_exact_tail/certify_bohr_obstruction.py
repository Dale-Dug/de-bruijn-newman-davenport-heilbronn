"""Certify a limitation of separate Wiener-norm mollifier domination.

This is not an off-line zero of the actual DH function. It certifies an
adversarial multiplicative character of the nominal model, ruling out one
phase-independent method at the stated parameter.
"""
import json,time,hashlib
from pathlib import Path
from flint import arb,ctx
ctx.prec=160;start=time.time();t=arb(21)/100;B=arb(1)/5;lam=arb(1)/10
kap=((10-2*arb(5).sqrt()).sqrt()-2)/(arb(5).sqrt()-1)
patterns=[arb(0),arb(1),kap,-kap,arb(-1)]
results=[]
for NN in [1000,1200,3000]:
 N=arb(NN);L=N.log();K=16*NN
 least=list(range(K+1))
 for p in range(2,int(K**.5)+1):
  if least[p]==p:
   for j in range(p*p,K+1,p):
    if least[j]==j:least[j]=p
 signs=[1]*(K+1)
 for m in range(2,K+1):
  p=least[m];sgn=-1 if p%5 in (1,2) else 1
  signs[m]=signs[m//p]*sgn
 sp=(1+B)/2+t*L/2;sm=sp-B;rho=(-B*L).exp()
 A=arb(0);C=arb(0)
 for n in range(1,K+1):
  if not n%5:continue
  v=arb(n).log();cut=(-(L-v)/(2*lam.sqrt())).erfc()/2
  bp=patterns[n%5]*signs[n]*(-sp*v+t*v*v/4).exp()*cut
  A+=bp;C+=bp*(B*v).exp()
 def tail(sig):
  v=arb(K).log();aa=1/(4*lam)-t/4
  bb=1-sig+L/(2*lam);cc=-L*L/(4*lam)
  slope=2*aa*v-bb
  assert slope>0
  return (-aa*v*v+bb*v+cc).exp()/2*(arb(1)/K+1/slope)
 tp=tail(sp);tm=rho*tail(sm);C*=rho
 gap=abs(A)-abs(C)
 err=tp+tm
 assert err<arb('1e-8')
 if NN==1000:
  assert abs(A)+tp<abs(C)-tm
 results.append({'N':NN,'K':K,'plus_truncation':str(A),'normalized_reflected_truncation':str(C),'tail_allowance_plus':str(tp),'tail_allowance_reflected':str(tm),'gap_mid_with_radius_before_tail':str(gap),'gap_additional_tail_radius':str(err),'obstruction_certified':bool(gap+err<0)})
out={'status':'PASS_METHOD_OBSTRUCTION_AT_N_1000','scope':'Any separate Wiener-norm bound ||P S_plus-1||_1+N^(-B)||P S_minus||_1, with any finite rational-frequency Laurent polynomial P, is >=1 at N=1000,t=.21,B=.2. This does not claim an actual DH zero.',
 'character':'epsilon_p=-sign(a_p) for p!=5, epsilon_5=1; extend completely multiplicatively.',
 't':'21/100','B':'1/5','lambda':'1/10','results':results,'precision_bits':ctx.prec,'runtime_seconds':time.time()-start,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
Path(__file__).with_name('DH_Bohr_Obstruction_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
