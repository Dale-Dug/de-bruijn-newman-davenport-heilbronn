"""Uniform actual-DH upper-boundary Rouché disk at y=11/10, N>=10000."""
import json,time,hashlib
from pathlib import Path
import numpy as np
from flint import arb,ctx
ctx.prec=160;start=time.time();base=Path(__file__).parent
t=arb(21)/100;Y=arb(11)/10;lam=arb(1)/10;cF=arb(1001)/1000
N0=arb(10000);L0=N0.log();sig=(1+Y)/2;a=t/4;K=100000
kap=((10-2*arb(5).sqrt()).sqrt()-2)/(arb(5).sqrt()-1)
rg=[arb(j)/500 for j in range(-1000,1001)]
fg=[(-r/(2*lam.sqrt())).erfc()/2 for r in rg]
hg=[(-r*r/(4*lam)).exp()/(2*(arb.pi()*lam).sqrt()*f) for r,f in zip(rg,fg)]
hf=np.array([float(h.mid()) for h in hg]);count=0
def env(q,rmin):
 global count
 ix=int(np.searchsorted(-hf,-float(q.mid()),side='left'))
 assert 0<ix<len(rg) and hg[ix-1]>q and q>hg[ix]
 count+=1
 if rmin>rg[ix]:return (-q*rmin).exp()*(-rmin/(2*lam.sqrt())).erfc()/2
 return (-q*rg[ix-1]).exp()*fg[ix]
sp=arb(0);sm=arb(0)
for n in range(2,K+1):
 rr=n%5
 if not rr:continue
 aa=arb(1) if rr in (1,4) else kap
 v=arb(n).log();q=t*v/2;rmin=L0-v;bb=aa*(-sig*v-a*v*v).exp()
 sp+=bb*env(q,rmin);sm+=bb*env(q+Y,rmin)
A=t*(1-t*lam)/4
def tail(ref):
 beta=1-sig+(lam*Y*t if ref else 0);cc=lam*Y*Y if ref else arb(0)
 V=arb(K).log();slope=2*A*V-beta;assert slope>0
 return (-A*V*V+beta*V+cc).exp()*(arb(1)/K+1/slope)
first_ref=cF*(-Y*L0).exp();defect=(L0/(2*lam.sqrt())).erfc()/2
arith=sp+tail(False)+cF*(sm+tail(True))+first_ref+defect
total=arith+arb(202)/100000
assert total<arb(1)/2
out={'status':'PASS_ACTUAL_UPPER_BOUNDARY_ALL_N_GE_10000',
 'theorem':'|C_(21/100)(21/20+iT)/M_(21/100)(21/20+iT)-1| < 1/2 for N=sqrt(5T/(2*pi))>=10000',
 'parameters':{'t':'21/100','y':'11/10','N0':10000,'K':K,'lambda':'1/10','precision_bits':ctx.prec},
 'arithmetic_majorant':str(arith),'actual_AFE_allowance':'0.00202','combined_majorant':str(total),
 'finite_plus':str(sp),'finite_reflected_before_fudge':str(sm),'tail_plus':str(tail(False)),
 'tail_reflected_before_fudge':str(tail(True)),'root_brackets':count,
 'runtime_seconds':time.time()-start,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'dependencies':{name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in ['DH_Exact_Target_AFE.md','DH_Exact_Target_AFE_Receipt.json']}}
(base/'DH_Upper_Boundary_Receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
