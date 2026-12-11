"""Uniform actual-DH zero-free tail at t=.21, |y|>=.2, N>=100000.

This producer uses the analytic nominal-model error theorem in
DH_Exact_Target_AFE.md and proves a uniform coefficient majorant for all
N>=100000. It does not assert the uncomputed finite bridge below this cutoff.
"""
import json,time,hashlib
from pathlib import Path
import numpy as np
from flint import arb,ctx
ctx.prec=160;start=time.time()
t=arb(21)/100;B=arb(1)/5;Y=arb(11)/10;lam=arb(1)/10
N0=arb(100000);L0=N0.log();pi=arb.pi();T0=2*pi*N0*N0/5
sig=(1+B)/2;heat=t/4;fudge=arb(1001)/1000
kap=((10-2*arb(5).sqrt()).sqrt()-2)/(arb(5).sqrt()-1)
K=2000000;rg=[arb(j)/500 for j in range(-1000,1001)]
fg=[(-r/(2*lam.sqrt())).erfc()/2 for r in rg]
hg=[(-r*r/(4*lam)).exp()/(2*(pi*lam).sqrt()*f) for r,f in zip(rg,fg)]
hf=np.array([float(h.mid()) for h in hg]);root_checks=0;endpoints=0
def envelope(q,rmin):
 global root_checks,endpoints
 ix=int(np.searchsorted(-hf,-float(q.mid()),side='left'))
 assert 0<ix<len(rg)
 assert hg[ix-1]>q and q>hg[ix]
 root_checks+=1
 if rmin>rg[ix]:
  endpoints+=1
  return (-q*rmin).exp()*(-rmin/(2*lam.sqrt())).erfc()/2
 return (-q*rg[ix-1]).exp()*fg[ix]
sp=arb(0);sm=arb(0)
for n in range(2,K+1):
 rr=n%5
 if not rr:continue
 aa=arb(1) if rr in (1,4) else kap
 v=arb(n).log();q=t*v/2;rmin=L0-v
 base=aa*(-sig*v-heat*v*v).exp()
 sp+=base*envelope(q,rmin)
 sm+=base*envelope(q+B,rmin)
A=t*(1-t*lam)/4
def omitted(ref):
 beta=1-sig+(lam*B*t if ref else 0)
 c=lam*B*B if ref else arb(0)
 V=arb(K).log();slope=2*A*V-beta
 assert slope>0
 return (-A*V*V+beta*V+c).exp()*(arb(1)/K+1/slope)
tp=omitted(False);tm=omitted(True)
first_ref=fudge*(-B*L0).exp()
first_defect=(L0/(2*lam.sqrt())).erfc()/2
# n>N^2, y>B: the actual extra reflected mass is bounded at L=log(n)/2.
V=2*L0;ay=1/(16*lam);by=arb(1)/2
assert V/(4*lam)-Y-t*V/2>0
sy=2*ay*V-by
moving=fudge/2*(-ay*V*V+by*V).exp()*(1/(N0*N0)+1/sy)
assert moving<arb('1e-130') and first_defect<arb('1e-140')
arith=sp+tp+fudge*(sm+tm)+first_ref+first_defect+moving
assert arith<arb(98)/100
# The reviewed AFE receipt proves this at every N>=1000, hence at this cutoff.
afe=arb(202)/100000
total=arith+afe
assert total<arb(983)/1000
out={'status':'PASS_ACTUAL_UNIFORM_EXACT_TARGET_TAIL',
 'theorem':'C_(21/100)((1+y)/2+iT) != 0 for 1/5<=y<=11/10 and N=sqrt(5T/(2*pi))>=100000',
 'finite_bridge':'NOT ASSERTED: heights below 2*T0 require a separate continuous certificate.',
 'parameters':{'t':'21/100','B':'1/5','Y':'11/10','N0':100000,'lambda':'1/10','K':K,'hazard_grid_step':'1/500','precision_bits':ctx.prec},
 'arithmetic_majorant':str(arith),'actual_AFE_allowance':'0.00202','combined_majorant':str(total),
 'simple_gap':'|C_t(s)/M_t(s)| > 0.017',
 'wide_cutoff':str(2*T0),'physical_T_cutoff':str(T0),
 'parts':{'finite_plus':str(sp),'finite_reflected_before_fudge':str(sm),'omitted_plus':str(tp),'omitted_reflected_before_fudge':str(tm),'first_reflected':str(first_ref),'first_defect':str(first_defect),'moving_y_correction':str(moving)},
 'root_cell_checks':root_checks,'endpoint_cases':endpoints,
 'analytic_dependency':'DH_Exact_Target_AFE.md; certify_exact_target_afe.py; DH_Exact_Target_AFE_Receipt.json',
 'dependency_sha256':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ['DH_Exact_Target_AFE.md','certify_exact_target_afe.py','DH_Exact_Target_AFE_Receipt.json']},
 'runtime_seconds':time.time()-start,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
Path(__file__).with_name('DH_Exact_Target_Tail_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
