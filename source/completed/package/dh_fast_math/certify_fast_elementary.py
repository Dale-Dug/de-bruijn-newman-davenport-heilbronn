"""Generate directed tables and verify analytic error budgets for fast arrays."""
import json,hashlib,time,math,sys,importlib
from pathlib import Path
import numpy as np
from flint import arb,acb,ctx
ctx.prec=192;ROOT=Path(__file__).resolve().parent;begun=time.time()
u=arb(1)/2**53;pi=arb.pi();lam=arb(1)/10
def fp(x):
    f=float(x.mid());n,d=f.as_integer_ratio();a=arb(n)/d
    return f.hex(),abs(x-a)
data={};errors={}
for tag,x in [('half_pi',pi/2),('inverse_half_pi',2/pi),('ln2',arb(2).log()),('inverse_ln2',1/arb(2).log())]:
    hx,e=fp(x);data[tag+'_hex']=hx;errors[tag]=str(e)
    assert e<u*abs(x)/(1-u)
arrays={
 'sin':[arb((-1)**j)/math.factorial(2*j+1) for j in range(11)],
 'cos':[arb((-1)**j)/math.factorial(2*j) for j in range(11)],
 'exp':[arb(1)/math.factorial(j) for j in range(17)],
 'log1p':[arb((-1)**(j+1))/j for j in range(1,15)]}
for name,arr in arrays.items():
    data[name+'_hex']=[fp(x)[0] for x in arr]
    assert all(fp(x)[1] <= u*abs(x)/(1-u) for x in arr)

tables=[[],[],[]];weighted_norms=[arb(0),arb(0),arb(0)];conversion=[arb(0),arb(0),arb(0)]
for j in range(-16,17):
    c=arb(j)/4
    g=[(-c*c/(4*lam)).exp()/(2*(pi*lam).sqrt())]
    for k in range(1,23):
        g.append((-c*g[k-1]/(2*lam)-(g[k-2]/(2*lam) if k>1 else 0))/k)
    rows=[ [(-c/(2*lam.sqrt())).erfc()/2]+[g[k-1]/k for k in range(1,21)],
           g[:21],[(k+1)*g[k+1] for k in range(21)] ]
    for d,row in enumerate(rows):
        hh=[];wn=arb(0);ce=arb(0)
        for k,x in enumerate(row):
            hx,e=fp(x);hh.append(hx);wn+=abs(x)/arb(8)**k;ce+=e/arb(8)**k
        tables[d].append(hh)
        assert wn<2 and ce<arb(1)/2**52
        if wn>weighted_norms[d]:weighted_norms[d]=wn
        if ce>conversion[d]:conversion[d]=ce
data['F_tables_hex']=tables
tablepath=ROOT/'Fast_Elementary_Coefficients.json'
tablepath.write_text(json.dumps(data,indent=2)+'\n')

# All budgets below are deliberately rounded upwards to simple powers of two.
gamma=lambda k:k*u/(1-k*u)
rr=arb('0.786')
sin_tail=rr**23/math.factorial(23);cos_tail=rr**22/math.factorial(22)
trig_eval=gamma(64)*rr.cosh()+sin_tail+cos_tail
assert trig_eval<arb(1)/2**43
phase_max=arb(2)**32
index_error=3*u*(2/pi*phase_max+1)
assert index_error<arb('0.000002')
assert pi/4+pi/2*index_error+4*u*(phase_max+2)<rr
exp_r=arb('0.347');exp_tail=exp_r.exp()*exp_r**17/math.factorial(17)
exp_eval=gamma(40)*exp_r.exp()+exp_tail
reduction=4*u*702
exp_relative=(reduction.exp()-1)+exp_eval*exp_r.exp()
assert exp_relative<arb(1)/2**38
lx=arb('0.051') # also covers the binary64 literal .05, slightly above 1/20
log_tail=lx**15/(15*(1-lx))
log_eval=gamma(40)*(- (1-lx).log())+log_tail
assert log_eval<arb(1)/2**48
M=[arb(12),arb(11),arb(275)]
cc=1/(2*(pi*lam).sqrt())
assert 1+cc*(1/(4*lam)).exp()<M[0]
assert cc*(1/(4*lam)).exp()<M[1]
assert 5/(2*lam)*cc*(1/(4*lam)).exp()<M[2]
F_errors=[]
for d in range(3):
    rem=M[d]*(arb(1)/8)**21/(1-arb(1)/8)
    # Uniform verified ceilings avoid relying on comparisons between overlapping balls.
    err=rem+arb(1)/2**52+gamma(42)*(2+arb(1)/2**52)
    assert err<arb(1)/2**(43 if d==0 else 40)
    F_errors.append(str(err))
outside=[(arb(4)/(2*lam.sqrt())).erfc()/2,cc*(-arb(16)/(4*lam)).exp(),20*cc*(-arb(16)/(4*lam)).exp()]
assert outside[0]<arb(1)/2**43
assert max(outside[1:])<arb(1)/2**40

# Independent direct Arb point checks catch branch, indexing and sign mistakes.
sys.path.insert(0,str(ROOT));import fast_elementary as fast
points=[-2.**32,-1e9,-10000.,-10.,-1.,0.,1.,10.,10000.,1e9,2.**32]
for k in [-1000000000,-1000,-1,0,1,1000,1000000000]:
    x=float((arb(k)*pi/2+pi/4).mid());points.extend([np.nextafter(x,-np.inf),x,np.nextafter(x,np.inf)])
trig_checks=0
for x in points:
    got=complex(fast.exp_i(x));exact=acb(0,arb(x)).exp()
    assert abs(exact-acb(got.real,got.imag))<arb(fast.exp_i_error_bound(abs(x)))
    trig_checks+=1
real_checks=0
for x in [-700.,-500.,-100.,-1.,0.,1.,10.,32.]:
    exact=arb(x).exp();got=float(fast.exp_real(x));assert abs(arb(got)/exact-1)<arb(1)/2**38;real_checks+=1
for x in np.linspace(-.05,.05,21):
    assert abs(arb(float(fast.log1p_small(x)))-(1+arb(float(x))).log())<arb(1)/2**48
F_checks=0
for x in np.arange(-4.25,4.25001,.125):
    z=arb(float(x));g=cc*(-z*z/(4*lam)).exp()
    exact=[(-z/(2*lam.sqrt())).erfc()/2,g,-z*g/(2*lam)]
    for d in range(3):
        got=float(fast.F_lambda_point(x,d));assert abs(arb(got)-exact[d])<arb(1)/2**(43 if d==0 else 40);F_checks+=1
out={'status':'PASS_DIRECTED_FAST_ELEMENTARY_ERROR_BUDGETS_AND_CODE_CHECKS','input_contract':'Exact finite binary64 points; input uncertainty is additional. IEEE round-to-nearest arithmetic without unsafe reassociation.',
 'domains':{'exp_i':'|x|<=2^32','exp_real':'-700<=x<=32','log1p_small':'|x|<=0.05','F_lambda':'all finite real x; lambda=1/10; derivatives0,1,2'},
 'budgets':{'exp_i_complex_absolute':'2*(4*2^-53*(|x|+2)+2^-43)+2^-42','exp_real_relative':'2^-38','log1p_absolute':'2^-48','F_absolute':'2^-43','F_derivatives_absolute':'2^-40'},
 'directed_checks':{'trig_evaluation':str(trig_eval),'exp_relative':str(exp_relative),'log1p_absolute':str(log_eval),'F_total_errors':F_errors,'F_outside_errors':[str(x) for x in outside],'F_weighted_norms':[str(x) for x in weighted_norms]},
 'code_point_checks':{'trig':trig_checks,'exp_real':real_checks,'log1p':21,'F':F_checks},'constant_conversion_errors':errors,'precision_bits':ctx.prec,
 'table_sha256':hashlib.sha256(tablepath.read_bytes()).hexdigest(),'module_sha256':hashlib.sha256((ROOT/'fast_elementary.py').read_bytes()).hexdigest(),'producer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'runtime_seconds':time.time()-begun}
(ROOT/'Fast_Elementary_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
