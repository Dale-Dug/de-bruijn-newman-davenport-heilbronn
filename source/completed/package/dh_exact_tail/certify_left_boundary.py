"""Directed-ball certificate of the actual N=10000 vertical boundary.

All arithmetic and special functions are Arb.  The finite nominal sum is
sampled on a rational y mesh; an analytic derivative bound and complete
infinite input tails pay the spaces between nodes.  No sampled-only claim.
"""
import hashlib,json,time
from pathlib import Path
from flint import arb,acb,ctx

ctx.prec=160
start=time.time();base=Path(__file__).parent
pi=arb.pi();t=arb(21)/100;a=t/4;lam=arb(1)/10
B=arb(1)/5;Y=arb(11)/10;cF=arb(1001)/1000
N=arb(10000);L=N.log();T=2*pi*N*N/5
omega=T+t*pi/8;K=160000;nodes=19
assert K<N*N
kap=((10-2*arb(5).sqrt()).sqrt()-2)/(arb(5).sqrt()-1)
pattern=[arb(0),arb(1),kap,-kap,arb(-1)]
sp=(1+B)/2+t*L/2
rhoB=(-B*L).exp()
AS=[acb(0) for j in range(nodes)]
QS=[acb(0) for j in range(nodes)]
dA=arb(0);dQ=arb(0);massQ=arb(0)
for n in range(1,K+1):
    if n%5==0:continue
    v=arb(n).log()
    cut=(-(L-v)/(2*lam.sqrt())).erfc()/2
    bb=pattern[n%5]*(-sp*v+a*v*v).exp()*cut
    phase=acb(0,-omega*v).exp()
    aa=bb*phase
    qq=bb*rhoB*(B*v).exp()*phase.conjugate()
    absb=abs(bb);absq=absb*rhoB*(B*v).exp()
    dA+=v*absb/2
    dQ+=(L-v/2)*absq
    massQ+=absq
    stepA=(-v/40).exp()
    stepQ=(v/40-L/20).exp()
    for j in range(nodes):
        AS[j]+=aa;QS[j]+=qq
        aa*=stepA;qq*=stepQ

logc=(5/pi).log()
def logM(s):
    z=(s+1)/2
    alpha=(logc+z.digamma())/2
    return z*logc+z.lgamma()+a*alpha*alpha

epsR=(3+t*(L+1)/2)/T
derivative=dA+cF*dQ+cF*epsR*massQ
assert derivative<12

def tail(exponent):
    # For n>K>N, erfc(v-L) <= exp(-(v-L)^2/(4lambda)).
    # A decreasing exponential Gaussian is paid by endpoint plus integral.
    V=arb(K).log();AA=1/(4*lam)-a
    beta=1-exponent+L/(2*lam);cc=-L*L/(4*lam)
    slope=2*AA*V-beta
    assert slope>0
    return (-AA*V*V+beta*V+cc).exp()/2*(arb(1)/K+1/slope)

tailA=tail(sp)
tailQB=rhoB*tail((1-B)/2+t*L/2)
tailQY=(-Y*L).exp()*tail((1-Y)/2+t*L/2)
# Each Q coefficient is log-linear in y, so its supremum is bounded by
# the sum of its two endpoint magnitudes, including n>N^2.
tailG=tailA+cF*(tailQB+tailQY)
assert tailG<arb('2e-9')
afe=arb(202)/100000

data=[]
minreal=None
for j in range(nodes):
    y=B+arb(j)/20
    s=acb((1+y)/2,T)
    rhat=(logM(1-s)-logM(s)+y*L).exp()
    assert abs(rhat)<cF
    value=AS[j]+rhat*QS[j]
    assert value.real>arb(88)/100
    if minreal is None or value.real.lower()<minreal.lower():minreal=value.real
    data.append({'j':j,'y':str(y),'nominal_head':str(value),
                 'A_head':str(AS[j]),'normalized_reflection':str(rhat)})

lower=minreal-derivative/40-tailG-afe
assert lower>arb(57)/100
assert AS[0].real-tailA>0
out={
    'status':'PASS_ACTUAL_LEFT_EDGE_RIGHT_HALF_PLANE',
    'theorem':'Re(C_(21/100)(s)/M_(21/100)(s)) > .57 at T=40000000*pi, 1/5<=y<=11/10, s=(1+y)/2+iT',
    'parameters':{'t':'21/100','N':10000,'T':'40000000*pi',
                  'wide_x':'80000000*pi','y_min':'1/5','y_max':'11/10',
                  'lambda':'1/10','K':K,'nodes':nodes,'mesh':'1/20',
                  'nearest_node_distance':'1/40','precision_bits':ctx.prec},
    'minimum_node_real_part':str(minreal),'finite_head_y_derivative_bound':str(derivative),
    'gamma_ratio_log_derivative_bound':str(epsR),
    'full_tail_allowance':str(tailG),'actual_AFE_allowance':'0.00202',
    'uniform_real_part_lower_bound':str(lower),
    'bottom_left_A_real_lower_bound':str(AS[0].real-tailA),
    'left_index':'zero: actual G remains in the open right half-plane; bottom principal logarithm matches there',
    'tail_plus':str(tailA),'tail_normalized_reflected_B':str(tailQB),
    'tail_normalized_reflected_Y':str(tailQY),
    'dependencies':{name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in
                    ['DH_Exact_Target_AFE.md','DH_Exact_Target_AFE_Receipt.json',
                     'DH_Mobius_Boundary_Receipt.json','DH_Upper_Boundary_Receipt.json',
                     'DH_Exact_Target_Tail_Receipt.json']},
    'nodes':data,'runtime_seconds':time.time()-start,
    'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
}
path=base/'DH_Left_Boundary_Receipt.json';path.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='nodes'},indent=2))
