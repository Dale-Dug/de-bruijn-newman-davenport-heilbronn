"""Directed complex-ball witness against phase-independent DH dominance.

The witness is a Bohr character of the nominal smoothed arithmetic model.
It is not the actual height phase and it does not assert an actual DH zero.
"""
import argparse,json,hashlib,time
from pathlib import Path
from flint import arb,acb,ctx

base=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--make-witness',action='store_true');args=p.parse_args()
source=base/'Torus_N3000_All_Primes.json';witness=base/'DH_Torus_N3000_Rational_Phases.json'
if args.make_witness:
 raw=json.loads(source.read_text())['minimizations'][0]
 data={'scope':'Exact rational phase data for a nominal-model method obstruction only','denominator':1000000,
       'prime_numerator_pairs':[[p,round(x*1000000)] for p,x in zip(raw['phase_primes'],raw['phase_displacements'])],
       'base_character':'epsilon_p=-sign(a_p) for p != 5, epsilon_5=1; multiply by exp(i*numerator/denominator) on listed primes; extend completely multiplicatively.'}
 witness.write_text(json.dumps(data,indent=2)+'\n')
data=json.loads(witness.read_text());ctx.prec=192;begun=time.time()
NN=3000;K=16*NN;N=arb(NN);t=arb(21)/100;B=arb(1)/5;lam=arb(1)/10;L=N.log()
kap=((10-2*arb(5).sqrt()).sqrt()-2)/(arb(5).sqrt()-1)
patterns=[arb(0),arb(1),kap,-kap,arb(-1)]
least=list(range(K+1))
for q in range(2,int(K**.5)+1):
 if least[q]==q:
  for j in range(q*q,K+1,q):
   if least[j]==j:least[j]=q
phase={int(q):int(v) for q,v in data['prime_numerator_pairs']}
assert len(phase)==len(data['prime_numerator_pairs'])
assert all(q!=5 and q>=2 and least[q]==q for q in phase)
eps=[acb(1) for _ in range(K+1)];signs=[1]*(K+1)
for n in range(2,K+1):
 q=least[n];sgn=-1 if q%5 in (1,2) else 1
 if n==q:
  eps[n]=sgn*acb(0,arb(phase.get(q,0))/data['denominator']).exp()
 else:eps[n]=eps[n//q]*eps[q]
 signs[n]=signs[n//q]*sgn
sp=(1+B)/2+t*L/2;sm=sp-B;rho=(-B*L).exp()
A=acb(0);C=acb(0);A0=arb(0);C0=arb(0)
for n in range(1,K+1):
 if n%5==0:continue
 v=arb(n).log();cut=(-(L-v)/(2*lam.sqrt())).erfc()/2
 bp=patterns[n%5]*(-sp*v+t*v*v/4).exp()*cut
 bm=bp*(B*(v-L)).exp()
 A+=bp*eps[n];C+=bm*eps[n]
 A0+=bp*signs[n];C0+=bm*signs[n]
def tail(sig):
 v=arb(K).log();aa=1/(4*lam)-t/4;bb=1-sig+L/(2*lam);cc=-L*L/(4*lam)
 slope=2*aa*v-bb
 assert slope>0
 return (-aa*v*v+bb*v+cc).exp()/2*(arb(1)/K+1/slope)
tp=tail(sp);tm=rho*tail(sm)
gap=abs(C)-abs(A)-tp-tm;positive0=abs(A0)-abs(C0)-tp-tm
assert gap>arb('0.017')
assert positive0>arb('0.239')
out={'status':'PASS_PHASE_INDEPENDENT_OBSTRUCTION_AT_N_3000',
 'scope':'Nominal-model obstruction only. No actual DH zero is asserted. Uniform separate Wiener domination and uniform positive energy over all multiplicative phases fail at these parameters.',
 'N':NN,'K':K,'t':'21/100','B':'1/5','lambda':'1/10','precision_bits':ctx.prec,
 'plus_sum_truncated':str(A),'rho_times_conjugate_reflected_sum_truncated':str(C),
 'abs_plus':str(abs(A)),'rho_abs_reflected':str(abs(C)),
 'plus_tail':str(tp),'reflected_tail':str(tm),'strict_reflected_minus_plus_lower_bound':str(gap),
 'base_sign_plus':str(A0),'base_sign_rho_reflected':str(C0),'base_sign_plus_minus_reflected_lower_bound':str(positive0),
 'rational_phase_file':witness.name,'rational_phase_sha256':hashlib.sha256(witness.read_bytes()).hexdigest(),
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'runtime_seconds':time.time()-begun}
(base/'DH_Full_Torus_Obstruction_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
