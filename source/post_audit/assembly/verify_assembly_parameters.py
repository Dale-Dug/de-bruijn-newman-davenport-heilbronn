"""Independent exact parameter/interface checks for the final DH assembly.

This checks the deterministic implications linking the analytic modules.
It does not replace the separate audit of the large actual-function bridge.
Frozen files are read only. Outputs are confined to this audit directory.
"""
import hashlib,json
from fractions import Fraction as F
from pathlib import Path
from flint import arb,ctx
ctx.prec=192
root=Path(__file__).resolve().parents[2]
frozen=root/'codex_completed_20261203/extracted'
out=Path(__file__).parent

def read(rel):return json.loads((frozen/rel).read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
t0=F(21,100);B=F(1,5);Y=F(11,10);S=t0+B*B/2
starlo=F('0.230607361896454609860659507485')
starhi=F('0.230607361896454609860659507486')
last=F('0.230608');r=F(7,20);R=F(1,2)
sigma=F('1.1203624981833250618014589222646378428151')
outer0=2*sigma-1;outer_square=outer0*outer0-2*t0
assert S==F(23,100) and S<starlo<starhi<last
assert 2*r*r<R*R and R*R-2*r*r==F(1,200)
assert 0<outer_square<Y*Y

coreleft=F(24000,128);coreright=F(6500000,128)
pilotleft=F(6480000,128);pilotright=F(6520000,128)
bridge_j0=407500;bridge_j1=640000000
bridgeleft=F(bridge_j0,8);bridgeright=F(bridge_j1,8)
tailleft=F(80000000)
assert arb(coreleft.numerator)/coreleft.denominator*arb.pi()<600
assert coreleft<pilotleft<coreright<pilotright
assert bridgeleft==pilotright and bridgeright==tailleft
N2left=F(5*bridge_j0,32)
assert N2left>250**2

moving=read('package/dh_analytic/DH_Moving_Disks_Receipt.json')
endpoint=read('package/dh_analytic/DH_Marked_Endpoint_Receipt.json')
collision=read('package/dh_analytic/DH_Collision_Receipt.json')
assert moving['t_interval']==['0.21','0.230608']
assert [F(x['radius']) for x in moving['disks']]==[r,R]
assert all(x['zeros_inside_counted_with_multiplicity']==2 for x in moving['disks'])
assert moving['exact_centre_x']==collision['exact_centre_x']
assert moving['taylor_centre_t']==collision['exact_centre_t']
assert F(endpoint['time'])==t0 and endpoint['zeros_in_disk']==1
assert endpoint['contained_in_uniform_inner_disk']
assert F(endpoint['upper_zero_disk_centre'][1])-F(endpoint['disk_radius'])>B
assert F(collision['exact_centre_x'])-R>0
assert arb(collision['Hxx_on_whole_box'])>0
assert arb(collision['root_t'])>arb(starlo.numerator)/starlo.denominator
assert arb(collision['root_t'])<arb(starhi.numerator)/starhi.denominator

# Independent nonzero-time-slice test: the first theta term dominates
# every other coefficient for beta >= 3/5 < pi/5.
theta_ratio=arb(17)/6*(-arb(9)/5).exp()
assert arb.pi()/5>arb(3)/5 and theta_ratio<1

inputs=[
 'publication/Raymond_DH_Exact_Constant_20261203.tex',
 'publication/FINAL_STATUS.json','package/Report.tex',
 'package/dh_analytic/DH_Local_Proof.md',
 'package/dh_analytic/DH_Collision_Receipt.json',
 'package/dh_analytic/DH_Moving_Disks_Receipt.json',
 'package/dh_analytic/DH_Marked_Endpoint_Receipt.json',
 'package/q15_audit/DH_Initial_Strip_Proof.md',
 'package/q15_audit/DH_Initial_Strip_Receipt.json',
 'package/dh_exact_tail/DH_Exact_Target_Improved_Tail.md',
 'package/dh_exact_tail/DH_Exact_Target_Improved_Tail_Receipt.json',
 'package/dh_afe_bridge_pilot/DH_Right_Half_Plane_Interface_Receipt.json',
 'full_run/coverage.json','full_independent.json'
]
replay=json.loads((out/'local_replay/Replay_Comparison.json').read_text())
assert replay['status']=='PASS_FRESH_LOCAL_ASSEMBLY_PREREQUISITE_REPLAY'
assert all(not row['nonruntime_differences'] for row in replay['checks'])

result={
 'status':'PASS_EXACT_ASSEMBLY_PARAMETERS',
 'mathematical_verdict':'The global equality follows if the large continuous actual-function bridge and its winding pass the separate independent producer/geometry audit.',
 'scope_exclusion':'This producer does not audit or establish the numerical correctness of the full bridge.',
 't0':str(t0),'B':str(B),'S':str(S),
 'tstar_strict_lower':str(starlo),'tstar_strict_upper':str(starhi),
 'outer_height_squared_at_t0_exact':str(outer_square),
 'outer_height_at_t0_enclosure':str((arb(outer_square.numerator)/outer_square.denominator).sqrt()),
 'Y':str(Y),'moving_disk_squared_slack':str(R*R-2*r*r),
 'wide_pi_coefficients':{
   'core_left':str(coreleft),'core_right':str(coreright),
   'pilot_left':str(pilotleft),'pilot_right':str(pilotright),
   'bridge_left':str(bridgeleft),'bridge_right':str(bridgeright),
   'tail_left':str(tailleft)},
 'minimum_N_squared_on_bridge_exact':str(N2left),
 'uniform_theta_tail_over_first_term_bound':str(theta_ratio),
 'nonzero_time_slices':'Phi(u)>0 for u>=0, hence H_t(0)>0 for every real t',
 'fresh_local_replay':'Collision, uniform disks, and endpoint match every frozen nonruntime field',
 'source_pins':{name:sha(frozen/name) for name in inputs},
 'sealed_q15_appendix_sha256':sha(out/'sealed_q15_analytic_appendix.tex'),
 'local_replay_comparison_sha256':sha(out/'local_replay/Replay_Comparison.json'),
 'checker_sha256':sha(Path(__file__))
}
(out/'Assembly_Parameter_Receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='source_pins'},indent=2))
