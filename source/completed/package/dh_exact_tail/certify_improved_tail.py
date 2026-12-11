"""Pinned assembly receipt for the proved actual DH tail at N>=10000.

The analytic contour proof is DH_Exact_Target_Improved_Tail.md.  This
producer checks all required numerical module receipts against their
producer source hashes and records the exact combination and scope.
"""
import hashlib,json
from pathlib import Path
from flint import arb,ctx
ctx.prec=160
base=Path(__file__).parent
modules=[
 ('certify_exact_target_afe.py','DH_Exact_Target_AFE_Receipt.json','PASS_ACTUAL_AFE_APPROXIMATION_ONLY'),
 ('certify_exact_target_tail.py','DH_Exact_Target_Tail_Receipt.json','PASS_ACTUAL_UNIFORM_EXACT_TARGET_TAIL'),
 ('certify_mobius_boundary.py','DH_Mobius_Boundary_Receipt.json','PASS_ACTUAL_LOWER_BOUNDARY_10000_TO_100000'),
 ('certify_upper_boundary.py','DH_Upper_Boundary_Receipt.json','PASS_ACTUAL_UPPER_BOUNDARY_ALL_N_GE_10000'),
 ('certify_left_boundary.py','DH_Left_Boundary_Receipt.json','PASS_ACTUAL_LEFT_EDGE_RIGHT_HALF_PLANE'),
 ('certify_low_height_afe.py','DH_Low_Height_AFE_Receipt.json','PASS_ACTUAL_AFE_APPROXIMATION_N_GE_250'),
 ('certify_upper_boundary_low.py','DH_Upper_Boundary_Low_Receipt.json','PASS_ACTUAL_UPPER_BOUNDARY_ALL_N_GE_250'),
]
def sha(name):return hashlib.sha256((base/name).read_bytes()).hexdigest()
data={};pins={}
for source,receipt,status in modules:
    d=json.loads((base/receipt).read_text())
    assert d['status']==status
    assert d['script_sha256']==sha(source)
    data[receipt]=d
    pins[source]=sha(source);pins[receipt]=sha(receipt)

bottom=data['DH_Mobius_Boundary_Receipt.json']
assert arb(bottom['max_uniform_comparison'])<arb(99)/100
assert arb(bottom['Pnorm0'])<arb(1901)/1000
assert bottom['parameters']['N0']==10000 and bottom['parameters']['N1']==100000
assert bottom['certified_cells']==231
assert bottom['data_sha256']==sha(bottom['data_file'])
pins[bottom['data_file']]=sha(bottom['data_file'])
top=data['DH_Upper_Boundary_Receipt.json']
assert arb(top['combined_majorant'])<arb(1)/2
assert top['parameters']['N0']==10000
left=data['DH_Left_Boundary_Receipt.json']
assert arb(left['uniform_real_part_lower_bound'])>arb(57)/100
assert left['parameters']['N']==10000
assert left['parameters']['T']=='40000000*pi'
assert left['parameters']['y_min']=='1/5' and left['parameters']['y_max']=='11/10'
lowtop=data['DH_Upper_Boundary_Low_Receipt.json']
assert arb(lowtop['combined_majorant'])<arb(94)/100
assert lowtop['parameters']['N0']==250

proofs=['DH_Exact_Target_AFE.md','DH_Exact_Target_Uniform_Tail.md',
        'DH_Mobius_Boundary_Proof.md','DH_Upper_Boundary_Proof.md',
        'DH_Low_Height_AFE_and_Top.md','DH_Exact_Target_Improved_Tail.md']
for name in proofs:pins[name]=sha(name)

out={
 'status':'PASS_ACTUAL_ALL_HEIGHT_TAIL_N_GE_10000',
 'theorem':'C_(21/100)((1+y)/2+iT) != 0 for T>=40000000*pi and 1/5<=y<=11/10',
 'wide_theorem':'H_(21/100)(x+i*y) != 0 for |x|>=80000000*pi and 1/5<=|y|<=11/10, by DH symmetries',
 'wide_cutoff_exact':'80000000*pi','wide_cutoff_enclosure':str(80000000*arb.pi()),
 'bottom_uniform_comparison':bottom['max_uniform_comparison'],
 'bottom_mollifier_norm':bottom['Pnorm0'],
 'left_actual_real_part_lower_bound':left['uniform_real_part_lower_bound'],
 'top_actual_disk_radius':top['combined_majorant'],
 'lower_height_top_actual_disk_radius':lowtop['combined_majorant'],
 'lower_height_top_wide_cutoff_exact':'50000*pi',
 'boundary_index':0,
 'boundary_index_proof':'Bottom logarithm has imaginary part in (-3*pi/2,3*pi/2); all three other edges are in the right half-plane, so principal logarithms match at both bottom corners and boundary winding is zero.',
 'remaining_exact_QED_obligation':'The finite unmarked-zero strip/census below |x|=80000000*pi at t=21/100, with marked-pair exclusions and continuous endpoint branch control, is not proved by this tail certificate.',
 'full_finite_bridge_launched':False,
 'source_and_receipt_pins':pins,
 'assembly_source_sha256':sha(Path(__file__).name)
}
(base/'DH_Exact_Target_Improved_Tail_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='source_and_receipt_pins'},indent=2))
