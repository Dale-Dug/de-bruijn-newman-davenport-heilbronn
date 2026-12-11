"""Reuse the sealed pilot inputs to certify its right edge in Re(C_t/M)>0."""
from pathlib import Path
import json,hashlib
import numpy as np
from flint import arb,ctx
ctx.prec=160;ROOT=Path(__file__).resolve().parent
receipt=json.loads((ROOT/'DH_AFE_Pilot_Receipt.json').read_text())
cache=ROOT/'Contour_Values.npz'
assert hashlib.sha256(cache.read_bytes()).hexdigest()==receipt['dependencies_sha256']['Contour_Values.npz']
assert receipt['status']=='PASS_ACTUAL_DH_AFE_RECTANGLE'
assert receipt['wide_rectangle']['x'][1]=='6520000*pi/128'
assert receipt['curves']['right']['derivative_allowance']==24
assert receipt['curves']['right']['segments']==144
assert arb(receipt['curves']['right']['actual_function_point_allowance'])<arb(17)/500
v=np.load(cache)['right'];assert len(v)==145
minimum=float(np.min(v.real));n,d=minimum.as_integer_ratio();m=arb(n)/d
# The continuous model derivative is <=24; nearest sampled y is <=1/320 away.
gap=m-arb(24)/320-arb(17)/500
assert gap>arb(109)/100
out={'status':'PASS_ACTUAL_RIGHT_HALF_PLANE_INTERFACE',
 'theorem':'Re[C_(21/100)((1+y)/2+i*T)/M_(21/100)((1+y)/2+i*T)]>1.09 for 1/5<=y<=11/10, T=6520000*pi/256.',
 'scope':'Derived from the independently reviewed sealed pilot coefficient and actual-function enclosures, not a new sampled assertion.',
 'minimum_dyadic_sample_real_part':minimum,'uniform_model_y_derivative':24,'nearest_node_distance':'1/320','assigned_point_error':'17/500','strict_lower_bound':str(gap),
 'dependencies_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [cache,ROOT/'DH_AFE_Pilot_Receipt.json',ROOT/'DH_AFE_Pilot_Proof.md',ROOT/'certify_pilot.py']},
 'producer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(ROOT/'DH_Right_Half_Plane_Interface_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
