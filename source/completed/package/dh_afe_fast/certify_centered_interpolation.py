#!/usr/bin/env python3
"""The bandwidth-six interpolation constant only; not a bridge certificate."""
from pathlib import Path
import json,hashlib,math
from flint import arb,ctx

ctx.prec=192
r=2*(6*arb.pi()/16)**64*arb(math.factorial(32)**2)/(4*math.factorial(64))
assert r<arb('1e-14')
dep=Path(__file__).resolve().parent.parent/'dh_bridge_scaling/Interpolation63_Receipt.json'
out={'status':'PASS_CENTERED_INTERPOLATION_CONSTANTS_ONLY',
     'not_proved':'No new actual-function contour or integrated arithmetic is certified.',
     'frequency_support':'[-6,6]','coarse_T_spacing':'pi/16','degree':63,
     'remainder_per_input_L1':r.str(60),'simple_remainder_per_input_L1':'<1e-14',
     'sample_error_multiplier':'Lebesgue bound <3; use exact quarter weights when available',
     'formula':'2 L1 (6*pi/16)^64 (32!^2/4)/64!',
     'exact_interpolation_receipt_sha256':hashlib.sha256(dep.read_bytes()).hexdigest(),
     'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
Path(__file__).with_name('Centered_Bandwidth6_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
