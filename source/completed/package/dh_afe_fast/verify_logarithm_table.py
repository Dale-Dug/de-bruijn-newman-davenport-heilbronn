#!/usr/bin/env python3
"""Re-enclose every cached log(n) point and pin its exact bytes."""
from pathlib import Path
import hashlib,json,math
import numpy as np
from flint import arb,ctx

ctx.prec=128
path=Path(__file__).with_name('Logarithm_Points.npy')
values=np.load(path)
assert values.dtype==np.dtype('float64') and values.ndim==1
maximum=0.
for j,p in enumerate(values):
    exact=arb(j+1).log();err=abs(exact-arb(float(p)))
    assert err<arb(1)/(1<<48)
    maximum=max(maximum,np.nextafter(float(err.upper()),np.inf))
out={'status':'PASS_DIRECTED_LOGARITHM_POINT_TABLE','nodes':len(values),
     'indexing':'entry j is log(j+1)','precision_bits':128,
     'absolute_error_allowance':'2^-48','maximum_absolute_error_upper':maximum,
     'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
     'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
     'loader_requirement':'A validated consumer must verify this data hash before use; the prototype loader does not do so.'}
Path(__file__).with_name('Logarithm_Table_Audit_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
