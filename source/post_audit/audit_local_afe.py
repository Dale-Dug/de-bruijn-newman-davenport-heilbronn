"""Independent scalar audit of the delivered per-block AFE allowances.

The proof of the all-height inequalities is in Local_AFE_Review.md.
This check uses Arb at 200 bits, and never imports the submitted producer.
"""
import hashlib
import json
import sys
from pathlib import Path
from flint import arb, ctx

ctx.prec = 200
ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
t, lam, B, Y = arb(21)/100, arb(1)/10, arb(1)/5, arb(11)/10
pi = arb.pi()
base_T = 2*pi*250**2/5
base_L = arb(250).log()
A = t*(1-lam*t)/4
eps = arb(1)/4
c = 1/(2*(pi*lam).sqrt())

def i0(beta):
    return pi.sqrt()/(2*A.sqrt())*(beta*beta/(4*A)).exp()*(-beta/(2*A.sqrt())).erfc()

def j(beta):
    return t/(2*arb(1).exp()*eps)*(1+i0(beta+eps))+c*(1+i0(beta))

def alpha(delta):
    bp = 1-(1+B)/2+t*delta
    bm = bp+lam*t*B
    return delta*(delta**2/(4*lam)).exp()*(j(bp)+arb(1001)/1000*(lam*Y**2+Y*delta).exp()*j(bm))

base_alpha = alpha(3/base_T)
assert base_alpha < arb(1)/500
assert -arb(9)/5+2/(base_L+2) < 0
assert arb(4)/5-2-t*base_L/2 < 0
records = sorted((ROOT/'full_run').glob('block-*.json'))
assert len(records) == 1828
rows = []
for path in records:
    item = json.loads(path.read_text())['receipt']
    block = item['block']
    centre, size = block['center_index'], block['FFT_size']
    a = centre-size//2
    n2 = arb(5)*a/32
    L = n2.log()/2
    T = arb(a)*pi/16
    assert n2 >= 250**2 and T >= base_T
    rho = arb(1001)/1000*(-L/5).exp()
    p = 25/T*(L/5).exp()*(arb(13)/1000*(L+2)**2+6)
    def r(d):
        return 25/T*(d*d+arb(501)/100)*(d*L-t*L*L/4+lam*d*d/(1-t*lam)).exp()
    near = p*(1+rho)+r(arb(3)/5)+rho*r(arb(4)/5)
    scaled_alpha = arb(1)/500*base_T/T
    direct_alpha = alpha(3/T)
    assert direct_alpha < scaled_alpha
    local = near+scaled_alpha+arb('1e-1000')
    uniform = arb(202)/100000 if n2 >= 1000**2 else arb(33)/1000
    expected = local.min(uniform)
    delivered = arb(item['budget']['afe'])
    assert delivered >= expected, (path.name, str(delivered-expected))
    rows.append({'block':block['id'], 'allowance':item['budget']['afe'],
                 'rounding_slack':str(delivered-expected)})

digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
out = {
    'status':'PASS_INDEPENDENT_ALL_BLOCK_AFE_SCALAR_AUDIT',
    'precision_bits':ctx.prec,
    'blocks':len(rows),
    'method':'Independent Arb reconstruction from exact integer block endpoints; no producer import',
    'base_alpha_replacement_bound':str(base_alpha),
    'base_alpha_simple_upper':'1/500',
    'all_block_allowances_outward':True,
    'all_direct_alpha_bounds_below_scaled_allowance':True,
    'minimum_allowance':min(x['allowance'] for x in rows),
    'maximum_allowance':max(x['allowance'] for x in rows),
    'source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in [
        ROOT/'package/dh_afe_fast/local_afe.py',
        ROOT/'package/dh_afe_fast/model_bounds.py',
        ROOT/'package/dh_exact_tail/DH_Exact_Target_AFE.md',
        ROOT/'package/dh_afe_bridge_pilot/certify_afe_error.py']},
    'audit_script_sha256':digest(Path(__file__)),
    'scope_limit':'This scalar check supports the analytic review. It is not a proof of nonvanishing by itself.'
}
OUT.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
