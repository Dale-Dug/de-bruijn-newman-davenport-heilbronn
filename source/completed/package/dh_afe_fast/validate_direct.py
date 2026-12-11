"""Check production against independent Arb sums on exact quarter-grid nodes.

Run with --reference FILE to build independent directed enclosures and then
with --check FILE --output RESULT to compare the live production path.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

import flint
from flint import acb, arb, ctx
import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / 'dh_afe_bridge_pilot'
PLAN = HERE / 'PROPOSED_Full_Bridge_Plan.json'
PLAN_PIN = '1ff50bbc332ddd4c402aaf9ce5fa17b3bdb8d08a39d59c9f1ffded2ed497c41c'
PILOT_PIN = '8f5b51405792188b40151247ee82a44f0c75577d22c480825a039b9ba40d7bcf'
PILOT_RECEIPT_PIN = 'd3447157dd8d4bc6755885ff956af3954f76cf5caea0bf254fada99b6345d5b0'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cases():
    require(digest(PLAN) == PLAN_PIN, 'plan hash')
    blocks = json.loads(PLAN.read_text())['blocks']
    middle = next(b for b in blocks if b['left_index'] <= 57600000 < b['right_index'])
    overlap = dict(id=-1, center_index=407500, FFT_size=4096,
                   left_index=405484, right_index=409515)
    for name, block in [('overlap', overlap), ('low', blocks[0]), ('mid', middle), ('high', blocks[-1])]:
        l, r = block['left_index'], block['right_index']
        if name == 'overlap':
            nodes = [4*405500+1, 4*406250+2, 4*407499+3, 4*407500]
        else:
            nodes = [4*l, 4*(l+(r-l)//4)+1, 4*(l+(r-l)//2)+2,
                     4*(l+3*(r-l)//4)+3, 4*r]
        yield name, block, nodes


def direct(block, nodes):
    """Direct finite sums with frozen and exact local log N. No fast helpers."""
    ctx.prec = 160
    mc, m = block['center_index'], block['FFT_size']
    k = math.isqrt(40*(mc + m//2)) + 1
    t = arb(21)/100
    log_c = (arb(5*mc)/32).log()/2
    denominator = 2*(arb(1)/10).sqrt()
    sqrt5 = arb(5).sqrt()
    kappa = ((10-2*sqrt5).sqrt()-2)/(sqrt5-1)
    periodic = [0, 1, kappa, -kappa, -1]
    pi = arb.pi()
    logbase = (5/pi).log()

    def log_m(s):
        z = (s+1)/2
        alpha = (logbase+z.digamma())/2
        return z*logbase+z.lgamma()+t*alpha*alpha/4

    lvals, frequencies, ratios = [], [], []
    for j4 in nodes:
        height = j4*pi/64
        s = acb(arb(3)/5, height)
        lvals.append((arb(5*j4)/128).log()/2)
        frequencies.append(height + t*pi/8)
        ratios.append((log_m(1-s)-log_m(s)).exp())
    frozen = [acb(0) for _ in nodes]
    unfrozen = [acb(0) for _ in nodes]
    pilot = [acb(0) for _ in nodes]
    for n in range(1, k+1):
        a = periodic[n % 5]
        if n % 5 == 0:
            continue
        v = arb(n).log()
        # exp(-2v/5) and exp(-3v/5) share the remaining real factor.
        minus = a*(-2*v/5+t*v*v/4).exp()
        relative = (-v/5).exp()
        def amplitude(ell):
            return (-t*v*ell/2).exp()*((v-ell)/denominator).erfc()/2
        frozen_amp = amplitude(log_c)
        for i, (omega, ell, ratio) in enumerate(zip(frequencies,lvals,ratios)):
            sn, cs = (omega*v).sin_cos()
            term = minus*(relative*acb(cs,-sn)+ratio*acb(cs,sn))
            local = term*amplitude(ell)
            frozen[i] += term*frozen_amp
            unfrozen[i] += local
            if 6480000 <= 4*nodes[i] <= 6520000 and n <= 4042:
                pilot[i] += local
    if any(6480000 <= 4*j4 <= 6520000 for j4 in nodes):
        require(k >= 4042, 'reference does not cover pilot truncation')
    def box(z):
        require(z.is_finite() and z.real.rad()<arb(2)**-80 and z.imag.rad()<arb(2)**-80,
                'direct reference did not resolve')
        return [str(z.real),str(z.imag)]
    return {'block': block, 'K': k, 'nodes': [
        dict(j4=j4, frozen=box(f), local=box(u),
             pilot=box(p) if 6480000 <= 4*j4 <= 6520000 else None)
        for j4,f,u,p in zip(nodes,frozen,unfrozen,pilot)]}


def reference(path):
    result = {}
    for name,block,nodes in cases():
        result[name] = direct(block,nodes)
        print('direct',name,flush=True)
    data = dict(precision=160, flint=flint.__version__, source=digest(Path(__file__)),
                plan=PLAN_PIN, cases=result)
    path.write_text(json.dumps(data,indent=2)+'\n')


def check(path, out):
    import production
    reference_data = json.loads(path.read_text())
    require(reference_data['source']==digest(Path(__file__)), 'reference source changed')
    require(reference_data['plan']==PLAN_PIN, 'reference plan changed')
    require(digest(PILOT/'Contour_Values.npz')==PILOT_PIN, 'pilot data hash')
    require(digest(PILOT/'DH_AFE_Pilot_Receipt.json')==PILOT_RECEIPT_PIN, 'pilot receipt hash')
    with np.load(PILOT/'Contour_Values.npz') as data:
        pilot = data['1/5']
    records = []
    for name,block,nodes in cases():
        ref = reference_data['cases'][name]
        require(ref['block']==block and [row['j4'] for row in ref['nodes']]==nodes,
                'reference grid changed')
        obj = production.prepare(block)
        require(obj.bounds.k == ref['K'], 'different model truncation')
        values = obj.values(4)
        ctx.prec=160
        e = arb(obj.node_error)
        fr = arb(obj.bounds.freeze)
        for row in ref['nodes']:
            j4=row['j4']
            value=complex(values[j4-4*block['left_index']])
            z=acb(value.real,value.imag)
            def exact(key):
                return acb(*[arb(coord) for coord in row[key]])
            df=abs(z-exact('frozen'))
            du=abs(z-exact('local'))
            require(df<e and du<e+fr, f'{name} {j4} frozen/local checks {df} {du} {e} {fr}')
            entry=dict(case=name, j4=j4, frozen_difference=str(df), node_allowance=str(e),
                       local_difference=str(du), freeze_allowance=str(fr))
            if row['pilot'] is not None:
                pv = complex(pilot[4*j4-6480000])
                p=acb(pv.real,pv.imag)
                # The sealed pilot analytic and arithmetic errors against its
                # own finite local sum total < 2e-5 (see pilot receipt).
                dp=abs(p-exact('pilot'))
                cut=abs(exact('pilot')-exact('local'))
                gap=abs(z-p)
                pilot_limit=arb(2)/100000
                require(dp<pilot_limit and gap<e+fr+cut+pilot_limit, 'pilot overlap mismatch')
                entry.update(pilot_model_difference=str(dp), truncation_difference=str(cut),
                             pilot_center_difference=str(gap))
            records.append(entry)
        print('checked',name,flush=True)
    out.write_text(json.dumps(dict(status='PASS_INDEPENDENT_REPRESENTATIVE_NODE_CHECKS',
                    reference_sha256=digest(path), source_sha256=digest(Path(__file__)),
                    production_sha256=digest(Path(production.__file__)),
                    dependencies_sha256={str(p.relative_to(HERE.parent)):digest(p) for p in (
                        HERE/'model_bounds.py', HERE/'local_afe.py', PLAN,
                        HERE/'Logarithm_Points.npy', HERE/'Logarithm_Table_Audit_Receipt.json',
                        HERE/'Centered_Bandwidth6_Receipt.json', HERE.parent/'MANIFEST.json',
                        HERE.parent/'dh_bridge_scaling/Interpolation63_Receipt.json',
                        HERE.parent/'dh_fast_math/fast_elementary.py',
                        HERE.parent/'dh_fast_math/Fast_Elementary_Coefficients.json',
                        PILOT/'fft_core.py',PILOT/'Contour_Values.npz',PILOT/'DH_AFE_Pilot_Receipt.json')},
                    runtime={'python_flint':flint.__version__,'numpy':np.__version__}, records=records),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--reference',type=Path)
    g.add_argument('--check',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.reference:
        reference(args.reference)
    else:
        if args.output is None:
            p.error('--check needs --output')
        check(args.check,args.output)
