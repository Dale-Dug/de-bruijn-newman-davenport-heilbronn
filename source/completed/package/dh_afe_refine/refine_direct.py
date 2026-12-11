"""Optional post-run direct Arb fallback on a quarter cell of the T=pi*j/16 mesh.

This separate path leaves the archived FFT producer and receipts intact.
See DIRECT_REFINEMENT.md for the pointwise-freezing homotopy proof.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from flint import arb, acb, ctx

ROOT = Path(__file__).resolve().parents[1]
FAST = ROOT/'dh_afe_fast'
sys.path.insert(0,str(FAST))
from local_afe import block_afe_bound
from bridge_geometry import exact_gap_lower, join, crossings
from independent_winding_audit import independent_increment, joined


def upper(x):
    if not x.is_finite():
        raise ArithmeticError('nonfinite Arb enclosure')
    return math.nextafter(float(x.upper()),math.inf)


def ball(q):
    return arb(q.numerator)/q.denominator


def coordinates(z):
    return [z.real,z.imag]


class DirectCell:
    def __init__(self,q):
        if type(q) != int or not 4*407500 <= q < 4*640000000:
            raise ValueError('invalid global quarter index')
        self.q = q
        ctx.prec = max(ctx.prec,160)
        self.t = t = arb(21)/100
        self.pi = pi = arb.pi()
        self.logbase = (5/pi).log()
        self.width = pi/64
        self.tmin = q*pi/64
        lmin = (arb(5*q)/128).log()/2
        lmax = (arb(5*(q+1))/128).log()/2
        self.k = k = math.isqrt(10*(q+1))+1
        if not (arb(k)>16*lmax.exp() and arb(k)<(2*lmin).exp()):
            raise ArithmeticError('truncation guard')
        rho = arb(1001)/1000*(-lmin/5).exp()
        self.afe = block_afe_bound(lmin,self.tmin)
        def tail(sigma):
            v = arb(k).log()
            w = v-lmax
            denominator = (5-t/2)*w-(1-sigma)
            if not (5*w-t*v/2>0 and denominator>0):
                raise ArithmeticError('tail monotonicity')
            return (-sigma*v-t*lmax*v/2+t*v*v/4-5*w*w/2).exp()*(1+k/denominator)/2
        self.tail = tail(arb(3)/5) + rho*tail(arb(2)/5)
        self.scale = 2*(arb(1)/10).sqrt()
        rootpi = pi.sqrt()
        dr = (6+t*(lmax+1))/self.tmin
        drr = 4/self.tmin+4*t*(lmax+2)/self.tmin**2
        root5 = arb(5).sqrt()
        kap = ((10-2*root5).sqrt()-2)/(root5-1)
        chars = [0,1,kap,-kap,-1]
        self.terms = []
        self.dl,self.d2 = arb(0),arb(0)
        for n in range(1,k+1):
            if n%5 == 0:
                continue
            v = arb(n).log()
            qv = t*v/2
            pminus = chars[n%5]*(-2*v/5+t*v*v/4).exp()
            relative = (-v/5).exp()
            self.terms.append((v,qv,pminus,relative))
            envelope_minus = abs(pminus)*(-qv*lmin).exp()
            envelope_plus = envelope_minus*relative
            fmax = ((v-lmax)/self.scale).erfc()/2
            distance = arb(0).max(lmin-v).max(v-lmax)
            fd = (-(distance/self.scale)**2).exp()/(self.scale*rootpi)
            self.dl += (envelope_plus+rho*envelope_minus)*(qv*fmax+fd)
            self.d2 += fmax*(envelope_plus*v*v+rho*envelope_minus*((2*lmax-v+dr)**2+drr))
        self.cache = {}

    def node(self,u):
        # u parametrizes 0..1 across this quarter cell.
        if u in self.cache:
            return self.cache[u]
        j4 = self.q+ball(u)
        T = j4*self.pi/64
        ell = (5*j4/128).log()/2
        omega = T+self.t*self.pi/8
        s = acb(arb(3)/5,T)
        def log_m(s):
            z = (s+1)/2
            alpha = (self.logbase+z.digamma())/2
            return z*self.logbase+z.lgamma()+self.t*alpha**2/4
        ratio = (log_m(1-s)-log_m(s)).exp()
        total = acb(0)
        for v,qv,pminus,relative in self.terms:
            sn,cs = (omega*v).sin_cos()
            amp = pminus*(-qv*ell).exp()*((v-ell)/self.scale).erfc()/2
            total += amp*(relative*acb(cs,-sn)+ratio*acb(cs,sn))
        point = complex(float(total.real),float(total.imag))
        e = abs(total-acb(arb(point.real),arb(point.imag)))
        if not e < arb(2)**-40:
            raise ArithmeticError('unresolved direct point')
        self.cache[u] = (point,e)
        return point,e

    def leaf(self,a,b):
        z,ez = self.node(a)
        w,ew = self.node(b)
        step = self.width*ball(b-a)
        amp = self.dl*step/(4*self.tmin)
        curv = self.d2*step**2/8
        tube = upper(self.afe+self.tail+amp+curv+ez.max(ew))
        gap = exact_gap_lower(z,w,tube)
        return {'offsets':[str(a),str(b)],'tube_upper':tube,'margin_lower':gap,
                'amplitude_variation_upper':upper(amp),'curvature_upper':upper(curv)}

    def partition(self,max_depth):
        stack = [(Fraction(0),Fraction(1),0)]
        accepted,unresolved = [],[]
        while stack:
            a,b,depth = stack.pop()
            rec = self.leaf(a,b)
            if rec['margin_lower']>0:
                accepted.append(rec)
                continue
            # A chord containing an endpoint inside the unavoidable actual
            # allowance cannot be certified by arbitrary further subdivision.
            # Record the current whole cell as unresolved in this case.
            irreducible = False
            for pt in (a,b):
                z,e = self.node(pt)
                if abs(acb(arb(z.real),arb(z.imag)))+e <= self.afe+self.tail:
                    irreducible = True
            if depth == max_depth or irreducible:
                rec['reason'] = 'endpoint within AFE/tail allowance' if irreducible else 'dyadic depth limit'
                unresolved.append(rec)
                continue
            mid = (a+b)/2
            stack.extend([(mid,b,depth+1),(a,mid,depth+1)])
        return accepted,unresolved


def refine_quarter(block,quarter_offset,evaluator,values,max_depth=12):
    if (type(quarter_offset) != int or not 0<=quarter_offset<4*(block['right_index']-block['left_index'])
            or type(max_depth) != int or not 0<=max_depth<=24):
        raise ValueError('invalid refinement request')
    if (values.dtype != np.complex128 or values.shape != (4*(block['right_index']-block['left_index'])+1,)
            or evaluator.error<0 or not math.isfinite(evaluator.error)):
        raise ValueError('invalid production quarter grid')
    q = 4*block['left_index']+quarter_offset
    cell = DirectCell(q)
    leaves,failures = cell.partition(max_depth)
    files = [Path(__file__),FAST/'local_afe.py',FAST/'bridge_geometry.py',
             FAST/'independent_winding_audit.py',FAST/'production.py',
             ROOT/'dh_exact_tail/DH_Exact_Target_AFE.md',
             ROOT/'dh_exact_tail/DH_Low_Height_AFE_and_Top.md',
             ROOT/'dh_afe_bridge_pilot/DH_AFE_Pilot_Proof.md',
             Path(__file__).with_name('DIRECT_REFINEMENT.md')]
    result = dict(status='FAIL_REFINEMENT',block=block,quarter_offset=quarter_offset,
                  left_j4=q,right_j4=q+1,true_grid='T=(left_j4+u)*pi/64',
                  precision_bits=ctx.prec,K=cell.k,afe_upper=upper(cell.afe),tail_upper=upper(cell.tail),
                  derivative_L_upper=upper(cell.dl),D2_upper=upper(cell.d2),leaves=leaves,
                  unresolved=failures,
                  hashes={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in files})
    if failures:
        return result
    offsets = [Fraction(leaves[0]['offsets'][0])]+[Fraction(leaf['offsets'][1]) for leaf in leaves]
    if (offsets[0]!=0 or offsets[-1]!=1 or any(leaf['offsets']!=[str(a),str(b)] or a>=b
            for leaf,a,b in zip(leaves,offsets,offsets[1:]))):
        raise ArithmeticError('incomplete direct partition')
    direct = [cell.node(u) for u in offsets]
    zs = [complex(values[quarter_offset])]+[z for z,e in direct]+[complex(values[quarter_offset+1])]
    radii = [evaluator.error]+[upper(cell.afe+cell.tail+e) for z,e in direct]+[evaluator.error]
    array = np.array(zs,dtype=np.complex128)
    hits = crossings(array[:-1],array[1:])
    for i in [0,len(zs)-2]:
        z,w,r,s = zs[i],zs[i+1],radii[i],radii[i+1]
        rec = lambda v,e: {'endpoints':[coordinates(v)]*2,'endpoint_radius':e}
        if join(rec(z,r),rec(w,s))!=joined(z,w,r,s):
            raise ArithmeticError('joining triangle increments differ')
    increment = independent_increment(array)
    if increment != sum(s for i,s in hits):
        raise ArithmeticError('crossing increments differ')
    result.update(status='PASS_DIRECT_REFINEMENT',crossing_events=hits,increment=increment,
                  offsets=['0']+list(map(str,offsets))+['1'],
                  vertices=[coordinates(z) for z in zs],endpoint_radii=radii)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block',type=int,required=True)
    parser.add_argument('--quarter-offset',type=int,required=True)
    parser.add_argument('--max-depth',type=int,default=12)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    from production import prepare
    if args.output.exists():
        raise FileExistsError(args.output)
    blocks=json.loads((FAST/'PROPOSED_Full_Bridge_Plan.json').read_text())['blocks']
    block=blocks[args.block]
    if block['id']!=args.block:
        raise ValueError('block id')
    evaluator=prepare(block)
    out=refine_quarter(block,args.quarter_offset,evaluator,evaluator.values(4),args.max_depth)
    with args.output.open('x') as dest:
        json.dump(out,dest,indent=2,allow_nan=False)
        dest.write('\n')
    print(out['status'],flush=True)
    sys.exit(0 if out['status']=='PASS_DIRECT_REFINEMENT' else 1)
