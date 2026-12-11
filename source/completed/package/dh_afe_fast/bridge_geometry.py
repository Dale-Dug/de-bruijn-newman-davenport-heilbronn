"""Directed tube-to-polygon certificate on a binary64 polygon at exact grid points."""
from fractions import Fraction
import math
import numpy as np

Q = Fraction
UP = np.inf
DOWN = -np.inf


def up(x):
    return np.nextafter(x, UP)


def down(x):
    return np.nextafter(x, DOWN)


def ceil_float(q):
    result = float(q)
    if Q(result) < q:
        result = math.nextafter(result, math.inf)
    return result


def norm_lower(x, y):
    # Nonnegative clamps only remove negative slack introduced at zero.
    squares = down(np.maximum(0., down(x*x)) + np.maximum(0., down(y*y)))
    return np.maximum(0., down(np.sqrt(np.maximum(0., squares))))


def chord_gap(a, b, tube):
    dx = up(abs(b.real-a.real))
    dy = up(abs(b.imag-a.imag))
    chord = up(np.sqrt(up(up(dx*dx) + up(dy*dy))))
    gap1 = down(np.minimum(norm_lower(a.real, a.imag), norm_lower(b.real, b.imag))
                - up(chord*.5))
    # Coordinate projections give independent lower bounds on distance.
    gap2 = np.maximum.reduce([np.minimum(a.real,b.real), -np.maximum(a.real,b.real),
                              np.minimum(a.imag,b.imag), -np.maximum(a.imag,b.imag)])
    return down(np.maximum(gap1,gap2) - tube)


def distance_squared(a,b):
    x,y = Q(float(a.real)),Q(float(a.imag))
    dx,dy = Q(float(b.real))-x,Q(float(b.imag))-y
    d = dx*dx+dy*dy
    if not d:
        return x*x+y*y
    t = min(Q(1),max(Q(0),-(x*dx+y*dy)/d))
    return (x+t*dx)**2 + (y+t*dy)**2


def exact_gap_lower(a,b,tube):
    d2 = distance_squared(a,b)
    radius = Q(tube)
    if d2 <= radius**2:
        return 0.
    # Convert (d²-r²)/(d+r) using d <= |a.x|+|a.y|.
    lb = (d2-radius**2)/(abs(Q(float(a.real)))+abs(Q(float(a.imag)))+radius)
    f = float(lb)
    return math.nextafter(f,-math.inf) if Q(f)>lb else f


def crossings(a,b,offset=0):
    """Return signed crossing witnesses, using the y>0 half-open convention."""
    positive0, positive1 = a.imag>0, b.imag>0
    cand = np.flatnonzero((positive0 != positive1) & ((a.real<=0)|(b.real<=0)))
    if not len(cand):
        return []
    p,q = a[cand],b[cand]
    xy,yx = p.real*q.imag,p.imag*q.real
    lo,hi = down(down(xy)-up(yx)),up(up(xy)-down(yx))
    signs = np.where(lo>0,1,np.where(hi<0,-1,0))
    for j in np.flatnonzero(signs==0):
        det = Q(float(p[j].real))*Q(float(q[j].imag)) - Q(float(p[j].imag))*Q(float(q[j].real))
        if det == 0:
            raise ArithmeticError("crossing segment contains origin")
        signs[j] = 1 if det>0 else -1
    ups = positive1[cand]
    hits = np.flatnonzero(np.where(ups,signs<0,signs>0))
    return [[int(cand[i])+offset,-1 if ups[i] else 1] for i in hits]


def certify(block,values,d2,error,divisor=4,refine_on_inconclusive=False):
    values = np.asarray(values)
    n = divisor*(block['right_index']-block['left_index'])
    if (not isinstance(divisor,int) or divisor<=0 or values.dtype!=np.complex128 or
        values.shape!=(n+1,) or n<=0 or not np.isfinite(values).all() or
        not all(math.isfinite(u) and u>=0 for u in [d2,error])):
        raise ValueError("invalid model grid or enclosure")
    # 355/113 > pi. The signed operation budget below uses exact dyadics.
    tube = ceil_float(Q(float(error))+Q(float(d2))*(Q(355,113*16*divisor)**2)/8)
    worst,failed,hits = math.inf,[],[]
    for start in range(0,n,32768):
        stop = min(n,start+32768)
        a,b = values[start:stop],values[start+1:stop+1]
        with np.errstate(over='raise',invalid='raise',under='ignore'):
            gaps = chord_gap(a,b,tube)
            if refine_on_inconclusive and np.any(gaps<=0):
                return None
            for i in np.flatnonzero(gaps<=0):
                gaps[i] = exact_gap_lower(a[i],b[i],tube)
                if gaps[i]<=0:
                    failed.append(start+int(i))
            if np.all(gaps>0):
                hits.extend(crossings(a,b,start))
        if not np.isfinite(gaps).all():
            raise ValueError("nonfinite geometry margin")
        worst = min(worst,float(np.min(gaps)))
    endpoints = [[float(z.real),float(z.imag)] for z in (values[0],values[-1])]
    return dict(status='FAIL_GEOMETRY' if failed else 'PASS_GEOMETRY',block=block,
                divisor=divisor,cells=n,endpoint_radius=float(error),endpoints=endpoints,
                d2_upper=float(d2),tube_upper=tube,min_margin_lower=worst,
                failed_cell_offsets=failed,crossing_events=None if failed else hits,
                increment=None if failed else sum(h[1] for h in hits))


def join(left,right):
    """Enclose true endpoint and both polygon vertices in an origin-free disk."""
    a,b = (complex(*left['endpoints'][1]),complex(*right['endpoints'][0]))
    r,s = (Q(left['endpoint_radius']),Q(right['endpoint_radius']))
    ax,ay,bx,by = map(Q,[a.real,a.imag,b.real,b.imag])
    length2 = (ax-bx)**2+(ay-by)**2
    if length2>(r+s)**2:
        raise ValueError("endpoint enclosures disjoint")
    if not (ax**2+ay**2>max(r*r,length2) or bx**2+by**2>max(s*s,length2)):
        raise ValueError("origin-free joining triangle unproved")
    hits = crossings(np.array([a]),np.array([b]))
    return sum(h[1] for h in hits)
