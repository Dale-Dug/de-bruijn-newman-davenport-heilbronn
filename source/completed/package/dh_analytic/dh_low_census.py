#!/usr/bin/env python3
"""Certified continuous DH zero census on a low rectangle at t=21/100.

The complete actual function is enclosed, including theta, quadrature and
Cauchy errors. Each accepted segment remains in a proved disk avoiding zero.
This is not a winding count inferred from sampled signs or arguments.
"""
import json,math,time
from fractions import Fraction as F
from pathlib import Path
from flint import arb,acb,ctx
import dh_collision as d

ORDER=32
CAUCHY_RADIUS=arb(4)
CAUCHY_BOUND=arb('1e12')
DERIV_ERROR=arb('1e-125')

def av(x):return arb(x.numerator)/x.denominator
def point(p):return acb(av(p[0]),av(p[1]))
def pstr(p):return [str(q) for q in p]

def main():
    start=time.time();ctx.prec=650
    kap,tab=d.build_table();time_value=arb(21)/100
    thermal=[(u,w*(time_value*u*u).exp()) for u,w in tab]
    # Enclosures for all order<=32 derivatives over the entire contour.
    strip_norm=32*arb(75).exp()*(2*(arb(17)/8)**32*(arb(226)/25).exp()+1)
    disc=strip_norm/((128*arb.pi()).exp()-1)
    theta=16*arb(2)**32*arb(10)**8*(-arb(3)*33*33/5).exp()
    node=16*arb(2)**32*(arb(10)-arb(3)/5*arb(8).exp()).exp()/512/(1-(-arb(1000)/512).exp())
    assert disc+theta+node<DERIV_ERROR
    # g=e^(3z/8)H, contour shifted by3/8; |Im z|<=1.1+4.
    cauchy_actual=5600*(2*(arb(426)/25).exp()+arb(1)/5)
    assert cauchy_actual<CAUCHY_BOUND
    fac=[math.factorial(k) for k in range(ORDER+1)]
    dpow=[(arb(3)/8)**k for k in range(ORDER+1)]
    lookup=[[arb(math.comb(k,j))*dpow[k-j]/fac[k] for j in range(k+1)] for k in range(ORDER+1)]
    padding=acb(arb(0,DERIV_ERROR),arb(0,DERIV_ERROR))
    def coefficients(p):
        z=point(p)
        vals=[acb(0) for _ in range(ORDER+1)]
        for u,w in thermal:
            si,co=(z*u).sin_cos();cyc=(co,-si,-co,si)
            uk=arb(1)
            for k in range(ORDER+1):
                vals[k]+=w*uk*cyc[k%4];uk*=u
        vals=[v+padding for v in vals]
        scale=(arb(3)*z/8).exp()
        return [scale*sum((lookup[k][j]*vals[j] for j in range(k+1)),acb(0)) for k in range(ORDER+1)]
    rows=[];splits=0;angle=arb(0);smallest_clearance=None;maxratio=arb(0)
    def prove(p,q,depth=0):
        nonlocal splits,angle,smallest_clearance,maxratio
        c=((p[0]+q[0])/2,(p[1]+q[1])/2)
        v=point(((q[0]-p[0])/2,(q[1]-p[1])/2));r=abs(v)
        cs=coefficients(c)
        tail=CAUCHY_BOUND*(r/CAUCHY_RADIUS)**(ORDER+1)/(1-r/CAUCHY_RADIUS)
        variation=sum((abs(cs[k])*r**k for k in range(1,ORDER+1)),arb(0))+tail
        if not variation<abs(cs[0])*arb(4)/5:
            assert depth<24,('cannot certify contour',pstr(p),pstr(q))
            splits+=1
            prove(p,c,depth+1);prove(c,q,depth+1);return
        def poly(w):
            x=cs[-1]
            for ck in reversed(cs[:-1]):x=x*w+ck
            return x+acb(arb(0,tail),arb(0,tail))
        rleft=poly(-v)/cs[0];rright=poly(v)/cs[0]
        assert rleft.real>0 and rright.real>0
        delta=rright.arg()-rleft.arg();angle+=delta
        clearance=abs(cs[0])-variation
        smallest_clearance=clearance if smallest_clearance is None else smallest_clearance.min(clearance)
        ratio=variation/abs(cs[0])
        maxratio=maxratio.max(ratio)
        rows.append({'start':pstr(p),'end':pstr(q),'argument_increment':delta.str(30),
          'nonvanishing_margin':clearance.str(15),'variation_ratio':ratio.str(15),
          'cauchy_error':tail.str(10),'depth':depth})
        if len(rows)%200==0:print('accepted',len(rows),'split',splits,'elapsed',round(time.time()-start,2),flush=True)
    lo=F(1,5);hi=F(11,10)
    for j in range(600):prove((F(j),lo),(F(j+1),lo))
    prove((F(600),lo),(F(600),hi))
    for j in range(600,0,-1):prove((F(j),hi),(F(j-1),hi))
    prove((F(0),hi),(F(0),lo))
    winding=angle/(2*arb.pi())
    assert winding>arb(99)/100 and winding<arb(101)/100
    # Make displayed global extrema reproducible from the directed segment
    # receipt alone, including its deliberately shorter printed intervals.
    smallest_clearance=arb(rows[0]['nonvanishing_margin'])
    maxratio=arb(rows[0]['variation_ratio'])
    for row in rows[1:]:
        smallest_clearance=smallest_clearance.min(arb(row['nonvanishing_margin']))
        maxratio=maxratio.max(arb(row['variation_ratio']))
    out={'status':'PASS_DH_LOW_RECTANGLE_CENSUS','scope':'Exactly one zero, counted with multiplicity, in the actual-function rectangle at t=21/100; not an infinite-height census.',
      'normalisation':'wide s=(1+iz)/2; H_t=-H_zz',
      'rectangle_exact':{'x':['0','600'],'y':['1/5','11/10']},
      'time_exact':'21/100','entire_nonvanishing_normaliser':'exp(3z/8)',
      'winding_interval':winding.str(60),'zero_count':1,'accepted_segments':len(rows),'split_count':splits,
      'min_nonvanishing_margin':smallest_clearance.str(50),'max_variation_ratio':maxratio.str(50),
      'extrema_note':'Conservative extrema re-enclosed from the directed serialized segment bounds.',
      'parameters':{'precision_bits':ctx.prec,'Taylor_degree':ORDER,'Cauchy_radius':'4','Cauchy_bound':'1e12',
        'actual_cauchy_bound':cauchy_actual.str(40),'derivative_error':'1e-125','actual_derivative_error':(disc+theta+node).str(40),
        'trapezoid_denominator':512,'theta_terms':32,'theta_endpoint':2},
      'elapsed_seconds':time.time()-start,'segments':rows}
    Path(__file__).with_name('DH_Low_Census_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='segments'},indent=2))

if __name__=='__main__':main()
