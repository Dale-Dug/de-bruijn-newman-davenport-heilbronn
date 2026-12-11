#!/usr/bin/env python3
"""Uniform Rouché disks for the actual DH flow around the certified fold."""
import json,math,time
from pathlib import Path
from flint import arb,ctx
import dh_collision as d

def main():
    start=time.time();ctx.prec=650
    receipt=json.loads(Path(__file__).with_name('DH_Collision_Receipt.json').read_text())
    xc=arb(receipt['exact_centre_x']);tc=arb(receipt['exact_centre_t'])
    _,tab=d.build_table()
    h=[v+arb(0,'1e-115') for v in d.evaluate(tab,xc,tc,64,pad=False)]
    # k<=64 quadrature majorant on strip Im u=1/8.
    strip_norm=32*(arb(482)/8).exp()*(2*(arb(17)/8)**64*arb(10).exp()+(-arb(2)).exp())
    disc=strip_norm/((128*arb.pi()).exp()-1)
    theta=16*arb(2)**64*arb(10)**8*(-arb(3)*33*33/5).exp()
    node_at_U=16*arb(2)**64*(arb(10)-arb(3)/5*arb(8).exp()).exp()
    node_tail=node_at_U/512/(1-(-arb(1000)/512).exp())
    assert disc+theta+node_tail<arb('1e-115')
    # Bidisk |z-xc|<=4, |t-tc|<=1, contour Im u=3/8.
    Mbound=5600*(-arb(476)*3/8+arb(1)/5).exp()*(2*(arb(41)/2).exp()+arb(1)/5)
    assert Mbound<arb('1e-63')
    Cauchy_M=arb('1e-63');R=arb(4);S=arb(1)
    D=arb('0.020608');K=32;L=16
    tlo=arb('0.21');thi=arb('0.230608')
    assert abs(tlo-tc)<D and abs(thi-tc)<D
    a=h[2]/2
    assert a>0
    rows=[]
    for radius in ['0.35','0.5']:
        r=arb(radius)
        bound=arb(0)
        for k in range(K+1):
            for m in range(L+1):
                if (k,m)==(2,0):continue
                bound+=abs(h[k+2*m])*r**k*D**m/(math.factorial(k)*math.factorial(m))
        tail=Cauchy_M*((r/R)**(K+1)+(D/S)**(L+1))/((1-r/R)*(1-D/S))
        bound+=tail
        leading=a*r*r
        assert bound<leading
        rows.append({'radius':radius,'leading_modulus_lower':leading.str(65),
          'remainder_upper':bound.str(65),'ratio':(bound/leading).str(35),
          'Cauchy_remainder':tail.str(35),'zeros_inside_counted_with_multiplicity':2})
    out={'status':'PASS_DH_UNIFORM_MOVING_DISKS',
      'scope':'Exactly two zeros in each fixed disk for every time in [0.21,0.230608]. No other-height exclusion.',
      'exact_centre_x':receipt['exact_centre_x'],'t_interval':['0.21','0.230608'],
      'taylor_centre_t':receipt['exact_centre_t'],'max_time_displacement':'0.020608',
      'taylor_orders':[K,L],'max_derivative':64,'precision_bits':ctx.prec,
      'derivative_quadrature_error':'1e-115','actual_error_bound':(disc+theta+node_tail).str(40),
      'cauchy_bidisk_radii':['4','1'],'bidisk_H_bound':Mbound.str(40),'assigned_bidisk_H_bound':'1e-63',
      'disks':rows,'elapsed_seconds':time.time()-start}
    Path(__file__).with_name('DH_Moving_Disks_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
