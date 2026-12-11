#!/usr/bin/env python3
"""Place the marked DH upper zero above1/5 at t=.21, and split after fold."""
import json,math
from pathlib import Path
from flint import arb,acb,ctx
import dh_collision as d

def main():
    ctx.prec=650;_,tab=d.build_table();t=arb('0.21')
    xs='480.7013029470282215468249707163414588188372459177903383'
    ys='0.20451640658501081972528438277956546104293961225231267'
    z=acb(xs,ys);r=arb('1e-6')
    h=[v+acb(arb(0,'1e-125'),arb(0,'1e-125')) for v in d.evaluate(tab,z,t,8,pad=False)]
    # The census evaluator proves the1e-125 derivative error on this band.
    # |H|<1e-63 on the radius4 disk follows from |exp(3z/8)H|<1e12.
    MH=arb('1e12')*(-arb(3)*(arb(xs)-4)/8).exp()
    assert MH<arb('1e-63')
    tail=arb('1e-63')*(r/4)**9/(1-r/4)
    lead=abs(h[1])*r
    remainder=abs(h[0])+sum((abs(h[k])*r**k/math.factorial(k) for k in range(2,9)),arb(0))+tail
    assert remainder<lead
    assert arb(ys)-r>arb(1)/5
    fold=json.loads(Path(__file__).with_name('DH_Collision_Receipt.json').read_text())
    xc=arb(fold['exact_centre_x'])
    assert abs(z-acb(xc))+r<arb(7)/20
    # At the rational time just above the fold, two sign changes force two
    # distinct real roots in the inner disk, which contains exactly two.
    tp=arb('0.230608');eps=arb(1)/500
    vals=[d.evaluate(tab,x,tp,0,pad=True)[0] for x in [xc-eps,xc,xc+eps]]
    assert vals[0]>0 and vals[1]<0 and vals[2]>0
    out={'status':'PASS_DH_MARKED_ENDPOINTS','time':'0.21',
      'upper_zero_disk_centre':[xs,ys],'disk_radius':'1e-6','zeros_in_disk':1,
      'rouche_remainder_ratio':(remainder/lead).str(50),
      'upper_zero_Im_lower':(arb(ys)-r).str(50),
      'contained_in_uniform_inner_disk':True,
      'above_fold_time':'0.230608','real_test_displacements':['-1/500','0','1/500'],
      'real_sign_test_values':[v.str(50) for v in vals],
      'conclusion':'The marked upper zero lies above1/5 at t=.21; both marked zeros in positive-x inner disk are real at t=.230608.'}
    Path(__file__).with_name('DH_Marked_Endpoint_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
