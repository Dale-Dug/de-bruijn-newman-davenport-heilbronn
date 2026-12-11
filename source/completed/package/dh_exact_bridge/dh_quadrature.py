#!/usr/bin/env python3
"""Uniform quadrature majorants for the time21/100 DH exact-target bridge."""
import json
from pathlib import Path
from flint import arb,ctx

def main():
    ctx.prec=256
    c=arb.pi()/5;t=arb(21)/100;Y=arb(6)/5;U=arb(7)/2
    phi=arb.pi()/8-arb(1)/10000;d=arb(3)/40000;h=arb(1)/131072
    beta=arb(628)/10000000;beta0=arb(251)/1000000
    assert c*(4*(phi+d)).cos()>beta
    assert c*(4*(phi-d)).cos()>beta
    assert c*(4*phi).cos()>beta0
    # On0<=u<=7/2, t*u²<=(147/200)u. Combined exponent is987u/200.
    # Gamma(987/800)<=1 and zeta(587/400)<=587/187 by integral test.
    exponent=arb(987)/800
    head=arb(1174)/187*beta**(-exponent)
    def tail(b):
        q=b*(4*U).exp()
        density=16*(t*U*U+(3+Y)*U-q).exp()
        slope=2*t*U+3+Y-4*q
        slope_derivative=2*t-16*q
        assert q>arb(1)/2 and slope<-200 and slope_derivative<0
        return density,density/200
    density,tailpart=tail(beta)
    l1=2*(head+tailpart)
    assert l1<arb('1e7')
    alias=arb('1e7')*(d*160000).exp()/((2*arb.pi()*d/h).exp()-1)
    density0,_=tail(beta0)
    node=density0*h/(1-(-200*h).exp())
    assert alias+node<arb('2.5e-15')
    left=arb(24000)*arb.pi()/128;right=arb(6500000)*arb.pi()/128
    assert left<600 and left>589 and right<160000
    out={'status':'PASS_DH_FFT_QUADRATURE','scope':'Uniform actual-function identification at21/100; no sampled-kernel argument.',
      'time':'21/100','phi':'pi/8-1/10000','step':'1/131072','endpoint':'7/2',
      'domain':'|Re z|<=160000, |Im z|<=6/5','analytic_half_width':'3/40000',
      'boundary_damping_lower':'628/10000000','central_damping_lower':'251/1000000',
      'head_gamma_parameter':'987/800','head_zeta_parameter':'587/400',
      'boundary_halfline_head':head.str(60),'boundary_halfline_tail':tailpart.str(60),
      'full_line_L1_bound':l1.str(60),'assigned_full_line_L1':'1e7',
      'alias_error':alias.str(60),'omitted_node_error':node.str(60),
      'assigned_total_error':'2.5e-15','left_x':left.str(60),'right_x':right.str(60),
      'overlaps_certified_low_census':True}
    Path(__file__).with_name('DH_FFT_Quadrature_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
