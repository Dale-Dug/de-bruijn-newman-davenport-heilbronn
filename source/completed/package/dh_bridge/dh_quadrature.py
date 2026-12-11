#!/usr/bin/env python3
"""Analytic quadrature majorants for the time2/5 DH finite bridge."""
import json
from pathlib import Path
from flint import arb,ctx

def main():
    ctx.prec=256
    c=arb.pi()/5;t=arb(2)/5;Y=arb(1);U=arb(7)/2
    phi=arb.pi()/8-arb(1)/10000;d=arb(3)/40000;h=arb(1)/131072
    beta=arb(628)/10000000;beta0=arb(251)/1000000
    assert c*(4*(phi+d)).cos()>beta
    assert c*(4*(phi-d)).cos()>beta
    assert c*(4*phi).cos()>beta0
    # On0<=u<=7/2, t*u²<=(7/5)u, so exponent(3+Y+7/5)u=27u/5.
    # Mellin substitution gives integral <=2 Gamma(27/20) beta^(-27/20) zeta(17/10).
    # Log-convexity Gamma(27/20)<=1; integral test zeta(17/10)<=17/7.
    head=arb(34)/7*beta**(-arb(27)/20)
    def tail(b):
        q=b*(4*U).exp()
        density=16*(t*U*U+(3+Y)*U-q).exp()
        slope=2*t*U+3+Y-4*q
        slope_derivative=2*t-16*q
        assert q>arb(1)/2 and slope<-200 and slope_derivative<0
        return density, density/200
    boundary_density,boundary_tail=tail(beta)
    l1=2*(head+boundary_tail)
    assert l1<arb('1e7')
    alias=arb('1e7')*(d*160000).exp()/((2*arb.pi()*d/h).exp()-1)
    central_density,_=tail(beta0)
    node=central_density*h/(1-(-200*h).exp())
    total=alias+node
    assert total<arb('2.5e-15')
    right=arb(6500000)*arb.pi()/128
    cutoff=50000*arb.pi()
    assert right>cutoff and right<160000
    out={'status':'PASS_DH_FFT_QUADRATURE','scope':'Uniform actual-function identification; no numerical kernel sampling assumption.',
      'time':'2/5','phi':'pi/8-1/10000','step':'1/131072','endpoint':'7/2',
      'domain':'|Re z|<=160000, |Im z|<=1','analytic_half_width':'3/40000',
      'boundary_damping_lower':'628/10000000','central_damping_lower':'251/1000000',
      'boundary_halfline_head':head.str(60),'boundary_halfline_tail':boundary_tail.str(60),
      'full_line_L1_bound':l1.str(60),'assigned_full_line_L1':'1e7',
      'alias_error':alias.str(60),'omitted_node_error':node.str(60),
      'assigned_total_error':'2.5e-15','right_x':right.str(60),'tail_cutoff_x':cutoff.str(60)}
    Path(__file__).with_name('DH_FFT_Quadrature_Receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
