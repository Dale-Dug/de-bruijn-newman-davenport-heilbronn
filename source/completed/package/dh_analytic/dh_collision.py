#!/usr/bin/env python3
"""Independent DH theta quadrature and local fold certificate.

Wide convention s=(1+i*x)/2, d_t H=-d_x^2 H.
Phi(u)=8 exp(3u) sum n*a_n exp(-pi*n*n*exp(4u)/5).
Analytic error proof is recorded separately; no external DH code is used.
"""
import json, time
from pathlib import Path
from flint import arb, ctx

ctx.prec=650
STEP=512
END=2
NMAX=32
ERR=arb('1e-140')

def build_table():
    sq5=arb(5).sqrt()
    kap=((10-2*sq5).sqrt()-2)/(sq5-1)
    coeff=[arb(0),arb(1),kap,-kap,arb(-1)]
    c=arb.pi()/5
    out=[]
    for j in range(STEP*END+1):
        u=arb(j)/STEP
        q=(-c*(4*u).exp()).exp()
        # Direct q^(n*n) is independent of theta recurrence implementations.
        theta=sum((n*coeff[n%5]*q**(n*n) for n in range(1,NMAX+1)),arb(0))
        weight=arb(1)/(STEP*(2 if j==0 else 1))
        out.append((u,8*(3*u).exp()*theta*weight))
    return kap,out

def evaluate(tab,x,t,maxder=5,pad=False):
    vals=[arb(0) for _ in range(maxder+1)]
    for u,w in tab:
        base=w*(t*u*u).exp()
        si,co=(x*u).sin_cos()
        cyc=(co,-si,-co,si)
        uk=arb(1)
        for k in range(maxder+1):
            vals[k]+=base*uk*cyc[k%4]
            uk*=u
    if pad:
        return [v+arb(0,ERR) for v in vals]
    return vals

def matinv(j):
    a,b=j[0];c,d=j[1]
    det=a*d-b*c
    return [[d/det,-b/det],[-c/det,a/det]]

def show(v):
    return v.str(75)

def main():
    t0=time.time()
    kap,tab=build_table()
    x=arb('480.83');t=arb('0.2306072')
    for j in range(9):
        h=evaluate(tab,x,t,3)
        inv=matinv([[h[1],-h[2]],[h[2],-h[3]]])
        dx=-(inv[0][0]*h[0]+inv[0][1]*h[1])
        dt=-(inv[1][0]*h[0]+inv[1][1]*h[1])
        x=(x+dx).mid();t=(t+dt).mid()
        print('iteration',j,show(x),show(t),flush=True)
    # Exact rational decimal centres, deliberately fewer digits than available.
    xs=x.mid().str(55,radius=False)
    ts=t.mid().str(55,radius=False)
    x=arb(xs);t=arb(ts)
    hc=evaluate(tab,x,t,5,pad=True)
    r=arb('1e-30')
    # Uniform shifted-contour bound |H^(k)|<1e-65 for k<=6,
    # x in [480,482], t in [0,1]. Hence derivatives vary at most
    # 2*r*1e-65 across the centred x,t box.
    uniform_derivative=arb('1e-65')
    variation=2*r*uniform_derivative
    hb=[v+arb(0,variation) for v in hc]
    jc=[[hc[1],-hc[2]],[hc[2],-hc[3]]]
    jb=[[hb[1],-hb[2]],[hb[2],-hb[3]]]
    inv=matinv(jc)
    # A preconditioner with exact rational entries: midpoint decimal strings.
    Y=[[arb(v.mid().str(60,radius=False)) for v in row] for row in inv]
    A=[[arb(int(i==j))-sum(Y[i][k]*jb[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    K=[-sum(Y[i][k]*hc[k] for k in range(2))+sum(A[i][k]*arb(0,r) for k in range(2)) for i in range(2)]
    rows=[sum(abs(v) for v in row) for row in A]
    assert all(v<arb('1e-10') for v in rows)
    assert all(abs(v)<arb('1e-40') for v in K)
    assert hb[2]>arb('4.5e-81')
    assert t+K[1]>arb('0.230607361896454609860659507485')
    assert t+K[1]<arb('0.230607361896454609860659507486')
    # Coarse analytic constants, with outward-rounded ball arithmetic.
    disc=2*arb(10)**30/((128*arb.pi()).exp()-1)
    assert disc<arb('1e-140')/2
    theta=16*64*arb(10)**8*(-arb(3)*33*33/5).exp()
    assert theta<arb('1e-270')
    # Infinite trapezoidal node tail after U=2.  Its logarithmic derivative
    # is below -1000, and .6 is a rational lower bound for pi/5.
    node_at_U=16*64*(arb(10)-arb(3)/5*arb(8).exp()).exp()
    node_tail=node_at_U/STEP/(1-(-arb(1000)/STEP).exp())
    assert node_tail < arb('1e-750')
    assert disc+theta+node_tail < ERR
    # k<=6 shifted-contour majorant at d=3/8 used for Jacobian variation.
    assert (arb.pi()/5*(arb(3)/2).cos())>arb(1)/25
    assert (1-(-arb(1)/25).exp())**-2 < 700
    # 0<=u<=2: (u+3/8)^k<=200; exp(u^2+3u)<=exp(10).
    # u>=2: exp(u^2+3u-(1/25)e^(4u))<=exp(-5u).
    # polynomial integral is bounded by 64*6!/5^7<1.
    contour_integral=5600*(2*200*arb(10).exp()+1)
    derivative_bound=contour_integral*(-arb(480)*3/8).exp()
    assert derivative_bound < uniform_derivative
    receipt={
      'status':'PASS_LOCAL_DH_FOLD',
      'scope':'Unique local nondegenerate real double zero; gives Lambda_DH>=t_star, not equality.',
      'normalisation':'s=(1+i*x)/2; partial_t H=-partial_x^2 H',
      'kappa':show(kap),'exact_centre_x':xs,'exact_centre_t':ts,
      'box_radius':'1e-30','root_x':show(x+K[0]),'root_t':show(t+K[1]),
      'Hxx':show(hc[2]),'Hxxx':show(hc[3]),'Hxx_on_whole_box':show(hb[2]),
      'Krawczyk_displacement':[show(v) for v in K],
      'Jacobian_contraction_row_bounds':[show(v) for v in rows],
      'preconditioner':[[show(v) for v in row] for row in Y],
      'analytic_errors':{'trapezoidal':show(disc),'theta':show(theta),'node_tail':show(node_tail),'assigned':'1e-140','derivative_majorant':show(derivative_bound),'used_derivative_majorant':'1e-65'},
      'parameters':{'precision_bits':ctx.prec,'step_denominator':STEP,'endpoint':END,'theta_N':NMAX},
      'elapsed_seconds':time.time()-t0,
    }
    Path(__file__).with_name('DH_Collision_Receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
