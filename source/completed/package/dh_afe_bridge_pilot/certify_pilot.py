#!/usr/bin/env python3
"""Continuous actual-function DH AFE rectangle, with an explicit small FFT.

All transcendental inputs are directed Arb balls. NumPy is used only for
binary64 arithmetic with the separately checked absolute error budgets.
"""
from pathlib import Path
from fractions import Fraction as Q
import hashlib,json,math,time
import numpy as np
from flint import arb,acb,acb_series,ctx
from fft_core import roots,fft_batched

ROOT=Path(__file__).resolve().parent
M=1<<16;ORDER=16;KC=6500000;KL=6480000;KR=6520000
EPS=Q(1,1<<48)
ctx.prec=160;ctx.cap=8
PI=arb.pi();TIME=arb(21)/100;LAM=arb(1)/10
TC=KC*PI/256;H=128*PI;TMIN=TC-H;TMAX=TC+H
LC=(5*TC/(2*PI)).log()/2
LMIN=(5*TMIN/(2*PI)).log()/2;LMAX=(5*TMAX/(2*PI)).log()/2
ELL=max(LC-LMIN,LMAX-LC);RAD=arb(1)/4
K=int(float(16*LMAX.exp()))+1
assert arb(K)>16*LMAX.exp() and arb(K)<(2*LMIN).exp()
assert K<8192
assert TMIN>2*PI*250**2/5
SQ5=arb(5).sqrt();KAPPA=((10-2*SQ5).sqrt()-2)/(SQ5-1)
assert 0<KAPPA<1
AS=[arb(0),arb(1),KAPPA,-KAPPA,arb(-1)]
LOGS=[arb(n).log() for n in range(1,K+1)]
INPUTS={}


def ab(x):
    return arb(x.numerator)/x.denominator if isinstance(x,Q) else arb(x)


def point_box(z):
    z=acb(z)
    point=complex(float(z.real),float(z.imag))
    assert abs(z-acb(point.real,point.imag))<ab(EPS)
    box=[]
    for v in [z.real,z.imag]:
        lo=np.nextafter(float(v.lower()),-np.inf)
        hi=np.nextafter(float(v.upper()),np.inf)
        assert math.isfinite(lo) and math.isfinite(hi)
        assert arb(lo)<=v.lower() and arb(hi)>=v.upper()
        box.extend([lo,hi])
    return point,box


def real_point(x):
    p=float(x)
    assert abs(x-arb(p))<ab(EPS)
    lo=np.nextafter(float(x.lower()),-np.inf)
    hi=np.nextafter(float(x.upper()),np.inf)
    assert arb(lo)<=x.lower() and arb(hi)>=x.upper()
    return p,[lo,hi]


def logm(z):
    alpha=((5/PI).log()+((z+1)/2).digamma())/2
    return ((z+1)/2)*(5/PI).log()+((z+1)/2).lgamma()+TIME*alpha*alpha/4


def log_ratio_jet(y):
    s=acb_series([acb((1+y)/2,TC),acb(0,1)],prec=8)
    def lm_series(z,direction):
        lg=((z+1)/2)*(5/PI).log()+((z+1)/2).lgamma()
        alpha=lg.derivative()/direction
        return lg+TIME*alpha*alpha/4
    jet=lm_series(1-s,acb(0,-1))-lm_series(s,acb(0,1))
    return [jet[j] for j in range(6)]


def analytic_bounds(y):
    density_constant=1/(2*(PI*LAM).sqrt())
    rho=arb(1001)/1000*(-y*LMIN).exp()
    masses=[];tails=[];coefficient_data=[]
    for sigma in [(1+y)/2,(1-y)/2]:
        cauchy=arb(0);mass=arb(0);massv=arb(0);derivative=arb(0)
        for n,v in enumerate(LOGS,1):
            if n%5==0:continue
            aa=abs(AS[n%5]);q=TIME*v/2;r=LC-v
            pref=aa*(-sigma*v-q*LC+TIME*v*v/4).exp()
            F=(-(r+RAD)/(2*LAM.sqrt())).erfc()/2
            cauchy+=pref*(q*RAD+RAD*RAD/(4*LAM)).exp()*F
            envpref=aa*(-sigma*v-q*LMIN+TIME*v*v/4).exp()
            envF=(-(LMAX-v)/(2*LAM.sqrt())).erfc()/2
            if v<LMIN:rr=LMIN-v
            elif v>LMAX:rr=LMAX-v
            else:rr=arb(0)
            fp=density_constant*(-rr*rr/(4*LAM)).exp()
            env=envpref*envF
            mass+=env;massv+=env*v;derivative+=envpref*(q*envF+fp)
        masses.append(cauchy);coefficient_data.append((mass,massv,derivative))
        V=arb(K).log();w=V-LMAX
        den=(1/(2*LAM)-TIME/2)*w-(1-sigma)
        assert den>0 and (1/(2*LAM)-TIME/2)*V-LMAX/(2*LAM)>0
        d=(-sigma*V-TIME*LMAX*V/2+TIME*V*V/4-w*w/(4*LAM)).exp()/2
        tails.append(d*(1+K/den))
    ratio=ELL/RAD;weighted=masses[0]+rho*masses[1]
    assert ratio<arb(1)/50
    amplitude=weighted*ratio**3/(1-ratio)
    frequency=weighted/(1-ratio)*(PI/2).exp()*(PI/2)**17/math.factorial(17)
    logr=4*H/6*(H/TMIN)**5+2*TIME*(LMAX+6)*(H/TMIN)**6
    gamma_effect=rho*masses[1]/(1-ratio)*logr.exp()*logr
    tail=tails[0]+rho*tails[1]
    assert amplitude+frequency+gamma_effect<arb('1e-5')
    assert tail<arb('5e-9')
    dr=(6+TIME*(LMAX+1))/TMIN
    c0,c1=coefficient_data
    dt=c0[1]+rho*((2*LMAX+dr)*c1[0]-c1[1])+(c0[2]+rho*c1[2])/(2*TMIN)
    dy=c0[1]/2+rho*(c1[1]/2+(LMAX+1)*(1+TIME/(2*TMIN))*c1[0])
    assert dt<(27 if y<arb(1)/2 else 3)
    if y<arb(1)/2:assert dy<24
    raw=(masses[0]+masses[1])/(1-ratio)
    assert raw<100
    u=Q(1,1<<53);gam=K*u/(1-K*u)
    ec=2*K*ab(EPS)*(1+ELL+ELL*ELL)
    scalar=ab(gam+Q(1,1<<42)+17*Q(1,1<<43)+100*EPS+1000*u)
    structural=((1+gam)*(1+Q(1,1<<42))*(1+17*Q(1,1<<43))
                *(1+500*u)*(1+50*EPS)-1)
    assert structural<gam+Q(1,1<<42)+17*Q(1,1<<43)+100*EPS+1000*u
    arithmetic=5*(ec+scalar*(raw+ec))+arb('1e-290')
    assert arithmetic<arb('1e-6')
    return {'amplitude_remainder':amplitude,'frequency_remainder':frequency,
            'log_ratio_remainder':logr,'gamma_effect':gamma_effect,'coefficient_tail':tail,
            'derivative_T':dt,'derivative_y':dy,'arithmetic_allowance':arithmetic,
            'raw_cauchy_mass':raw}


def prepare_grid():
    uu=np.empty(M);ell=np.empty(M);boxes=np.empty((M,2))
    for j in range(M):
        d=(j-M//2)*PI/256
        uu[j],_=real_point(d/128)
        ell[j],boxes[j]=real_point(((TC+d)/TC).log()/2)
    residual=np.empty(K);bins=np.empty(K,dtype=np.int64);rb=np.empty((K,2))
    for j,v in enumerate(LOGS):
        k=int(round(128*float(v)));r=128*v-k
        assert abs(r)<arb(1)/2
        bins[j]=k;residual[j],rb[j]=real_point(r)
    INPUTS['logN_points']=ell;INPUTS['logN_boxes']=boxes
    INPUTS['scaled_offsets']=uu;INPUTS['residual_points']=residual
    INPUTS['residual_boxes']=rb;INPUTS['frequency_bins']=bins
    return uu,ell,residual,bins


def horizontal(num,den,grid,twiddle):
    y=arb(num)/den;label=f'{num}_{den}';uu,ell,residual,bins=grid
    bounds=analytic_bounds(y)
    coeff=np.empty((2,3,K),dtype=np.complex128)
    cb=np.empty((2,3,K,4))
    omega=TC+TIME*PI/8
    for j,v in enumerate(LOGS):
        n=j+1;q=TIME*v/2;r=LC-v
        f=(-r/(2*LAM.sqrt())).erfc()/2
        fp=(-r*r/(4*LAM)).exp()/(2*(PI*LAM).sqrt())
        fpp=-r*fp/(2*LAM)
        for side in range(2):
            sigma=(1+y)/2 if side==0 else (1-y)/2
            pref=AS[n%5]*(-sigma*v-q*LC+TIME*v*v/4).exp()
            phase=acb(0,(-1 if side==0 else 1)*omega*v).exp()
            data=[pref*f,pref*(fp-q*f),pref*(fpp-2*q*fp+q*q*f)/2]
            for jj in range(3):coeff[side,jj,j],cb[side,jj,j]=point_box(data[jj]*phase)
    INPUTS[f'coefficients_{label}']=coeff;INPUTS[f'coefficient_boxes_{label}']=cb
    arrays=np.zeros((2,3,ORDER+1,M),dtype=np.complex128)
    for side in range(2):
        sign=-1 if side==0 else 1
        indices=(bins if side==0 else -bins)&(M-1)
        moment=np.ones(K,dtype=np.complex128)
        for m in range(ORDER+1):
            for j in range(3):
                w=coeff[side,j]*moment
                arrays[side,j,m]=np.bincount(indices,weights=w.real,minlength=M)+1j*np.bincount(indices,weights=w.imag,minlength=M)
            moment*=sign*1j*residual/(m+1)
    values=np.fft.fftshift(fft_batched(arrays,twiddle),axes=-1)
    del arrays
    sums=[]
    for side in range(2):
        polynomials=[]
        for j in range(3):
            v=values[side,j,-1].copy()
            for m in range(ORDER-1,-1,-1):v=v*uu+values[side,j,m]
            polynomials.append(v)
        sums.append(polynomials[0]+ell*(polynomials[1]+ell*polynomials[2]))
    del values
    jet=log_ratio_jet(y);rho=np.empty(M,dtype=np.complex128);rbox=np.empty((M,4))
    for j in range(M):
        d=(j-M//2)*PI/256
        z=jet[-1]
        for c in reversed(jet[:-1]):z=z*d+c
        r=z.exp();assert abs(r)<1
        rho[j],rbox[j]=point_box(r)
    INPUTS[f'ratio_points_{label}']=rho;INPUTS[f'ratio_boxes_{label}']=rbox
    INPUTS[f'log_ratio_jet_{label}']=np.asarray([[float(c.real),float(c.imag)] for c in jet])
    out=sums[0]+rho*sums[1]
    return out,{k:v.str(45) for k,v in bounds.items()}


def vertical(index):
    tt=index*PI/256;L=(5*tt/(2*PI)).log()/2;omega=tt+TIME*PI/8
    base=np.empty(K,dtype=np.complex128);bb=np.empty((K,4))
    seeds=np.empty((2,K));seedboxes=np.empty((2,K,2));mass=arb(0)
    for j,v in enumerate(LOGS):
        n=j+1;q=TIME*v/2;r=L-v
        f=(-r/(2*LAM.sqrt())).erfc()/2
        p=AS[n%5]*(-v/2-q*L+TIME*v*v/4).exp()*f
        base[j],bb[j]=point_box(p*acb(0,-omega*v).exp())
        mass+=abs(p)*(1+(arb(11)*v/20).exp())
        for si,sign in enumerate([1,-1]):
            exact=(sign*v/320).exp();point=float(exact)
            assert abs(arb(point)/exact-1)<ab(EPS)
            seeds[si,j]=point
            seedboxes[si,j]=[np.nextafter(float(exact.lower()),-np.inf),np.nextafter(float(exact.upper()),np.inf)]
    u=Q(1,1<<53);gam=K*u/(1-K*u)
    assert (1+EPS+u)**176-1<Q(1,1<<37)
    arithmetic=2*K*ab(EPS)*(1+arb(K)**(arb(11)/20))+(ab(gam+Q(1,1<<37)+1000*u)+ab(EPS))*mass
    assert arithmetic<arb('1e-6')
    ep=np.ones(K);em=np.ones(K);values=[];rb=[]
    for j in range(177):
        if j>=32:
            y=arb(j)/160;s=acb((1+y)/2,tt)
            exact=(logm(1-s)-logm(s)).exp();assert abs(exact)<1
            rr,box=point_box(exact)
            values.append(np.sum(base*em)+rr*np.sum(np.conj(base)*ep));rb.append(box)
        ep*=seeds[0];em*=seeds[1]
    INPUTS[f'vertical_base_{index}']=base;INPUTS[f'vertical_base_boxes_{index}']=bb
    INPUTS[f'vertical_seeds_{index}']=seeds;INPUTS[f'vertical_seed_boxes_{index}']=seedboxes
    INPUTS[f'vertical_ratio_boxes_{index}']=np.asarray(rb)
    return np.asarray(values),{'arithmetic_allowance':arithmetic.str(45)}


def winding(v):
    total=0;crossings=0;fallback=0
    for p,q in zip(v[:-1],v[1:]):
        up=p.imag<=0<q.imag;down=q.imag<=0<p.imag
        if not(up or down):continue
        crossings+=1
        a=float(p.real)*float(q.imag);b=float(q.real)*float(p.imag)
        cross=a-b;error=1e-14*(abs(a)+abs(b))+1e-290
        if abs(cross)>error:sign=1 if cross>0 else -1
        else:
            exact=Q(float(p.real))*Q(float(q.imag))-Q(float(q.real))*Q(float(p.imag))
            assert exact;sign=1 if exact>0 else -1;fallback+=1
        if up and sign>0:total+=1
        if down and sign<0:total-=1
    return [total,crossings,fallback]


def curve(v,derivative,step,error):
    norm=np.sqrt(v.real*v.real+v.imag*v.imag)
    diff=np.diff(v)
    chord=np.sqrt(diff.real*diff.real+diff.imag*diff.imag)*(1+1e-12)
    lower=np.minimum(norm[:-1],norm[1:])*(1-1e-12)
    allowance=error+derivative*step/2+1e-11*(1+lower+chord)
    gap=lower-chord-allowance
    bad=np.flatnonzero(gap<=0)
    return {'segments':len(v)-1,'bad_count':len(bad),'bad_first':bad[:20].tolist(),
            'minimum_gap':float(gap.min()),'minimum_endpoint_modulus':float(norm.min()),
            'derivative_allowance':derivative,'step_upper':step,
            'actual_function_point_allowance':error,'winding':winding(v) if len(bad)==0 else None}


def main():
    start=time.time();base=json.loads((ROOT/'DH_Bridge_AFE_Error_Receipt.json').read_text())
    assert base['status']=='PASS_ACTUAL_AFE_APPROXIMATION_ONLY' and base['simple_uniform_bound']=='<0.033'
    grid=prepare_grid();twiddle=roots(M);ctx.prec=160;ctx.cap=8
    receipt={'status':'IN_PROGRESS','time':'21/100','normalization':'C_t(s)/M_t(s), s=(1+y)/2+iT',
             'wide_rectangle':{'x':['6480000*pi/128','6520000*pi/128'],'y':['1/5','11/10']},
             'T_center':'6500000*pi/256','T_half_width':'128*pi','terms':K,
             'FFT_size':M,'phase_Taylor_order':16,'logN_Taylor_order':2,'logR_Taylor_order':5,
             'primitive_input_allowance':'2^-48','arithmetic_assigned':'1e-6',
             'actual_function_point_allowance':'0.03302','curves':{},'analytic_bounds':{}}
    start_index=M//2+KL-KC;stop_index=M//2+KR-KC
    lines={};winds=0
    for num,den in [(1,5),(11,10)]:
        label=f'{num}/{den}';v,bounds=horizontal(num,den,grid,twiddle)
        lines[label]=v[start_index:stop_index+1].copy()
        chk=curve(lines[label],27 if num==1 else 3,float(PI/256)*(1+1e-15),.03302)
        receipt['curves'][label]=chk;receipt['analytic_bounds'][label]=bounds
        if chk['winding']:winds+=(1 if num==1 else -1)*chk['winding'][0]
        print('horizontal',label,json.dumps(chk),'elapsed',time.time()-start,flush=True)
    vertical_tail=sum(arb(receipt['analytic_bounds'][label]['coefficient_tail'])
                      for label in ['1/5','11/10'])
    assert vertical_tail<arb('1e-8')
    receipt['vertical_uniform_coefficient_tail']=vertical_tail.str(45)
    for side,index in [('left',KL),('right',KR)]:
        v,bounds=vertical(index);j=0 if side=='left' else -1
        diff=np.asarray([v[0]-lines['1/5'][j],v[-1]-lines['11/10'][j]])
        mismatch=float(np.sqrt(diff.real*diff.real+diff.imag*diff.imag).max())*(1+1e-12)
        v[0]=lines['1/5'][j];v[-1]=lines['11/10'][j]
        chk=curve(v,24,1/160,.03302+mismatch)
        chk['corner_replacement_allowance']=float(mismatch)
        receipt['curves'][side]=chk;receipt['analytic_bounds'][side]=bounds
        if chk['winding']:winds+=(1 if side=='right' else -1)*chk['winding'][0]
        lines[side]=v
        print('vertical',side,json.dumps(chk),'elapsed',time.time()-start,flush=True)
    np.savez_compressed(ROOT/'Directed_Inputs.npz',**INPUTS)
    np.savez_compressed(ROOT/'Contour_Values.npz',**lines)
    receipt['total_winding']=winds
    receipt['status']='PASS_ACTUAL_DH_AFE_RECTANGLE' if winds==0 and all(c['bad_count']==0 for c in receipt['curves'].values()) else 'FAIL_ACTUAL_DH_AFE_RECTANGLE'
    receipt['wide_endpoints']=[(KL*PI/128).str(45),(KR*PI/128).str(45)]
    receipt['overlaps_existing_bridge']=KL<6500000<KR
    receipt['dependencies_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [
        Path(__file__),ROOT/'fft_core.py',ROOT/'certify_afe_error.py',ROOT/'DH_Bridge_AFE_Error_Receipt.json',
        ROOT/'Directed_Inputs.npz',ROOT/'Contour_Values.npz']}
    receipt['elapsed_seconds']=time.time()-start
    (ROOT/'DH_AFE_Pilot_Receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
