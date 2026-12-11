#!/usr/bin/env python3
"""Actual DH finite bridge, time21/100. Q15 explicit radix-2 FFT adapted to DH.

Algorithmic helpers are retained from the audited Q15 publication;
new parameters, actual modular kernel, analytic bounds and separate exact
rounding checks are used. NumPy FFT is not in the acceptance path.
"""
from pathlib import Path
from fractions import Fraction as F
import math,json,time,sys,hashlib,platform
import numpy as np
from mpmath.ctx_iv import MPIntervalContext

ROOT=Path(__file__).resolve().parent
CACHE_ROOT=ROOT/'fft_cache'
iv=MPIntervalContext();iv.dps=65
N=1<<25;DEN=1<<17;J=7*DEN//2+1
KL=24000;KR=6_500_000;OFFSET=6
TWIDDLE_ERROR=2.0**-44
EXP_ERROR=2.0**-44
FFT_ROUND_FACTOR=26*2.0**-43

def norm(v):
    return np.sqrt(v.real*v.real+v.imag*v.imag)

def singleton_complex(x):
    # Each component is an outward MP interval. Conversion endpoints differ
    # by at most one binary64 spacing; midpoint error is below 4u here.
    return complex(float(x.real.mid),float(x.imag.mid))

def unit_roots():
    w=np.empty(N//2,dtype=np.complex128);w[0]=1
    for b in range(24):
        angle=2*iv.pi*(1<<b)/N
        z=complex(float(iv.cos(angle).mid),float(iv.sin(angle).mid))
        m=1<<b;w[m:2*m]=w[:m]*z
    return w

def positive_exp_grid(rate,count=J):
    """e^(rate*j/DEN) using at most19 rounded products per node."""
    out=np.ones(1,dtype=np.float64)
    for b in range((count-1).bit_length()):
        rr=iv.mpf(rate.numerator)/rate.denominator if isinstance(rate,F) else iv.mpf(rate)
        factor=float(iv.exp(rr*(1<<b)/DEN).mid)
        out=np.concatenate((out,out*factor))
    return out[:count]

def bit_reverse25(k):
    v=np.asarray(k,dtype=np.uint32).copy()
    v=((v>>1)&0x55555555)|((v&0x55555555)<<1)
    v=((v>>2)&0x33333333)|((v&0x33333333)<<2)
    v=((v>>4)&0x0f0f0f0f)|((v&0x0f0f0f0f)<<4)
    v=((v>>8)&0x00ff00ff)|((v&0x00ff00ff)<<8)
    v=(v>>16)|(v<<16)
    return v>>7

def transform(a,w):
    """Unnormalised positive-sign DFT, output in bit-reversed order."""
    size=len(a);length=size
    while length>=2:
        view=a.reshape(-1,length);half=length//2
        left=view[:,:half].copy();right=view[:,half:].copy()
        view[:,:half]=left+right
        view[:,half:]=(left-right)*w[::size//length]
        length//=2
    return a

def pair_sum(v):
    a=v.copy()
    while len(a)>1:
        n=len(a)//2
        b=a[:2*n].reshape(n,2).sum(axis=1)
        if len(a)&1:b=np.concatenate((b,a[-1:]))
        a=b
    return a[0]

def winding_piece(a):
    p=a[:-1];q=a[1:]
    up=(p.imag<=0)&(q.imag>0);down=(p.imag>0)&(q.imag<=0)
    ids=np.flatnonzero(up|down);total=0;fallback=0
    for j in ids:
        aa=float(p[j].real)*float(q[j].imag)
        bb=float(q[j].real)*float(p[j].imag)
        cross=aa-bb
        err=1e-14*(abs(aa)+abs(bb))+1e-290
        if abs(cross)>err:sign=1 if cross>0 else -1
        else:
            from fractions import Fraction as F
            exact=F(float(p[j].real))*F(float(q[j].imag))-F(float(q[j].real))*F(float(p[j].imag))
            if exact==0:raise AssertionError('polygon passes through horizontal ray degeneracy')
            sign=1 if exact>0 else -1;fallback+=1
        if up[j] and sign>0:total+=1
        if down[j] and sign<0:total-=1
    return total,int(len(ids)),fallback

def curve_check(v,start,stop,error,step_upper,l1,moment_u=3.5):
    # Degree13 interpolation on nodes k-6,...,k+7. Its difference
    # from the straight chord is <=.288 max |Delta^2 v|, with the
    # exact Bernstein constant 768170636117/2671391923200 < .288.
    second=norm(v[:-2]-2*v[1:-1]+v[2:])
    second_round=1e-13*(norm(v[:-2])+2*norm(v[1:-1])+norm(v[2:]))
    local=np.zeros(stop-start)
    for j in range(-6,6):
        local=np.maximum(local,second[start+j:stop+j]+second_round[start+j:stop+j])
    left=v[start:stop];right=v[start+1:stop+1]
    lower=np.minimum(norm(left),norm(right))*(1-1e-13)
    chord=norm(right-left)*(1+1e-13)
    interpolation=2*l1*(moment_u*step_upper)**14*(math.factorial(7)**2/4)/math.factorial(14)
    round_extra=1e-12*(norm(left)+norm(right)+local)
    allowance=.288*local*(1+1e-12)+3*error+interpolation+round_extra
    gap=lower-chord-allowance
    bad=np.flatnonzero(gap<=0)
    result=dict(segments=stop-start,bad_count=int(len(bad)),
        minimum_absolute_gap=float(gap.min()),
        minimum_relative_gap=float((gap/np.maximum(lower,1e-300)).min()),
        sample_error_upper=error,interpolation_remainder_upper=interpolation,
        max_local_second_difference=float(local.max()),
        bad_indices=(bad[:30]+start).tolist())
    if len(bad):return result,None
    return result,winding_piece(v[start:stop+1])

def main():
    begun=time.time()
    qr=json.loads((ROOT/'DH_FFT_Quadrature_Receipt.json').read_text())
    rr=json.loads((ROOT/'DH_FFT_Rounding_Receipt.json').read_text())
    kr=json.loads((ROOT/'DH_Kernel_Receipt.json').read_text())
    assert qr['status']=='PASS_DH_FFT_QUADRATURE'
    assert rr['status']=='PASS_INDEPENDENT_FFT_ERROR_AND_INTERPOLATION_CHECKS'
    assert kr['status']=='PASS_DH_MODULAR_KERNEL'
    data_path=ROOT/'DH_Kernel_Intervals.bin'
    assert hashlib.sha256(data_path.read_bytes()).hexdigest()==kr['sha256']
    bounds=np.fromfile(data_path,dtype=np.float64).reshape(-1,4)
    assert len(bounds)==J
    assert np.all(bounds[:,0]<=bounds[:,1]) and np.all(bounds[:,2]<=bounds[:,3])
    k=(bounds[:,0]+bounds[:,1])*.5+1j*((bounds[:,2]+bounds[:,3])*.5)
    rad=np.maximum(abs(k.real-bounds[:,0]),abs(k.real-bounds[:,1]))+np.maximum(abs(k.imag-bounds[:,2]),abs(k.imag-bounds[:,3]))
    mag=np.maximum(abs(bounds[:,0]),abs(bounds[:,1]))+np.maximum(abs(bounds[:,2]),abs(bounds[:,3]))
    assert bounds[0,2]<=0<=bounds[0,3]
    k[0]=k[0].real
    rad[0]=max(abs(k[0].real-bounds[0,0]),abs(k[0].real-bounds[0,1]))+max(abs(bounds[0,2]),abs(bounds[0,3]))
    CACHE_ROOT.mkdir(exist_ok=True)
    w=unit_roots()
    indices=(np.arange(-OFFSET,KR+9,dtype=np.int64)&(N-1)).astype(np.uint32)
    rev=bit_reverse25(indices)
    quad=2.5e-15
    receipt={'status':'IN_PROGRESS','normalisation':'g(z)=exp((pi/8-1/10000)z)H_(21/100)(z)',
      'time':'21/100','rectangle':{'x':['24000*pi/128','6500000*pi/128'],'y':['1/5','11/10']},
      'DFT_length':N,'step_denominator':DEN,'kernel_endpoint':'7/2','kernel_nodes':J,
      'right_index':KR,'horizontal_frequency_step':'pi/128','vertical_step':'1/80',
      'twiddle_absolute_error':TWIDDLE_ERROR,'fft_round_factor':FFT_ROUND_FACTOR,
      'actual_function_quadrature_error':quad,'curves':{}}
    total_winding=0;values={}
    for y in [F(1,5),F(11,10)]:
        label=str(y)
        ep=positive_exp_grid(y);em=positive_exp_grid(-y)
        coeffp=k*em/(2*DEN);coeffm=np.conj(k)*ep/(2*DEN)
        a=np.zeros(N,dtype=np.complex128)
        a[:J]=coeffp;a[0]=k[0]/(2*DEN)
        a[-np.arange(1,J)]=coeffm[1:]
        l1=float(np.sum(mag*(ep+em))/(2*DEN))*(1+1e-8)
        ein=float(np.sum(rad*(ep+em))/(2*DEN))*(1+1e-8)+(EXP_ERROR+2**-49)*l1
        error=ein*(1+1e-8)+FFT_ROUND_FACTOR*l1+quad
        print('transform',label,'L1',l1,'sample_error',error,'elapsed',time.time()-begun,flush=True)
        transform(a,w);v=a[rev];del a
        np.save(CACHE_ROOT/f'line_{y.numerator}_{y.denominator}.npy',v)
        values[y]=v
        chk,wind=curve_check(v,KL+OFFSET,KR+OFFSET,error,1/40,l1)
        receipt['curves'][f'y={label}']={**chk,'L1_bound':l1,'input_error_bound':ein,'winding_contribution':wind}
        print(json.dumps({f'y={label}':receipt['curves'][f'y={label}'],'elapsed':time.time()-begun}),flush=True)
        if wind:total_winding+=(1 if y==F(1,5) else -1)*wind[0]
    js=np.arange(J,dtype=np.uint64)
    for side,ki in [('left',KL),('right',KR)]:
        wi=(js*ki)&(N-1)
        phase=w[(wi&(N//2-1)).astype(np.int64)].copy();phase[wi>=N//2]*=-1
        vals=[];errs=[];maxl1=0.
        for jy in range(97):
            y=F(jy,80);ep=positive_exp_grid(y);em=positive_exp_grid(-y)
            arr=(k*em*phase+np.conj(k)*ep*np.conj(phase))/(2*DEN);arr[0]*=.5
            value=pair_sum(arr)
            l1=float(np.sum(mag*(ep+em))/(2*DEN))*(1+1e-8);maxl1=max(maxl1,l1)
            ein=float(np.sum(rad*(ep+em))/(2*DEN))*(1+1e-8)
            error=ein+2**-40*l1+quad
            vals.append(value);errs.append(error)
        v=np.asarray(vals);error=max(errs)
        idx=ki+OFFSET
        mismatch=max(norm(v[16]-values[F(1,5)][idx]),norm(v[88]-values[F(11,10)][idx]))*(1+1e-12)
        error+=mismatch
        v[16]=values[F(1,5)][idx];v[88]=values[F(11,10)][idx]
        chk,wind=curve_check(v,16,88,error,1/80,maxl1)
        receipt['curves'][side]={**chk,'L1_bound':maxl1,'corner_replacement_allowance':float(mismatch),'winding_contribution':wind}
        np.save(CACHE_ROOT/f'side_{side}.npy',v)
        print(json.dumps({side:receipt['curves'][side],'elapsed':time.time()-begun}),flush=True)
        if wind:total_winding+=(1 if side=='right' else -1)*wind[0]
    receipt['total_winding']=total_winding
    passed=all(c['bad_count']==0 for c in receipt['curves'].values()) and total_winding==0
    receipt['status']='PASS_DH_FINITE_BRIDGE' if passed else 'FAIL_DH_FINITE_BRIDGE'
    receipt['kernel_sha256']=kr['sha256']
    receipt['dependencies_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [
      ROOT/'dh_kernel.py',ROOT/'DH_Kernel_Receipt.json',ROOT/'dh_quadrature.py',ROOT/'DH_FFT_Quadrature_Receipt.json',
      ROOT/'dh_fft_rounding.py',ROOT/'DH_FFT_Rounding_Receipt.json',Path(__file__)]}
    receipt['runtime']={'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform()}
    receipt['elapsed_seconds']=time.time()-begun
    (ROOT/'DH_FFT_Bridge_Receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()

