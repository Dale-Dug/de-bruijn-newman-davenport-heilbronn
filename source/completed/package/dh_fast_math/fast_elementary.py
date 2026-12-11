"""Vector elementary approximations with explicit mathematical error budgets.

Inputs are exact binary64 points. Input uncertainty must be paid separately.
All arithmetic assumes IEEE round-to-nearest binary64, without unsafe reassociation.
Read DH_Fast_Elementary_Proof.md and the directed coefficient receipt.
"""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=json.loads((ROOT/'Fast_Elementary_Coefficients.json').read_text())
HALF_PI=float.fromhex(DATA['half_pi_hex'])
INV_HALF_PI=float.fromhex(DATA['inverse_half_pi_hex'])
LN2=float.fromhex(DATA['ln2_hex'])
INV_LN2=float.fromhex(DATA['inverse_ln2_hex'])
SIN=np.array([float.fromhex(x) for x in DATA['sin_hex']])
COS=np.array([float.fromhex(x) for x in DATA['cos_hex']])
EXP=np.array([float.fromhex(x) for x in DATA['exp_hex']])
LOG=np.array([float.fromhex(x) for x in DATA['log1p_hex']])
FT=np.array([[[float.fromhex(x) for x in row] for row in der] for der in DATA['F_tables_hex']])

def _horner(coeff,x):
    out=np.zeros_like(x,dtype=np.float64)+coeff[-1]
    for c in coeff[-2::-1]:out=out*x+c
    return out

def exp_i(x):
    """Approximate exp(i*x) for finite |x|<=2^32; see exp_i_error_bound."""
    x=np.asarray(x,dtype=np.float64)
    if np.any(~np.isfinite(x)) or np.any(abs(x)>2**32):raise ValueError('phase outside certified domain')
    k=np.rint(x*INV_HALF_PI).astype(np.int64)
    r=x-k*HALF_PI
    z=r*r
    sr=r*_horner(SIN,z);cr=_horner(COS,z)
    q=k%4
    real=np.where(q==0,cr,np.where(q==1,-sr,np.where(q==2,-cr,sr)))
    imag=np.where(q==0,sr,np.where(q==1,cr,np.where(q==2,-sr,-cr)))
    return real+1j*imag

def exp_i_error_bound(max_abs_x):
    """Conservative absolute complex error, including argument reduction."""
    if not 0<=max_abs_x<=2**32:raise ValueError('phase outside certified domain')
    # The outward factor 2 and added 2^-42 dominate scalar rounding in this return.
    return 2.0*(4.0*2**-53*(max_abs_x+2.0)+2**-43)+2**-42

def exp_real(x):
    """Approximate exp(x) for -700<=x<=32, relative error <2^-38."""
    x=np.asarray(x,dtype=np.float64)
    if np.any(~np.isfinite(x)) or np.any(x<-700) or np.any(x>32):raise ValueError('exponential outside certified domain')
    k=np.rint(x*INV_LN2).astype(np.int32)
    r=x-k*LN2
    return np.ldexp(_horner(EXP,r),k)

def exp_complex(z):
    """Approximate exp(z) within the component domains of exp_real/exp_i."""
    z=np.asarray(z,dtype=np.complex128)
    return exp_real(z.real)*exp_i(z.imag)

def exp_complex_relative_error(max_abs_imag):
    """Relative complex error at exact binary64 input z."""
    e=2**-38;p=exp_i_error_bound(max_abs_imag)
    return 2.0*(e+(1.0+e)*p+2**-52*(1.0+e)*(1.0+p))

def log1p_small(x):
    """Approximate log(1+x), |x|<=.05, absolute error <2^-48."""
    x=np.asarray(x,dtype=np.float64)
    if np.any(~np.isfinite(x)) or np.any(abs(x)>.05):raise ValueError('log1p outside certified domain')
    return x*_horner(LOG,x)

def F_lambda_point(x,derivative=0):
    """F_(1/10)(x), or derivative 1 or2. Absolute error<2^-40.

    For derivative0 the sharper absolute error<2^-43 is certified.
    The mathematical input is the exact binary64 x, including all finite x.
    """
    x=np.asarray(x,dtype=np.float64)
    if derivative not in (0,1,2) or np.any(~np.isfinite(x)):raise ValueError('invalid F input')
    xc=np.clip(x,-4.,4.)
    k=np.rint(4.*xc).astype(np.int32)
    h=xc-k/4.
    rows=FT[derivative,k+16]
    out=rows[...,-1].copy()
    for j in range(19,-1,-1):out=out*h+rows[...,j]
    if derivative==0:
        out=np.clip(out,0.,1.)
        out=np.where(x<=-4.,0.,np.where(x>=4.,1.,out))
    else:out=np.where(abs(x)>=4.,0.,out)
    return out
