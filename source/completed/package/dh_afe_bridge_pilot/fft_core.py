#!/usr/bin/env python3
"""Explicit bounded-workspace radix-two FFT; batching does not change errors.

The primitive/root/butterfly bounds are checked exactly.  The main program
only benchmarks the existing exploratory AFE block; it does not certify its
SciPy coefficients or any contour.
"""
from pathlib import Path
from fractions import Fraction as F
import time,json
import numpy as np
from flint import arb,acb,ctx


def roots(n):
    ctx.prec=128
    stages=n.bit_length()-1
    w=np.empty(n//2,dtype=np.complex128);w[0]=1
    for b in range(stages-1):
        angle=-2*arb.pi()*(1<<b)/n
        exact=acb(angle.cos(),angle.sin())
        seed=complex(float(exact.real),float(exact.imag))
        assert abs(exact-acb(seed.real,seed.imag))<arb(2)/(1<<53)
        m=1<<b;w[m:2*m]=w[:m]*seed
    u=F(1,1<<53);tw=F(1,1<<44)
    assert ((1+2*u)*(1+4*u))**(stages-1)-1<tw
    assert (1+tw)*(1+u)*(1+4*u)-1<F(1,1<<43)
    assert (1+F(1,1<<43))**stages-1<(stages+1)*F(1,1<<43)
    return w


def bitreverse(n):
    stages=n.bit_length()-1
    v=np.arange(n,dtype=np.uint32)
    v=((v>>1)&0x55555555)|((v&0x55555555)<<1)
    v=((v>>2)&0x33333333)|((v&0x33333333)<<2)
    v=((v>>4)&0x0f0f0f0f)|((v&0x0f0f0f0f)<<4)
    v=((v>>8)&0x00ff00ff)|((v&0x00ff00ff)<<8)
    v=(v>>16)|(v<<16)
    return v>>(32-stages)


def fft_batched(array,w,max_pairs=1<<17):
    n=array.shape[-1]
    assert n&(n-1)==0 and len(w)==n//2
    out=np.array(array,dtype=np.complex128,copy=True)
    length=n
    while length>=2:
        half=length//2;v=out.reshape(-1,length)
        row_count=max(1,max_pairs//half)
        for row in range(0,len(v),row_count):
            block=v[row:row+row_count]
            column_count=max(1,max_pairs//len(block))
            for col in range(0,half,column_count):
                hi=min(half,col+column_count)
                left=block[:,col:hi].copy()
                right=block[:,half+col:half+hi].copy()
                block[:,col:hi]=left+right
                block[:,half+col:half+hi]=(left-right)*w[col*n//length:hi*n//length:n//length]
        length//=2
    return out[...,bitreverse(n)]

