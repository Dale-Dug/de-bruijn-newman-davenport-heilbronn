"""Frozen finite AFE node evaluation. See PRODUCTION_ARITHMETIC.md."""
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import numpy as np
from flint import arb, acb, acb_series, ctx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST_HASH = 'e9bb388dd11977f36e8335a34487cabe2da77a1c5aa1b68c0000147a3b6807a6'
U = Fraction(1, 2**53)


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


@lru_cache(None)
def verify_inputs():
    require(__debug__, 'FFT seed checks require assertions')
    import ctypes
    require(ctypes.CDLL(None).fegetround() == 0, 'requires FE_TONEAREST on Linux')
    require(np.finfo(float).nmant == 52 and np.float64(2.0**-1022)*0.5 > 0,
            'requires IEEE binary64 and gradual underflow')
    manifest = (ROOT/'MANIFEST.json').read_bytes()
    require(sha256(manifest).hexdigest() == MANIFEST_HASH, 'unrecognized manifest')
    prefixes = ('dh_afe_bridge_pilot/', 'dh_afe_fast/', 'dh_bridge_scaling/',
                'dh_fast_math/', 'dh_exact_tail/')
    for item in json.loads(manifest)['files']:
        if item['path'].startswith(prefixes):
            digest = sha256((ROOT/item['path']).read_bytes()).hexdigest()
            require(digest == item['sha256'], 'frozen input mismatch: '+item['path'])


verify_inputs()
sys.path[:0] = [str(HERE), str(ROOT/'dh_fast_math'), str(ROOT/'dh_afe_bridge_pilot')]
from fast_elementary import exp_i, exp_complex
from fft_core import roots, fft_batched


def up(a):
    f = math.nextafter(float(a.upper()), math.inf)
    require(math.isfinite(f) and a < arb(f), 'outward scalar conversion failed')
    return f


def point(z):
    return complex(float(z.real), float(z.imag))


def ball(z):
    return acb(z.real, z.imag)


@lru_cache(4)
def carriers(div):
    ctx.prec = 160
    table = []
    for j in range(32*div):
        theta = 6*j*arb.pi()/(16*div)
        z = acb(theta.cos(), theta.sin())
        v = point(z)
        require(abs(z-ball(v)) < arb(2)**-51, 'carrier conversion')
        table.append(v)
    return np.array(table)


@lru_cache(3)
def weights(div):
    if div == 1:
        return []
    receipt = json.loads((ROOT/'dh_bridge_scaling/Interpolation63_Receipt.json').read_text())
    result = []
    for j in range(1, div):
        exact = [Fraction(x) for x in receipt['quarter_grid_weights'][str(Fraction(j,div))]['exact_coefficients']]
        require(sum(map(abs,exact)) < 3, 'FIR norm')
        result.append(np.array([float(x) for x in exact]))
    return result


@lru_cache(4)
def twiddles(n):
    return roots(n)


def centered_sum(coeff, residual, bins, sign, n):
    pi = float(arb.pi())
    require(abs(arb.pi()-arb(pi)) < arb(2)**-51, "pi conversion")
    grid = np.arange(-n//2,n//2)*pi/(n//2)
    moments = [np.ones(len(coeff), dtype=np.float64)]
    for j in range(1,13):
        moments.append(moments[-1]*residual/j)
    index = (-sign*bins) & (n-1)
    out = np.zeros(n,dtype=np.complex128)
    for j in range(12,-1,-1):
        w = coeff*moments[j]
        grouped = (np.bincount(index,weights=w.real,minlength=n)
                   +1j*np.bincount(index,weights=w.imag,minlength=n))
        transform = np.fft.fftshift(fft_batched(grouped,twiddles(n)))
        # Multiplication by a Gaussian unit is an exact sign/permutation.
        out = out*grid + transform*((sign*1j)**(j%4))
    return out


def gamma_jet(b):
    ctx.prec = 160
    ctx.cap = 8
    t = arb(21)/100
    s = acb_series([acb(arb(3)/5,b.tc),acb(0,1)],prec=8)
    def log_m(z, direction):
        lg = (z+1)/2*(5/arb.pi()).log()+((z+1)/2).lgamma()
        alpha = lg.derivative()/direction
        return lg+t*alpha*alpha/4
    jet = log_m(1-s,acb(0,-1))-log_m(s,acb(0,1))
    rzero = jet[0].exp()
    require(abs(rzero) > arb(1)/10, "gamma prefactor bounded away from zero")
    rpoint = point(rzero)
    rerr = abs(rzero-ball(rpoint))/abs(rzero)
    coefficients = []
    sum_abs = arb(0)
    conversion = arb(0)
    for j in range(1,6):
        z = jet[j]*b.half**j
        v = point(z)
        coefficients.append(v)
        sum_abs += abs(ball(v))
        conversion += abs(z-ball(v))
    ratio = b.half/(b.tc-b.half)
    trunc = (4*b.half/6)*ratio**5+2*t*(b.lmax+6)*ratio**6
    horner = arb(2)**-46 * sum_abs + arb(2)**-900
    delta = trunc + conversion + horner
    im_bound = sum_abs + horner
    require(im_bound < 2**32 and delta < 1, 'gamma jet domain')
    phase = 2*(4*arb(2)**-53*(im_bound+2)+arb(2)**-43)+arb(2)**-42
    exp_error = 2*(arb(2)**-38+(1+arb(2)**-38)*phase
                   +arb(2)**-52*(1+arb(2)**-38)*(1+phase))
    relative = (1+rerr)*delta.exp()*(1+exp_error)*(1+arb(2)**-48)-1
    return rpoint, coefficients, relative


def prepare(block):
    from model_bounds import prepare_block
    ctx.prec = 160
    n = block['FFT_size']
    mc = block['center_index']
    require(isinstance(n,int) and 128 <= n <= 2**19 and n & (n-1)==0, 'FFT size')
    require(isinstance(mc,int) and 0<mc<2**30, 'center grid index')
    left = block['left_index']-(mc-n//2)
    right = block['right_index']-(mc-n//2)
    require(isinstance(left,int) and isinstance(right,int) and 32<=left<right<=n-33, 'FIR guards')
    b = prepare_block(mc,n)
    ctx.prec = 160
    require(b.k<=160128 and b.half < 52000 and b.half/(b.tc-b.half) < arb(51)/10000,
            'padded width or truncation exceeds model domain')
    require(b.mass_plus+b.rho*b.mass_minus < 20,'weighted mass')
    require(len(b.logs)==b.k and np.all(np.isfinite(b.logs)) and
            np.all((b.logs>=0)&(b.logs<12)), 'logarithm domain')
    require((arb(b.k)).log()<12, 'exact centered bandwidth')
    omega = b.tc+(arb(21)/100)*arb.pi()/8
    omega0 = float(omega)
    v = b.logs
    theta = -omega0*v
    xmax = arb(float(np.max(abs(theta))))
    phase_arg = (12*abs(omega-arb(omega0))+abs(omega)*arb(2)**-48
                 +arb(2)**-52*(xmax+1))
    primitive = 2*(4*arb(2)**-53*(xmax+2)+arb(2)**-43)+arb(2)**-42
    phase_error = phase_arg+primitive
    phase = exp_i(theta)
    scale = n//32
    scaled = (v-6)*scale
    bins = np.rint(scaled).astype(np.int64)
    residual = scaled-bins
    require(np.max(abs(residual))<=0.5, 'FFT residual guard')
    freq_error = b.half*arb(2)**-47
    # Compare exact rounded-frequency exponential with its degree-12 series.
    A = arb.pi()/2
    rem = A.exp()*A**13/math.factorial(13)
    # Bilinear forward-error estimate, including the rounded Horner argument.
    u = arb(2)**-53
    gamma_k = b.k*u/(1-b.k*u)
    path_error = ((1+2*gamma_k)*(1+arb(2)**-42)*
                  (1+20*arb(2)**-43)*(1+arb(2)**-42)-1)
    rounding = arb(2)**-27
    require(6*path_error+6*arb(2)**-48 < rounding, 'FFT forward error')
    coarse = []
    core = []
    for coeff, mass, coefferr, sign in [
            (b.coeff_plus,b.mass_plus,b.coeff_l1_error_plus,-1),
            (b.coeff_minus,b.mass_minus,b.coeff_l1_error_minus,1)]:
        require(np.all(np.isfinite(coeff)) and len(coeff)==b.k,'coefficient input')
        phased = coeff*(phase if sign==-1 else phase.conj())
        phase_round = arb(2)**-49
        phased_mass = (mass+coefferr)*(1+phase_error)*(1+phase_round)+arb(2)**-700
        phased_err = coefferr+(mass+coefferr)*(phase_error+(1+phase_error)*phase_round)
        coarse_err = phased_err+phased_mass*(freq_error+rem+rounding)+arb(2)**-690
        # Lebesgue norm, finite Fourier remainder, FIR conversion and operations.
        coarse.append(3*coarse_err+mass*arb('1e-14')+
                      3*(mass+coarse_err)*arb(2)**-45+arb(2)**-690)
        core.append(centered_sum(phased,residual,bins,sign,n))
    rzero, jet, gamma_rel = gamma_jet(b)
    generic_round = arb(2)**-46
    p,m = coarse
    combined = p+b.rho*m+b.rho*(b.mass_minus+m)*gamma_rel
    node = combined+generic_round*(b.mass_plus+b.rho*b.mass_minus+combined)+arb(2)**-680
    return Evaluator(b,n,left,right,core,rzero,jet,node,phase_error,freq_error,rem,gamma_rel,p,m)


class Evaluator:
    def __init__(self,b,n,left,right,core,rzero,jet,node,phase_error,freq_error,rem,gamma,p,m):
        self.bounds = b
        self.n,self.left,self.right = n,left,right
        self.core,self.rzero,self.jet = core,rzero,jet
        self.node_error = up(node)
        self.d2 = up(b.d2)
        self.error = up(node+b.afe+b.tail+b.freeze)
        self.budget = {k:up(v) for k,v in {
            'center_phase_absolute':phase_error,'offset_frequency_error':freq_error,
            'residual_series_per_mass':rem,'gamma_relative':gamma,
            'interpolated_plus_error':p,'interpolated_minus_error':m,
            'frozen_node_error':node,'afe':b.afe,'freeze':b.freeze,'tail':b.tail,
            'd2':b.d2,'rho':b.rho,'mass_plus':b.mass_plus,'mass_minus':b.mass_minus,
            'coefficient_plus_l1_error':b.coeff_l1_error_plus,
            'coefficient_minus_l1_error':b.coeff_l1_error_minus}.items()}

    def values(self,divisor=4):
        require(divisor in (1,2,4),'supported mesh divisor')
        left,right,n = self.left,self.right,self.n
        first = (left-n//2)*divisor
        last = (right-n//2)*divisor
        grid = np.arange(first,last+1,dtype=np.int64)
        x = grid.astype(float)/(divisor*(n//2))
        z = np.full(len(x),self.jet[-1],dtype=np.complex128)
        for c in self.jet[-2::-1]:
            z = z*x+c
        ratio = self.rzero*exp_complex(z*x)
        carrier = carriers(divisor)[grid%(32*divisor)]
        parts = []
        for coarse in self.core:
            out = np.empty(len(grid),dtype=np.complex128)
            out[::divisor] = coarse[left:right+1]
            for j,w in enumerate(weights(divisor),1):
                target = np.zeros(right-left,dtype=np.complex128)
                for k,c in enumerate(w):
                    target += c*coarse[left-31+k:right-31+k]
                out[j::divisor] = target
            parts.append(out)
        y = carrier.conj()*parts[0]+ratio*carrier*parts[1]
        require(np.all(np.isfinite(y)), 'nonfinite reconstructed node')
        return y


def evaluate_block(block,divisor=4):
    e = prepare(block)
    return e.values(divisor), e.d2,e.error,e.budget
