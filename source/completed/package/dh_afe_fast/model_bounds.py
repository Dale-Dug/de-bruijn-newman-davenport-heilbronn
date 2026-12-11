"""Directed bottom-edge model bounds, for the WIDE t=21/100 convention.

Ordered endpoint operations are binary64 round-to-nearest followed by one
nextafter towards the required infinity. The F and exp routines are evaluated
at the interval endpoints and widened by their reviewed *point* errors.
Nonnegative quantities may be intersected with [0,infinity). No transcendental
is entrusted to NumPy/libm. See INTEGRATION_AND_ERROR_GATES.md A, B, F and
DH_AFE_Pilot_Proof.md (1). The output coefficients do not include phases.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import io
import json
import numpy as np
from flint import arb, ctx
from local_afe import block_afe_bound

ROOT = Path(__file__).resolve().parent
FAST = ROOT.parent / 'dh_fast_math'
LOG_HASH = '61ebcb9f500b9b69b6244a3f26c4ea0e2d2c01ef7c4f5c8603ba984dfaaa838f'
LOG_AUDIT = 'c468794b36a67eaf3e8795d9cf9dabe0ca6c7f6193148d8c55699f5b81a5e4dd'
FAST_TABLE = '3c89163b5bd1b114b6b93b54307fc858f054d5ba2342cd63ec642e7cab1bd416'
FAST_CODE = '5ea34b4b9c57f74db4ca54cbd11104c34da259282f78115fd38efe8e64905bc4'


def verified(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'dependency hash mismatch: {path}')
    return data


@lru_cache(maxsize=1)
def inputs():
    audit = json.loads(verified(ROOT/'Logarithm_Table_Audit_Receipt.json', LOG_AUDIT))
    if audit['data_sha256'] != LOG_HASH:
        raise ValueError('logarithm audit does not bind the table')
    data = np.load(io.BytesIO(verified(ROOT/'Logarithm_Points.npy', LOG_HASH)), allow_pickle=False)
    if data.shape != (160128,) or data.dtype != np.float64:
        raise ValueError('invalid logarithm table')
    data.flags.writeable = False
    verified(FAST/'Fast_Elementary_Coefficients.json', FAST_TABLE)
    path = FAST/'fast_elementary.py'
    verified(path, FAST_CODE)
    spec = importlib.util.spec_from_file_location('_dh_sealed_math', path)
    fast = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fast)
    return data, fast


def up(x):
    return np.nextafter(x, np.inf)


def down(x):
    return np.nextafter(x, -np.inf)


def endpoints(x):
    return down(float(x.lower())), up(float(x.upper()))


def positive_sum(x):
    # Every addition is nonnegative. At most K rounded additions on any
    # reduction path. Include K minimum-normal units for subnormal error.
    if np.any(x < 0) or not np.all(np.isfinite(x)):
        raise ArithmeticError('invalid nonnegative reduction')
    k = len(x)
    return (arb(float(np.sum(x))) + k*arb(2)**-1022)/(1-k*arb(2)**-53)


def checked_tail(k, lmax, sigma, t):
    v = arb(k).log()
    w = v-lmax
    # At v and all larger arguments, the summand exponent increases in L.
    if not 5*w-t*v/2 > 0:
        raise ArithmeticError('tail monotonicity')
    denominator = (5-t/2)*w-(1-sigma)
    if not denominator > 0:
        raise ArithmeticError('tail denominator')
    return (-sigma*v-t*lmax*v/2+t*v*v/4-5*w*w/2).exp()*(1+k/denominator)/2


def prepare_block(center_index, fft_size):
    ctx.prec = max(ctx.prec, 128)
    if type(center_index) != int or type(fft_size) != int or fft_size < 64 or fft_size > 2**19 or fft_size & (fft_size-1):
        raise ValueError('invalid FFT block')
    t = arb(21)/100
    pi = arb.pi()
    mc, m = center_index, fft_size
    tc, half = mc*pi/16, m*pi/32
    tmin = tc-half
    # Exact cancellation of pi gives N^2=5*j/32.
    nsq = arb(5)/32
    nmin = (nsq*(mc-m//2)).sqrt()
    nmax = (nsq*(mc+m//2)).sqrt()
    lc = (nsq*mc).log()/2
    lmin, lmax = nmin.log(), nmax.log()
    k = int((16*nmax).upper().floor().unique_fmpz())+1
    if not (nmin >= 250 and half/tmin < arb(51)/10000 and half < 52000
            and 16*nmax < k and arb(k) < (2*lmin).exp() and k <= 160128 and arb(k).log() < 12):
        raise ArithmeticError('block outside reviewed model domain')
    rho = arb(1001)/1000 * (-lmin/5).exp()
    afe = arb(202)/100000 if nmin >= 1000 else arb(33)/1000
    afe = afe.min(block_afe_bound(lmin, tmin))
    sigmas = (arb(3)/5, arb(2)/5)
    tail = checked_tail(k, lmax, sigmas[0], t) + rho*checked_tail(k, lmax, sigmas[1], t)
    logs, fast = inputs()
    v = logs[:k]
    vl = np.maximum(0., down(v-2**-48))
    vh = up(v+2**-48)
    ql = np.maximum(0., down(endpoints(t/2)[0]*vl))
    qh = up(endpoints(t/2)[1]*vh)
    tl, th = endpoints(t/4)
    quadratic_lo = np.maximum(0., down(down(tl*vl)*vl))
    quadratic_hi = up(up(th*vh)*vh)
    sqrt5 = arb(5).sqrt()
    kap = ((10-2*sqrt5).sqrt()-2)/(sqrt5-1)
    if not (kap > 0 and kap < 1):
        raise ArithmeticError('coefficient sign')
    kl, kh = endpoints(kap)
    residues = np.arange(1,k+1)%5
    al = np.asarray([0.,1.,kl,kl,1.])[residues]
    ah = np.asarray([0.,1.,kh,kh,1.])[residues]
    sign = np.asarray([0.,1.,1.,-1.,-1.])[residues]
    lcl,lch = endpoints(lc)
    lml,_ = endpoints(lmin)
    _,lxh = endpoints(lmax)
    flo = np.maximum(0., down(fast.F_lambda_point(down(lcl-vh)) - 2**-43))
    fhi = np.minimum(1., up(fast.F_lambda_point(up(lch-vl)) + 2**-43))
    fmax = np.minimum(1., up(fast.F_lambda_point(up(lxh-vl)) + 2**-43))
    # F' is even and decreasing on [0,infinity). Use a lower bound on
    # distance from zero to the interval of all smoothing arguments.
    dist = np.maximum(0., np.maximum(down(lml-vh), down(vl-lxh)))
    density = up(fast.F_lambda_point(dist, derivative=1) + 2**-40)
    variation_factor = up(up(qh*fmax)+density)
    dr = (6+t*(lmax+1))/tmin
    drr = 4/tmin+4*t*(lmax+2)/tmin**2
    reflected_frequency = up(endpoints(2*lmax+dr)[1]-vl)
    if not np.all(reflected_frequency >= 0):
        raise ArithmeticError('reflected frequency sign')
    weights = (up(vh*vh),up(up(reflected_frequency*reflected_frequency)+endpoints(drr)[1]))
    masses, errors, variations, derivatives, points = [],[],[],[],[]
    for sigma, weight in zip(sigmas,weights):
        sl,sh = endpoints(sigma)
        def pref_upper(log_lower):
            exponent = up(up(up(-sl*vl)-down(ql*log_lower))+quadratic_hi)
            return up(ah*up(fast.exp_real(exponent)/(1.-2**-38)))
        exponent_lo = down(down(down(-sh*vh)-up(qh*lch))+quadratic_lo)
        pref_lo = np.maximum(0.,down(al*down(fast.exp_real(exponent_lo)/(1.+2**-38))))
        blo = np.maximum(0.,down(pref_lo*flo))
        bhi = up(pref_upper(lcl)*fhi)
        # Choose the nearer endpoint to zero as the magnitude of the signed
        # approximation. Its error cannot exceed the full interval width.
        points.append(sign*blo)
        masses.append(positive_sum(bhi))
        errors.append(positive_sum(up(bhi-blo)))
        variations.append(positive_sum(up(pref_upper(lml)*variation_factor)))
        derivatives.append(positive_sum(up(bhi*weight)))
    ell = (lc-lmin).max(lmax-lc)
    freeze = ell*(variations[0]+rho*variations[1])
    d2 = derivatives[0]+rho*derivatives[1]
    if not masses[0]+rho*masses[1] < 20:
        raise ArithmeticError('mass guard')
    return SimpleNamespace(tc=tc,half=half,lc=lc,lmin=lmin,lmax=lmax,rho=rho,
                           mass_plus=masses[0],mass_minus=masses[1],d2=d2,freeze=freeze,
                           tail=tail,afe=afe,coeff_l1_error_plus=errors[0],
                           coeff_l1_error_minus=errors[1],k=k,logs=v,
                           coeff_plus=points[0],coeff_minus=points[1])
