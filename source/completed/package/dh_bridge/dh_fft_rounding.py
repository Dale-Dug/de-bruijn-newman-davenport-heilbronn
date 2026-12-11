"""DH adaptation of the audited Q15 exact FFT and 14-point interpolation checks.

Source: Exact_Newman_Constant_Q15/evidence/counterfeit_q/continuation_20261202/validated_fft/check_fft_error_and_interpolation.py.
Changes:25 FFT stages,24 twiddle factors,DEN=2^17,J=7*DEN/2+1,vertical rates j/80.

This does not rerun the large FFT. It reconstructs the rational interpolation
constants and checks the conservative binary64 operation budgets.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import sympy as sp
from mpmath.ctx_iv import MPIntervalContext

u=F(1,2**53)
tw=F(1,2**44)

# Check the actual primitive conversions used by the FFT, including both
# signs and every vertical-side rate. These are short checks, not an FFT run.
iv=MPIntervalContext(); iv.dps=65
iu=iv.mpf(1)/(2**53)
for b in range(24):
    angle=2*iv.pi*(1<<b)/(1<<25)
    co,si=iv.cos(angle),iv.sin(angle)
    z=complex(float(co.mid),float(si.mid))
    assert abs(iv.mpf(z.real)-co)+abs(iv.mpf(z.imag)-si)<2*iu
for jy in range(-80,81):
    rate=iv.mpf(jy)/80
    for b in range(19):
        exact=iv.exp(rate*(1<<b)/(1<<17))
        point=float(exact.mid)
        assert abs(iv.mpf(point)/exact-1)<2*iu

# Covers a naive positive summation, component radii and scalar products.
J=7*(1<<17)//2+1
assert (4*J*u)/(1-4*J*u)<F(1,10**8)

# Each primitive unit root is within 2u of its exact value. A rounded complex
# multiplication has normwise error <=4u times the product of operand norms.
unit_root_error=((1+2*u)*(1+4*u))**24-1
assert unit_root_error<tw

# Butterfly: one rounded sum/difference and one rounded complex product.
butterfly_error=(1+tw)*(1+u)*(1+4*u)-1
assert butterfly_error<F(1,2**43)
fft_error=(1+F(1,2**43))**25-1
assert fft_error<26*F(1,2**43)

# Positive real exp grid: at most nineteen primitive factors and products.
exp_error=((1+2*u)*(1+u))**19-1
assert exp_error<tw

# Side dots: exp and phase errors, two conservative complex multiplication
# allowances, and at most 22 additions (including the 19-level reduction).
side_error=(1+tw)**2*(1+4*u)**2*(1+u)**22-1
assert side_error<F(1,2**40)

x=sp.symbols('x')
nodes=list(range(-6,8))
degree=13
lagrange={j:sp.Poly(sp.prod((x-k)/sp.Rational(j-k)
                           for k in nodes if k!=j),x) for j in nodes}

def bernstein(poly):
    return [sum(poly.nth(j)*sp.binomial(k,j)/sp.binomial(degree,j)
                for j in range(k+1)) for k in range(degree+1)]

# Reconstruct arbitrary data from its initial affine part and second
# differences. The affine part cancels against the chord on [0,1].
weights=[]
for j in range(-6,6):
    q=sum((i-j-1)*lagrange[i].as_expr() for i in nodes if i>=j+2)
    q-=(1-x)*max(0,-j-1)+x*max(0,-j)
    poly=sp.Poly(q,x)
    assert poly.eval(0)==poly.eval(1)==0
    weights.append(poly)

second_difference_constant=sum(max(abs(c) for c in bernstein(p))
                               for p in weights)
lebesgue_constant=sum(max(abs(c) for c in bernstein(p))
                     for p in lagrange.values())
assert second_difference_constant==sp.Rational(768170636117,2671391923200)
assert second_difference_constant<sp.Rational(36,125) # .288
assert lebesgue_constant==sp.Rational(6675974205283,2671391923200)
assert lebesgue_constant<sp.Rational(5,2)<3

receipt={
 'status':'PASS_INDEPENDENT_FFT_ERROR_AND_INTERPOLATION_CHECKS',
 'scope':'Exact scalar/structural checks; the separate kernel, quadrature, and actual contour receipt are also required.',
 'binary64_unit_roundoff':'2^-53',
 'actual_primitive_conversion_checks':'24 unit roots; 161*19 real exponential factors; all pass their 2u budgets',
 'unit_root_error_upper':float(unit_root_error),
 'unit_root_allowance':'2^-44',
 'butterfly_error_upper':float(butterfly_error),
 'butterfly_allowance':'2^-43',
 'full_fft_error_upper':float(fft_error),
 'full_fft_allowance':'26*2^-43 times input L1',
 'positive_exp_grid_error_upper':float(exp_error),
 'side_dot_error_upper':float(side_error),
 'side_dot_allowance':'2^-40 times input L1',
 'interpolation_nodes':nodes,
 'chord_correction_exact':str(second_difference_constant),
 'chord_correction_decimal':str(sp.N(second_difference_constant,30)),
 'lebesgue_bound_exact':str(lebesgue_constant),
 'lebesgue_bound_decimal':str(sp.N(lebesgue_constant,30)),
 'interpolation_remainder':'2 L1 ((7/2)h)^14 (7!^2/4)/14!',
}
out=Path(__file__).with_name('DH_FFT_Rounding_Receipt.json')
out.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
