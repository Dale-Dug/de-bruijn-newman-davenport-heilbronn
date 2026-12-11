#!/usr/bin/env python3
"""Independent directed Euler-phase bound for the standard DH completion.

The prime sum is converted by exact Dirichlet convolution to rapidly
convergent logarithms of two Dirichlet L-functions.  This certifies the
necessary zero-free half-plane, not the converse abscissa theorem.
"""
from pathlib import Path
from fractions import Fraction
from decimal import Decimal, localcontext
import hashlib
import json
import time
from flint import arb, acb, ctx

ctx.prec = 768
LIMIT = 192


def mobius(n):
    sign = 1
    p = 2
    while p * p <= n:
        if n % p == 0:
            n //= p
            sign = -sign
            if n % p == 0:
                return 0
            while n % p == 0:
                n //= p
        p += 1
    return -sign if n > 1 else sign


def chi4(n):
    return 0 if n % 2 == 0 else (1 if n % 4 == 1 else -1)


def convolution(n):
    return sum(mobius(d) * chi4(n // d) for d in range(1, n + 1) if n % d == 0)


COEFF = [(n, convolution(n)) for n in range(1, LIMIT + 1, 2)]
assert all(abs(c) <= n for n, c in COEFF)


def ball(q):
    q = Fraction(q)
    return arb(q.numerator) / q.denominator


def exact_decimal(q):
    with localcontext() as dc:
        dc.prec = 250
        return format(Decimal(q.numerator) / Decimal(q.denominator), 'f')


def phase_sum(sigma):
    terms = []
    for n, coefficient in COEFF:
        if not coefficient:
            continue
        s = n * sigma
        factor = (-s * arb(5).log()).exp()
        principal = s.zeta() * (1 - factor)
        quadratic = factor * sum(
            (character * acb(s).zeta(arb(residue) / 5).real
             for residue, character in [(1, 1), (2, -1), (3, -1), (4, 1)]),
            arb(0),
        )
        assert principal > 0 and quadratic > 0
        terms.append(arb(coefficient) / (2 * n) * (principal.log() - quadratic.log()))
    finite = sum(terms, arb(0))
    # For n>LIMIT and sigma>=28/25, F(n sigma)<3*2^(-n sigma).
    # |c(n)|/n<=1; the odd-index geometric tail is <3*2^(-(LIMIT+1)sigma).
    tail = 3 * (-(LIMIT + 1) * sigma * arb(2).log()).exp()
    return finite + arb(0, tail), tail


def main():
    start = time.time()
    sqrt5 = arb(5).sqrt()
    kappa = ((10 - 2 * sqrt5).sqrt() - 2) / (sqrt5 - 1)
    target = arb.pi() / 2 - kappa.atan()
    low = Fraction(28, 25)
    high = Fraction(1121, 1000)
    # Uniform numerical check for the elementary omitted-logarithm bound.
    z0 = ball((LIMIT + 1) * low)
    factor_bound = 2 * (1 + 2 / (z0 - 1)) / (1 - (-2 * z0 * arb(2).log()).exp())
    assert factor_bound < 3
    assert arb(3) / (2 * (1 - (-2 * ball(low) * arb(2).log()).exp())) < 3
    left, _ = phase_sum(ball(low))
    right, _ = phase_sum(ball(high))
    assert left > target and right < target
    steps = 0
    while high - low > Fraction(1, 10**43):
        mid = (low + high) / 2
        value, _ = phase_sum(ball(mid))
        if value > target:
            low = mid
        elif value < target:
            high = mid
        else:
            raise ArithmeticError('Undecided directed phase comparison')
        steps += 1
    scale = 10**40
    lower_integer = low.numerator * scale // low.denominator
    upper_integer = -((-high.numerator * scale) // high.denominator)
    lower = Fraction(lower_integer, scale)
    upper = Fraction(upper_integer, scale)
    lower_value, lower_tail = phase_sum(ball(lower))
    upper_value, upper_tail = phase_sum(ball(upper))
    assert lower_value > target and upper_value < target
    lambda_upper = 2 * (upper - Fraction(1, 2))**2
    assert lambda_upper < Fraction(77, 100)
    simple_upper = Fraction(1120362498183326, 10**15)
    simple_value, _ = phase_sum(ball(simple_upper))
    assert simple_value < target
    simple_lambda = 2 * (simple_upper - Fraction(1, 2))**2
    receipt = {
        'status': 'PASS_INDEPENDENT_DH_EULER_PHASE_STRIP',
        'scope': 'Initial zero-free half-plane and de Bruijn upper bound. No claim to a new abscissa theorem or exact Newman constant.',
        'precision_bits': ctx.prec,
        'odd_series_cutoff': LIMIT,
        'bisection_steps': steps,
        'phase_target': target.str(85),
        'kappa': kappa.str(85),
        'phase_root_lower_exact': exact_decimal(lower),
        'phase_root_upper_exact': exact_decimal(upper),
        'lower_phase_minus_target': (lower_value - target).str(85),
        'upper_phase_minus_target': (upper_value - target).str(85),
        'omitted_series_error_bound': upper_tail.str(85),
        'wide_lambda_upper_rational': str(lambda_upper),
        'wide_lambda_upper_exact_decimal': exact_decimal(lambda_upper),
        'simple_half_plane_exact': exact_decimal(simple_upper),
        'simple_phase_minus_target': (simple_value - target).str(85),
        'simple_wide_lambda_upper_exact_decimal': exact_decimal(simple_lambda),
        'less_than_77_over_100': True,
        'normalisation': 's=(1+i*z)/2; partial_t H=-partial_z^2 H',
        'identity': 'B(sigma)=sum_{p=2,3 mod5}atan(p^-sigma)=1/2 sum_{n odd} (mu*chi4)(n)/n log(L(n*sigma,chi0 mod5)/L(n*sigma,chi2 mod5))',
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'elapsed_seconds': time.time() - start,
    }
    Path(__file__).with_name('DH_Initial_Strip_Receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
