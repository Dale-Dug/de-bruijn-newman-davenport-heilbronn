#!/usr/bin/env python3
"""A direct Rouché enclosure of a classical off-line DH zero at heat time zero.

The theta evaluator is shared with the independently audited local module.
Its t<=.21, |Re z|<=600, |Im z|<=1.1 derivative error and radius-four
shifted-contour majorant are proved in DH_Local_Proof.md, census section.
This certificate deliberately does not claim that this is the first zero.
"""
import json
import math
import sys
from pathlib import Path
from flint import acb, arb, ctx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'dh_analytic'))
import dh_collision as d


def main():
    ctx.prec = 650
    kap, tab = d.build_table()
    z = acb('171.398696970755185', '-0.617034365')
    for _ in range(8):
        h = d.evaluate(tab, z, arb(0), 1)
        z = (z - h[0] / h[1]).mid()
    xs = z.real.mid().str(52, radius=False)
    ys = z.imag.mid().str(52, radius=False)
    c = acb(xs, ys)
    r = arb('1e-10')
    pad = acb(arb(0, '1e-125'), arb(0, '1e-125'))
    h = [v + pad for v in d.evaluate(tab, c, arb(0), 8)]
    majorant = arb('1e12') * (-arb(3) * (arb(xs) - 4) / 8).exp()
    tail = majorant * (r / 4)**9 / (1 - r / 4)
    lead = abs(h[1]) * r
    rem = abs(h[0]) + sum((abs(h[k]) * r**k / math.factorial(k)
                           for k in range(2, 9)), arb(0)) + tail
    assert rem < lead
    assert -arb(ys) - r > arb('0.6')
    # Independent special-function evaluation at the exact centre.
    s = (1 + acb(0, 1) * c) / 2
    zz = [s.zeta(arb(j) / 5) for j in range(1, 5)]
    scale = (-s * arb(5).log()).exp()
    chi = scale * (zz[0] + acb(0, 1) * zz[1]
                   - acb(0, 1) * zz[2] - zz[3])
    bar = scale * (zz[0] - acb(0, 1) * zz[1]
                   + acb(0, 1) * zz[2] - zz[3])
    f = ((1 - acb(0, kap)) * chi + (1 + acb(0, kap)) * bar) / 2
    gamma = (((s + 1) / 2) * (arb(5) / arb.pi()).log()).exp() * ((s + 1) / 2).gamma()
    assert (gamma * f).overlaps(h[0])
    assert abs(chi) > 0 and abs(bar) > 0
    # Evaluate both factors throughout a rectangle containing the certified
    # s-disk. This proves their nonvanishing here without a GRH assumption.
    sb = s + acb(arb(0, r / 2), arb(0, r / 2))
    zb = [sb.zeta(arb(j) / 5) for j in range(1, 5)]
    scaleb = (-sb * arb(5).log()).exp()
    chib = scaleb * (zb[0] + acb(0, 1) * zb[1]
                     - acb(0, 1) * zb[2] - zb[3])
    barb = scaleb * (zb[0] - acb(0, 1) * zb[1]
                     + acb(0, 1) * zb[2] - zb[3])
    assert abs(chib) > arb('0.7') and abs(barb) > arb('0.7')
    out = {
        'status': 'PASS_DH_INITIAL_OFF_LINE_ZERO',
        'scope': 'Exactly one zero of the actual H_0 in the stated complex disk; no claim of first zero.',
        'normalisation': 's=(1+i*z)/2',
        'exact_z_centre': [xs, ys],
        'z_disk_radius': '1e-10',
        's_centre': [s.real.str(55), s.imag.str(55)],
        's_disk_radius': '5e-11',
        'rouche_ratio': (rem / lead).str(45),
        'zero_count': 1,
        'derivative_error_per_component': '1e-125',
        'radius_four_cauchy_bound': majorant.str(45),
        'independent_Hurwitz_zeta_check': 'OVERLAP',
        'L_chi_at_centre': chi.str(55),
        'L_chibar_at_centre': bar.str(55),
        'L_chi_modulus_throughout_s_disk': abs(chib).str(30),
        'L_chibar_modulus_throughout_s_disk': abs(barb).str(30),
        'constituent_nonvanishing': 'Both moduli exceed 0.7 throughout the certified zero disk, proved directly by ball Hurwitz-zeta evaluation; no GRH assumption is needed for this particular zero.'
    }
    Path(__file__).with_name('DH_Initial_Zero_Receipt.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
