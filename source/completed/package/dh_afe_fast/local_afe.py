"""Block AFE bound from A3, A4, A7 and the alpha-replacement inequality.

All near-contour prefactors are those proved for N>=250. The alpha
replacement in the N=250 receipt is delta times a positive expression
increasing in delta. It includes I0(beta), the integral on [0,infinity)
of exp(beta*v-A*v**2), which is increasing in beta. Thus the replacement
allowance decreases at least proportionally to 1/T. This uses the original
uniform y range and both reflected and unreflected terms.
"""
from flint import arb


def block_afe_bound(lmin, tmin):
    pi = arb.pi()
    if not (lmin >= arb(250).log() and tmin >= 2*pi*250**2/5):
        raise ValueError("low-height AFE domain")
    t = arb(21)/100
    lam = arb(1)/10
    rho = arb(1001)/1000 * (-lmin/5).exp()
    p = 25/tmin * (lmin/5).exp() * (arb(13)/1000*(lmin+2)**2+6)

    def reflected_envelope(d):
        exponent = d*lmin-t*lmin**2/4+lam*d**2/(1-t*lam)
        return 25/tmin*(d**2+arb(501)/100)*exponent.exp()

    near = p*(1+rho) + reflected_envelope(arb(3)/5) + rho*reflected_envelope(arb(4)/5)
    alpha_replacement = arb(1)/500 * (2*pi*250**2/5)/tmin
    return near + alpha_replacement + arb('1e-1000')
