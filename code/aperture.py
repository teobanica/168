"""Check the bin contrast in a solvable model with a fixed rectangular aperture.
This checks the averaging identity only. No microscopic gas response is assumed.
Run with standard Python 3.
"""
from math import log, expm1, tan, pi


def primitive2(y, theta, jump):
    # Second primitive of (1-|y|^theta)/theta + jump*1_{y>0}*|y|^theta.
    # At theta=0 use -log|y| + jump*1_{y>0}.
    if not y:
        return 0.
    m = log(abs(y))
    if theta == 0:
        value = (1.5-m)/2
    else:
        value = (1.5 + theta/2 - expm1(theta*m)/theta)/((1+theta)*(2+theta))
    if y > 0:
        value += jump*y**theta/((1+theta)*(2+theta))
    return y*y*value


def test(theta):
    # The local turn drifts by y, 0 <= y <= 1. Each bin is integrated exactly.
    jump = pi*tan(.04*pi)

    def integral(v):
        return primitive2(v+1, theta, jump)-primitive2(v, theta, jump)

    def slope(sigma):
        return (integral(sigma)-2*integral(0)+integral(-sigma))/sigma**2

    def change(sigma):
        return slope(2*sigma)-slope(sigma)

    def total(r):
        return (integral(r)-integral(-r))/r

    def asymmetry(r):
        return (total(2*r)-total(r))/(r*change(r))

    rho = 1-theta*jump
    target = (rho-1)/(rho+1)*(2**(1+theta)-1)/(2**theta-1) if theta else -jump/(2*log(2))
    print("theta", theta, "targets", 2**theta, target)
    for k in (3, 5, 7, 9, 11, 13):
        s = 2.**(-k)
        ratio = change(2*s)/change(s)
        print(f"  sigma={s:.10f}  ratio={ratio:.10f}  asymmetry={asymmetry(s):.10f}")
    assert abs(asymmetry(s)-target) < .001
    assert abs(ratio-2**theta) < 1.e-4
    if theta == 0:
        assert abs(change(s)-log(2)) < 1.e-5


if __name__ == "__main__":
    for power in (.12, 0., -.12):
        test(power)
    print("All checks passed.")
