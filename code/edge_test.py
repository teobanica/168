"""Sharp aperture test adapted from Claude's independent report.

Compare the two ratios of Section 9 for explicit varying local spectra.
This is a numerical quadrature check, independent of the gas solver.
Run with Python 3 and NumPy.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss

ell = 0.12


def model(y, v, theta0, b0):
    """Leading profile plus a smooth background and a subleading power."""
    theta = theta0 + 0.15*y + 0.25*y*y
    b = b0 + 0.1*y
    a = theta + 0.5 - b
    assert np.all((abs(theta) <= 1/8) & (b > 0) & (a > b))
    assert np.all(np.sqrt(a) + np.sqrt(b) < 1)
    amplitude = 1 + 0.7*y
    logv = np.log(abs(v))
    x = theta*logv
    quotient = np.divide(np.expm1(x), x, out=np.ones_like(x), where=(x != 0))
    # Write H=(1-rho)/theta without cancellation through theta=0.
    H = -np.pi*np.sinc(theta/2)*np.sin(np.pi*(theta/2-b))/np.sin(np.pi*a)
    power = np.exp(x)
    return (amplitude*(-logv*quotient + H*(v > 0)*power)
            + 3 + y + 0.4*v + 0.8*abs(v)*power*(1 + 0.5*np.sign(v)))


def panels(lo, hi, rule, cutoff):
    """Gauss-Legendre on dyadic panels toward the small endpoint."""
    edges = [hi]
    while edges[-1]/2 > max(lo, cutoff):
        edges.append(edges[-1]/2)
    edges.append(lo)
    edges = np.asarray(edges)
    mid = 0.5*(edges[:-1] + edges[1:])
    half = 0.5*(edges[:-1] - edges[1:])
    nodes, weights = rule
    return ((mid[:, None] + half[:, None]*nodes).ravel(),
            (half[:, None]*weights).ravel())


def average(v, theta0, b0, rule):
    # Solve v + 0.9 Y + 1.1 Y^2 = 0 near zero without cancellation.
    root = -2*v/(0.9 + np.sqrt(0.81 - 4.4*v))
    assert root < ell

    def segment(sign, lo, hi):
        t, weights = panels(lo, hi, rule, 1.e-22)
        offset = sign*t
        y = root + offset
        local_v = offset*(0.9 + 1.1*(y + root))
        return np.sum(weights*model(y, local_v, theta0, b0))

    total = segment(1, max(-root, 0), ell-root)
    if root > 0:
        total += segment(-1, 0, root)
    return total/ell


def ratios(r, theta0, b0, spatial, energy):
    p = {}
    for m in (1, 2, 4):
        t, weights = panels(0, 1, energy, 2.**-26)
        p[m] = np.array([np.sum(weights*[average(sign*m*r*y, theta0, b0, spatial)
                                          for y in t]) for sign in (1, -1)])
    slope = {m: (p[m][0]-p[m][1])/(m*r) for m in p}
    u = slope[2]-slope[1]
    return np.array([(slope[4]-slope[2])/u, (sum(p[2])-sum(p[1]))/(r*u)])


def run(spatial_order, energy_order):
    spatial, energy = leggauss(spatial_order), leggauss(energy_order)
    print("Spatial and energy orders", spatial_order, energy_order)
    print("Each pair gives U(2r)/U(r) and V(r)/U(r).")
    values = []
    for theta0, b0 in ((0.1, 0.03), (0., 0.04), (-0.1, 0.02)):
        a0 = theta0 + 0.5 - b0
        rho = np.cos(np.pi*b0)/np.sin(np.pi*a0)
        target = ((rho-1)/(rho+1)*(2**(1+theta0)-1)/(2**theta0-1)
                  if theta0 else -np.pi*np.tan(np.pi*b0)/(2*np.log(2)))
        print("theta=%g b=%g limits %.7f %.7f" % (theta0, b0, 2**theta0, target))
        for k in (6, 9, 12, 15):
            pair = ratios(2.**-k, theta0, b0, spatial, energy)
            print("  r=2^-%d %.7f %.7f" % (k, *pair))
            values.append(pair)
        assert abs(pair[0]-2**theta0) < 0.00015 and abs(pair[1]-target) < 0.01
    return np.asarray(values)


if __name__ == "__main__":
    coarse = run(32, 8)
    fine = run(40, 10)
    change = np.max(abs(fine-coarse))
    print("Largest absolute change between quadratures %.3g" % change)
    assert change < 1.e-7
