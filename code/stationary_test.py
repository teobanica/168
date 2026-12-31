"""Stationary point test adapted from Claude's independent report.

Section 11 with explicit gamma differences and a varying drift.
Run with Python 3, NumPy and SciPy. This tests asymptotic formulas
on prescribed local spectra, independently of the gas solver.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import gamma


def bump(x):
    """Unnormalized bump on the open interval (-1/2,1/2), zero outside."""
    return np.exp(1 - 1/(1-4*x*x)) if abs(x) < 0.5 else 0.


normalization = quad(bump, -0.5, 0.5, epsabs=1.e-13, epsrel=1.e-13)[0]
scale1, scale2 = 1.3, 0.7
times = (100, 1000, 10000, 100000, 1000000)
cases = ((2, 1, -0.4, 0.01), (2, -1, -0.4, 0.01),
         (3, 1, -0.42, 0.01), (3, 1, -1/3, 0.02),
         (4, 1, -0.4, 0.01), (4, -1, -0.4, 0.01), (5, 1, -0.4, 0.01))


def transform(t, k, beta, theta0, b0, rule):
    """Composite Gauss-Legendre on the spatial support, in batches."""
    nodes, weights = rule
    count = 4000 + int(t/3)
    half = 0.5/count
    value = 0j
    for start in range(0, count, 8192):
        mid = (np.arange(start, min(start+8192, count))+0.5)/count - 0.5
        x = (mid[:, None]+half*nodes).ravel()
        w = np.exp(1-1/(1-4*x*x))/normalization
        theta = theta0 + 0.08*x + 0.04*x*x
        b = b0 + 0.01*x
        a = theta + 0.5 - b
        assert np.all((b > 0) & (a > b))
        assert np.all(np.sqrt(a)+np.sqrt(b) < 1)
        drift = beta*x**k*(1 + 0.4*x)
        local = (1+1j*scale1*t)**(-0.5-b)*(1-1j*scale2*t)**(-a)
        integrand = w*(1+0.3*x)*np.exp(1j*t*drift)*local
        value += np.sum(integrand.reshape(-1, len(nodes))*weights)*half
    return value


def run(order):
    rule = leggauss(order)
    values = []
    print("Gauss-Legendre order", order)
    print("t =", *times)
    print("Pairs give t^(1+Theta)*|Rhat|/A0 and phase error in radians.")
    for k, beta, theta0, b0 in cases:
        a0 = theta0 + 0.5 - b0
        amplitude = scale1**(-0.5-b0)*scale2**(-a0)
        phi = np.pi*(theta0/2-b0)
        angle = np.pi/(2*k)
        factor = (np.exp(1j*np.sign(beta)*angle) if k % 2 == 0 else np.cos(angle))
        C = 2*gamma(1+1/k)*abs(beta)**(-1/k)*factor
        Theta = theta0 + 1/k
        leading = C*amplitude*np.exp(1j*phi)/normalization
        row = np.array([transform(t, k, beta, theta0, b0, rule)*t**(1+Theta)/leading
                        for t in times])
        print("k=%d beta=%d Theta=%.6f" % (k, beta, Theta),
              *["%.6f/%+.6f" % (abs(z), np.angle(z)) for z in row])
        values.append(row)
    return np.asarray(values)


if __name__ == "__main__":
    coarse, fine = run(8), run(10)
    change = np.max(abs(fine-coarse))
    print("Largest absolute change of normalized complex values %.3g" % change)
    print("At t=10^6 maximum modulus error %.6g, maximum phase error %.6g"
          % (np.max(abs(abs(fine[:, -1])-1)), np.max(abs(np.angle(fine[:, -1])))))
    assert change < 1.e-7
    assert np.max(abs(fine[:, -1]-1)) < 0.1
