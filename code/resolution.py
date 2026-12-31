"""Numerical checks of the spatial crossover and the six readings.

Synthetic local spectra only. The profile is exactly the pole-cancelled
singular part in Section 7 plus a smooth background. This checks averaging
and inversion, with no simulation of a microscopic gas or a noisy detector.

Run with Python 3, NumPy and SciPy. All energies are in a fixed unit.
"""
from functools import lru_cache
from math import atan2, log, pi
import numpy as np
from scipy.optimize import minimize_scalar


# theta(X)=X, b(X)=BETA, a(X)=1/2+X-BETA, B_I(X)=1+DRIFT*X.
# A(X)=1+X/2, G(X,v)=4+0.3*X-0.1*v. The spatial density (1+0.4*z)/2
# on [-1,1] is deliberately asymmetric.
BETA = 0.04
DRIFT = 0.8


def jump(theta):
    # (1-rho)/theta, continued to theta=0 by the sine quotient.
    return (-pi * np.sin(pi * (theta / 2 - BETA)) * np.sinc(theta / 2)
            / np.cos(pi * (theta - BETA)))


def exprel(t):
    return np.divide(np.expm1(t), t, out=np.ones_like(t), where=t != 0)


@lru_cache(None)
def rule(order):
    return np.polynomial.legendre.leggauss(order)


def spatial(order, xi, drift):
    """Split at either bin boundary where a primitive meets its singularity."""
    cuts = [-1., 1.]
    if drift:
        cuts.extend(z for z in ((1-xi)/drift, (-1-xi)/drift) if -1 < z < 1)
    cuts.sort()
    t, w = rule(order)
    zz, weights = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        z = (a+b)/2 + t*(b-a)/2
        zz.append(z)
        weights.append(w*(b-a)/2 * (1+0.4*z)/2)
    return np.concatenate(zz), np.concatenate(weights)


def primitive(t, sigma, theta):
    """Integral in y from 0 to t of the singular part at v=sigma*y."""
    ln = np.log(np.where(t != 0, np.abs(t), 1.)) + log(sigma)
    u = theta*ln
    return t*(1-ln*exprel(u) + jump(theta)*(t > 0)*np.exp(u))/(1+theta)


def bin_trace(x, ell, sigma, xi, drift, order):
    """Average at a bin center xi*sigma, with drift in bin units."""
    z, weights = spatial(order, xi, drift)
    y = x + ell*z
    t = xi + drift*z
    value = (primitive(t+1, sigma, y) - primitive(t-1, sigma, y))/2
    return weights @ (4 + 0.3*y - 0.1*sigma*t + (1+y/2)*value)


def crossover(power, lam, aligned, order):
    """Return height, contrast, and both limiting values at xi=1."""
    sigma = 2.**(-power)
    length = power*log(2)
    x = lam/length
    drift, r = (0., 0.5) if aligned else (DRIFT, 0.)
    ell = r/length if aligned else sigma
    vals = [bin_trace(x, ell, sigma, u, drift, order) for u in (0., 1.)]

    def limiting_integral(u):
        z, wt = spatial(order, u, drift)
        s = lam + r*z
        t = u + drift*z
        # The limiting critical kernel is -log|y| + pi*tan(pi*b)*1_(y>0).
        def anti(v):
            return v*(1-np.log(np.where(v != 0, np.abs(v), 1.))
                      + pi*np.tan(pi*BETA)*(v > 0))
        return wt @ (np.exp(-s)*(anti(t+1)-anti(t-1))/2)

    z, wt = spatial(order, 0., 0.)
    hlim = wt @ exprel(-lam-r*z)
    clim = limiting_integral(1.) - limiting_integral(0.)
    return np.array([vals[0]/length, vals[1]-vals[0], hlim, clim])


def wings(power, x, order):
    """Locate a binned maximum and infer theta and b at one resolution."""
    sigma = 2.**(-power)
    ell = sigma
    tau = (2+DRIFT)*sigma
    w = np.sqrt(tau)

    def peak(xi):
        return bin_trace(x, ell, sigma, xi, DRIFT, order)

    # Locate the highest grid sample and refine between neighboring samples.
    grid = np.linspace(-3., 3., 61)
    index = np.argmax([peak(u) for u in grid])
    assert 0 < index < len(grid)-1
    fit = minimize_scalar(lambda t: -peak(t), method='bounded',
                          bounds=(grid[index-1], grid[index+1]),
                          options={'xatol': 1.e-10})
    assert fit.success
    center = fit.x*sigma

    # Off-center bins use direct quadrature to avoid subtracting two
    # large values of a primitive at nearly equal arguments.
    z, weights = spatial(order, 0., 0.)
    t, wt = rule(12)
    y = x + ell*z[:, None]
    def trace(offset):
        v = center + offset + DRIFT*ell*z[:, None] + sigma*t
        ln = np.log(np.abs(v))
        u = y*ln
        value = -ln*exprel(u) + jump(y)*(v > 0)*np.exp(u)
        return weights @ ((4+0.3*y-0.1*v+(1+y/2)*value) @ (wt/2))

    vals = {k: trace(k*w) for k in (-4, -2, -1, 1, 2, 4)}
    def even(k):
        return vals[k]+vals[-k]-vals[2*k]-vals[-2*k]
    odd = 2*(vals[1]-vals[-1])-(vals[2]-vals[-2])
    assert even(1) > 0
    q = even(2)/even(1)
    r = odd/even(1)
    theta = log(q)/log(2)
    # Use a removable expression for cot(pi*a).
    f = -log(2)*exprel(theta*log(2))/(2-q)
    cot = (-np.tan(pi*theta/2) - 2*r*f/((1-r*theta*f)*pi*np.sinc(theta)))
    a = atan2(1., cot)/pi
    b = 0.5+theta-a
    return np.array([fit.x, theta, b])


def run():
    print('Synthetic spectra; asymmetric spatial weight; no added noise.')
    print('Crossover at xi=1; sigma=2^(-k), X=lambda/log(1/sigma).')
    print('mode   lambda   k     height/L   contrast  height limit  contrast limit')
    change = 0.
    for aligned in (False, True):
        for lam in (-0.45, 0., 0.45):
            for power in (16, 64, 256, 1024):
                row = crossover(power, lam, aligned, 128)
                old = crossover(power, lam, aligned, 64)
                change = max(change, np.max(np.abs(row-old)))
                mode = 'align' if aligned else 'raw'
                print(f'{mode:5} {lam:7.2f} {power:4d}', *[f'{a:12.8f}' for a in row])
            assert abs(row[0]-row[2]) < 0.012 and abs(row[1]-row[3]) < 0.005
    print(f'Maximum crossover change, 64 to 128 nodes per piece: {change:.3g}')
    print('Six readings; ell=sigma, w=sqrt(2.8*sigma), b=0.04.')
    print('theta    k   center/sigma    recovered theta   recovered b')
    change = 0.
    for x in (-0.08, 0., 0.08):
        for power in (12, 20, 28, 36):
            row = wings(power, x, 128)
            old = wings(power, x, 64)
            change = max(change, np.max(np.abs(row[1:]-old[1:])))
            print(f'{x:5.2f} {power:4d} {row[0]:14.8f} {row[1]:17.10f} {row[2]:14.10f}')
        assert abs(row[1]-x) < 1.e-4 and abs(row[2]-BETA) < 1.e-4
    print(f'Maximum inferred parameter change, 64 to 128 nodes per piece: {change:.3g}')
    print('All checks passed.')


if __name__ == '__main__':
    run()
