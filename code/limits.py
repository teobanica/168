"""Numerical checks of two drop questions in Section 6, using threshold.py."""
from threshold import make_solver, drop
from scipy.optimize import brentq
import numpy as np
import mpmath as mp


def limits(dps, method):
    """Invert the Laplace transform of III and of its two primitives."""
    with mp.workdps(dps):
        def transform(s):
            b = s/(2*mp.pi)
            return mp.exp(b*(mp.log(b)-1))/(mp.sqrt(s)*mp.gamma(1+b))

        def primitive(w, r=0):
            return mp.invertlaplace(lambda s: transform(s)/s**r, w, method=method)

        def level(w):
            H, T, I = (primitive(w, r) for r in range(3))
            return 2*T*T-5*I*H

        w = mp.findroot(level, (mp.mpf('1.45'), mp.mpf('1.55')))
        nu = primitive(w, 1)/primitive(w)
        xr = 3*nu**2/8
        w0 = mp.findroot(lambda x: primitive(x)-1/mp.sqrt(2),
                         (mp.mpf('0.66'), mp.mpf('0.67')))
        xs = 3*primitive(w0, 1)**2/4
        return [w, nu, xr, xs, xr/xs]


def sample(j, scale):
    """Use implicit differentiation of theta(Q,j)=0 at fixed current j."""
    order = max(96, 2*int(scale*j**(1/3)))
    Gas = make_solver(order)
    q = brentq(lambda y: Gas(y).n*Gas(y).c-j, 1e-6, 3*j**(1/3)+0.21)
    Q = brentq(lambda y: Gas(y).turn(j).theta, min(q/100, j*j), q,
               xtol=2e-15, rtol=2e-15)
    g, h = Gas(Q), Gas(q)
    t = g.turn(j)
    z, u, _, G, E = g.evaluate(Q+t.w)
    A, B = z/g.d, (u*z-t.momentum)/(g.d*g.c)
    Us = 1+(u*E-g.c*G)/A
    jQprime = u*(A*E+B*G)/(Us*t.theta_Q)
    x = drop(g, h, j)
    chi = (u*u-h.c**2+(g.c-u*u/g.c)*jQprime)/x
    return x, chi


if __name__ == "__main__":
    mp.mp.dps = 45
    a = limits(28, "talbot")
    b = limits(38, "cohen")
    print("Inverse transforms, Talbot (28 digits) and Cohen (38 digits)")
    for name, lo, hi in zip(["w", "nu", "x_r", "x_star", "ratio"], a, b):
        print(name, mp.nstr(lo, 20), mp.nstr(hi, 20))
        assert abs(lo-hi) < mp.mpf('1e-18')
    js = np.geomspace(1e-3, 1e4, 29)
    y1, y2 = (np.array([sample(j, s) for j in js]) for s in (16, 20))
    print("j           x_star          chi")
    for j, (x, chi) in zip(js, y2):
        print(f"{j:10.4g} {x:15.9g} {chi:15.9g}")
    print("Largest change in chi", "%.3g" % max(abs(y2[:, 1]-y1[:, 1])))
    secants = np.diff(np.log(y2[:, 0]))/np.diff(np.log(js))
    print("Logarithmic secants", "%.9g %.9g" % (min(secants), max(secants)))
    assert np.all(y2[:, 1] < 0) and np.all(secants < 0)
    assert max(abs(y2[:, 1]-y1[:, 1])) < 2e-6
