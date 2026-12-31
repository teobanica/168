"""Numerical checks for the two spectral landmarks and the phase inverse.
Run python3 phase.py next to threshold.py, with numpy, scipy and mpmath.
The gamma laws in the last test are positive model spectra, not LL data.
All tolerances are numerical checks, not interval certificates.
"""
from threshold import make_solver, drop
from math import sin, cos, pi, sqrt
from scipy.optimize import brentq
from scipy.special import roots_legendre
import numpy as np
import mpmath as mp


def edge(degree):
    # Derivatives of H at zero from the Bernoulli recursion of III and IV.
    coeff = [(2*mp.pi)**k*mp.bernoulli(k+1)/(k+1) for k in range(degree+1)]
    deriv = [mp.mpf(1)]
    for k in range(1, degree+1):
        deriv.append(-mp.fsum(coeff[i]*deriv[k-i] for i in range(1, k+1))/k)

    def primitive(w, order):
        return mp.fsum(d*w**(k+order)/mp.factorial(k+order)
                       for k, d in enumerate(deriv) if k+order >= 0)

    w = mp.findroot(lambda x: primitive(x, 0) - 1/mp.sqrt(2),
                    (mp.mpf('.66'), mp.mpf('.67')))
    Hp, H, T, I = [primitive(w, i) for i in (-1, 0, 1, 2)]
    nu = T/H
    kappa = -8*H*Hp/(3*nu*(1-nu*Hp/H))
    C = T*T/(32*kappa)
    x = 3*nu*nu/8
    return dict(w0=w, Hprime=Hp, T0=T, I0=I, nu0=nu, b0=3*nu/4, x_infinity=x,
                kappa=kappa, C=C, depth_gap=C*mp.sqrt(mp.pi/2),
                distance_gap=C/(2*mp.sqrt(x)), phase_gap=mp.pi*T*T/64,
                depth=3*mp.sqrt(mp.pi)*(nu*T-I)/4)


def check_constants():
    mp.mp.dps = 65
    a, b = edge(220), edge(300)
    err = max(abs(a[key]-b[key]) for key in a)
    assert err < mp.mpf('1e-35')
    print("Bernoulli recursion, degrees 220 and 300 at 65 digits")
    print("Maximum absolute change", mp.nstr(err, 5))
    for k, x in b.items():
        print(f"{k:16s} {mp.nstr(x, 30)}")


def invert(Gas, D, B, phi):
    # Solve for Q at fixed phase, using the primitive formulas in threshold.py.
    # The brackets are for these examples only. Use hbar=m=1 for the scale.
    def trial(Q):
        g = Gas(Q)

        def difference(s):
            t = g.at_rapidity(s)
            return pi*(t.theta/2-t.b)-phi

        s = brentq(difference, Q, Q+20)
        j = g.n*g.evaluate(s)[1]
        q = brentq(lambda y: Gas(y).n*Gas(y).c-j, Q, Q+20)
        x = drop(g, Gas(q), j)
        return g.at_rapidity(s).depth/x, x, j

    Q = brentq(lambda y: trial(y)[0]-B/D, .2, 2.5)
    _, x, j = trial(Q)
    S = D/x
    return Q, sqrt(S), S*j


def check_inverse():
    # Generate independent input by integrating u Z - W in rapidity.
    # For B=dY integrate both endpoint columns to infinity, without P.
    make_data, recover = make_solver(96), make_solver(64)
    t, omega = roots_legendre(40)
    j = current(make_data)
    q = brentq(lambda y: make_data(y).n*make_data(y).c-j, 1, 2)
    S = 1.7
    print("\nPhase inverse: forward 96 nodes, inverse 64 nodes, S=1.7, hbar=m=1")
    print("Target g, J", "%.13g %.13g" % (sqrt(S), S*j))
    print("Q    D              B_I            phi            recovered g     recovered J    max relative error")
    for Q in (.7, 1., 1.2):
        g = make_data(Q)
        u = j/g.n
        s = brentq(lambda y: g.evaluate(y)[1]-u, Q, Q+10)

        def work(y):
            z, U = g.evaluate(y)[:2]
            return z*(u-U)

        B = S*(s-Q)/2*sum(w*work(Q+(s-Q)*(1+v)/2) for v, w in zip(t, omega))
        D = S*drop(g, make_data(q), j)

        def tail(y):
            return .5-np.arctan(y)/pi

        col = tail(s-Q)+tail(s+Q)+(tail(s-g.t)+tail(s+g.t))@g.even[:, 2]
        phi = pi*(g.evaluate(s)[0]*col/g.d-.5)/2
        Qfit, gfit, Jfit = invert(recover, D, B, phi)
        error = max(abs(Qfit/Q-1), abs(gfit/sqrt(S)-1), abs(Jfit/(S*j)-1))
        print(f"{Q:3.1f} {D:14.11f} {B:14.11f} {phi:14.11f} {gfit:14.11f} {Jfit:14.11f} {error:.2e}")
        assert error < 1.e-9


def current(Gas):
    # The stationary flow has its logarithmic point at Q=1.
    g = Gas(1.)
    s = brentq(lambda y: g.at_rapidity(y).theta, 1., 3.)
    return g.n*g.evaluate(s)[1]


def signal(Gas, j, nodes, tau):
    # Take Q(X)=1-X around X=0, fix j and use the exact gas turn and exponents.
    # The spatial weight 3(1+2y^2)/10 has integral 1. Its transforms at
    # 1.8 and 3.6 have opposite signs. The inverse never uses these factors.
    g0 = Gas(1.)
    t0 = g0.turn(j)
    slope = t0.z*((j/g0.n)**2/g0.c-g0.c)
    ell, sigma = 1.8/(slope*tau), .4/tau
    y, omega = roots_legendre(nodes)
    X = ell*y
    weight = omega*3*(1+2*y*y)/10
    turns = [Gas(1-x).turn(j) for x in X]
    depth = np.array([t.depth for t in turns])
    b = np.array([t.b for t in turns])
    a = .5 + np.array([t.theta for t in turns])-b

    def transform(t):
        # A positive model line: signed energy is -depth plus the difference
        # of independent gamma variates of shapes b+1/2, a and scales 1.3, .7.
        # Its time power and phase are exactly the ones used in the theorem.
        # Differentiate at fixed ell, sigma, using the same spatial nodes.
        plus, minus = 1+1.3j*t, 1-.7j*t
        z = weight*(1+X/2)*np.exp(1j*t*depth)*plus**(-b-.5)*minus**(-a)
        dz = z*(1j*depth-1.3j*(b+.5)/plus+.7j*a/minus)
        r = sigma*t
        h = sin(r)/r
        return h*z.sum(), h*dz.sum()+(cos(r)-h)/t*z.sum()

    Z, derivative = transform(tau)
    W = transform(2*tau)[0]
    phase = .5*np.angle((Z**2/W)**2)
    B = (derivative/Z).imag
    return np.array([phase, B]), np.angle(Z**2/W)


def check_modes():
    Gas = make_solver(64)
    j = current(Gas)
    t0 = Gas(1.).turn(j)
    true = np.array([pi*(t0.theta/2-t0.b), t0.depth])
    print("\nTwo modes in the gamma model: Q(X)=1-X, j=%.13g" % j)
    print("Target phase and depth %.13g %.13g" % tuple(true))
    print("tau   absolute phase error   absolute depth error   phase before squaring")
    for tau in (100, 300, 1000, 3000, 10000):
        a, _ = signal(Gas, j, 32, tau)
        b, raw = signal(Gas, j, 64, tau)
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0.)
        e = abs(b-true)
        print(f"{tau:5d} {e[0]:21.10e} {e[1]:22.10e} {raw:22.10f}")
        assert abs(raw-true[0]) > 2.5
        assert e[0] < 30/tau and e[1] < 30/tau**2


if __name__ == "__main__":
    check_constants()
    check_inverse()
    check_modes()
    print("All checks passed.")
