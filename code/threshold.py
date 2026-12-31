"""A stationary 87Rb guide at the nominal inside current of paper III.
Run with Python 3, NumPy and SciPy. All reported errors are numerical checks.
The solver uses hbar = m = g = 1 internally. The inverse takes three frequencies
D_star/h, D_read/h, B_read/h, and the known atomic mass. It does not use either
fitted speed or the assumed transverse confinement.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from functools import lru_cache
from math import pi, sqrt
from typing import NamedTuple
import numpy as np
from scipy.special import roots_legendre
from scipy.optimize import brentq
from scipy.linalg import solve

h = 6.62607015e-34
mass = 1.44316e-25
vg = 4*pi*140*5.3e-9             # nominal g/hbar in m/s
scale = mass*vg**2/h              # S/h in Hz
k0 = 2*pi*mass*vg/h*1.e-6         # inverse micrometers


class Turn(NamedTuple):
    theta: float
    depth: float
    momentum: float
    z: float
    theta_Q: float                # derivative at fixed current
    w: float
    b: float                      # small chiral exponent


def kernel(x):
    return 1/(pi*(1+x*x))


def make_solver(order):
    """Use reflection to solve even and odd systems on the positive half."""
    assert order % 2 == 0
    a, b = roots_legendre(order)
    a, b = a[order//2:], b[order//2:]

    @lru_cache(maxsize=100)
    class Gas:
        def __init__(self, Q):
            self.Q = Q
            t = self.t = Q*a
            w = np.sqrt(Q*b)
            L = kernel(t[:, None]-t)*w[:, None]*w
            H = kernel(t[:, None]+t)*w[:, None]*w

            def dress(matrix, columns):
                rhs = w[:, None]*np.column_stack(columns)
                return solve(np.eye(len(t))-matrix, rhs, assume_a="pos")*w[:, None]

            self.even = dress(L+H, [np.ones_like(t), t*t/2, kernel(t-Q)+kernel(t+Q)])
            self.odd = dress(L-H, [t, kernel(t-Q)-kernel(t+Q)])
            self.n = self.even[:, 0].sum()/pi
            self.d, self.c, self.mu, sp, df = self.evaluate(Q)
            self.r = (sp-df)/2
            self.alpha = 1-4*self.c*self.r

        def evaluate(self, s):
            Q, t = self.Q, self.t
            z, eps, sp = np.array([1, s*s/2, kernel(s-Q)+kernel(s+Q)]) + (kernel(s-t)+kernel(s+t))@self.even
            W, df = np.array([s, kernel(s-Q)-kernel(s+Q)]) + (kernel(s-t)-kernel(s+t))@self.odd
            return z, W/z, eps/z, sp, df

        def at_rapidity(self, s):
            Q, t = self.Q, self.t
            z, u, _, G, E = self.evaluate(s)

            def primitive(y):
                return (np.arctan(s-y)-np.arctan(Q-y))/pi

            p = s-Q+(primitive(t)+primitive(-t))@self.even[:, 0]
            energy = (s-Q)*(s+Q)/2+(primitive(t)-primitive(-t))@self.odd[:, 0]
            A, B = z/self.d, (u*z-p)/(self.d*self.c)
            Us = 1+(u*E-self.c*G)/A
            UQ = (self.c*E-u*G)/A
            sd = (-u/self.c-UQ)/Us
            thq = A*(G-2*self.r*A-E*sd)+B*(E+2*self.r*B-G*sd)
            return Turn((A*A+B*B-1)/2, u*p-energy, p, z, thq, s-Q, (A-B)**2/4)

        def turn(self, j):
            u = j/self.n
            s = brentq(lambda y: self.evaluate(y)[1]-u, 0, self.Q+u+10)
            return self.at_rapidity(s)

    return Gas


def drop(gas, horizon, j):
    return gas.mu-horizon.mu+0.5*((j/gas.n)**2-horizon.c**2)


def invert(Gas, Dstar, Dread, Bread):
    """Illustrative bracket in critical rapidity for the synthetic data."""
    ratio = Dread/Dstar

    def trial(Q):
        g = Gas(Q)
        s = brentq(lambda y: g.at_rapidity(y).theta, Q, Q+3)
        j = g.n*g.evaluate(s)[1]
        q = brentq(lambda y: Gas(y).n*Gas(y).c-j, Q, Q+2)
        gh = Gas(q)
        x = drop(g, gh, j)
        qr = brentq(lambda y: drop(Gas(y), gh, j)-x*ratio, q-3, q)
        predicted = Gas(qr).turn(j).depth*Dstar/x
        return predicted, Dstar/x, j

    Q = brentq(lambda y: trial(y)[0]-Bread, 72., 96., xtol=2.e-8)
    _, S_hz, j = trial(Q)
    return sqrt(h*S_hz/mass), 2*pi*S_hz*j


def run(order):
    Gas = make_solver(order)
    gi = Gas(brentq(lambda y: Gas(y).c*vg-0.25e-3, 52., 53.))
    j = gi.n*1.02e-3/vg
    q = brentq(lambda y: Gas(y).n*Gas(y).c-j, 84., 85.)
    gh = Gas(q)
    Q = brentq(lambda y: Gas(y).turn(j).theta, q-1, q)
    g = Gas(Q)
    u = j/g.n
    x = drop(g, gh, j)
    t = g.turn(j)

    def slope(y):
        gy = Gas(y)
        return gy.c-(j/gy.n)**2/gy.c

    def symmetry(y):
        turn = Gas(y).turn(j)
        return turn.theta-2*turn.b     # XY - 1/2

    Qs = brentq(symmetry, Q, q)
    gs = Gas(Qs)
    ts = gs.turn(j)
    xs = drop(gs, gh, j)

    # Integrate over the small interval to avoid subtracting nearby levels.
    nodes, weights = roots_legendre(6)

    def integrate(f, start, end):
        r = (end-start)/2
        return r*sum(w*f((end+start)/2+r*v) for v, w in zip(nodes, weights))

    x_int = integrate(slope, q, Q)
    dx = integrate(slope, Qs, Q)
    dB = integrate(lambda y: slope(y)*Gas(y).turn(j).z, Qs, Q)
    np.testing.assert_allclose([x_int, dx, dB], [x, x-xs, t.depth-ts.depth], atol=2.e-10)

    def diff(step):
        return (np.array(Gas(Q+step).turn(j)[:2])-np.array(Gas(Q-step).turn(j)[:2]))/(2*step)

    fd = (4*diff(.0005)-diff(.001))/3/slope(Q)
    thx = t.theta_Q/slope(Q)
    np.testing.assert_allclose([thx, t.z], fd, rtol=2.e-7)

    # Independent reading at the first positive drop of Table 7 in III.
    Dread = 0.01
    qr = brentq(lambda y: drop(Gas(y), gh, j)*scale-Dread, q-2, q)
    Bread = Gas(qr).turn(j).depth*scale
    J = j*2*pi*scale
    v_fit, J_fit = invert(Gas, x*scale, Dread, Bread)
    np.testing.assert_allclose([v_fit, J_fit], [vg, J], rtol=1.e-7)
    assert round(Bread, 5) == 0.08332
    assert 0 < xs < x and 0 < ts.depth < t.depth and ts.theta > 0
    assert abs(t.theta) < 1.e-10

    # First-order cancellation of current error at a known second drop.
    def sensitivity(y):
        gy = Gas(y)
        ty = gy.turn(j)
        uy = j/gy.n
        return (gh.c**2-uy**2+drop(gy, gh, j))*ty.z+uy*ty.momentum-ty.depth

    q_opt = brentq(sensitivity, q-5, q-.05)
    x_opt = drop(Gas(q_opt), gh, j)
    b_opt = Gas(q_opt).turn(j).depth
    assert abs(sensitivity(q_opt)) < 1.e-7 and x_opt > x
    results = dict(x_r=x_opt, D_r_over_D_star=x_opt/x, D_r_Hz=x_opt*scale, B_r_Hz=b_opt*scale,
        S_Hz=scale, j=j, J_per_second=J, inside_Q=gi.Q, inside_theta=gi.turn(j).theta, inside_turn_Hz=gi.turn(j).depth*scale,
        q=q, n_h_per_um=gh.n*k0, gamma_h=1/gh.n, c_h_mm_per_s=gh.c*vg*1e3, alpha_h=gh.alpha, d_h=gh.d,
        Q_star=Q, w_star=t.w, n_star_per_um=g.n*k0, gamma_star=1/g.n, u_star_mm_per_s=u*vg*1e3,
        c_star_mm_per_s=g.c*vg*1e3, M_star=u/g.c, D_star_over_S=x, D_star_Hz=x*scale, B_star_Hz=t.depth*scale,
        B_star_over_D_star=t.depth/x, k_star_per_um=t.momentum*k0, wavelength_um=2*pi/(t.momentum*k0),
        distance_over_sqrt_S_over_a=sqrt(x), kappa_times_distance_um_per_s=vg*sqrt((1+gh.alpha)*x)*1e6,
        b_star=t.b, theta_x=thx, B_D=t.z, theta_log_distance=2*x*thx, B_Hz_log_distance=2*x*t.z*scale,
        M_s=j/(gs.n*gs.c), theta_s=ts.theta, D_s_Hz=xs*scale, B_s_Hz=ts.depth*scale,
        D_gap_microHz=dx*scale*1e6, B_gap_microHz=dB*scale*1e6, relative_distance_gap=1-sqrt(xs/x),
        D_read_Hz=Dread, B_read_Hz=Bread, recovered_g_over_hbar_m_per_s=v_fit, recovered_J_per_second=J_fit)
    print("Order", order)
    for k, v in results.items():
        print(f"{k:34s} {v:.12g}")
    return list(results.values())


if __name__ == "__main__":
    low, high = run(1500), run(1800)
    np.testing.assert_allclose(low, high, rtol=5.e-7, atol=1.e-12)
    print("All checks passed.")
