"""Cross-check the stationary point calculation in Section 5.

Use Q to parameterize the curve of minima and vary Q and j independently
at each sample. Finite differences check signs and the factorization of
the curvature. All results are in dimensionless units and floating point.
"""
from threshold import make_solver
from math import sqrt
from scipy.optimize import brentq
import numpy as np


def data(gas, j):
    turn = gas.turn(j)
    z, u, _, G, E = gas.evaluate(gas.Q + turn.w)
    c, A = gas.c, z / gas.d
    M, v = u / c, (z*u - turn.momentum) / (c*z)
    rho, sigma = c*G/A, c*E/A
    L = 2*c*gas.r*(1 - v*v)
    Us = 1 - rho + M*sigma
    K = ((1 + M*v)*(rho*(1 - rho) + sigma**2)
         + (M*(1 - L) + v)*sigma) / ((1 - rho)*L)
    C = A*A*(1 - rho)*L / Us
    return np.array([turn.theta_Q, K, C, A, turn.theta])


def derivative(fun, step):
    """Fourth order centered derivative using two step sizes."""
    def central(h):
        return (fun(h) - fun(-h))/(2*h)
    return (4*central(step/2) - central(step))/3


def check(Q, order):
    Gas = make_solver(order)
    g = Gas(Q)
    s = brentq(lambda y: g.at_rapidity(y).theta_Q, Q,
               Q + 30 + 10*Q + 1/sqrt(Q), xtol=2e-14)
    c, j = g.c, g.n*g.evaluate(s)[1]
    fq, K, C, A, f = data(g, j)
    dq = derivative(lambda h: data(Gas(Q + h*c), j), 1e-4)
    dj = derivative(lambda h: data(g, j*(1 + h)), 1e-4)
    curv = c*dq[0]/A**2              # c^2 f_QQ / A^2
    mixed = c*dj[0]/A**2             # c j f_Qj / A^2
    eta = -c*mixed/(Q*curv)          # j Q_min'(j) / Q
    errors = abs(K - 1), abs(C*dq[1]/(c*dq[0]) - 1), abs(C*dj[1]/(c*dj[0]) - 1)
    assert s > 2 and s - Q > 1 and -0.5 < f < 0
    assert curv > 0 and mixed < 0 and dq[1] > 0 and dj[1] < 0
    assert max(errors) < 1e-7
    print(f"{Q:6g} {s:11.6f} {j:14.7g} {-f:12.7g} {curv:12.7g} "
          f"{mixed:12.7g} {eta:10.7f} {max(errors):10.3g}")


if __name__ == "__main__":
    for order in (384, 512):
        print(f"order {order}")
        print("     Q           s              j         zeta    curvature        mixed        eta  max error")
        for Q in (0.01, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20):
            check(Q, order)
