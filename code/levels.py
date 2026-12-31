"""Numerical illustrations for stationary points of order k in the guide.

Run python3 levels.py with threshold.py, NumPy and SciPy.
Use python3 levels.py --plot ../levels-plot.tex for the two TikZ panels.
The search and curvature check are numerical, without interval certificates.
"""
from threshold import make_solver
from argparse import ArgumentParser
from math import pi, sqrt
from pathlib import Path
from typing import NamedTuple
import numpy as np
from scipy.optimize import brentq, minimize_scalar


class Result(NamedTuple):
    Qk: float
    Qmin: float
    jmin: float
    smin: float
    curvature: float


def level(Gas, k):
    """Return Q_k and the current, its total derivative and the rapidity."""
    Qk = brentq(lambda Q: (1-2/k)*Gas(Q).d**2-1, 1.e-6, 2., xtol=2.e-15)

    def evaluate(Q):
        g = Gas(Q)
        assert Q > Qk

        def residual(s):
            return g.at_rapidity(s).theta + 1/k

        end = Q + 2
        while residual(end) > 0:
            end = Q + 2*(end-Q)
        s = brentq(residual, Q, end, xtol=5.e-15)
        turn = g.at_rapidity(s)
        z, u, _, sp, df = g.evaluate(s)
        A, B = z/g.d, (u*z-turn.momentum)/(g.d*g.c)
        U_s = 1+(u*df-g.c*sp)/A
        theta_s = -A*df-B*sp
        # Implicit differentiation of theta(Q,f_k(Q)) = -1/k.
        # The field theta_Q in Turn holds the current fixed.
        slope = -g.n*U_s*turn.theta_Q/theta_s
        assert abs(turn.theta + 1/k) < 2.e-12
        return g.n*u, slope, s

    return Qk, evaluate


def search(Gas, k):
    Qk, evaluate = level(Gas, k)
    # Scan from 1.001 Q_k to 5 in coordinates logarithmic in Q-Q_k.
    grid = Qk + np.geomspace(.001*Qk, 5-Qk, 121)
    slopes = np.array([evaluate(q)[1] for q in grid])
    changes = np.flatnonzero(slopes[:-1]*slopes[1:] < 0)
    assert len(changes) == 1 and slopes[0] < 0 < slopes[-1]
    i = changes[0]
    Q = brentq(lambda q: evaluate(q)[1], grid[i], grid[i+1], xtol=5.e-15)
    j, slope, s = evaluate(Q)
    # Compare with direct scalar minimization on the entire search interval.
    test = minimize_scalar(lambda q: evaluate(q)[0], bounds=(grid[0], grid[-1]),
                           method="bounded", options={"xatol": 1.e-13})
    assert test.success and abs(test.x/Q-1) < 2.e-6
    assert abs(test.fun/j-1) < 1.e-10 and abs(slope)*Q/j < 1.e-9

    # Check the slope formula against differences of the current at two
    # interior points. Compute the curvature by two centered stencils.
    for q in ((Qk+Q)/2, 1.5*Q):
        h = q*1.e-5
        diff = (evaluate(q+h)[0]-evaluate(q-h)[0])/(2*h)
        np.testing.assert_allclose(diff, evaluate(q)[1], rtol=2.e-7)

    def curvature(h):
        return (evaluate(Q+h)[1]-evaluate(Q-h)[1])/(2*h)

    a, b = curvature(Q*1.e-4), curvature(Q*5.e-5)
    assert b > 0 and abs(a/b-1) < 1.e-5
    return Result(Qk, Q, j, s, (4*b-a)/3)


def examples(order):
    Gas = make_solver(order)
    print("Gauss-Legendre order", order)
    print(" k          Q_k           Qmin           jmin           smin           f''(Qmin)     scaled jmin")
    values = {}
    for k in (3, 4, 5, 6, 8, 10, 20, 50):
        row = search(Gas, k)
        values[k] = row
        print(f"{k:2d}", " ".join(f"{x:14.10f}" for x in row),
              f"{pi*sqrt(k/2)*row.jmin:14.10f}")
    q, f = level(Gas, 3)
    mid = values[3].Qmin
    endpoints = [brentq(lambda y: f(y)[0]-12, a, b)
                 for a, b in ((1.001*q, mid), (mid, 4.))]
    print("At k=3 and j=12 the two roots in the plot are", *[f"{x:.11f}" for x in endpoints])
    return Gas, values, endpoints


def plot(path, Gas, values, endpoints):
    """Write a TikZ fragment without a preamble, caption or external data."""
    lines = [r"\begin{tikzpicture}[x=1cm,y=1cm,>=stealth,font=\small,line join=round,line cap=round]"]
    add = lines.append
    height = 3.80

    def xy(x, y):
        return f"({x:.5f},{y:.5f})"

    def segment(a, b, style):
        add(r"\draw[" + style + "] " + xy(*a) + " to " + xy(*b) + ";")

    def label(x, y, text, style=""):
        add(r"\node[inner sep=1pt," + style + "] at " + xy(x, y) + "{$" + text + "$};")

    def dot(pt, color):
        add(r"\filldraw[fill=" + color + ",draw=white,line width=.65pt] " + xy(*pt) + " circle (2.1pt);")

    def axes(left, right, bottom, top, xticks, yticks, xlabel, ylabel, width):
        X = lambda x: width*(x-left)/(right-left)
        Y = lambda y: height*(y-bottom)/(top-bottom)
        for t in yticks:
            segment((0, Y(t)), (width, Y(t)), "black!10,line width=.32pt")
            segment((0, Y(t)), (-.055, Y(t)), "black!70")
            label(-.105, Y(t), f"{t:g}", "anchor=east")
        for t in xticks:
            segment((X(t), 0), (X(t), -.055), "black!70")
            label(X(t), -.09, f"{t:g}", "anchor=north")
        segment((0, 0), (width+.13, 0), "->,black!72")
        segment((0, 0), (0, height+.13), "->,black!72")
        label(width+.20, 0, xlabel, "anchor=west")
        label(-.06, height+.38, ylabel, "anchor=west")
        return X, Y

    def points(X, Y, fun, lo, hi, count=100):
        return " ".join(xy(X(x), Y(fun(x))) for x in np.linspace(lo, hi, count))

    X, Y = axes(1.05, 3.05, 5.5, 18.5, (1.2, 1.6, 2, 2.4, 2.8), (6, 9, 12, 15, 18),
                "Q", "f_3(Q)", 6.15)
    Qk, f = level(Gas, 3)
    a, b = endpoints
    F = lambda x: f(x)[0]
    left = brentq(lambda x: F(x)-18.5, 1.001*Qk, a)
    q0, j0 = values[3].Qmin, values[3].jmin
    curve = points(X, Y, F, a, b, 72)
    add(r"\fill[sea!13] plot coordinates {" + curve + "} to cycle;")
    segment((0, Y(12)), (X(3.05), Y(12)), "berry,densely dashed,line width=.9pt")
    for x in (a, b):
        segment((X(x), 0), (X(x), Y(12)), "berry!65,densely dotted,line width=.7pt")
    full = points(X, Y, F, left, a, 34) + " " + curve + " " + points(X, Y, F, b, 3.05, 30)
    add(r"\draw[sea,line width=1.25pt] plot coordinates {" + full + "};")
    for x in (a, b):
        dot((X(x), Y(12)), "berry")
    dot((X(q0), Y(j0)), "night")
    label(X(q0), Y(j0)-.12, "j_3", "night,anchor=north")
    label(X(3.04), Y(12)-.11, "j=12", "berry,anchor=north east")
    add(r"\begin{scope}[xshift=8cm]")
    X, Y = axes(.92, 3.47, .77, 3.36, (1, 1.5, 2, 2.5, 3), (1, 1.5, 2, 2.5, 3),
                "y", r"\pi\sqrt{k/2}\,f_k(Q_k y)", 6.27)
    for k, color in ((10, "berry"), (20, "gold"), (50, "sea"), (None, "night")):
        if k is None:
            fun = lambda y: y/(2*sqrt(y-1))
            xm, legend, style = 2., r"\infty", "night,densely dashed,line width=1pt"
        else:
            q, f = level(Gas, k)
            fun = lambda y: pi*sqrt(k/2)*f(q*y)[0]
            xm, legend, style = values[k].Qmin/q, str(k), color + ",line width=1.08pt"
        x0 = brentq(lambda y: fun(y)-3.36, 1.001, xm)
        # Sample the steep left part geometrically in y-1.
        xx = 1 + np.geomspace(x0-1, xm-1, 48)
        pts = " ".join(xy(X(x), Y(fun(x))) for x in xx) + " " + points(X, Y, fun, xm, 3., 37)
        add(r"\draw[" + style + "] plot coordinates {" + pts + "};")
        dot((X(xm), Y(fun(xm))), color)
        label(X(3.)+.085, Y(fun(3.)), "k=" + legend, color + r",anchor=west,font=\footnotesize")
    add(r"\end{scope}")
    add(r"\end{tikzpicture}")
    path.write_text("\n".join(lines)+"\n", encoding="ascii")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--plot", type=Path, help="write the TikZ source for the figure")
    args = parser.parse_args()
    print("Floating point searches on [1.001 Q_k, 5].")
    print("Each 121-point scan detected one derivative sign change.")
    low = examples(96)
    high = examples(160)
    a, b = (np.array(list(run[1].values())) for run in (low, high))
    print("Maximum relative change by column: Q_k, Qmin, jmin, smin, curvature")
    print(" ".join(f"{x:.3g}" for x in np.max(np.abs(a/b-1), axis=0)))
    np.testing.assert_allclose(a, b, rtol=1.e-7)
    np.testing.assert_allclose(low[2], high[2], rtol=1.e-9)
    print("No assertion of global uniqueness follows from the numerical scans.")
    if args.plot:
        plot(args.plot, *high)
