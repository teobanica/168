"""Minimum of the exponent along the nominal inside current.
Also generate the two panels of the guide figure as plain TikZ.
"""
from threshold import make_solver, drop, scale, vg
from math import sqrt, pi
from scipy.optimize import brentq
import numpy as np


def limiting_profile():
    y = brentq(lambda y: 2*y**3-23*y**2+10*y-1, 2., 14.)
    v = sqrt(y)
    M = 2*v-1/v
    value = M**(1/3)*(y+1)/(y-1)/(2*pi)
    location = M**(-2/3)+.5*M**(4/3)-1.5
    print("y, v, M, value, location")
    print(y, v, M, value, location)


def example(order, plot=False):
    gas = make_solver(order)
    j = gas(brentq(lambda Q: gas(Q).c*vg-.00025, 52., 53.)).n*.00102/vg
    q = brentq(lambda Q: gas(Q).n*gas(Q).c-j,84.,85.)
    gh = gas(q)
    qmin = brentq(lambda Q: gas(Q).turn(j).theta_Q, .35*q, .8*q)
    g = gas(qmin)
    x = drop(g,gh,j)
    turn = g.turn(j)
    M = j/(g.n*g.c)
    row = np.array([qmin, M, turn.theta, x*scale, turn.depth*scale,
                    j**(1/3)*(.5+turn.theta), x/j**(2/3)])
    print(order, "Q M theta D/h B/h scaled_value scaled_drop")
    print(" ".join("%.11g"%v for v in row))
    # Check that the selected minimum lies below a discrete scan.
    for Q in np.linspace(.035*q,q-.01,32):
        assert gas(Q).turn(j).theta > turn.theta
    if plot:
        qs = brentq(lambda Q: gas(Q).turn(j).theta, q-1, q)
        rows = []
        for Q in np.linspace(q,2*qs-q,49):
            gy = gas(Q)
            # Normalize length by the crossing position for a quadratic drop.
            r = sqrt(max(0,drop(gy,gh,j)/drop(gas(qs),gh,j)))
            rows.append([r,gy.c*vg*1000,j/gy.n*vg*1000,gy.turn(j).theta])
        draw(np.array(rows))
    return row


def draw(rows):
    # Axes in centimeters, physical speed in mm/s.
    with open("guide-plot.tex","w",encoding="ascii") as f:
        def emit(s):
            print(s,file=f)
        emit(r"\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize,line join=round]")
        for panel in [0,1]:
            emit(r"\begin{scope}[xshift=%.2fcm]"%(panel*7.7))
            emit(r"\fill[sea!5] (0,0) rectangle (3,4);")
            emit(r"\fill[berry!5] (3,0) rectangle (6,4);")
            emit(r"\draw[black!20] (0,0) rectangle (6,4);")
            for x in [0,.5,1,1.5,2]:
                emit(r"\draw[black!15] (%g,0)--(%g,4);"%(3*x,3*x))
                emit(r"\node[below] at (%g,0) {$%g$};"%(3*x,x))
            emit(r"\draw[black!45,dashed] (3,0)--(3,4);")
            emit(r"\node at (3,-.74) {$|X|/|X_*|$};")
            emit(r"\node at (3,4.35) {%s};"%("Speed in mm/s" if panel==0 else r"Local exponent $\theta$"))
            def height(y):
                return 4*(y+.3)/.8 if panel else 4*(y-.395)/.013
            for y in ([-.2,0,.2,.4] if panel else [.396,.399,.402,.405]):
                color = "black!45" if y==0 else "black!15"
                emit(r"\draw[%s] (0,%.4f)--(6,%.4f) node[left,pos=0,black] {$%g$};"%(color,height(y),height(y),y))
            for idx,col in ([(3,"night")] if panel else [(1,"sea"),(2,"berry")]):
                emit(r"\draw[%s,line width=1.1pt] plot coordinates {"%col)
                for x,y in rows[:,[0,idx]]:
                    assert -.01 < height(y) < 4.01 and -.001 < x < 2.01
                    emit("(%.5f,%.5f)"%(x*3,height(y)))
                emit("};")
                emit(r"\fill[%s] (3,%.5f) circle (1.9pt);"%(col,height(rows[24,idx])))
            if not panel:
                emit(r"\node[sea] at (5.45,.75) {$c$};")
                emit(r"\node[berry] at (5.45,3.15) {$u$};")
            emit(r"\end{scope}")
        emit(r"\end{tikzpicture}")


if __name__=="__main__":
    limiting_profile()
    a,b = example(1500),example(1800,True)
    np.testing.assert_allclose(a,b,rtol=2.e-7)
    print("All checks passed.")

