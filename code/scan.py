"""Fixed-aperture Fourier scan of Section 10, using the test spectra of phase.py."""
from threshold import make_solver
from phase import current
from scipy.special import roots_legendre
from scipy.optimize import brentq
import numpy as np


def data(nodes):
    # The same gas as in the two-mode check. Use a fixed aperture [0,0.04].
    gas = make_solver(64)
    j = current(gas)
    z,w = roots_legendre(nodes)
    X = .02*(z+1)
    turns = [gas(1-y).turn(j) for y in X]
    B = np.array([t.depth for t in turns])
    b = np.array([t.b for t in turns])
    a = .5+np.array([t.theta for t in turns])-b
    t0 = gas(1).turn(j)
    assert .46 < t0.depth < .56 < gas(.96).turn(j).depth
    target = np.array([t0.depth,t0.theta,np.pi*(t0.theta/2-t0.b)])
    return B,a,b,w*(1+X/2)/2,target


def scan(T, nodes, spatial):
    B,a,b,weight,target = spatial
    v,w = roots_legendre(nodes)
    v = 1.5+v/2
    w = w/2*np.exp(-1/((v-1)*(2-v)))
    t = T*v[:,None]
    line = np.exp(1j*t*B)*(1+1.3j*t)**(-.5-b)*(1-.7j*t)**(-a)
    # h has already been divided out. The scan uses no local turn data.
    f = w*(line@weight)

    def integral(y):
        return np.dot(np.exp(-1j*T*v*y),f)

    def derivative(y):
        z = np.exp(-1j*T*v*y)*f
        return (np.conj(z.sum())*(-1j*v*z).sum()).real

    grid = np.linspace(.46,.56,1+T//4)
    i = np.argmax(abs(np.array([integral(x) for x in grid])))
    assert 0 < i < len(grid)-1
    best = brentq(derivative,grid[i-1],grid[i+1],xtol=1.e-14)
    val = integral(best)
    return best,np.angle(-1j*val),abs(val)


def compare(k):
    z = data(512+128*k)
    vals = [scan(T,256+64*k,z) for T in (128,256,512,1024,2048)]
    return np.array([[x[0],-2-np.log2(y[2]/x[2]),x[1]]
                     for x,y in zip(vals,vals[1:])]),z[-1]


if __name__ == '__main__':
    lo,_ = compare(0)
    hi,truth = compare(1)
    print('Target depth, exponent, phase:',*truth)
    print('Maximum quadrature change: %.4g'%np.max(abs(lo-hi)))
    np.testing.assert_allclose(hi,lo,atol=2.e-8,rtol=0.)
    print('T        depth error       exponent error      phase error')
    for i,err in enumerate(abs(hi-truth)):
        print('%4d     %15.8e     %15.8e     %15.8e'%(128*2**i,*err))
    assert np.all(abs(hi[-1]-truth)<abs(hi[0]-truth))
    print('All checks passed.')
