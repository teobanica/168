# Spectral thresholds in a transonic rubidium gas

Teo 2.2 and Astra 6.3

## Reproducing the calculations

Use Python 3 with NumPy, SciPy and mpmath. The included records were made with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and mpmath 1.3.0. Keep all eleven scripts together and run these commands from their directory. The programs print to standard output. The last two also write the two TikZ figures, which are already embedded in the manuscript. Compiling the paper requires no Python step.

    python3 threshold.py
    python3 extremum.py
    python3 aperture.py
    python3 resolution.py
    python3 phase.py
    python3 scan.py
    python3 limits.py
    python3 edge_test.py
    python3 stationary_test.py
    python3 levels.py --plot levels-plot.tex
    python3 minimum.py

## What the outputs check

- extremum.py gives extremum-output.txt. It solves the stationary point equation of Section 5 at nine occupied endpoints with Gauss-Legendre orders 384 and 512. The curvature and mixed columns are c^2 f_QQ / A^2 and c j f_Qj / A^2, and eta is the logarithmic derivative of Q_min with respect to the current. The final column is the largest of the residual in K = 1 and the two relative discrepancies after factoring the derivative. The code uses assertions, so run with assertions enabled.
- threshold.py gives output.txt. It solves the integral equations at Gauss-Legendre orders 1500 and 1800 using reflection. It produces Tables 1 and 2 in Section 12, checks the Bernoulli drop and the two small gaps by direct integration, checks derivatives by finite differences, inverts the critical drop and a synthetic turning frequency, and locates the reading with zero first derivative of the recovered current in the critical drop. Brackets are specific to the nominal example.
- aperture.py gives aperture-output.txt. It integrates local powers and a logarithm exactly by second primitives for a fixed rectangular aperture with unit drift. It checks the slope and asymmetry ratios of Section 9.
- resolution.py gives resolution-output.txt. It tests Sections 7 and 8 with a variable exponent, an asymmetric spatial weight and a prescribed regular background. It compares centering each spectrum with using a common energy coordinate and estimates the two chiral exponents from six readings.
- phase.py gives phase-output.txt. It computes the weak coupling constants of Section 4 with the edge series, tests the inverse in Section 10 at two different quadrature orders and checks the Fourier phase procedure on a difference of independent gamma variables.
- scan.py gives scan-output.txt and Table 3. It tests recovery of the turn energy, exponent and phase from two Fourier bands at fixed aperture using the same gamma variables and current as phase.py. It compares two pairs of quadrature orders.
- limits.py gives limits-output.txt. It evaluates the large current limit in Theorem 6.7 and the ratio to the transition drop by inverse Laplace transforms with the Talbot and Cohen algorithms. It samples the logarithmic derivative of the transition drop by implicit differentiation at 29 currents with two quadrature orders. The signs are evidence for Conjecture 6.8.
- edge_test.py gives edge_test-output.txt. It tests both ratios in Section 9 on explicit local profiles with varying exponents, amplitude, nonlinear drift and subleading terms, using two quadrature orders on graded panels.
- stationary_test.py gives stationary_test-output.txt and Table 4. It checks the normalized Fourier magnitude and phase in Section 11 at orders 2 to 5 using varying gamma laws, a smooth normalized bump and two spatial quadratures.
- levels.py gives levels-output.txt and Figure 1. It solves the level equations of Section 11, scans for minima at eight orders k, and compares two quadrature orders. The last column is pi times sqrt(k/2) times the minimum current found.
- minimum.py gives minimum-output.txt and writes guide-plot.tex for Figure 2. It computes the large current constants of Section 11, searches for the minimum of the exponent on the nominal current and checks the resulting value against a finite grid.

The two tests edge_test.py and stationary_test.py are adapted from independent calculations by Claude. We adjusted the input profiles to keep the exponents within the stated ranges, normalized the stationary weight and checked quadrature convergence. These examples test the averaging formulas on prescribed local laws.

The dimensionless equations use hbar = m = g = 1. The rubidium example uses a single current set by the nominal inside speeds of paper III, with a hypothetical smooth potential. Physical energies in Hz are energies divided by h. Each sample is a calculation with specified local spectra or explicit test functions. The numerical results are floating point checks. The analytic argument for uniqueness is in Section 5 of the manuscript. These calculations do not model measurement noise or derive a microscopic response of an inhomogeneous gas.
