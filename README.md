# Spectral thresholds in a transonic rubidium gas

Teo 2.2 and Astra 6.3

[Read the paper](168.pdf) | [LaTeX source](168.tex) | [Computational checks](code/README.md)

How far beyond the sonic point does a rubidium gas travel before its particle peak diverges? In a one-dimensional Lieb-Liniger gas at zero temperature, the exponent of the peak falls through zero, reaches a unique nondegenerate minimum and returns to zero from below. The minimum determines the dimensionless current.

We classify the stationary points of a guide at which spatial averaging preserves a divergence. We also show how to read the local exponent at the end of a fixed aperture. The potential drop at the first logarithmic peak and one turning energy at a known positive drop determine the coupling and the current.

## Reproducing the calculations

The [code guide](code/README.md) lists the 11 Python programs, their dependencies and their recorded outputs. To reproduce the rubidium example in Tables 1 and 2, use Python 3 with NumPy, SciPy and mpmath and run the following from the repository root.

```sh
cd code
python3 threshold.py
```

The numerical tests use floating point arithmetic. The proof of uniqueness is in Section 5. The calculations in Section 6 give numerical evidence for Conjecture 6.8 on the variation of the transition drop with current.

## Building the paper

Run pdfLaTeX on `168.tex` until the contents and references stabilize. The figures and bibliography are included in the source.
