"""Rolling-mean benchmark against ridge on 120 predictors, with a 120-observation window.

The predictors carry no signal here, so the noise-corrected test should not reject, while the
Diebold-Mariano test sees a large loss of accuracy from the estimation noise.
    python examples/ridge_example.py
"""
import numpy as np

import nctest

g = np.random.default_rng(0)
N, P = 1500, 120
X = g.standard_normal((N, P))        # row t holds the predictors used to forecast y[t]
y = 0.5 + g.standard_normal(N)

res = nctest.compare(y, X, benchmark="mean", window=120, penalty=1.0)
print(res)
