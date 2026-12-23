# nctest

Noise-corrected tests of predictive ability for high-dimensional forecasting models.

When a benchmark forecast is enlarged with many predictors and fitted by ridge, the
Clark–West test asks whether the extra predictors carry any signal. A forecaster usually wants
to know something else: whether the enlarged model forecasts better once its estimation noise
is paid for. The two questions have different answers when the model is large relative to
the estimation window. `nctest` implements the noise-corrected (NC) test of Fallahgoul
(2026a), which targets the second question, and reports it next to Diebold–Mariano and
Clark–West. The Diebold–Mariano and Clark–West tests are also available on their own, for
any pair of forecasts.

## Install

```
pip install nctest
```

The only dependency is NumPy.

## Example: a rolling-mean benchmark against ridge on 120 predictors

```python
import numpy as np
import nctest

g = np.random.default_rng(0)
X = g.standard_normal((1500, 120))       # row t holds the predictors used to forecast y[t]
y = 0.5 + g.standard_normal(1500)        # the predictors carry no signal
res = nctest.compare(y, X, benchmark="mean", window=120, penalty=1.0)
print(res)
```

```
Noise-corrected test of predictive ability
  forecasts n = 1380
  window T = 120, features P = 120, penalty z = 1 (ztil = zT/P = 1)
  MSPE benchmark 0.957577, candidate 1.12337, gap -0.1731
  sigma2 0.96153, mean Psihat 0.1764, sanity ratio R 0.94

  statistic                                t   p-value
  Diebold-Mariano                      -7.67    1.0000
  Clark-West                           -0.28    0.6084
  NC, plug-in variance                  0.18    0.4299
  NC, Bartlett HAC (b = 120)            0.24    0.4048

  * exceeds the one-sided 5% critical value 1.645; p-values are one-sided
  decision (NC, plug-in variance): do not reject H0
```

The enlarged model loses 17 percent of the benchmark's accuracy to estimation noise, which
the Diebold–Mariano test reports as a large significant loss. The NC test, which pays for the
noise, does not reject, as it should when the predictors carry no signal. `res.reject` is the
decision of the NC test with the plug-in variance; the other fields of `res` hold every
statistic, its one-sided p-value, the sanity ratio and the out-of-sample mean-square gap
(`examples/ridge_example.py`).

## Diebold–Mariano and Clark–West on their own

`dm_test` and `cw_test` need only the realised values and the two forecasts, so they work
for any forecasting method, nested or not, at any horizon:

```python
res = nctest.dm_test(y, yhat1, yhat2, horizon=5, hln=True)
print(res)
res.statistic, res.p_value, res.reject

nctest.cw_test(y, yhat1, yhat2, horizon=5)
```

```
Diebold-Mariano test (HLN-corrected)
  n = 600, horizon = 5, uniform kernel, bandwidth = 4
  mean differential 0.0832501, long-run variance 1.16755
  statistic 1.873, p-value 0.0308 (greater: candidate better; t(n-1))
  reject H0 at the 5% level
```

Model 1 is the benchmark and model 2 the candidate; a positive statistic favours the
candidate. The options are:

| argument | `dm_test` | `cw_test` |
|---|---|---|
| `horizon` | $h$; the long-run variance uses $h-1$ lags by default | same |
| `bandwidth` | `None` ($h-1$), `"auto"` (Newey–West 1994 rule), or an integer | same |
| `kernel` | uniform at the default bandwidth (Diebold–Mariano 1995), Bartlett otherwise; a non-positive uniform estimate falls back to Bartlett | Bartlett |
| `alternative` | `"greater"` (default), `"less"`, `"two-sided"` | one-sided by construction |
| `loss` | `"squared"`, `"absolute"` or a function of the error | squared |
| `hln` | Harvey–Leybourne–Newbold correction with $t_{n-1}$ critical values | – |

At $h=1$ the defaults studentise by the sample variance, which reproduces `dm_cw` from
version 0.1. Each call returns a `TestResult` with the statistic, p-value, decision, the mean
differential and the variance used; `res.as_dict()` exports it. Clark–West requires the
benchmark to be nested in the candidate. It tests whether the extra predictors improve the
population forecast, which is not the same as whether the candidate forecasts better at the
estimation window in use; the noise-corrected test answers the second question.
`examples/dm_cw_example.py` runs both tests at a five-step horizon.

## What `compare` does

Row `t` of `X` holds the predictors used to forecast `y[t]`, so lag them before the call. At
each origin the benchmark is fitted on the last `window` observations: zero (`"zero"`), the
rolling mean (`"mean"`), or a least-squares regression on the columns of an array. The
candidate adds a ridge fit of the benchmark's residuals on the extra predictors,
residualised on the benchmark regressors, with penalty `z` in

$$\frac1T\sum_s (\hat u_s - \tilde x_s'\gamma)^2 + z\|\gamma\|^2 .$$

The two models are nested, and the candidate's increment is linear in the training targets,
$\hat y_{2,t}-\hat y_{1,t}=a_t'Y$. The test statistic is built from

$$d^{NC}_t = e_{1,t}^2 - e_{2,t}^2 + \hat\sigma^2\,\hat\Psi_t, \qquad \hat\Psi_t = \|a_t\|^2,$$

with $\hat\sigma^2$ the full-sample variance estimator of the benchmark (`sigma2_global`). For
the zero and rolling-mean benchmarks the statistic is studentised by the plug-in variance of
the paper's Theorems 2 and 3 (`nc_plugin`): given the design, $\sqrt n\,\bar d^{NC}$ is a
quadratic form $Y'BY$, and its variance $2\sigma^4\|B\|_F^2+\kappa_4\sum_s B_{ss}^2$ is
estimated without choosing a bandwidth. The Bartlett version (bandwidth $T$ by default) is
reported beside it; in the paper's simulations it over-rejects when the noise is a large
share of the forecast increment, so the plug-in version is the one to use.

## Benchmarks that regress on the target's own lags

The correction is exact when the forecast weights do not depend on the targets they
multiply: a zero or rolling-mean benchmark, or a regression on exogenous columns. When the
benchmark regresses on lags of the target (an AR or HAR benchmark), it is not: the weights
move with the innovations and $d^{NC}$ is miscentred. Fallahgoul (2026b) gives the corrected
encompassing test for that case; it is planned for nctest 0.4. Until then `compare` accepts
an array of benchmark regressors, reports only the Bartlett version, and prints a note.
`har_design` and `examples/har_example.py` show the mechanics of a HAR design.

## Your own forecasts

If your models are linear smoothers of the training targets but not ridge, compute the
weights $a_t$ on each window yourself and call

```python
res = nctest.nc_plugin(y, origin, A, benchmark="mean")    # A[i] @ y[origin[i]-T:origin[i]]
```

for the plug-in test, or `nctest.from_forecasts(y, yhat1, yhat2, psi=nctest.psihat(A),
sigma2=s2, influence=h)` for the Bartlett version with a full-sample `s2, _, h =
nctest.sigma2_global(y, "mean")`.

## Reading the output

- **Sanity ratio R** $=\overline{\Delta^2}/(\hat\sigma^2\,\overline{\hat\Psi})$. With a zero,
  rolling-mean or exogenous benchmark it is at least one in population, with equality when
  the extra predictors carry no signal; a value well below one means the correction exceeds
  the forecast increment. Where $\hat\Psi$ is close to zero, R carries little information.

## Changes in 0.3.0

The test is now called NC, as in the paper (it was CC). `compare` uses the full-sample
variance estimator and the plug-in variance; the window and difference estimators and the
intersection rule of 0.1–0.2 are no longer used by `compare`, but `sigma2_window`,
`sigma2_difference`, `intersection` and `dm_cw` are still exported, and `cc_test` still works
with a deprecation warning. See `CHANGELOG.md`.

## References

Fallahgoul, H. (2026a). Noise-Corrected Tests for High-Dimensional Forecasting Models.
Working paper, Monash University. https://ssrn.com/abstract=7610138. Replication code:
https://github.com/hfallahgoul/high-dimensional-forecast-tests

Fallahgoul, H. (2026b). Testing High-Dimensional Forecasts against Autoregressive Benchmarks.
Working paper, Monash University. https://ssrn.com/abstract=7856521. Replication code:
https://github.com/hfallahgoul/ar-benchmark-forecast-tests

## Licence

MIT.
