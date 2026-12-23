# Changelog

## 0.3.0

Aligned with the paper as split in December 2026: Fallahgoul (2026a), "Noise-Corrected Tests
for High-Dimensional Forecasting Models", and Fallahgoul (2026b), "Testing High-Dimensional
Forecasts against Autoregressive Benchmarks".

- The test is called NC, as in the paper (it was CC). `nc_test` replaces `cc_test`, which
  still works and warns that it is deprecated.
- New `nc_plugin`: the bandwidth-free plug-in variance of Theorems 2 and 3 of Fallahgoul
  (2026a), computed from the exact linear-quadratic form of the statistic for the zero and
  rolling-mean benchmarks; banded, so O(n T^2) time and O(N T) memory. It reproduces the
  paper's replication code (`mc_paper1.py`, column CCp) to 1e-9.
- New `sigma2_global`: the full-sample variance estimator and its influence terms.
- `compare` now uses the full-sample variance estimator, reports the plug-in test as the
  decision for the zero and rolling-mean benchmarks and the Bartlett test (bandwidth T)
  beside it. The window and difference estimators and the intersection rule are no longer
  used; `sigma2_window`, `sigma2_difference` and `intersection` are still exported.
- `Result` fields: `t_NC`, `t_NC_hac`, `p_NC`, `p_NC_hac`, `variance`, `sigma2` replace
  `t_CC_window`, `t_CC_difference`, `reject_window`, `reject_difference` and their p-values.
- With an array of benchmark regressors, `compare` reports the Bartlett test only and prints
  a note: if the regressors include lags of the target, the fixed-weight correction is
  miscentred (Fallahgoul 2026b). The corrected encompassing test for that case is planned
  for 0.4.
- `rolling_ridge` keeps the increment weights (`ForecastPath.weights`).
- `from_forecasts` takes `sigma2` (and optional `influence`); the old keyword `sigma2_w` is
  still accepted.
- Requires Python 3.10 or later (3.9 reached end of life in October 2025 and is no longer
  available on GitHub's test runners); tested on 3.10 to 3.14.
- New example `examples/ridge_example.py`; links point to the two papers' replication
  repositories.

## 0.2.0

- `dm_test` and `cw_test` run the Diebold–Mariano and Clark–West tests on their own, on any
  pair of forecasts: p-values, forecast horizon, Bartlett or uniform kernel, automatic or
  fixed bandwidth, squared, absolute or user-supplied loss, one- or two-sided alternatives
  for DM, and the Harvey–Leybourne–Newbold correction. They return a `TestResult`.
- `cc_test` also returns a one-sided p-value; `compare` and `from_forecasts` report
  p-values for all four statistics.
- The sanity-ratio note now says that in designs whose benchmark regresses on the target's
  own past the reference value is kappa_a, about 0.94, not one.
- New helpers `long_run_variance`, `normal_cdf` and `t_cdf`; still no dependency beyond NumPy.
- `dm_cw` is unchanged and kept for compatibility.

## 0.1.0

First release. `compare` runs Diebold–Mariano, Clark–West and both noise-corrected
statistics on a rolling ridge comparison; `from_forecasts` runs them on forecasts made
elsewhere; `har_design` builds the HAR benchmark and own-lag predictors used in the paper.
