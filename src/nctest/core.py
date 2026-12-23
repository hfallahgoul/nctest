"""Building blocks of the noise-corrected (NC) test.

Notation follows Fallahgoul (2026a), "Noise-Corrected Tests for High-Dimensional Forecasting
Models". At each forecast origin t the benchmark forecast is yhat1_t and the candidate
forecast is yhat2_t. Both are linear in the training targets, so the increment
yhat2_t - yhat1_t = a_t' Y for a weight vector a_t fixed by the design and the penalty. Then

    Psihat_t = ||a_t||^2
    d^DM_t   = e1_t^2 - e2_t^2
    d^CW_t   = e1_t^2 - [e2_t^2 - (yhat1_t - yhat2_t)^2]
    d^NC_t   = e1_t^2 - e2_t^2 + sigma2 * Psihat_t

and the test rejects H0: 2E[fg] <= E[g^2] when t_NC exceeds the one-sided normal critical
value. The paper's primary studentisation is the bandwidth-free plug-in variance of its
Theorems 2 and 3 (nc_plugin), which uses the exact linear-quadratic form of the statistic
given the design; nc_test studentises with a Bartlett long-run variance instead.

The correction is exact when the weights a_t do not depend on the targets: a zero or
rolling-mean benchmark, or a benchmark on exogenous regressors. When the benchmark regresses
on lags of the target (an AR or HAR benchmark), the weights depend on the innovations they
multiply and d^NC is miscentred; see Fallahgoul (2026b), "Testing High-Dimensional Forecasts
against Autoregressive Benchmarks".
"""
import math
import warnings

import numpy as np

CRIT_5 = 1.6448536269514722          # one-sided 5% normal critical value


def default_bandwidth(n):
    """Bartlett bandwidth ceil(4 (n/100)^(2/9)), the rule used in the paper."""
    return max(1, int(math.ceil(4.0 * (n / 100.0) ** (2.0 / 9.0))))


def bartlett_lrv(x, bandwidth):
    """Bartlett long-run variance of x, with sample autocovariances normalised by n."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    s = x @ x / n
    for l in range(1, int(bandwidth) + 1):
        s += 2.0 * (1.0 - l / (bandwidth + 1.0)) * (x[l:] @ x[:-l]) / n
    return s


def psihat(a):
    """Psihat_t = ||a_t||^2 for an (n, T) array of increment weights."""
    a = np.atleast_2d(np.asarray(a, float))
    return np.einsum("ij,ij->i", a, a)


def ridge_increment_weights(X, s, z, H=None):
    """Weights a_t of a ridge increment over a benchmark that projects on H.

    X (T, P) training features, s (P,) the feature vector at the forecast origin, z the ridge
    penalty in eigenvalue units of X'X/T, H (T, q) benchmark regressors or None for the zero
    benchmark. The ridge is solved on the raw design and its weights are residualised on H,
    a_t = M_t w_{t-1}. This is the route of the paper's Monte Carlo (Section 5). For a ridge
    fitted to the benchmark's residuals, as in Section 6, use nctest.rolling_ridge.
    """
    X = np.asarray(X, float)
    T, P = X.shape
    A = np.linalg.solve(z * np.eye(P) + X.T @ X / T, np.asarray(s, float))
    w = X @ A / T
    if H is None:
        return w
    H = np.asarray(H, float).reshape(T, -1)
    return w - H @ np.linalg.lstsq(H, w, rcond=None)[0]


def sigma2_window(Ywin, Hwin=None):
    """Kept for compatibility with 0.1-0.2; compare now uses sigma2_global.

    Window-residual estimator ||M_t Y_{t-1}||^2 / (T - q).

    Ywin (n, T) training targets for each origin; Hwin (n, T, q) benchmark regressors, or
    None for a rolling-mean benchmark (q = 1).
    """
    Y = np.atleast_2d(np.asarray(Ywin, float))
    n, T = Y.shape
    if Hwin is None:
        r = Y - Y.mean(axis=1, keepdims=True)
        return np.einsum("ij,ij->i", r, r) / (T - 1)
    out = np.empty(n)
    for t in range(n):
        H = np.asarray(Hwin[t], float).reshape(T, -1)
        r = Y[t] - H @ np.linalg.lstsq(H, Y[t], rcond=None)[0]
        out[t] = r @ r / (T - H.shape[1])
    return out


def sigma2_difference(y):
    """Kept for compatibility with 0.1-0.2; compare now uses sigma2_global.

    Difference estimator (1/2n) sum (y_t - y_{t-1})^2 and the per-period terms
    h_t = (y_t - y_{t-1})^2 / 2 that enter the long-run variance. The first h_t is set to the
    mean of the rest."""
    y = np.asarray(y, float)
    h = 0.5 * np.r_[0.0, np.diff(y) ** 2]
    h[0] = h[1:].mean()
    return 0.5 * np.mean(np.diff(y) ** 2), h


def nc_test(y, yhat1, yhat2, psi, sigma2, bandwidth=None, influence=None, crit=CRIT_5):
    """The noise-corrected test with a Bartlett long-run variance.

    y, yhat1, yhat2, psi  length-n arrays aligned on forecast origin.
    sigma2     scalar (a global estimator or a known value) or length-n array (window
               estimator).
    bandwidth  Bartlett bandwidth; None uses default_bandwidth(n).
    influence  per-period terms h_t of a GLOBAL variance estimator. When given, the long-run
               variance is that of d^NC_t - mean + mean(Psihat)(h_t - mean(h)). Leave None for
               a known sigma2 or for the window estimator, whose estimation error is already
               part of d^NC_t.
    Returns the mean differential, its long-run variance, t_NC, its one-sided p-value and
    the decision. For the paper's primary, bandwidth-free studentisation use nc_plugin.
    """
    y, yhat1, yhat2, psi = (np.asarray(v, float) for v in (y, yhat1, yhat2, psi))
    if bandwidth is None:
        bandwidth = default_bandwidth(len(y))
    e1, e2 = y - yhat1, y - yhat2
    d = e1 ** 2 - e2 ** 2 + np.asarray(sigma2, float) * psi
    score = d if influence is None else (
        d - d.mean() + psi.mean() * (np.asarray(influence, float) - np.mean(influence)))
    lrv = max(bartlett_lrv(score, bandwidth), 1e-14)
    t = math.sqrt(len(d)) * d.mean() / math.sqrt(lrv)
    p = 0.5 * math.erfc(t / math.sqrt(2.0))
    return dict(mean=float(d.mean()), lrv=float(lrv), t=float(t), p_value=float(p),
                reject=bool(t > crit))


def dm_cw(y, yhat1, yhat2, bandwidth=None):
    """Diebold-Mariano and Clark-West t-statistics. With bandwidth=None the sample variance
    studentises (one-step forecasts); otherwise the Bartlett long-run variance.

    Kept for compatibility with 0.1. For p-values, horizons, loss functions and kernel
    choice, use nctest.dm_test and nctest.cw_test."""
    y, yhat1, yhat2 = (np.asarray(v, float) for v in (y, yhat1, yhat2))
    e1, e2 = y - yhat1, y - yhat2
    dDM = e1 ** 2 - e2 ** 2
    dCW = dDM + (yhat1 - yhat2) ** 2
    n = len(y)

    def t(x):
        v = x.var() if bandwidth is None else bartlett_lrv(x, bandwidth)
        return math.sqrt(n) * x.mean() / math.sqrt(max(v, 1e-14))
    return dict(t_DM=t(dDM), t_CW=t(dCW))


def sanity_ratio(yhat1, yhat2, psi, sigma2):
    """R = mean(Delta_t^2) / mean(sigma2_t Psihat_t).

    With exogenous benchmark regressors R cannot fall below one in population. When the
    benchmark regresses on the target's own past its null value is kappa_a instead, about
    0.94 for HAR-type designs, and R should be read against that. Where Psihat is close to
    zero the correction barely moves the statistic and R carries little information."""
    D = np.asarray(yhat2, float) - np.asarray(yhat1, float)
    return float(np.mean(D ** 2) / np.mean(np.asarray(sigma2, float) * np.asarray(psi, float)))


def intersection(test_a, test_b):
    """Kept for compatibility with 0.1-0.2 (the intersection rule is no longer used). Reject only if both tests reject."""
    return bool(test_a["reject"] and test_b["reject"])


def cc_test(*args, **kwargs):
    """Deprecated name of nc_test (the test was called CC before version 0.3.0)."""
    warnings.warn("cc_test is deprecated; use nc_test (same arguments)", DeprecationWarning,
                  stacklevel=2)
    return nc_test(*args, **kwargs)


def sigma2_global(y, benchmark="mean", H=None):
    """Full-sample variance estimator sigma2 = Y'QY and its per-period influence terms.

    benchmark 'zero': Q = I/N, residuals r = y.
    benchmark 'mean': Q = (I - 11'/N)/(N - 1), residuals r = y - mean(y).
    H (N, q) array: residuals of the full-sample regression of y on H, Q = M_H/(N - q).
    Returns (sigma2, r, h): r the residual vector and h_t the influence terms used by nc_test,
    h_t = r_t^2 - sigma2, or r_t^2 N/(N - q) - sigma2 for a regression on H.
    """
    y = np.asarray(y, float).ravel()
    N = len(y)
    if H is not None:
        H = np.asarray(H, float).reshape(N, -1)
        r = y - H @ np.linalg.lstsq(H, y, rcond=None)[0]
        q = H.shape[1]
    elif benchmark == "zero":
        r, q = y.copy(), 0
    elif benchmark == "mean":
        r, q = y - y.mean(), 1
    else:
        raise ValueError("benchmark must be 'zero' or 'mean', or pass H")
    s2 = float(r @ r / (N - q))
    return s2, r, (r ** 2 * N / (N - q) if H is not None else r ** 2) - s2


def nc_plugin(y, origin, weights, benchmark="mean", crit=CRIT_5):
    """The noise-corrected test with the plug-in variance of Theorems 2 and 3 of the paper.

    y        (N,) the full target series; the variance estimator uses all of it.
    origin   (n,) indices of the forecast targets, each at least T.
    weights  (n, T) increment weights: yhat2_t - yhat1_t = weights[i] @ y[origin[i]-T:origin[i]].
    benchmark  'zero' (yhat1 = 0) or 'mean' (yhat1 = mean of the same T observations).

    With sigma2 = Y'QY (sigma2_global), the statistic sqrt(n) mean(d^NC) is the quadratic
    form Y'BY with B = n^{-1/2} sum_t (c_t a_t' + a_t c_t' - a_t a_t') + n^{-1/2} sum_t Psihat_t Q,
    where c_t selects the target minus the benchmark weights. Its variance at the sharp null
    is 2 sigma^4 ||B||_F^2 + kappa_4 sum_s B_ss^2, estimated by plugging in sigma2 and the
    sample fourth cumulant. B is banded with bandwidth T, so the cost is O(n T^2) time and
    O(N T) memory. No bandwidth is chosen.

    Returns a dict with the mean differential, the variance, t_NC, its one-sided p-value, the
    decision and sigma2.
    """
    y = np.asarray(y, float).ravel()
    origin = np.asarray(origin, int).ravel()
    A = np.atleast_2d(np.asarray(weights, float))
    N, (n, T) = len(y), A.shape
    if len(origin) != n:
        raise ValueError("origin and weights must have the same number of rows")
    if origin.min() < T or origin.max() >= N:
        raise ValueError("each origin must satisfy T <= origin < len(y)")
    if benchmark not in ("zero", "mean"):
        raise ValueError("the plug-in variance covers the 'zero' and 'mean' benchmarks")
    s2, r, _ = sigma2_global(y, benchmark)
    k4 = float(np.mean(r ** 4) - 3.0 * s2 ** 2)
    lo = origin - T
    win = np.stack([y[l:l + T] for l in lo])
    yhat1 = np.zeros(n) if benchmark == "zero" else win.mean(1)
    yt = y[origin]
    e1 = yt - yhat1
    e2 = e1 - np.einsum("ij,ij->i", A, win)
    psi = np.einsum("ij,ij->i", A, A)
    d = e1 ** 2 - e2 ** 2 + s2 * psi
    # banded B0 = sum_t (c a' + a c' - a a'), stored as band[j, k - j + T]
    band = np.zeros((N, 2 * T + 1))
    I = np.arange(T + 1)
    rows_l, cols_l = np.meshgrid(I, I, indexing="ij")
    off = (cols_l - rows_l) + T
    c = np.zeros(T + 1); c[T] = 1.0
    if benchmark == "mean":
        c[:T] = -1.0 / T
    a = np.zeros(T + 1)
    for i in range(n):
        a[:T] = A[i]
        S = np.outer(c, a)
        S = S + S.T - np.outer(a, a)
        band[lo[i] + rows_l, off] += S
    sq = math.sqrt(n)
    fro0 = float((band ** 2).sum()) / n
    tr0 = float(band[:, T].sum()) / sq
    diag0 = band[:, T] / sq
    kap = float(psi.sum()) / sq
    if benchmark == "zero":
        cc = kap / N
        fro = fro0 + 2 * cc * tr0 + N * cc ** 2
        diag = diag0 + cc
    else:
        tot0 = float(band.sum()) / sq
        cc, dd = kap / (N - 1), kap / (N * (N - 1))
        fro = fro0 + 2 * cc * tr0 - 2 * dd * tot0 + cc ** 2 * N - 2 * cc * dd * N + dd ** 2 * N ** 2
        diag = diag0 + cc - dd
    V = max(2.0 * s2 ** 2 * fro + k4 * float(diag @ diag), 1e-14)
    t = sq * d.mean() / math.sqrt(V)
    p = 0.5 * math.erfc(t / math.sqrt(2.0))
    return dict(mean=float(d.mean()), variance=float(V), t=float(t), p_value=float(p),
                reject=bool(t > crit), sigma2=s2)
