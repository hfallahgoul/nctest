"""Tests for nctest. Reference values come from the papers' replication code: ccpa.py and
rv_application.rolling (0.1-0.2), and mc_paper1.py of the Paper 1 repository for the plug-in
variance (0.3).

    pytest -q
"""
import math
import warnings

import numpy as np
import pytest

import nctest


def _mc_path():
    """Rolling-mean benchmark with the Monte Carlo ridge increment, as in the paper's
    Section 5."""
    g = np.random.default_rng(2026)
    N, T, P, z = 700, 24, 12, 0.5
    S = g.standard_normal((N, P))
    y = 0.3 * S @ np.r_[0.4, np.zeros(P - 1)] + g.standard_normal(N)
    yt, yh1, yh2, psi, Yw = [], [], [], [], []
    for i in range(N - T - 1):
        X, Y, s = S[i:i + T], y[i + 1:i + T + 1], S[T + i]
        a = nctest.ridge_increment_weights(X, s, z, H=np.ones(T))
        yt.append(y[T + 1 + i]); yh1.append(Y.mean()); yh2.append(Y.mean() + a @ Y)
        psi.append(a @ a); Yw.append(Y)
    return (*map(np.array, (yt, yh1, yh2, psi)), np.array(Yw))


def test_core_matches_replication_code():
    yt, yh1, yh2, psi, Yw = _mc_path()
    b = 18
    oracle = nctest.nc_test(yt, yh1, yh2, psi, 1.0, b)
    s2d, h = nctest.sigma2_difference(yt)
    diff = nctest.nc_test(yt, yh1, yh2, psi, s2d, b, influence=h)
    win = nctest.nc_test(yt, yh1, yh2, psi, nctest.sigma2_window(Yw), b)
    dc = nctest.dm_cw(yt, yh1, yh2)
    ref = dict(oracle=0.26333294823869136, diff=0.18819163230051383,
               win=-0.10692959345199678, dm=-5.596553336671523, cw=-0.21361578131011633,
               ratio=0.9241379789486317)
    got = dict(oracle=oracle["t"], diff=diff["t"], win=win["t"], dm=dc["t_DM"],
               cw=dc["t_CW"], ratio=nctest.sanity_ratio(yh1, yh2, psi, 1.0))
    for k in ref:
        assert got[k] == pytest.approx(ref[k], rel=1e-9, abs=1e-12), k


def _ar_series(n=600, seed=3):
    g = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.9 * x[t - 1] + g.standard_normal()
    return x


def test_rolling_matches_replication_code():
    y, H, X = nctest.har_design(_ar_series(), extra_lags=9)
    p = nctest.rolling_ridge(y, X, benchmark=H, window=120, penalty=0.05)
    assert len(p.y) == 458
    ref = {0: (0.22340009498858307, -0.33996805240219363, 0.09855704230582726, 1.1051096659985664),
           100: (-2.7542981492724374, -3.199812453471863, 0.2265592203837426, 0.8901201179850589),
           457: (1.8124423020180225, 1.8011824998522026, 0.021501936715729326, 0.9214238190423084)}
    for i, (yb, yh, psi, s2) in ref.items():
        assert p.yhat1[i] == pytest.approx(yb, rel=1e-9)
        assert p.yhat2[i] == pytest.approx(yh, rel=1e-9)
        assert p.psi[i] == pytest.approx(psi, rel=1e-8)
        assert p.sigma2_w[i] == pytest.approx(s2, rel=1e-9)


def test_dual_branch_equals_primal():
    """P > T uses the T x T system; it must give the same forecasts as the P x P one."""
    g = np.random.default_rng(1)
    N, P = 140, 60
    X, y = g.standard_normal((N, P)), g.standard_normal(N)
    wide = nctest.rolling_ridge(y, X, window=40, penalty=0.3)          # P > T: dual
    narrow = nctest.rolling_ridge(y, X, window=100, penalty=0.3)       # P < T: primal
    # same windows solved both ways, through the core helper on raw features
    for p in (wide, narrow):
        assert np.all(np.isfinite(p.yhat2)) and np.all(p.psi > 0)
    i = 0
    T = 40
    Xe = X[i:i + T]; mu, sd = Xe.mean(0), Xe.std(0)
    Z = (Xe - mu) / sd; Z = Z - Z.mean(0); s = (X[T] - mu) / sd
    a_primal = Z @ np.linalg.solve(Z.T @ Z / T + 0.3 * np.eye(P), s) / T
    assert wide.psi[0] == pytest.approx(a_primal @ a_primal, rel=1e-9)
    assert wide.yhat2[0] - wide.yhat1[0] == pytest.approx(a_primal @ y[:T], rel=1e-9)


def test_har_design_alignment():
    x = np.arange(60.0)
    y, H, X = nctest.har_design(x, extra_lags=9)
    assert y[0] == 22.0
    assert H[0].tolist() == [1.0, 21.0, np.mean(x[17:22]), np.mean(x[0:22])]
    assert X[0].tolist() == [20.0, 19.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0, 12.0]


def test_compare_runs_and_reports():
    y, H, X = nctest.har_design(_ar_series(), extra_lags=24)
    res = nctest.compare(y, X, benchmark=H, window=120, penalty=0.01)
    assert res.n == len(y) - 120
    assert res.variance == "HAC" and res.t_NC == res.t_NC_hac
    text = str(res)
    for word in ("Diebold-Mariano", "Clark-West", "NC, Bartlett HAC", "sanity ratio",
                 "miscentred"):
        assert word in text
    g = np.random.default_rng(4)
    y2, X2 = g.standard_normal(400), g.standard_normal((400, 30))
    res2 = nctest.compare(y2, X2, benchmark="mean", window=60, penalty=1.0)
    assert res2.variance == "plug-in" and res2.reject == (res2.t_NC > nctest.CRIT_5)
    assert "NC, plug-in variance" in str(res2) and "miscentred" not in str(res2)


def test_cc_test_is_deprecated_alias():
    yt, yh1, yh2, psi, _ = _mc_path()
    with pytest.warns(DeprecationWarning):
        old = nctest.cc_test(yt, yh1, yh2, psi, 1.0, 18)
    assert old == nctest.nc_test(yt, yh1, yh2, psi, 1.0, 18)


def _dense_plugin(y, origin, A, benchmark):
    """Dense reference: the formulas of mc_paper1.one_rep (Paper 1 repository), sharp null,
    naive variance estimator."""
    N, (n, T) = len(y), A.shape
    W = np.zeros((n, N)); Bw = np.zeros((n, N)); Em = np.zeros((n, N))
    for i, t in enumerate(origin):
        W[i, t - T:t] = A[i]; Em[i, t] = 1.0
        if benchmark == "mean":
            Bw[i, t - T:t] = 1.0 / T
    if benchmark == "mean":
        Q = (np.eye(N) - np.ones((N, N)) / N) / (N - 1); r = y - y.mean()
    else:
        Q = np.eye(N) / N; r = y
    s2 = y @ Q @ y
    k4 = np.mean(r ** 4) - 3 * s2 ** 2
    e1 = y[origin] - Bw @ y
    e2 = e1 - W @ y
    Psi = (W ** 2).sum(1)
    d = e1 ** 2 - e2 ** 2 + s2 * Psi
    C = Em - Bw
    M = C.T @ W
    B = (M + M.T - W.T @ W) / math.sqrt(n) + Psi.sum() * Q / math.sqrt(n)
    V = 2 * s2 ** 2 * (B ** 2).sum() + k4 * (np.diag(B) ** 2).sum()
    return math.sqrt(n) * d.mean() / math.sqrt(V)


@pytest.mark.parametrize("benchmark", ["zero", "mean"])
def test_plugin_matches_dense_formula(benchmark):
    g = np.random.default_rng(11)
    N, T, P = 260, 30, 45
    X = g.standard_normal((N, P))
    y = g.standard_t(5, N) + (0.0 if benchmark == "zero" else 0.7)
    path = nctest.rolling_ridge(y, X, benchmark=benchmark, window=T, penalty=0.8)
    got = nctest.nc_plugin(y, path.origin, path.weights, benchmark)
    assert got["t"] == pytest.approx(_dense_plugin(y, path.origin, path.weights, benchmark),
                                     rel=1e-10)
    # the increment weights reproduce the forecasts
    win = np.stack([y[t - T:t] for t in path.origin])
    assert np.allclose(path.yhat2 - path.yhat1, np.einsum("ij,ij->i", path.weights, win))


def test_plugin_matches_paper1_replication_code():
    """t-statistic of mc_paper1.one_rep (cfg T=40, n=300, P=20, z=0.5, Gaussian rows and
    innovations, seed 7), column CCp, recomputed from the same weights."""
    ref = {"zero": 0.5046638731, "mean": 0.5640876757}
    T, n, P, z = 40, 300, 20, 0.5
    for bench, value in ref.items():
        rng = np.random.default_rng(7)
        m, t0 = n + 2 * T, 2 * T
        X = rng.standard_normal((m, P))
        y = rng.standard_normal(m)
        A = np.empty((n, T))
        for i in range(n):
            t = t0 + i; Xw = X[t - T:t]
            w = Xw @ np.linalg.solve(Xw.T @ Xw / T + z * np.eye(P), X[t]) / T
            A[i] = w - w.mean() if bench == "mean" else w
        got = nctest.nc_plugin(y, np.arange(t0, t0 + n), A, bench)["t"]
        assert got == pytest.approx(value, abs=1e-9)


def test_plugin_input_checks():
    y = np.zeros(50)
    with pytest.raises(ValueError):
        nctest.nc_plugin(y, np.arange(5, 50), np.zeros((45, 10)))
    with pytest.raises(ValueError):
        nctest.nc_plugin(y, np.arange(10, 50), np.zeros((40, 10)), benchmark="har")


def test_benchmarks_and_errors():
    g = np.random.default_rng(0)
    y, X = g.standard_normal(300), g.standard_normal((300, 5))
    zero = nctest.rolling_ridge(y, X, benchmark="zero", window=50)
    assert np.all(zero.yhat1 == 0.0)
    mean = nctest.rolling_ridge(y, X, benchmark="mean", window=50)
    assert mean.yhat1[0] == pytest.approx(y[:50].mean())
    with pytest.raises(ValueError):
        nctest.rolling_ridge(y, X, window=400)
    with pytest.raises(ValueError):
        nctest.rolling_ridge(np.r_[y[:-1], np.nan], X, window=50)
