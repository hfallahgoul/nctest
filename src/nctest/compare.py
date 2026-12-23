"""One call that runs DM, CW and the noise-corrected test side by side."""
from dataclasses import dataclass, field

import numpy as np

from . import classic, core
from .rolling import rolling_ridge

_OWN_LAG_NOTE = (
    "The benchmark is a regression on the columns you supplied. The noise correction is exact "
    "only if those columns are exogenous. If they include lags of the target (an AR or HAR "
    "benchmark), the forecast weights depend on the innovations they multiply and d^NC is "
    "miscentred; see Fallahgoul (2026b), 'Testing High-Dimensional Forecasts against "
    "Autoregressive Benchmarks', which gives the corrected encompassing test for that case.")


@dataclass
class Result:
    n: int
    t_DM: float
    t_CW: float
    t_NC: float                  # primary statistic: plug-in variance where available, else HAC
    t_NC_hac: float              # Bartlett long-run variance of the influence-augmented score
    reject: bool                 # one-sided 5% test on t_NC
    variance: str                # "plug-in" or "HAC"
    bandwidth: int               # Bartlett bandwidth of t_NC_hac
    sigma2: float                # full-sample variance estimator in the correction
    ratio: float                 # sanity ratio R
    mean_psi: float
    mspe_benchmark: float
    mspe_candidate: float
    window: int = None
    n_features: int = None
    penalty: float = None
    notes: list = field(default_factory=list)
    p_DM: float = None           # one-sided p-values, candidate better
    p_CW: float = None
    p_NC: float = None
    p_NC_hac: float = None

    @property
    def gap(self):
        """(MSPE_1 - MSPE_2) / MSPE_1, the out-of-sample R^2 of the candidate over the
        benchmark."""
        return 1.0 - self.mspe_candidate / self.mspe_benchmark

    def summary(self):
        crit = core.CRIT_5
        mark = lambda t: "*" if t > crit else " "

        def row(label, t, p):
            ps = f"{p:>9.4f}" if p is not None else f"{'':>9}"
            return f"  {label:<34}{t:>8.2f}{mark(t)}{ps}"
        lines = ["Noise-corrected test of predictive ability", f"  forecasts n = {self.n}"]
        if self.window is not None and self.n_features is not None:
            lines.append(f"  window T = {self.window}, features P = {self.n_features}, "
                         f"penalty z = {self.penalty:g} (ztil = zT/P = "
                         f"{self.penalty * self.window / self.n_features:g})")
        lines += [
            f"  MSPE benchmark {self.mspe_benchmark:.6g}, candidate {self.mspe_candidate:.6g}, "
            f"gap {self.gap:.4f}",
            f"  sigma2 {self.sigma2:.6g}, mean Psihat {self.mean_psi:.4f}, sanity ratio R "
            f"{self.ratio:.2f}",
            "",
            f"  {'statistic':<34}{'t':>8} {'p-value':>9}",
            row("Diebold-Mariano", self.t_DM, self.p_DM),
            row("Clark-West", self.t_CW, self.p_CW),
        ]
        if self.variance == "plug-in":
            lines.append(row("NC, plug-in variance", self.t_NC, self.p_NC))
        lines.append(row(f"NC, Bartlett HAC (b = {self.bandwidth})", self.t_NC_hac, self.p_NC_hac))
        lines += [
            "",
            f"  * exceeds the one-sided 5% critical value {crit:.3f}; p-values are one-sided",
            f"  decision (NC, {self.variance} variance): "
            f"{'reject H0, the candidate adds predictive ability' if self.reject else 'do not reject H0'}",
        ]
        lines += [f"  note: {s}" for s in self.notes]
        return "\n".join(lines)

    def __str__(self):
        return self.summary()


def _ratio_note(ratio):
    if ratio < 0.9:
        return (f"R = {ratio:.2f} is well below one. With a zero, rolling-mean or exogenous benchmark "
                "R >= 1 in population, with equality when the extra predictors carry no signal; a "
                "value well below one means the correction exceeds the forecast increment.")
    return None


def from_forecasts(y, yhat1, yhat2, psi, sigma2=None, influence=None, bandwidth=None, window=None,
                   sigma2_w=None):
    """The NC test (Bartlett HAC) on forecasts you have produced yourself.

    psi       Psihat_t = ||a_t||^2, where yhat2_t - yhat1_t = a_t' Y is the candidate's
              increment written as weights on the training targets.
    sigma2    variance estimator in the correction: a scalar (a full-sample estimator or a
              known value) or a length-n array (a window estimator).
    influence per-period influence terms h_t of a full-sample sigma2 (see sigma2_global);
              leave None for a known sigma2 or a window estimator.
    bandwidth Bartlett bandwidth; None uses window if given, else default_bandwidth(n).

    The paper's bandwidth-free plug-in variance needs the weights themselves; use compare,
    or nc_plugin directly. sigma2_w is the 0.1-0.2 name of sigma2 and is still accepted.
    """
    if sigma2 is None:
        if sigma2_w is None:
            raise TypeError("from_forecasts needs sigma2")
        sigma2 = sigma2_w
    y, yhat1, yhat2, psi = (np.asarray(v, float) for v in (y, yhat1, yhat2, psi))
    n = len(y)
    b = int(bandwidth) if bandwidth is not None else (int(window) if window else core.default_bandwidth(n))
    dm = classic.dm_test(y, yhat1, yhat2)
    cw = classic.cw_test(y, yhat1, yhat2)
    hac = core.nc_test(y, yhat1, yhat2, psi, sigma2, b, influence=influence)
    s2 = float(np.mean(sigma2))
    ratio = core.sanity_ratio(yhat1, yhat2, psi, sigma2)
    notes = [x for x in [_ratio_note(ratio)] if x]
    return Result(
        n=n, t_DM=dm.statistic, t_CW=cw.statistic, t_NC=hac["t"], t_NC_hac=hac["t"],
        reject=hac["reject"], variance="HAC", bandwidth=b, sigma2=s2, ratio=ratio,
        mean_psi=float(psi.mean()), mspe_benchmark=float(np.mean((y - yhat1) ** 2)),
        mspe_candidate=float(np.mean((y - yhat2) ** 2)), window=window, notes=notes,
        p_DM=dm.p_value, p_CW=cw.p_value, p_NC=hac["p_value"], p_NC_hac=hac["p_value"])


def compare(y, X, benchmark="mean", window=250, penalty=1.0, standardize=True,
            bandwidth=None):
    """Fit the rolling benchmark and ridge candidate, then run DM, CW and the NC test.

    See rolling_ridge for the arguments. The correction uses the full-sample variance
    estimator of sigma2_global. With a 'zero' or 'mean' benchmark, the primary statistic is
    studentised by the paper's plug-in variance (nc_plugin) and the Bartlett version (bandwidth
    T unless given) is reported beside it. With an array of benchmark regressors only the
    Bartlett version is available. Returns a Result; print it for a summary.
    """
    path = rolling_ridge(y, X, benchmark=benchmark, window=window, penalty=penalty,
                         standardize=standardize)
    yfull = np.asarray(y, float).ravel()
    T = path.window
    b = T if bandwidth is None else int(bandwidth)
    if path.benchmark == "regressors":
        H = np.asarray(benchmark, float).reshape(len(yfull), -1)
        s2, _, h = core.sigma2_global(yfull, H=H)
    else:
        s2, _, h = core.sigma2_global(yfull, path.benchmark)
    hac = core.nc_test(path.y, path.yhat1, path.yhat2, path.psi, s2, b, influence=h[path.origin])
    dm = classic.dm_test(path.y, path.yhat1, path.yhat2)
    cw = classic.cw_test(path.y, path.yhat1, path.yhat2)
    ratio = core.sanity_ratio(path.yhat1, path.yhat2, path.psi, s2)
    notes = [x for x in [_ratio_note(ratio)] if x]
    if path.benchmark == "regressors":
        notes.append(_OWN_LAG_NOTE)
        main, variance = hac, "HAC"
    else:
        main, variance = core.nc_plugin(yfull, path.origin, path.weights, path.benchmark), "plug-in"
    return Result(
        n=len(path.y), t_DM=dm.statistic, t_CW=cw.statistic, t_NC=main["t"], t_NC_hac=hac["t"],
        reject=main["reject"], variance=variance, bandwidth=b, sigma2=s2, ratio=ratio,
        mean_psi=float(path.psi.mean()), mspe_benchmark=float(np.mean((path.y - path.yhat1) ** 2)),
        mspe_candidate=float(np.mean((path.y - path.yhat2) ** 2)), window=T,
        n_features=path.n_features, penalty=path.penalty, notes=notes, p_DM=dm.p_value,
        p_CW=cw.p_value, p_NC=main["p_value"], p_NC_hac=hac["p_value"])
