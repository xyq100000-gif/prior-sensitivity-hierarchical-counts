"""Empirical Bayes regression on a scale of exposure relative to a common year effect."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize, root
from scipy.special import digamma, gammaln

from .data import require


def design(history, training, extra=False):
    """The basic design uses no collision history, even for the training areas."""
    e = history.e[-1]
    length = history.length[-1]
    z = [np.log(1000 * e / length), np.log(length)]
    if extra:
        # Historical composition of police reports, excluding the latest five years.
        # Not admissible in the cold-start comparison.
        denominator = history.all[:-5].sum(0) + 1
        z.extend(
            (a[:-5].sum(0) + 0.5) / denominator
            for a in (history.rural, history.fast, history.motorway)
        )
    train = np.asarray(training, bool)
    features = np.stack(z, axis=1)
    centre = features[train].mean(axis=0)
    scale = np.maximum(1e-6, features[train].std(axis=0))
    scaled = np.clip((features - centre) / scale, -4, 4)
    return np.column_stack(
        [
            np.ones(len(e)),
            scaled,
            np.asarray(history.country) == "Wales",
            np.asarray(history.country) == "Scotland",
            [code.startswith("E09") for code in history.codes],
        ]
    )


def objective(theta, total, offset, X):
    """Penalised negative marginal log likelihood for area totals."""
    beta, logshape = theta[:-1], theta[-1]
    a = np.exp(logshape)
    logmu = X @ beta + np.log(offset)
    denom = np.logaddexp(logshape, logmu)
    obj = (
        gammaln(total + a)
        - gammaln(a)
        - gammaln(total + 1)
        + a * (logshape - denom)
        + total * (logmu - denom)
    ).sum()
    r = (total + a) * np.exp(-denom)
    score_b = X.T @ (total - np.exp(logmu) * r)
    score_shape = a * np.sum(digamma(total + a) - digamma(a) + logshape + 1 - denom - r)
    prior = np.zeros_like(theta)
    prior[-1] = np.log(10)
    scale = np.ones_like(theta) * 0.5
    scale[0] = 1
    scale[-1] = 1.5
    gap = (theta - prior) / scale
    return 0.5 * (gap @ gap) - obj, gap / scale - np.r_[score_b, score_shape]


@dataclass(frozen=True)
class Regression:
    coefficients: np.ndarray
    shape: float
    mean: np.ndarray
    gradient: float


def estimate(total, offset, X, training):
    training = np.asarray(training, bool)
    require(
        training.sum() > X.shape[1] and training.shape == total.shape, "Context training mask"
    )
    init = np.zeros(X.shape[1] + 1)
    init[-1] = np.log(10)
    result = minimize(
        objective,
        init,
        args=(total[training], offset[training], X[training]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-3, 3)] * X.shape[1] + [(-2.5, 7)],
        options=dict(maxiter=200, ftol=1e-13, gtol=1e-8, maxls=50),
    )
    opt = result.x
    args = (total[training], offset[training], X[training])
    bottom = np.r_[np.repeat(-3, X.shape[1]), -2.5]
    top = np.r_[np.repeat(3, X.shape[1]), 7]
    # Polish an interior optimum by solving the score equations directly.
    if np.all((bottom < opt) & (opt < top)):
        proposal = root(lambda t: objective(t, *args)[1], opt, tol=1e-10).x
        if (
            np.all((proposal > bottom) & (proposal < top))
            and objective(proposal, *args)[0] <= result.fun + 1e-7
        ):
            opt = proposal
    gradient = objective(opt, *args)[1]
    projected = np.clip(opt - gradient, bottom, top) - opt
    residual = np.max(np.abs(projected))
    require(np.isfinite(result.fun) and residual < 1e-6, "Unstable context likelihood")
    return Regression(opt[:-1], np.exp(opt[-1]), np.exp(X @ opt[:-1]), residual)


def context(
    history,
    future,
    training,
    window=None,
    extra=False,
    level="weighted",
    horizon=2,
    feature_set="full",
):
    """Predict all areas. Held areas contribute no counts or fitted local posterior."""
    train = np.asarray(training, bool)
    require(not extra or train.all(), "Report composition unavailable in a cold start")
    w = len(history.y) if window is None else window
    e = history.e[-w:]
    y = history.y[-w:, train]
    annual = (y.sum(axis=1) + 0.5) / e[:, train].sum(axis=1)
    # A common intensity is estimated from completed years only.
    predicted = np.exp(np.average(np.log(annual[-3:]), weights=[1, 2, 4]))
    if level == "slope":
        # An alternative national trajectory. Clip the annual log change at eight percent.
        slope = np.clip(np.polyfit(np.arange(5), np.log(annual[-5:]), 1)[0], -0.08, 0.08)
        predicted *= np.exp((horizon + 4 / 7) * slope)
    elif level != "weighted":
        raise ValueError("Unexpected common rate")
    offset = annual @ e
    total = np.zeros(len(train), float)
    total[train] = y.sum(0)
    features = design(history, train, extra)
    if feature_set == "intercept":
        features = features[:, :1]
    elif feature_set == "inventory":
        features = features[:, :3]
    else:
        require(feature_set == "full", "Unknown feature set")
    reg = estimate(total, offset, features, train)
    shape = reg.shape + total
    rate = reg.shape / reg.mean + np.where(train, offset, 0.0)
    return shape, rate, predicted * future, reg
