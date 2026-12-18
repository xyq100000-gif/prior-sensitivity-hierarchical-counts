"""Predictive distributions on 0..128, retaining residual mass above the grid."""

from dataclasses import dataclass
import numpy as np
from scipy.special import gammaln

from .data import K, require


@dataclass(frozen=True)
class Prediction:
    mean: np.ndarray
    var: np.ndarray
    pmf: np.ndarray

    def __post_init__(self):
        m, v, p = self.mean, self.var, self.pmf
        require(
            m.ndim == 1 and v.shape == m.shape and p.shape == (len(m), K + 1),
            "Distribution shapes",
        )
        require(
            np.all(np.isfinite(p) & (p >= 0)) and np.all(p.sum(1) < 1 + 1e-9),
            "Invalid probabilities",
        )
        require(np.all(np.isfinite(m + v) & (m > 0) & (v > 0)), "Nonpositive moments")
        # Check the minimum possible contribution from the residual bucket.
        lower = p @ np.arange(K + 1) + np.maximum(0, 1 - p.sum(1)) * (K + 1)
        require(np.all(m + 1e-6 >= lower), "Mean below truncated support")
        for a in (m, v, p):
            a.flags.writeable = False

    @property
    def cdf(self):
        return np.minimum(1, self.pmf.cumsum(1))

    def intervals(self):
        c = self.cdf
        lo = (c < 0.05).sum(1)
        hi = (c < 0.95).sum(1)
        require(np.all(hi <= K), "Widen the grid before reporting intervals")
        left = np.column_stack((np.zeros(len(lo)), c))
        idx = np.arange(len(lo))
        return lo, hi, c[idx, hi] - left[idx, lo]

    def tails(self, cutoff):
        q = np.asarray(cutoff)
        require(
            q.shape == self.mean.shape and q.dtype.kind in "iu" and np.all((q >= 1) & (q <= K)),
            "Unsupported threshold",
        )
        sf = 1 - self.cdf
        p = sf[np.arange(len(q)), q - 1]
        # E[(Y-q+1)+] = E[Y] - E[min(Y,q-1)]. No truncation of the upper tail.
        over = self.mean - (sf * (np.arange(K + 1) < (q - 1)[:, None])).sum(1)
        require(np.all(over + 1e-7 >= p), "Tail expectation smaller than tail probability")
        return p, np.maximum(over, p)

    def metrics(self, observed, threshold):
        y = np.asarray(observed)
        require(
            y.dtype.kind in "iu" and np.all((0 <= y) & (y <= K)) and y.shape == self.mean.shape,
            "Outcome beyond supported grid",
        )
        ix = np.arange(len(y))
        mass = self.pmf[ix, y]
        require(np.all(mass > 0), "An observation has zero predictive mass")
        event = y >= threshold
        p, over = self.tails(threshold)
        c = self.cdf
        lo, hi, actual = self.intervals()
        return dict(
            nll=-np.log(mass),
            rps=((c - (np.arange(K + 1) >= y[:, None])) ** 2).sum(1),
            mae=np.abs(self.mean - y),
            bias=self.mean - y,
            coverage=((lo <= y) & (y <= hi)).astype(float),
            expected_coverage=actual,
            width=hi - lo,
            brier=(event - p) ** 2,
            zero_brier=((y == 0) - self.pmf[:, 0]) ** 2,
            expected_events=p,
            events=event.astype(float),
        )


def gamma_predict(shape, rate, future):
    a, b, x = (np.asarray(v, dtype=float) for v in np.broadcast_arrays(shape, rate, future))
    require(a.ndim == 1 and np.all((a > 0) & (b > 0) & (x > 0)), "Gamma parameters")
    mean = x * a / b
    # Work in logs so very small per-area cutoffs remain distinguishable.
    j = np.arange(K + 1)
    logp = gammaln(a[:, None] + j) - gammaln(a[:, None]) - gammaln(j + 1)
    logp -= a[:, None] * np.log1p(x / b)[:, None] + np.log1p(b / x)[:, None] * j
    return Prediction(mean, mean + mean * x / b, np.exp(logp))


def mix(fits, weights):
    w = np.asarray(weights)
    require(
        len(w) == len(fits) and np.all(w >= 0) and abs(w.sum() - 1) < 1e-10, "Mixture weights"
    )
    mean = sum(x * f.mean for x, f in zip(w, fits))
    var = sum(x * (f.var + (f.mean - mean) ** 2) for x, f in zip(w, fits))
    return Prediction(mean, var, sum(x * f.pmf for x, f in zip(w, fits)))


def pit(probs, y, bins=10):
    """Integrate a uniform randomiser over each discrete CDF jump."""
    c = probs.cdf
    j = np.arange(len(y))
    p = probs.pmf[j, y]
    lower = np.column_stack((np.zeros(len(j)), c))[j, y]
    border = np.linspace(0, 1, bins + 1)
    # Balanced residual allocation in case an extreme probability rounds to zero width.
    r = np.clip((border - lower[:, None]) / p[:, None], 0.0, 1.0)
    r[:, 0] = 0.0
    r[:, -1] = 1.0
    return np.diff(r, axis=1)
