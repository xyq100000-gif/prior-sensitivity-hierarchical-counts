"""Model definitions shared by two independent numerical integrations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class GammaPrior:
    shape: float
    rate: float


# Shape and rate, including the gamma normalising constants in both solvers.
PRIORS = {
    "weak": GammaPrior(1.0, 1.0),
    "historical": GammaPrior(36.0, 6.0),
    "discounted": GammaPrior(3.6, 0.6),
}
KAPPA = GammaPrior(6.0, 2.0)
MIXTURES = {"mix10": 0.1, "mix50": 0.5, "mix90": 0.9}
REFERENCE_POLICIES = (*PRIORS, "mix50")


def validate_panel(counts, exposure):
    """Group totals and exposure must describe the same nonempty panel."""
    s = np.asarray(counts, dtype=float)
    t = np.asarray(exposure, dtype=float)
    if not s.size or s.ndim != 1 or s.shape != t.shape:
        raise ValueError("Expected two nonempty vectors with matching lengths")
    if not np.isfinite(s).all() or (s < 0).any() or (s != np.floor(s)).any():
        raise ValueError("Counts must be finite nonnegative integers")
    if not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError("Exposure must be finite and positive")
    return s.astype(np.int64), t


def history_weight(log_bayes_factor, initial):
    """Posterior mass on the historical component of a proper prior mixture."""
    if not 0 < initial < 1:
        raise ValueError("The initial mixture weight must lie in (0, 1)")
    return expit(log_bayes_factor + np.log(initial) - np.log1p(-initial))


def mixture_evidence(weak_log_z, historical_log_z, initial):
    """Log marginal probability of the panel under a two-component prior."""
    if not 0 < initial < 1:
        raise ValueError("The initial mixture weight must lie in (0, 1)")
    return np.logaddexp(
        weak_log_z + np.log1p(-initial), historical_log_z + np.log(initial)
    )
