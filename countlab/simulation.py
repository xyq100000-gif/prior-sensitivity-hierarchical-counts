"""Paired predictive experiments for a new group with one unit of exposure."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.special import gammainc, rel_entr
from scipy.stats import nbinom

from . import collapsed
from .grid import Grid
from .model import MIXTURES, history_weight


@dataclass
class Forecast:
    mu: np.ndarray
    bins: np.ndarray
    historical_mass: np.ndarray | None = None


def six_bins(shape, rate):
    """Poisson predictive probabilities mixed over a gamma rate."""
    law = nbinom(shape, rate / (1 + rate))
    return np.stack([law.pmf(y) for y in range(5)] + [law.sf(4)], axis=-1)


def simulate_cell(plan, groups, target, zeros):
    """Draw independent panels. Integrate the future group law without sampling it."""
    seed = np.random.SeedSequence([plan["seed"], groups, target, zeros])
    rng = np.random.Generator(np.random.PCG64(seed))
    size = (plan["replicates_per_cell"], groups)
    fraction = zeros / 100
    rate = plan["gamma_rate"]
    shape = target * rate / (1 - fraction)
    intensity = rng.gamma(shape, 1 / rate, size=size)
    if fraction:
        intensity[rng.random(size) < fraction] = 0
    observed = rng.poisson(intensity * plan["training_exposure_per_group"])
    truth = (1 - fraction) * six_bins(shape, rate)
    truth[0] += fraction
    return observed, truth


def candidates(batch, counts, exposure):
    """The pooled baseline estimates one rate with a Gamma(1,1) prior."""
    estimates = {key: Forecast(z.mu, z.bins) for key, z in batch.items()}
    weak, historical = batch["weak"], batch["historical"]
    for name, weight in MIXTURES.items():
        w = history_weight(historical.log_z - weak.log_z, weight)
        estimates[name] = Forecast(
            weak.mu * (1 - w) + historical.mu * w,
            weak.bins * (1 - w[:, None]) + historical.bins * w[:, None],
            w,
        )
    shape = 1 + counts.sum(axis=1)
    rate = 1 + counts.shape[1] * exposure
    estimates["pooled"] = Forecast(shape / rate, six_bins(shape, rate))
    return estimates


def cdf_at_truth(batch, estimates, y, exposure, target):
    """Diagnostic only. Forecasts have already been made on the full grid.

    A second integral ending at sqrt(true mu) avoids interpolating the CDF
    between quadrature nodes. Retain the normalisation of the full prior.
    """
    lower = Grid(nodes=192, upper=sqrt(target)).panels(y, exposure)
    probability = {}
    for name, result in lower.items():
        mass = np.exp(result.log_z - batch[name].log_z)
        if not np.isfinite(mass).all() or mass.max() > 1 + 5e-7:
            raise ArithmeticError("Invalid posterior CDF")
        probability[name] = np.minimum(mass, 1)
    for name in MIXTURES:
        w = estimates[name].historical_mass
        probability[name] = (1 - w) * probability["weak"] + w * probability[
            "historical"
        ]
    probability["pooled"] = gammainc(
        1 + y.sum(axis=1), target * (1 + y.shape[1] * exposure)
    )
    return probability


def evaluate(bins, truth, fp, fn):
    """Expected excess log loss and regret for a binary action on counts of 5+."""
    if not np.isfinite(bins).all() or (bins <= 0).any():
        raise FloatingPointError("Invalid predictive probability")
    np.testing.assert_allclose(bins.sum(axis=1), 1, rtol=0, atol=1e-10)
    kl = rel_entr(truth, bins).sum(axis=1)
    alert = bins[:, -1] > fp / (fp + fn)
    loss_alert = fp * (1 - truth[-1])
    loss_no_alert = fn * truth[-1]
    regret = np.where(alert, loss_alert, loss_no_alert) - min(loss_alert, loss_no_alert)
    return kl, alert, regret


def mcse(values):
    return np.std(values, ddof=1) / sqrt(len(values))


def summarise(observed, truth, forecasts, cdf, label, target, plan):
    costs = plan["false_positive_cost"], plan["false_negative_cost"]
    ref_log, _, ref_regret = evaluate(forecasts["weak"].bins, truth, *costs)
    for name, pred in forecasts.items():
        kl, action, regret = evaluate(pred.bins, truth, *costs)
        difference = kl - ref_log
        change = regret - ref_regret
        err = pred.mu - target
        event = pred.bins[:, -1]
        mass = pred.historical_mass
        below = cdf[name] < 0.025
        above = cdf[name] > 0.975
        covered = ~(below | above)
        out = dict(
            population=label,
            groups=observed.shape[1],
            true_mu=target,
            prior=name,
            replicates=len(observed),
            true_p5=truth[-1],
            mu_bias=err.mean(),
            mu_rmse=np.sqrt(np.mean(err**2)),
            mu95_coverage=covered.mean(),
            mu95_coverage_mcse=mcse(covered),
            truth_below95=below.mean(),
            truth_above95=above.mean(),
            mean_p5=event.mean(),
            excess_brier=np.mean((event - truth[-1]) ** 2),
            excess_log=kl.mean(),
            excess_log_mcse=mcse(kl),
            delta_log_vs_weak=difference.mean(),
            delta_log_mcse=mcse(difference),
            alert_rate=action.mean(),
            regret=regret.mean(),
            delta_regret_vs_weak=change.mean(),
            delta_regret_mcse=mcse(change),
            history_mean=None,
            history_q10=None,
            history_median=None,
            history_q90=None,
        )
        if mass is not None:
            out["history_mean"] = mass.mean()
            out["history_q10"], out["history_median"], out["history_q90"] = np.quantile(
                mass, [0.1, 0.5, 0.9]
            )
        yield out


def check_panels(batch, y, exposure, errors, cdf, target):
    """Cross-check central and extreme panels against analytic mu integration."""
    totals = y.sum(axis=1)
    indices = {0, totals.argmin(), totals.argmax(), (y == 0).sum(axis=1).argmax()}
    for i in sorted(indices):
        exact = collapsed.fit(y[i], np.full(y.shape[1], exposure))
        for name, estimate in batch.items():
            reference = exact[name]
            for attr in ("log_z", "mu", "kappa"):
                diff = abs(float(getattr(estimate, attr)[i]) - getattr(reference, attr))
                errors[attr] = max(errors[attr], diff)
            delta = np.max(abs(estimate.bins[i] - reference.predict()))
            errors["bins"] = max(errors["bins"], float(delta))
            diff = abs(float(cdf[name][i]) - reference.mu_cdf(target))
            errors["mu_cdf"] = max(errors["mu_cdf"], diff)
        errors["panels"] += 1


def run(grid, plan, *, verbose=True, cost_rows=None):
    if plan["future_exposure"] != 1 or plan["outcomes"] != [
        "0",
        "1",
        "2",
        "3",
        "4",
        "5+",
    ]:
        raise ValueError("This study evaluates six outcomes at one unit of exposure")
    if list(MIXTURES.values()) != plan["prior_weights_on_history"]:
        raise ValueError("Mixture weights disagree with the design")
    exposure = plan["training_exposure_per_group"]
    errors = dict(panels=0, log_z=0.0, mu=0.0, kappa=0.0, bins=0.0, mu_cdf=0.0)
    rows = []
    for design in plan["designs"]:
        label = design["population"]
        for groups in plan["group_counts"]:
            for target in design["population_means"]:
                y, truth = simulate_cell(
                    plan, groups, target, design["structural_zero_percent"]
                )
                batch = grid.panels(y, exposure)
                forecasts = candidates(batch, y, exposure)
                if cost_rows is not None:
                    from .costs import sensitivity
                    cost_rows.extend(sensitivity(label, groups, target, truth, forecasts))
                cdf = cdf_at_truth(batch, forecasts, y, exposure, target)
                check_panels(batch, y, exposure, errors, cdf, target)
                rows.extend(summarise(y, truth, forecasts, cdf, label, target, plan))
            if verbose:
                print(f"Scored {label} panels with {groups} groups", flush=True)
    if max(errors[k] for k in ("log_z", "mu", "kappa", "bins", "mu_cdf")) > 5e-7:
        raise ArithmeticError(
            f"Reference integral differs from the simulation grid {errors}"
        )
    return rows, errors
