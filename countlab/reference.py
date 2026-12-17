"""Recover the balanced design, check the tie boundary and vary exposure."""

from __future__ import annotations

import csv
import json
from itertools import combinations
from math import comb, log, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import gamma, spearmanr

from . import collapsed
from .model import MIXTURES, PRIORS, REFERENCE_POLICIES, history_weight, validate_panel


def load_reference(directory: Path):
    with (directory / "balanced_totals.csv").open(
        encoding="utf8", newline=""
    ) as source:
        rows = list(csv.DictReader(source))
    labels = np.array([row["group"] for row in rows])
    counts, exposure = validate_panel(
        [int(row["count"]) for row in rows],
        [float(row["exposure"]) for row in rows],
    )
    if len(set(labels)) != len(labels) or not np.all(exposure == exposure[0]):
        raise ValueError(
            "The archived benchmark requires distinct labels and equal exposure"
        )
    legacy = json.loads((directory / "legacy_summary.json").read_text(encoding="utf8"))
    return labels, counts, exposure, legacy


def tie_structure(labels, counts, size):
    """Keep tied ranks equal and enumerate the possible cutoff selections."""
    if not 1 <= size <= len(counts):
        raise ValueError("Selection size must be between one and the group count")
    cutoff = int(np.sort(counts)[-size])
    above = sorted(labels[counts > cutoff].tolist())
    tied = sorted(labels[counts == cutoff].tolist())
    slots = size - len(above)
    return dict(
        selected=size,
        cutoff=cutoff,
        above=above,
        tied=tied,
        remaining_slots=slots,
        possible_lists=comb(len(tied), slots),
        minimum_overlap=len(above) + max(0, 2 * slots - len(tied)),
        maximum_overlap=size,
    )


def local_log_ratio(mu):
    """Log density ratio for the historical and weak components at known mu."""
    if np.any(np.asarray(mu) <= 0):
        raise ValueError("A positive population mean is required")
    h = PRIORS["historical"]
    weak = PRIORS["weak"]
    return gamma.logpdf(mu, h.shape, scale=1 / h.rate) - gamma.logpdf(
        mu, weak.shape, scale=1 / weak.rate
    )


def borrowing_curve(fit, grid, counts, exposure, errors):
    """Check component weights by integrating the conditional membership rule."""
    ratios = local_log_ratio(grid.mu)
    likelihood = grid.loglik(counts, exposure)
    discrepancies = []
    for name, initial in MIXTURES.items():
        # Construct the mixture posterior directly from unnormalised log masses.
        weak = np.log1p(-initial) + grid.log_prior["weak"]
        historical = np.log(initial) + grid.log_prior["historical"]
        mixture = likelihood + np.logaddexp(weak, historical)
        marginal = np.exp(mixture - logsumexp(mixture)).sum(axis=0)
        integrated = marginal @ history_weight(ratios, initial)
        expected = collapsed.components(fit, name)["historical"]
        discrepancies.append(abs(float(integrated) / expected - 1))
    errors["history_weight_max_relative"] = max(discrepancies)
    rows = []
    for value in np.arange(1, 201) / 10:
        ratio = local_log_ratio(value)
        row = dict(mu=value, log_density_ratio=ratio)
        row.update({name: history_weight(ratio, w) for name, w in MIXTURES.items()})
        rows.append(row)
    return rows


def rank_table(labels, counts, size, slopes):
    rows = []
    for count in sorted(np.unique(counts), reverse=True):
        tied = labels[counts == count]
        above = int((counts > count).sum())
        row = dict(
            count=int(count),
            groups="|".join(sorted(tied)),
            frequency=len(tied),
            first_rank=above + 1,
            last_rank=above + len(tied),
            midrank=above + (len(tied) + 1) / 2,
            top10_share=min(len(tied), max(0, size - above)) / len(tied),
        )
        for name, (a, b) in slopes.items():
            row[name] = a + b * count
        rows.append(row)
    return rows


def _cross_check(fit, grid, counts, exposure, errors):
    """Compare absolute evidence and posterior expectations on each fixed panel."""
    joint = grid.posterior(counts, exposure)
    for name, (log_z, w) in joint.items():
        component = fit[name]
        direct = [log_z, np.sum(w * grid.mu), np.sum(w * grid.kappa)]
        reduced = [component.log_z, component.mu, component.kappa]
        for t in np.unique(exposure):
            direct.extend(
                [
                    np.sum(w * grid.alpha / (grid.kappa + t)),
                    np.sum(w / (grid.kappa + t)),
                ]
            )
            reduced.extend(component.affine(t))
        errors["reference_max_abs"] = max(
            errors["reference_max_abs"],
            float(np.max(np.abs(np.subtract(direct, reduced)))),
        )
    return joint


def leave_one_out(s, t, fit, grid, errors):
    """Identical count and exposure pairs need just one refit per distinct total."""
    rows = []
    for count, multiplicity in zip(*np.unique(s, return_counts=True)):
        held = np.flatnonzero(s == count)[0]
        reduced_s = np.delete(s, held)
        reduced_t = np.delete(t, held)
        reduced = collapsed.fit(reduced_s, reduced_t)
        posterior = grid.posterior(reduced_s, reduced_t)
        mass = np.exp(grid.loglik([count], [t[held]]))
        conditional = {key: np.sum(w * mass) for key, (_, w) in posterior.items()}
        for mix, initial in MIXTURES.items():
            w = history_weight(
                posterior["historical"][0] - posterior["weak"][0], initial
            )
            conditional[mix] = (1 - w) * conditional["weak"] + w * conditional[
                "historical"
            ]
        for name in REFERENCE_POLICIES:
            full_z = collapsed.log_evidence(fit, name)
            omit_z = collapsed.log_evidence(reduced, name)
            log_p = full_z - omit_z
            errors["loo_max_abs"] = max(
                errors["loo_max_abs"], abs(log_p - log(conditional[name]))
            )
            mean = collapsed.average(reduced, name, lambda c: c.mu)
            rows.append(
                dict(
                    count=int(count),
                    frequency=int(multiplicity),
                    prior=name,
                    predicted_count=mean * t[held],
                    nll=-log_p,
                )
            )
    return rows


def _pair_probability(fit, name, joint, conditional):
    return float(
        sum(
            weight * np.sum(joint[key][1] * conditional)
            for key, weight in collapsed.components(fit, name).items()
        )
    )


def balanced(labels, s, t, legacy, grid, errors):
    fit = collapsed.fit(s, t)
    joint = _cross_check(fit, grid, s, t, errors)
    loo = leave_one_out(s, t, fit, grid, errors)
    curve = borrowing_curve(fit, grid, s, t, errors)
    top = tie_structure(labels, s, 10)
    cut = top["cutoff"]
    nearest = int(min(s[s > cut]))
    if (nearest, cut) != (14, 13):
        raise ValueError("The archived cutoff pair has changed")
    pair = grid.superiority(nearest, t[0], cut, t[0])
    slopes = {}
    rows = []
    for name in REFERENCE_POLICIES:
        a, b = collapsed.average(fit, name, lambda c: c.affine(t[0]))
        slopes[name] = (a, b)
        if b <= 0 or not 0 < t[0] * b < 1:
            raise ArithmeticError("Invalid posterior mean slope")
        historical = legacy["sampled"].get(name, {})
        loo_sum = sum(r["frequency"] * r["nll"] for r in loo if r["prior"] == name)
        rows.append(
            dict(
                prior=name,
                mu=collapsed.average(fit, name, lambda c: c.mu),
                mu_q025=collapsed.mu_quantile(fit, name, 0.025),
                mu_q975=collapsed.mu_quantile(fit, name, 0.975),
                kappa=collapsed.average(fit, name, lambda c: c.kappa),
                intercept=a,
                slope=b,
                pooling_weight=1 - t[0] * b,
                effective_target=a / (1 - t[0] * b),
                log_evidence=collapsed.log_evidence(fit, name),
                p_14_gt_13=_pair_probability(fit, name, joint, pair),
                new_group_p5=collapsed.average(fit, name, lambda c: c.predict()[-1]),
                loo_nll=loo_sum / len(s),
                archived_mu=historical.get("posterior_mu"),
            )
        )
    ranks = rank_table(labels, s, 10, slopes)
    rates = {name: a + b * s for name, (a, b) in slopes.items()}
    correlations = [
        float(spearmanr(rates[i], rates[j]).statistic)
        for i, j in combinations(REFERENCE_POLICIES, 2)
    ]
    np.testing.assert_allclose(correlations, 1, atol=1e-12, rtol=0)
    tied = grid.superiority(cut, t[0], cut, t[0])
    tied_probability = _pair_probability(fit, "weak", joint, tied)
    np.testing.assert_allclose(tied_probability, 0.5, atol=1e-12, rtol=0)
    details = dict(
        groups=len(labels),
        events=int(s.sum()),
        exposure_per_group=float(t[0]),
        observed_rate=float(s.sum() / t.sum()),
        distinct_totals=len(ranks),
        tied_pairs=sum(comb(r["frequency"], 2) for r in ranks),
        boundary=top,
        tied_pair_superiority=tied_probability,
        spearman_with_midranks=min(correlations),
        posterior_history_mass_mix50=float(
            collapsed.components(fit, "mix50")["historical"]
        ),
        log_bayes_factor_history_vs_weak=fit["historical"].log_z - fit["weak"].log_z,
        known_mu_equal_density_points=[
            brentq(local_log_ratio, 0.01, 7),
            brentq(local_log_ratio, 7, 20),
        ],
        archived_inversions={
            k: v["distinct_count_inversions"] for k, v in legacy["sampled"].items()
        },
    )
    return rows, ranks, loo, curve, details


def direct_pair_draws(component, *, draws=200_000, seed=890617):
    """Independently simulate the rate pair A=(1,1) and B=(11,10)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    cdf = np.cumsum(component.weights.ravel())
    cell = np.searchsorted(cdf / cdf[-1], rng.random(draws))
    i, j = np.unravel_index(cell, component.weights.shape)
    mu = rng.gamma(component.shape[i, 0], 1 / component.rate[j])
    k = component.k[j]
    a = rng.gamma(k * mu + 1, 1 / (k + 1))
    b = rng.gamma(k * mu + 11, 1 / (k + 10))
    return a - b


def _sample_check(component, exact_gap, exact_prob):
    sample = direct_pair_draws(component)
    win = sample > 0
    gap_se = sample.std(ddof=1) / sqrt(len(sample))
    win_se = win.std(ddof=1) / sqrt(len(sample))
    if (
        abs(sample.mean() - exact_gap) > 5 * gap_se
        or abs(win.mean() - exact_prob) > 5 * win_se
    ):
        raise ArithmeticError("Direct draws disagree with integrated pair comparison")
    return dict(
        draws=len(sample),
        seed=890617,
        simulated_gap=float(sample.mean()),
        simulated_gap_mcse=float(gap_se),
        simulated_probability=float(win.mean()),
        simulated_probability_mcse=float(win_se),
    )


def exposure_path(s, t, grid, errors):
    """Append two groups to the same background. Hold their raw rates fixed."""
    rows = []
    for exposure in range(1, 11):
        extended_s = np.r_[s, exposure, 11]
        extended_t = np.r_[t, exposure, 10]
        fit = collapsed.fit(extended_s, extended_t)
        joint = _cross_check(fit, grid, extended_s, extended_t, errors)
        pair = grid.superiority(exposure, exposure, 11, 10)
        for name in REFERENCE_POLICIES:
            offset_a, slope_a = collapsed.average(
                fit, name, lambda c: c.affine(exposure)
            )
            offset_b, slope_b = collapsed.average(fit, name, lambda c: c.affine(10))
            a = offset_a + slope_a * exposure
            b = offset_b + slope_b * 11
            p = _pair_probability(fit, name, joint, pair)
            rows.append(
                dict(
                    exposure_a=exposure,
                    count_a=exposure,
                    exposure_b=10,
                    count_b=11,
                    prior=name,
                    mean_a=a,
                    mean_b=b,
                    gap=a - b,
                    p_a_gt_b=p,
                    choice_mean="A" if a > b else "B",
                    choice_probability="A" if p > 0.5 else "B",
                )
            )
            if exposure == 1 and name == "historical":
                errors["historical_pair"] = _sample_check(fit[name], a - b, p)
    return rows


def run(directory, grid):
    labels, s, t, archive = load_reference(directory)
    errors = dict(
        prior_mass_max_abs=max(
            abs(float(np.expm1(logsumexp(z)))) for z in grid.log_prior.values()
        ),
        reference_max_abs=0.0,
        loo_max_abs=0.0,
    )
    anchor, ranks, loo, curve, details = balanced(labels, s, t, archive, grid, errors)
    exposure = exposure_path(s, t, grid, errors)
    if (
        max(
            errors[k]
            for k in (
                "reference_max_abs",
                "loo_max_abs",
                "prior_mass_max_abs",
                "history_weight_max_relative",
            )
        )
        > 1e-8
    ):
        raise ArithmeticError(f"Independent quadratures differ {errors}")
    tables = dict(
        balanced=anchor, ranks=ranks, loo=loo, exposure=exposure, borrowing=curve
    )
    return tables, details, errors
