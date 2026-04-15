#!/usr/bin/env python3
"""End-to-end analysis for prior sensitivity in a hierarchical count model.

Model
-----
mu ~ Gamma(mu_shape, mu_rate)
kappa ~ Gamma(kappa_shape, kappa_rate)
lambda_i | mu, kappa ~ Gamma(kappa * mu, kappa)
y_ij | lambda_i ~ Poisson(lambda_i)

Computation
-----------
The group-level rates lambda_i are integrated out. The script samples the marginal
posterior of (mu, kappa) with a random-walk Metropolis algorithm on log(mu), log(kappa),
then recovers lambda_i from the exact conditional Gamma posterior.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Dict

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "simulated_grouped_counts.csv"
TABLE_DIR = REPO_ROOT / "results" / "tables"
FIG_DIR = REPO_ROOT / "results" / "figures"

PRIOR_SCENARIOS: Dict[str, Dict[str, float]] = {
    "historical_conflict": {
        "mu_shape": 36.0,
        "mu_rate": 6.0,
        "kappa_shape": 6.0,
        "kappa_rate": 2.0,
    },
    "historical_discounted": {
        "mu_shape": 3.6,
        "mu_rate": 0.6,
        "kappa_shape": 6.0,
        "kappa_rate": 2.0,
    },
    "weakly_informative": {
        "mu_shape": 1.0,
        "mu_rate": 1.0,
        "kappa_shape": 6.0,
        "kappa_rate": 2.0,
    },
}


def ensure_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_data(path: Path) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    df = pd.read_csv(path)
    groups = df["group_id"].tolist()
    y = df.drop(columns=["group_id"]).to_numpy(dtype=int)
    return df, y, groups


def summarize_observed(y: np.ndarray) -> pd.DataFrame:
    observed_means = y.mean(axis=1)
    return pd.DataFrame(
        {
            "metric": ["overall_mean", "zero_proportion", "max_count", "between_group_sd"],
            "value": [
                y.mean(),
                (y == 0).mean(),
                y.max(),
                observed_means.std(ddof=1),
            ],
        }
    )


def prior_scenarios_df() -> pd.DataFrame:
    rows = []
    for scenario, pars in PRIOR_SCENARIOS.items():
        rows.append(
            {
                "scenario": scenario,
                "mu_shape": pars["mu_shape"],
                "mu_rate": pars["mu_rate"],
                "mu_prior_mean": pars["mu_shape"] / pars["mu_rate"],
                "mu_prior_sd": np.sqrt(pars["mu_shape"]) / pars["mu_rate"],
                "kappa_shape": pars["kappa_shape"],
                "kappa_rate": pars["kappa_rate"],
                "kappa_prior_mean": pars["kappa_shape"] / pars["kappa_rate"],
                "kappa_prior_sd": np.sqrt(pars["kappa_shape"]) / pars["kappa_rate"],
            }
        )
    return pd.DataFrame(rows)


def draw_metrics(y_rep: np.ndarray) -> dict[str, float]:
    return {
        "overall_mean": float(y_rep.mean()),
        "zero_proportion": float((y_rep == 0).mean()),
        "max_count": float(y_rep.max()),
        "between_group_sd": float(y_rep.mean(axis=1).std(ddof=1)),
    }


def summarize_interval_draws(draw_df: pd.DataFrame, observed_df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    rows = []
    for metric in [c for c in draw_df.columns if c not in {"draw", "scenario"}]:
        values = draw_df[metric].to_numpy()
        lower_95, median, upper_95 = np.quantile(values, [0.025, 0.5, 0.975])
        observed = float(observed_df.loc[observed_df["metric"] == metric, "value"].iloc[0])
        rows.append(
            {
                "scenario": scenario,
                "metric": metric,
                "lower_95": lower_95,
                "median": median,
                "upper_95": upper_95,
                "observed": observed,
                "observed_in_95_interval": bool(lower_95 <= observed <= upper_95),
            }
        )
    return pd.DataFrame(rows)


def sample_prior_predictive(scenario: str, pars: Dict[str, float], n_groups: int, n_periods: int, n_draws: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mu = rng.gamma(shape=pars["mu_shape"], scale=1.0 / pars["mu_rate"], size=n_draws)
    kappa = rng.gamma(shape=pars["kappa_shape"], scale=1.0 / pars["kappa_rate"], size=n_draws)
    lam = rng.gamma(shape=(kappa * mu)[:, None], scale=1.0 / kappa[:, None], size=(n_draws, n_groups))
    y_rep = rng.poisson(lam[:, :, None], size=(n_draws, n_groups, n_periods))

    rows = []
    for draw_id in range(n_draws):
        rows.append({"draw": draw_id + 1, "scenario": scenario, **draw_metrics(y_rep[draw_id])})
    return pd.DataFrame(rows)


def log_posterior(log_mu: float, log_kappa: float, group_sums: np.ndarray, n_periods: int, pars: Dict[str, float]) -> float:
    mu = np.exp(log_mu)
    kappa = np.exp(log_kappa)
    a_mu, b_mu = pars["mu_shape"], pars["mu_rate"]
    a_kappa, b_kappa = pars["kappa_shape"], pars["kappa_rate"]
    t = kappa * mu

    log_prior = (a_mu - 1.0) * np.log(mu) - b_mu * mu + (a_kappa - 1.0) * np.log(kappa) - b_kappa * kappa
    log_marginal = np.sum(
        gammaln(group_sums + t)
        - gammaln(t)
        + t * np.log(kappa)
        - (group_sums + t) * np.log(kappa + n_periods)
    )
    return float(log_prior + log_marginal + log_mu + log_kappa)


def metropolis_chain(
    pars: Dict[str, float],
    group_sums: np.ndarray,
    n_periods: int,
    start: tuple[float, float],
    n_iter: int,
    burnin: int,
    thin: int,
    proposal_sd: tuple[float, float],
    seed: int,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    log_mu, log_kappa = np.log(start[0]), np.log(start[1])
    current_log_post = log_posterior(log_mu, log_kappa, group_sums, n_periods, pars)
    proposal_sd = np.array(proposal_sd, dtype=float)

    retained = []
    batch = 100
    batch_accepts = 0
    total_accepts = 0

    for it in range(n_iter):
        proposal = np.array([log_mu, log_kappa]) + rng.normal(scale=proposal_sd, size=2)
        proposal_log_post = log_posterior(proposal[0], proposal[1], group_sums, n_periods, pars)

        if np.log(rng.random()) < proposal_log_post - current_log_post:
            log_mu, log_kappa = float(proposal[0]), float(proposal[1])
            current_log_post = proposal_log_post
            batch_accepts += 1
            total_accepts += 1

        if it < burnin and (it + 1) % batch == 0:
            rate = batch_accepts / batch
            proposal_sd *= np.exp(np.clip(rate - 0.30, -0.25, 0.25))
            batch_accepts = 0

        if it >= burnin and ((it - burnin) % thin == 0):
            retained.append((np.exp(log_mu), np.exp(log_kappa)))

    return np.asarray(retained), float(total_accepts / n_iter)


def fit_scenario(
    scenario: str,
    pars: Dict[str, float],
    y: np.ndarray,
    groups: list[str],
    observed_df: pd.DataFrame,
    seed: int,
    n_iter: int = 30000,
    burnin: int = 10000,
    thin: int = 10,
    n_chains: int = 2,
) -> dict[str, pd.DataFrame | np.ndarray]:
    group_sums = y.sum(axis=1)
    n_groups, n_periods = y.shape
    starts = [
        (max(y.mean() * 0.8, 0.1), 2.0),
        (max(y.mean() * 1.4, 0.1), 3.5),
    ]

    chains = []
    acceptances = []
    for chain_id in range(n_chains):
        draws, acceptance = metropolis_chain(
            pars=pars,
            group_sums=group_sums,
            n_periods=n_periods,
            start=starts[chain_id],
            n_iter=n_iter,
            burnin=burnin,
            thin=thin,
            proposal_sd=(0.12, 0.12),
            seed=seed + 17 * chain_id,
        )
        chains.append(draws)
        acceptances.append(acceptance)

    chains_arr = np.stack(chains, axis=0)
    idata = az.from_dict(posterior={"mu": chains_arr[:, :, 0], "kappa": chains_arr[:, :, 1]})
    diagnostics = az.summary(idata, var_names=["mu", "kappa"])

    mu_draws = chains_arr[:, :, 0].reshape(-1)
    kappa_draws = chains_arr[:, :, 1].reshape(-1)

    rng = np.random.default_rng(seed + 999)
    lambda_draws = rng.gamma(
        shape=(kappa_draws * mu_draws)[:, None] + group_sums[None, :],
        scale=1.0 / (kappa_draws[:, None] + n_periods),
    )
    population_mean_draws = mu_draws.copy()

    observed_mean_by_group = y.mean(axis=1)
    max_index = np.argmax(lambda_draws, axis=1)

    class_summary = pd.DataFrame(
        {
            "scenario": scenario,
            "group_id": groups,
            "observed_mean": observed_mean_by_group,
            "posterior_mean": lambda_draws.mean(axis=0),
            "lower_95": np.quantile(lambda_draws, 0.025, axis=0),
            "median": np.quantile(lambda_draws, 0.5, axis=0),
            "upper_95": np.quantile(lambda_draws, 0.975, axis=0),
            "prob_above_observed_overall_mean": (lambda_draws > y.mean()).mean(axis=0),
            "prob_above_population_mean": (lambda_draws > population_mean_draws[:, None]).mean(axis=0),
            "prob_highest": np.array([(max_index == j).mean() for j in range(n_groups)]),
        }
    ).sort_values("posterior_mean", ascending=False, ignore_index=True)

    hyper_rows = []
    for parameter, values in {
        "mu": mu_draws,
        "kappa": kappa_draws,
        "alpha": kappa_draws * mu_draws,
        "beta": kappa_draws,
        "population_mean": population_mean_draws,
    }.items():
        hyper_rows.append(
            {
                "scenario": scenario,
                "parameter": parameter,
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "lower_95": float(np.quantile(values, 0.025)),
                "median": float(np.quantile(values, 0.5)),
                "upper_95": float(np.quantile(values, 0.975)),
            }
        )
    hyperparameter_summaries = pd.DataFrame(hyper_rows)

    mcmc_rows = []
    for parameter in ["mu", "kappa"]:
        mcmc_rows.append(
            {
                "scenario": scenario,
                "parameter": parameter,
                "effective_sample_size": float(diagnostics.loc[parameter, "ess_bulk"]),
                "rhat": float(diagnostics.loc[parameter, "r_hat"]),
                "mean_acceptance": float(np.mean(acceptances)),
            }
        )
    mcmc_diagnostics = pd.DataFrame(mcmc_rows)

    posterior_predictive_rows = []
    for draw_id in range(lambda_draws.shape[0]):
        y_rep = rng.poisson(lambda_draws[draw_id][:, None], size=(n_groups, n_periods))
        posterior_predictive_rows.append({"draw": draw_id + 1, "scenario": scenario, **draw_metrics(y_rep)})
    posterior_predictive_draws = pd.DataFrame(posterior_predictive_rows)
    posterior_predictive_intervals = summarize_interval_draws(posterior_predictive_draws, observed_df, scenario)

    shrinkage_weight = kappa_draws / (kappa_draws + n_periods)
    posterior_means = class_summary.set_index("group_id")["posterior_mean"].reindex(groups).to_numpy()
    shift = posterior_means - observed_mean_by_group

    shrinkage_summary = pd.DataFrame(
        {
            "scenario": [scenario],
            "posterior_population_mean": [population_mean_draws.mean()],
            "posterior_kappa_mean": [kappa_draws.mean()],
            "mean_shrinkage_weight": [shrinkage_weight.mean()],
            "mean_absolute_shift": [np.mean(np.abs(shift))],
            "max_upward_shift": [np.max(shift)],
            "max_downward_shift": [np.min(shift)],
            "n_groups_shifted_up": [int(np.sum(shift > 0))],
            "n_groups_shifted_down": [int(np.sum(shift < 0))],
        }
    )

    top_groups = class_summary.head(5).copy()
    top_groups.insert(1, "rank", np.arange(1, len(top_groups) + 1))

    return {
        "class_summary": class_summary,
        "hyperparameter_summaries": hyperparameter_summaries,
        "mcmc_diagnostics": mcmc_diagnostics,
        "posterior_predictive_intervals": posterior_predictive_intervals,
        "shrinkage_summary": shrinkage_summary,
        "top_groups": top_groups,
    }


def pairwise_rank_summary(class_summary_df: pd.DataFrame, scenario_a: str, scenario_b: str, top_n: int = 10) -> pd.DataFrame:
    a = class_summary_df.loc[class_summary_df["scenario"] == scenario_a].sort_values("group_id")
    b = class_summary_df.loc[class_summary_df["scenario"] == scenario_b].sort_values("group_id")

    rank_a = a["posterior_mean"].rank(ascending=False, method="first")
    rank_b = b["posterior_mean"].rank(ascending=False, method="first")

    top_a = a.sort_values("posterior_mean", ascending=False)["group_id"].head(top_n)
    top_b = b.sort_values("posterior_mean", ascending=False)["group_id"].head(top_n)

    return pd.DataFrame(
        {
            "scenario_a": [scenario_a],
            "scenario_b": [scenario_b],
            "spearman_rank_correlation": [spearmanr(rank_a, rank_b).statistic],
            "pearson_posterior_mean_correlation": [pearsonr(a["posterior_mean"], b["posterior_mean"]).statistic],
            "top_n": [top_n],
            "top_n_overlap": [len(set(top_a).intersection(set(top_b)))],
            "mean_absolute_rank_difference": [np.mean(np.abs(rank_a.to_numpy() - rank_b.to_numpy()))],
        }
    )


def plot_predictive_intervals(interval_df: pd.DataFrame, outpath: Path, title: str) -> None:
    metrics = ["overall_mean", "zero_proportion", "max_count", "between_group_sd"]
    scenarios = list(PRIOR_SCENARIOS.keys())

    positions, labels, lower, upper, median, observed = [], [], [], [], [], []
    idx = 0
    for scenario in scenarios:
        for metric in metrics:
            row = interval_df.loc[(interval_df["scenario"] == scenario) & (interval_df["metric"] == metric)].iloc[0]
            positions.append(idx)
            labels.append(f"{scenario}\n{metric}")
            lower.append(row["lower_95"])
            upper.append(row["upper_95"])
            median.append(row["median"])
            observed.append(row["observed"])
            idx += 1

    x = np.asarray(positions)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.errorbar(
        x,
        median,
        yerr=[np.array(median) - np.array(lower), np.array(upper) - np.array(median)],
        fmt="o",
        capsize=3,
    )
    ax.scatter(x, observed, marker="x")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_title(title)
    ax.set_ylabel("Metric value")
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def plot_posterior_intervals(class_summary_df: pd.DataFrame, outpath: Path) -> None:
    ordering = (
        class_summary_df.loc[class_summary_df["scenario"] == "weakly_informative"]
        .sort_values("posterior_mean", ascending=False)["group_id"]
        .head(15)
        .tolist()
    )
    scenarios = list(PRIOR_SCENARIOS.keys())
    offsets = np.linspace(-0.22, 0.22, len(scenarios))
    base_x = np.arange(len(ordering))

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for offset, scenario in zip(offsets, scenarios):
        subset = class_summary_df.loc[
            (class_summary_df["scenario"] == scenario) & (class_summary_df["group_id"].isin(ordering))
        ].copy()
        subset["group_id"] = pd.Categorical(subset["group_id"], categories=ordering, ordered=True)
        subset = subset.sort_values("group_id")
        x = base_x + offset
        y = subset["posterior_mean"].to_numpy()
        yerr = np.vstack([y - subset["lower_95"].to_numpy(), subset["upper_95"].to_numpy() - y])
        ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=2, label=scenario)

    ax.set_xticks(base_x)
    ax.set_xticklabels(ordering, rotation=45, ha="right")
    ax.set_ylabel("Posterior mean and 95% interval")
    ax.set_title("Posterior group-rate intervals under three priors")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def plot_population_mean_by_prior(hyper_df: pd.DataFrame, outpath: Path) -> None:
    subset = hyper_df.loc[hyper_df["parameter"] == "population_mean"].copy()
    subset["scenario"] = pd.Categorical(
        subset["scenario"],
        categories=list(PRIOR_SCENARIOS.keys()),
        ordered=True,
    )
    subset = subset.sort_values("scenario").reset_index(drop=True)

    x = np.arange(len(subset))
    y = subset["mean"].to_numpy()
    yerr = np.vstack([y - subset["lower_95"].to_numpy(), subset["upper_95"].to_numpy() - y])

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(subset["scenario"], rotation=20, ha="right")
    ax.set_ylabel("Posterior population mean")
    ax.set_title("Posterior shrinkage target under alternative priors")
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def plot_rank_stability(class_summary_df: pd.DataFrame, outpath: Path) -> None:
    a = class_summary_df.loc[class_summary_df["scenario"] == "historical_conflict"].sort_values("group_id")
    b = class_summary_df.loc[class_summary_df["scenario"] == "weakly_informative"].sort_values("group_id")
    rank_a = a["posterior_mean"].rank(ascending=False, method="first")
    rank_b = b["posterior_mean"].rank(ascending=False, method="first")

    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    ax.scatter(rank_a, rank_b, s=28)
    low = min(rank_a.min(), rank_b.min())
    high = max(rank_a.max(), rank_b.max())
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set_xlabel("Rank under historical_conflict")
    ax.set_ylabel("Rank under weakly_informative")
    ax.set_title("Rank stability across prior targets")
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    _, y, groups = load_data(DATA_PATH)
    observed_df = summarize_observed(y)
    observed_df.to_csv(TABLE_DIR / "observed_summary.csv", index=False)
    prior_scenarios_df().to_csv(TABLE_DIR / "prior_scenarios.csv", index=False)

    prior_interval_frames = []
    class_frames = []
    hyper_frames = []
    diag_frames = []
    posterior_interval_frames = []
    shrink_frames = []
    top_frames = []

    n_groups, n_periods = y.shape

    for idx, (scenario, pars) in enumerate(PRIOR_SCENARIOS.items()):
        prior_draws = sample_prior_predictive(
            scenario=scenario,
            pars=pars,
            n_groups=n_groups,
            n_periods=n_periods,
            n_draws=2000,
            seed=2026 + 10 * idx,
        )
        prior_interval_frames.append(summarize_interval_draws(prior_draws, observed_df, scenario))

        fit = fit_scenario(
            scenario=scenario,
            pars=pars,
            y=y,
            groups=groups,
            observed_df=observed_df,
            seed=3000 + 100 * idx,
        )
        class_frames.append(fit["class_summary"])
        hyper_frames.append(fit["hyperparameter_summaries"])
        diag_frames.append(fit["mcmc_diagnostics"])
        posterior_interval_frames.append(fit["posterior_predictive_intervals"])
        shrink_frames.append(fit["shrinkage_summary"])
        top_frames.append(fit["top_groups"])

    prior_intervals_df = pd.concat(prior_interval_frames, ignore_index=True)
    class_summary_df = pd.concat(class_frames, ignore_index=True)
    hyper_df = pd.concat(hyper_frames, ignore_index=True)
    diag_df = pd.concat(diag_frames, ignore_index=True)
    posterior_intervals_df = pd.concat(posterior_interval_frames, ignore_index=True)
    shrink_df = pd.concat(shrink_frames, ignore_index=True)
    top_df = pd.concat(top_frames, ignore_index=True)

    rank_summary_df = pd.concat(
        [pairwise_rank_summary(class_summary_df, a, b) for a, b in itertools.combinations(PRIOR_SCENARIOS.keys(), 2)],
        ignore_index=True,
    )

    prior_intervals_df.to_csv(TABLE_DIR / "prior_predictive_intervals.csv", index=False)
    class_summary_df.to_csv(TABLE_DIR / "posterior_class_summaries.csv", index=False)
    hyper_df.to_csv(TABLE_DIR / "hyperparameter_summaries.csv", index=False)
    diag_df.to_csv(TABLE_DIR / "mcmc_diagnostics.csv", index=False)
    posterior_intervals_df.to_csv(TABLE_DIR / "posterior_predictive_intervals.csv", index=False)
    rank_summary_df.to_csv(TABLE_DIR / "rank_stability_pairwise.csv", index=False)
    shrink_df.to_csv(TABLE_DIR / "shrinkage_summary.csv", index=False)
    top_df.to_csv(TABLE_DIR / "top_groups_by_scenario.csv", index=False)

    plot_predictive_intervals(
        prior_intervals_df,
        FIG_DIR / "prior_predictive_vs_observed.png",
        "Prior predictive intervals vs observed metrics",
    )
    plot_population_mean_by_prior(hyper_df, FIG_DIR / "posterior_population_mean_by_prior.png")
    plot_posterior_intervals(class_summary_df, FIG_DIR / "posterior_intervals_by_prior.png")
    plot_predictive_intervals(
        posterior_intervals_df,
        FIG_DIR / "posterior_predictive_vs_observed.png",
        "Posterior predictive intervals vs observed metrics",
    )
    plot_rank_stability(class_summary_df, FIG_DIR / "rank_stability_historical_vs_weak.png")


if __name__ == "__main__":
    main()
