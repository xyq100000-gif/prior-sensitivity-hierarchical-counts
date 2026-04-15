# Methods note

## Scope

This repository isolates one methodological issue from a grouped-count analysis: the interaction between **historical priors**, **partial pooling**, and **predictive checking** in a hierarchical Poisson-Gamma model.

The dataset is fully synthetic. The group labels have no substantive interpretation; they are placeholders used to study how prior choice changes posterior behavior.

## Statistical specification

For groups `i = 1, ..., G` and periods `j = 1, ..., K`,

```text
mu ~ Gamma(mu_shape, mu_rate)
kappa ~ Gamma(kappa_shape, kappa_rate)
lambda_i | mu, kappa ~ Gamma(kappa * mu, kappa)
y_ij | lambda_i ~ Poisson(lambda_i)
```

This parameterization makes the interpretation explicit:

- `mu` is the population-level target toward which group-specific rates are shrunk.
- `kappa` controls pooling strength.

Given `K` observations per group and group mean `ybar_i`, the posterior mean of `lambda_i` has the form

```text
E[lambda_i | mu, kappa, y_i]
= K / (kappa + K) * ybar_i + kappa / (kappa + K) * mu
```

so prior sensitivity can be read directly as movement in the posterior distribution of `mu` and, through it, the shrinkage target.

## Prior scenarios

Three prior settings are compared.

1. `historical_conflict`  
   `mu ~ Gamma(36, 6)`, so the prior mean for `mu` is 6 with relatively high concentration.

2. `historical_discounted`  
   `mu ~ Gamma(3.6, 0.6)`, so the prior mean remains 6 but the concentration is much lower.

3. `weakly_informative`  
   `mu ~ Gamma(1, 1)`, placing the prior mean for `mu` near 1.

In all scenarios, `kappa ~ Gamma(6, 2)`.

This design separates two distinct questions:

- what happens when the historical target is misaligned with the current data;
- how much discounting is needed before that target stops dominating the shrinkage direction.

## Posterior computation

The script integrates out the latent group-specific rates `lambda_i` and samples the two-dimensional marginal posterior of `(mu, kappa)` with a random-walk Metropolis algorithm on `(log mu, log kappa)`.

For group totals `s_i = sum_j y_ij`, the marginal log posterior is proportional to

```text
log p(mu, kappa | Y)
= log p(mu) + log p(kappa)
  + sum_i [
      log Gamma(s_i + kappa * mu)
      - log Gamma(kappa * mu)
      + (kappa * mu) log kappa
      - (s_i + kappa * mu) log(kappa + K)
    ]
```

up to constants in `(mu, kappa)`.

After sampling `(mu, kappa)`, the exact conditional posterior is used to recover group-level rates:

```text
lambda_i | mu, kappa, Y ~ Gamma(kappa * mu + s_i, kappa + K)
```

This yields:

- posterior summaries for each `lambda_i`;
- posterior summaries for `mu` and `kappa`;
- posterior predictive replicated data;
- rank-stability comparisons across prior scenarios.

## Main numerical results

Observed summaries of the synthetic dataset:

- overall mean = **0.976**
- zero proportion = **0.444**
- max count = **8**
- between-group SD = **0.765**

Prior-predictive coverage of the four observed summary metrics:

- `historical_conflict`: **0/4**
- `historical_discounted`: **2/4**
- `weakly_informative`: **4/4**

Posterior population mean `mu`:

- `historical_conflict`: **1.357** [1.079, 1.742]
- `historical_discounted`: **1.003** [0.823, 1.219]
- `weakly_informative`: **0.971** [0.796, 1.166]

Posterior-predictive coverage of the same four summary metrics:

- `historical_conflict`: **4/4**
- `historical_discounted`: **4/4**
- `weakly_informative`: **4/4**

Rank comparison between `historical_conflict` and `weakly_informative`:

- Spearman rank correlation = **0.996**
- top-10 overlap = **9/10**
- mean absolute rank difference = **0.880**

The top five groups are identical across all three priors: **G18, G16, G49, G50, G13**.

## Interpretation

The results support a specific conclusion rather than a vague “priors matter” claim.

- The historical prior mismatch is visible before fitting through prior-predictive failure.
- Updating restores acceptable posterior predictive fit in all three scenarios.
- Group ordering is highly stable.
- The most persistent effect of the mismatched historical prior is movement in the posterior population mean, which changes the direction of shrinkage even after the data are incorporated.

That combination—predictive recovery with continued movement in the shrinkage target—is the main point of the repository.

## Reproducibility

Run:

```bash
pip install -r requirements.txt
python src/run_analysis.py
```

The script writes all final figures and summary tables to `results/`.
