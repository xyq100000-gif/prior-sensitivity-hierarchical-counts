# Updating a local collision rate over time

For a previously observed area, how much weight should a forecast give to recent changes in its collision rate relative to the wider panel? The four settings below use the same exposure input, annual reference rates, initial prior and count likelihood. They vary persistence and forecast spread.

A count is a **fatal collision**. A collision involving several fatalities still contributes one event. Exposure is measured in billions of motor vehicle miles.

## The information available at the cutoff

Let $T$ be the last observed year and $h$ the forecast horizon in years. All historical counts $y_{it}$ and exposures $e_{it}$ end at $T$. The main two-year forecast uses $e_{iT}$ as the target exposure. A separate analysis supplies the actual target exposure retrospectively. Neither calculation uses any intervening observation.

For each completed year form the pooled reference rate

$$
g_t = \frac{0.5+\sum_i y_{it}}{\sum_i e_{it}}.
$$

The half-event correction keeps the reference positive even in a year with no events. Use a geometric mean of the latest three completed rates at either horizon,

$$
\widehat g_{T+h} = \exp\{(4\log g_T+2\log g_{T-1}+\log g_{T-2})/7\}.
$$

For shorter histories, truncate and renormalise the weights. The common reference can adjust after a shock appears in the observed history. No intervention date is supplied. The procedure uses the data as supplied and cannot establish which revisions were available on an actual historical release date.

## A persistent relative rate

The historical working likelihood and latent process are

$$
\begin{aligned}
y_{it}\mid z_{it} &\sim \mathrm{Poisson}(e_{it}g_t\exp z_{it}),\\
z_{i1}&\sim N(c,s^2),\\
z_{i,t+1}\mid z_{it}&\sim N(c+\rho(z_{it}-c),s^2(1-\rho^2)).
\end{aligned}
$$

Here $s=0.5$ and $c=-s^2/2$. The initial relative rate $\exp z$ has mean one. The transition preserves this prior distribution before observing counts. A zero count contributes its full Poisson likelihood. No log transform of an observed local count is needed.

| Setting | Annual persistence $\rho$ | Additional log spread $a$ | Interpretation |
|---|---|---|---|
| `fixed` | 1.00 | 0 | Constant local multiplier, changing common reference |
| `slow` | 0.98 | 0 | Annual innovation standard deviation about 0.10 on the log scale |
| `fast` | 0.90 | 0 | Annual innovation standard deviation about 0.22 |
| `diffuse` | 0.98 | 0.20 | Same history updates as slow, wider forecast |

These are fixed alternatives for development comparisons. The filter updates the distribution of $z$ after each completed year. In the fixed case, the area count total and the sum of $e_{it}g_t$ suffice for this update.

For the target, integrate over the unseen years in a single transition. Conditional on the last latent value $z$, the forecast log multiplier has mean and variance

$$
c+\rho^h(z-c)-ha^2/2,\qquad s^2(1-\rho^{2h})+ha^2.
$$

The additional forecast factor in the diffuse setting has mean one. It widens the predictive distribution while preserving the slow model's mean. It does not feed back into historical rate estimates.

## Reading the predictive distribution

At each grid point $z_j$ set $\lambda_j=e^*_{i,T+h}\widehat g_{T+h}\exp z_j$ using the caller's exposure. With forecast probabilities $w_j$ over the grid,

$$
\begin{aligned}
m &= \sum_j w_j\lambda_j,\\
\operatorname{Var}(Y)&=m+\sum_j w_j(\lambda_j-m)^2,\\
P(Y=k)&=\sum_j w_j\exp(-\lambda_j)\lambda_j^k/k!.
\end{aligned}
$$

The returned mass columns cover integers from zero to the requested maximum. Retain the remaining probability above this maximum when scoring tails. Both moments use the full mixture. Zero target exposure gives a point mass at zero.

These are marginal forecasts conditional on a plug-in reference and an exposure scenario. Each historical area contributes to its year's pooled rate. The method supplies no joint uncertainty distribution for that rate or for an unobserved future exposure. Summing marginal variances would miss shared shocks. Forecast calibration must be checked on later observations. For a discrete interval, compare observed coverage with the model probability between its actual integer endpoints as well as the nominal level.

## Numerical checks

The filter evaluates Gaussian transitions on a regular log-rate grid. It normalises observation weights after subtracting the largest log weight. The default support spans −5 to 5. If an endpoint receives probability at least $10^{-10}$ the calculation retries on −8 to 8 and raises an error if that support remains inadequate. The grid has at least 25 points per unit of log rate. Higher counts and longer fixed-rate histories trigger finer spacing. The implementation rejects requests needing more than 256 points per unit under its precision rule.

The [integration check](../scripts/check_dynamic.py) reads only 2004–2017 for 199 areas, projects to 2019 using 2017 exposures and independently reconstructs the reference rate. It repeats all four settings with 1,201 grid points spanning −6 to 6. Maximum absolute discrepancies in the mean, variance and each count mass from zero to 128 were all below $10^{-12}$ in the recorded run. Agreement at two resolutions checks integration accuracy. It provides no evidence about predictive calibration.

The [synthetic tests](../tests/test_dynamic.py) independently integrate three Gaussian latent variables by Gauss–Hermite quadrature and check a concentrated fixed-rate posterior with adaptive integration. They also cover both horizons, recent reversals, exposure units, zero counts, omitted tails and the diffuse variance identity.

From the repository root, run

```sh
python -B scripts/check_dynamic.py
python -B -m unittest discover -s tests -p test_dynamic.py
```

Use `--data` to supply a panel with the same initial rows and `--out` for a new CSV path. No additional data are needed for the synthetic tests.
