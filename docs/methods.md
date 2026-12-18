# How much can a region learn from its neighbours?

Here a peer is any other area in the training sample. No geographical adjacency graph is used. A forecast assigns probabilities to the count of reported fatal collisions, including zero. Each area contributes once per target year. The reported performance is conditional on a particular panel of revised data.

**Start here** · [Plan written before scoring](design.md) · [Data and attribution](../data/provenance.md) · [Population priors](bayes.md) · [Dynamic models](dynamic.md) · [Total and allocation](aggregates.md) · [External comparison](external.md) · [Geographic transfer](transfer.md)

## Four different questions

| Question | Admissible inputs | Output |
|---|---|---|
| Forecast a known area | Collision and exposure histories through t−2 | `known` in [scores](../results/scores.csv) |
| Predict without local counts | No collision history for any area in an entire fold. Its old mileage, road length and labels remain available. | `hidden` and `country` |
| Check the combined load | Same local distributions coupled in two ways | [British totals](../results/national.csv) |
| Rank historical records for review | A known area's predictive distribution and five-year threshold, fixed before looking at the target count | [Review lists](../results/review.csv) |

## Area models

For each target year from 2020 to 2025 take a **copy** of data through $T=t-2$. Carry $e_{iT}$, in billions of motor vehicle miles, into the target year. In 2022 the method can therefore learn from 2020 but cannot use 2021. The oldest histories begin in 2004. Selection averages natural log loss for 2012–18, leaving 2019 for diagnostics. A [machine-readable snapshot](../results/selection.json) fixes inputs, selected methods and development tables. The [information boundaries](design.md) document the limited preview of an official spreadsheet and the absence of a real-time data vintage.

| Family | Implementation and role |
|---|---|
| `pooled`, `year`, `direct` | Aggregate the last five years across eligible areas, use one local year, or use five local years. For $S$ historical events and $E$ exposure the rate has Gamma shape $S+1/2$ and rate $E$. Mixing Poisson counts over that rate includes parameter uncertainty. |
| `wide`, `tight`, `loose`, `low`, `high`, `one` | [Integrate over both population parameters](bayes.md). Use five years except for `one`, which uses one year and the `wide` prior. New areas get the population predictive distribution. |
| `fixed`, `slow`, `fast`, `diffuse` | [Filter relative log rates](dynamic.md) against a changing annual reference. These variants differ in persistence or spread. |
| `intercept`, `inventory`, `roads` | Same empirical Bayes regression, with additional features introduced in stages. |
| `recent`, `history`, `trend` | Keep only five years in the regression, add earlier reporting composition to that short-window model, or estimate a clipped trend for the reference rate using the full-history model. |
| `annual` | The marginal of the [annual shock experiment](aggregates.md), added after the 19-model development comparison. |

### Regression with an offset

Define $g_s=(0.5+\sum_{i\in A}y_{is})/\sum_{i\in A}e_{is}$ for each completed year and training set $A$. Let $b_i=\sum_s g_s e_{is}$ and $C_i=\sum_s y_{is}$. Conditional on this fitted reference, assume an area multiplier with a Gamma prior of shape $a$ and rate $a/\exp(x_i^\top\beta)$. Poisson counts then imply a negative binomial total with mean $b_i\exp(x_i^\top\beta)$ and shape $a$.

[The solver](../ratepanel/context.py) maximises the penalised marginal likelihood with analytic scores and checks the projected gradient. The quadratic penalties correspond to independent normals with standard deviations 1 on the intercept, 0.5 on other coefficients, and 1.5 on log shape. Their centres are zero except for log shape, centred on log 10. The code limits coefficients to ±3 and log shape to [−2.5, 7]. It polishes an interior optimum by solving the score equations.

- `inventory` adds log vehicle miles per road mile and log road miles. Standardise on training rows only, then clip at ±4 standard deviations.
- `roads` additionally supplies Wales, Scotland and London indicators. Identification under whole-country exclusion is limited. [Transfer diagnostics](transfer.md) explain the role of regularisation.
- `history` takes the earlier fractions of rural, higher-limit and motorway injury reports from before the latest five years, with 0.5 added to the numerator and 1 to the denominator. It requires local collision records.
- Project the reference using the geometric average of its last three values with weights 1, 2 and 4 in chronological order. `trend` adds a five-year log-linear slope clipped to ±0.08 per year. The distance from the centre of the weighted reference to the target is the horizon plus 4/7 years.

For a known area the conditional posterior shape and rate are $a+C_i$ and $a/\exp(x_i^\top\beta)+b_i$. Multiply the predicted reference rate by projected mileage to obtain the future offset. For a withheld area remove both $C_i$ and $b_i$ in the update. This model plugs in the fitted regression, reference and dispersion. It does not propagate uncertainty in all those estimates.

### What survived changes in setting?

Negative numbers indicate lower log loss for the first method. The 95% ranges below resample all six records of an area together 10,000 times, conditional on the fitted predictions and years. They are descriptive, with no adjustment for spatial dependence, model search or temporal shocks.

| Contrast | Mean change | Area resampling range | Years ahead | 2024–25 |
|---|---:|---:|---:|---:|
| Known · hierarchical versus direct five years | −0.02850 | −0.04301 to −0.01442 | 4/6 | −0.01194 |
| Known · roads versus intercept | −0.00132 | −0.00593 to +0.00326 | 4/6 | −0.00432 |
| Hidden · roads versus intercept | −0.09316 | −0.13922 to −0.04682 | 6/6 | −0.14151 |
| Country · roads versus intercept | +0.00941 | −0.05971 to +0.07907 | 3/6 | −0.05439 |

The selected `roads` model was best by development log score for both known and hidden areas. On known evaluation areas, `trend` had the lowest observed loss (2.26256) and `roads` scored 2.27515. Keep the original choice visible. The hierarchical-versus-direct gain for known areas was concentrated at low exposures. Sorting each year by available mileage gives differences of −0.06523 in the smallest 50, −0.02502 in the middle 99 and +0.00136 in the largest 50. See [all contrasts](../results/contrasts.csv), [area losses](../results/losses.csv) and [annual scores](../results/annual.csv).

## Proper scores and diagnostics

The main local loss is $-\log p_i(y_i)$ in nats. Ranked probability score is $\sum_k(F_i(k)-\mathbf{1}\{y_i\leq k\})^2$. Lower values are better. Local RPS uses 0 through 128 with a final category for 129 and above. The code keeps the original mass on 0–128 and rejects observations or required quantiles outside that grid. Analytical means and variances refer to the complete distribution.

A central interval runs from the smallest integer attaining 5% cumulative probability to the smallest attaining 95%. [Scores](../results/scores.csv) report both empirical coverage and the average enclosed model probability, which can exceed 90% for discrete outcomes. [PIT bins](../results/pit.csv) integrate a uniform draw across each observed probability jump. Other columns include absolute error of the predictive mean, bias as forecast minus observation, and squared probability error for a zero and for crossing the review threshold. `expected_events` and `events` are proportions of area records in the relevant cell.

`mileage` substitutes actual target mileage, `projected` extrapolates the last two-year log change with the annual log rate clipped to ±0.05, and `later` uses an additional year of history. These are separate diagnostics. For `roads`, losses are 2.23672, 2.34742 and 2.24605 respectively. Giving the model final mileage helps on average but hurts in each of the last three years.

## Prior sensitivity and the decision

On 2015–19 data alone, [the reference posterior](../results/rates.csv) puts more than 99% population weight on the lowest-exposure history. Of 19,701 unordered pairs, [136](../results/reversals.csv) have opposite orderings by posterior mean and probability of being higher. Excluding the Isles of Scilly leaves 132. The largest reversal has a probability of only 46.86% for the higher-mean area. The calculation integrates the conditional Beta comparison at each population posterior node, using the shared node for both areas. These are near ties.

[Peer thinning](../results/peers.csv) keeps all real outcomes intact. Within each outer fold, sort eligible training codes using a seeded hash for each repeat. Use the first 8 or 32 and compare with all 159 or 160 eligible areas. Weight fold losses by held size. Five subsets share targets and do not create independent replications. The log loss difference between `tight` and `loose` changes from +0.00133 with all histories to −0.04752 with eight. The five-prior range rises from 0.00162 to 0.07523.

For known areas define $q=\max(3,\lceil 1.5\bar y_{5}\rceil)$ using the most recent five **available** counts. An event is $Y\ge q$. Excess units are $(Y-q+1)_+$ so reaching the cutoff contributes one. [Expected excess](../ratepanel/distribution.py) subtracts $\sum_{j=1}^{q-1}P(Y\ge j)$ from the complete predictive mean. With equal review costs and additive rewards, selecting the largest expected contributions maximises the expected score. Ties follow area code order. The hidden-area probability score instead uses a fixed q of 10.

For `roads` at 20 records a year, [probability ranking](../results/records.csv) reached 45 of 158 qualifying records against 57.27 expected hits. Ranking by expected excess reached 43 and ranking by mean count reached one. The random expectation was 15.88. Larger areas also tend to face higher thresholds. These outcomes depend on the definition of a record of interest. No treatment or prevention effect is estimated.
