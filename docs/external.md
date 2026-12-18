# A second country challenges the finding

**The drift forecast fails its primary comparison.** With only the six years 2020–25 in Great Britain, drift looked promising for the combined total. With 12 years and two national panels it failed to beat the baseline on mean ranked probability score in either country. A narrower comparison at matched means did carry over.

[Question and fixed rules](replication_plan.md) · [Data credits](../data/provenance.md) · [Implementation](../ratepanel/external.py) · [All 165 rows](../results/external.csv)

## Why change the experiment?

Britain has 199 harmonised study areas with roadway information. Australia supplies 8 state and territory counts in this exercise. To keep the comparison portable, the second analysis uses only annual fatal crash counts. Each model is refitted within its own country. It uses no shared parameter estimates. Scores are compared **within** each panel because their scales depend on the size and variability of the target.

The structure of the comparison was written after the British experiments and before constructing the Australian panel. The [study note](replication_plan.md) mentions public headlines visible during data discovery. It has no external registration. Britain informs the choice of approach. Australia provides the external challenge, with a separate source and a different aggregation scheme.

## A common conditional allocation

Choose a target $t$ from 2014 to 2025. Use only data through $T=t-2$, starting in 2004. Define $a_i=0.5+\sum_{s=T-4}^{T}Y_{is}$ and $A=\sum_i a_i$. A common vector of concentration parameters $a$ governs how the total is divided.

**Product law.** Independent negative binomials of shape $a_i$ and common success probability $p$ have total $S\sim\mathrm{NB}(A,p)$ with mean $A(1-p)/p$. The conditional probability for a vector $y$ summing to $s$ is

$$
P(y\mid S=s)=
\frac{s!\,\Gamma(A)}{\Gamma(A+s)}
\prod_i\frac{\Gamma(a_i+y_i)}{\Gamma(a_i)y_i!}.
$$

This is Dirichlet-multinomial and contains no $p$. For a five-year baseline take $p=5/6$. Its mean is $A/5$, exceeding the unadjusted five-year mean by 19.9 in Britain and 0.8 in Australia because the half-count applies in every area.

**Top-down law.** Use a [discretised lognormal forecast](aggregates.md) for $S$ with either no drift or a drift estimated from alternate-year changes. Then allocate with exactly the same conditional law. For area $i$, integrate a beta-binomial mass at the actual $y_i$ over all considered totals, without applying the small-count grid from the British study.

**Matched product law.** If $m$ is the mean of either discretised forecast, set $p=A/(A+m)$. Now every area has the same mean $ma_i/A$ as its top-down counterpart. The total distributions still differ in variance and tails. This changes marginal probabilities as well as dependence. The matched experiment cannot isolate dependence alone. The [paired British experiment](aggregates.md) can.

A useful check follows from this factorisation. At a common realised vector, the difference in joint log loss equals the difference in log loss of its total. It is one piece of evidence. All three product rules must also agree with direct multiplication of independent area probabilities. The code checks both ways of computing the scores.

## Results on identical annual cutoffs

| Dataset and method | Mean RPS ↓ | 90% hits | Width | Area log loss ↓ | Joint log loss ↓ |
|---|---:|---:|---:|---:|---:|
| Britain · five-year product | 90.24 | 6/12 | 147.6 | 2.3265 | 462.98 |
| Britain · drift | 109.50 | 11/12 | 611.4 | 2.3427 | 459.65 |
| Britain · drift-matched product | 135.89 | 3/12 | 136.2 | 2.3468 | 467.02 |
| Britain · level | 81.17 | 12/12 | 793.8 | 2.3241 | 459.46 |
| Britain · level-matched product | 74.71 | 7/12 | 144.7 | 2.3213 | 461.94 |
| Australia · five-year product | 66.32 | 4/12 | 120.6 | 4.4057 | 35.25 |
| Australia · drift | 67.39 | 10/12 | 260.4 | 4.2569 | 33.68 |
| Australia · drift-matched product | 76.95 | 3/12 | 116.6 | 4.5480 | 36.38 |
| Australia · level | 54.70 | 10/12 | 292.1 | 4.1114 | 33.18 |
| Australia · level-matched product | 63.24 | 4/12 | 119.7 | 4.3643 | 34.91 |

For drift minus each comparator, negative differences favour drift.

| Panel and comparator | 2014–19 | 2020–25 | All years | Annual wins | Range after removing one target year |
|---|---:|---:|---:|---:|---:|
| Britain · baseline | +51.23 | −12.72 | +19.25 | 5/12 | +1.24 to +37.09 |
| Australia · baseline | +9.50 | −7.36 | +1.07 | 6/12 | −12.12 to +12.08 |
| Britain · matched | −38.89 | −13.90 | −26.40 | 9/12 | −32.52 to −22.79 |
| Australia · matched | −10.22 | −8.89 | −9.56 | 9/12 | −11.61 to −7.91 |

The time split reverses the primary comparison in both countries. The matched-drift result holds in both halves, with much wider intervals than the independent product. The level version supplies another counterexample. At matched means, the narrower product beats level on RPS in Britain but loses in Australia. There is no universal benefit to adding spread.

## Source revision check

The [October 2023 vintage](../data/vintage.csv) gives complete Australian years through 2022. [Five of 152 cells](../results/revisions.csv) differ from the later release. Restricting both vintages to the same nine target years, the drift-minus-baseline difference is +5.87 then +5.95. Drift minus matched product is −7.37 then −7.45. The signs persist for these two contrasts. Both vintages refer to largely the same events. Replaying them tests sensitivity to revisions without supplying another independent population.
