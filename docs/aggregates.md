# The distribution of a sum

**A simple counterexample.** In 2024 the fitted model expected 1,616 fatal collisions across 199 assigned British areas. One joint forecast gave a 90% range of 1,548–1,685 and the other gave 1,491–1,743. They had exactly the same distribution in every single area. The observed 1,502 fell inside only the second interval.

[Plan](design.md) · [Annual scores](../results/national.csv) · [Analytic implementation](../ratepanel/joint.py) · [Separate convolution check](direct_sum.md) · [External comparison](external.md)

## 1. Change dependence at fixed margins

Let $a_i$ and $\mu_i$ be the posterior shape and predicted mean from the [road model](methods.md). Given a multiplier $U_i$, use independent negative binomial counts of shape $a_i$ and mean $\mu_iU_i$. For $K\sim\mathrm{Binomial}(16,1/2)$ set

$$
U = 1+c(K-8)/2.
$$

This bounded scenario has mean one and standard deviation $c$. Compare independent draws across areas with a single shared draw. Each area mixes over exactly the same 17 probabilities, so the marginal scoring rules cannot tell the models apart. The mean of $S=\sum_iY_i$ is $M=\sum_i\mu_i$. Its variances follow from the law of total variance.

$$
\begin{aligned}
B &= M+(1+c^2)\sum_i\mu_i^2/a_i,\\
V_{\mathrm{ind}} &= B+c^2\sum_i\mu_i^2,\\
V_{\mathrm{shared}} &= B+c^2M^2.
\end{aligned}
$$

At $c=0$ the forecasts coincide. At other scales the difference includes every pairwise covariance twice. Neither law models a full spatial covariance structure. Estimated road parameters and historical exposure remain fixed throughout.

| Scale chosen from 2012–18 | Dependence | Mean RPS ↓ | 90% hits | Mean width | Interval score ↓ |
|---|---|---:|---:|---:|---:|
| 4%, by RPS | Independent | 145.47 | 1/6 | 134.7 | 2,254.7 |
| 4%, by RPS | Shared | 131.57 | 3/6 | 245.5 | 1,488.8 |
| 8%, by interval score | Independent | 144.75 | 1/6 | 139.8 | 2,216.5 |
| 8%, by interval score | Shared | 116.37 | 4/6 | 433.8 | 820.5 |

The 90% interval score is the width plus twenty times the distance outside, zero extra inside. The 4% shared law missed 2020–22 and scored worse on RPS in 2023. Its mean advantage in RPS remains between 12.52 and 17.70 when any one target year is omitted. There are only six annual realisations. Giving a **single** area the annual mixture instead of plain `roads` changes the marginal forecast. Its local improvement cannot be attributed to sharing.

### Computing thousands of probabilities

At a complex point $z$ the conditional probability generating function for one area is $[1+U_i\mu_i(1-z)/a_i]^{-a_i}$. Mix then multiply for local draws, multiply then mix for common draws. Evaluate on 8,192 roots of unity and invert. The result is a distribution modulo the transform length. [The code](../ratepanel/joint.py) bounds wraparound by applying the exponential Markov inequality to the largest multiplier. It also bounds each omitted high-frequency modulus by $\exp(-48)$ using the smallest multiplier. These are analytical error controls before floating-point rounding.

For both selected scales in each year, [a second calculation](../ratepanel/direct_sum.py) forms conditional count masses by recurrence and convolves them directly. Across 24 distributions of 8,192 entries, the largest single-cell difference was below $7\times10^{-15}$, with total absolute difference below $1.7\times10^{-12}$. Both endpoints matched for every interval. See [the error table](../results/convolution.csv). Use direct absolute probabilities for log scoring rare totals, where a tiny additive error can be consequential.

## 2. Challenge the seven-year choice

The remaining analyses here are exploratory. Development RPS differed little between 4% (67.62) and 8% (68.17). [Deleting a development score year](../results/deletions.csv) selected 0% twice and 8% five times. The original 4% won **none** of the seven deletions. The interval score selected 8% on all seven. The code keeps each original forecast and drops the year only when ranking choices. Later rolling choices include historical forecast errors through t−2.

[Benchmarks](../results/benchmarks.csv) also include a method which observes only past totals. Working backwards from the cutoff, select every second annual total. Form consecutive log differences $d$. For a drift forecast, add $\bar d$ to the log of the latest total and set the predictive log standard deviation to the sample SD times $\sqrt{1+1/n}$, with $n$ increments. For a constant level, use no drift and the root mean square of increments. Round the lognormal distribution to the nearest nonnegative integer by differencing its CDF at half-integers. Require upper-tail mass beyond the grid below $10^{-14}$. These are working distributional assumptions, with a plug-in variance.

| British total forecast | Mean RPS | Width | Hits |
|---|---:|---:|---:|
| Original shared, 4% | 131.57 | 245.5 | 3/6 |
| Re-select by RPS each year | 126.27 | 366.2 | 3/6 |
| Average distributions after deleting a score year | 125.16 | 402.2 | 3/6 |
| Equal mixture over all five scales | 117.37 | 536.2 | 4/6 |
| Maintain log level | 98.18 | 700.2 | 6/6 |
| Estimate drift | 95.03 | 587.7 | 5/6 |

The drift model did best on this average RPS, while the equal mixture had the best interval score among the rows above. The longer [cross-country comparison](external.md) weakens the case for drift.

## 3. Keep the sum and the allocations consistent

Given a forecast mass $q_s$ for the total, take local shares $p_i=\mu_i/M$ from the road model. The [allocation code](../ratepanel/reconcile.py) compares multinomial sampling with random shares. In the latter case draw a vector of shares from a Dirichlet distribution with parameters $C p_i$, then allocate exactly $s$ events by a multinomial. This describes a law on integer counts. Scoring requires no Monte Carlo samples.

Approximate the trace of the covariance matrix of shares by linearising the normalisation of independent latent intensities of means $\mu_i$ and variances $\mu_i^2/a_i$. Match it to the Dirichlet trace.

$$
\tau = \sum_i \frac{p_i^2}{a_i}\left((1-p_i)^2+\sum_{j\ne i}p_j^2\right),\qquad C=\frac{1-\sum_i p_i^2}{\tau}-1.
$$

This is a first-order approximation. For $p_i=a_i/\sum_j a_j$ it yields $\sum_i a_i-1$. Independent Gamma intensities with identical rate would instead give exact concentration $\sum_i a_i$. The [external comparison](external.md) uses that exact special case.

For each integer total, evaluate the beta-binomial marginal by recurrence, then integrate over $q_s$. For the multinomial use the binomial marginal. If $m$ and $v$ are the total mean and variance, the local mean is $mp_i$. The variance is

$$
p_i^2v+p_i(1-p_i)\left(m+\frac{E[S(S-1)]}{C+1}\right).
$$

The final fraction is zero in the multinomial case. The full-vector log loss separates into the loss of the total and the conditional allocation. These are different questions from the average of individual log losses.

| [Joint law](../results/coherence.csv) | Mean area loss | Total RPS | Total log loss | Allocation log loss | Vector log loss |
|---|---:|---:|---:|---:|---:|
| Independent 4% | 2.27357 | 145.47 | 15.47 | 436.97 | 452.44 |
| Shared 4% | 2.27357 | 131.57 | 8.58 | 437.02 | 445.60 |
| Shared 8% | 2.26993 | 116.37 | 6.82 | 437.02 | 443.84 |
| Drift + multinomial | 2.26138 | 95.03 | 6.56 | 437.41 | 443.97 |
| Drift + random shares | 2.25966 | 95.03 | 6.56 | 436.95 | 443.52 |
| Level + random shares | 2.25913 | 98.18 | 6.54 | 436.95 | 443.49 |

The difference between drift and level on the vector score is small. The [area ledger](../results/coherence_areas.csv) includes years in which drift increased local loss, particularly 2022. Wide national intervals can earn coverage at a cost in sharpness.

## 4. Try a later traffic signal

[An exploratory nowcast](../ratepanel/nowcast.py) uses the [daily national indicator](../data/provenance.md) through March, June or September of the target year. Form the ratio of the year-to-date mean index to the mean for the same months two years earlier. Treat each pre-series day as one. This fills 60 days in early 2020, with a complete reference of ones for 2018 and 2019. Only comparisons from 2023 require no fills. Hold road coefficients fixed. Multiply every carried mileage by the ratio or its square root. Keep the original 4% and secondary 8% joint scales. These updates use later information than the main forecasts. They have no access to current-year collision counts.

| June check at 4% | Mean absolute mileage error, billion miles | RPS in 2020–22 | RPS in 2023–25 | Six-year RPS |
|---|---:|---:|---:|---:|
| Carry last available exposure | 37.438 | 204.89 | 58.24 | 131.57 |
| Full ratio | 18.155 | 110.38 | 176.74 | 143.56 |
| Square root | 10.057 | 28.14 | 100.59 | 64.37 |
| Give the model final local mileage | 0.000 | 25.83 | 120.81 | 73.32 |

A better exposure estimate can make a count forecast worse. For example, in 2024 the carried forecast already exceeded the recorded count. Supplying higher realised mileage moved it farther away. The square-root rule improved every early year and lost every later one. The split reflects both unusual years and the availability of index history. It cannot separate those effects. [All month and scale results](../results/nowcast.csv) are included.
