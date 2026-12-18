# Checking the total count by direct convolution

Two models may agree on the full predictive distribution in every area yet assign different probabilities to national totals. This check keeps each area's distribution fixed and changes how the areas share a random multiplier. It uses only the supplied posterior shapes and baseline means. It never fits a model.

## Inputs and output

```python
from ratepanel.direct_sum import distribution

independent, shared = distribution(a=[8, 8], mu=[8, 8], cv=0.25, limit=512)
```

`a` and `mu` must be matching nonempty one-dimensional arrays of positive shapes and nonnegative means. The integer `limit` is inclusive. Each output vector contains the absolute probabilities of counts $0,\ldots,\text{limit}$. The final entry is the probability of exactly that count. The function neither adds a tail bucket nor rescales the returned mass.

In the example, both models have mean 16. The independent total has variance 41 and the shared total has variance 49. Each area has exactly the same marginal distribution in the two models.

## Two ways to combine the same local probabilities

Let $K$ have a binomial distribution with 16 trials and success probability $1/2$. Its weights are $w_k=\binom{16}{k}/2^{16}$. For $c=\text{cv}$ the multiplier is

$$
u_k=1+c(k-8)/2,\qquad k=0,\ldots,16.
$$

The multiplier has mean one and variance $c^2$. The range $0\le c\le 1/4$ ensures nonnegative multipliers. At the upper endpoint $u_0=0$ gives a point mass at zero.

Given its multiplier, area $i$ has a negative binomial count of shape $a_i$ and mean $m=\mu_i u_k$. Let $P_{ik}(z)$ be the polynomial whose coefficients are its retained conditional probabilities. The two total distributions are obtained from

$$
P_{\rm independent}(z)=\prod_i\left(\sum_k w_kP_{ik}(z)\right),
\qquad
P_{\rm shared}(z)=\sum_k w_k\prod_i P_{ik}(z).
$$

The first mixes before multiplying, so each area redraws its multiplier. The second collects a separate product for each shared value and mixes the totals. All multiplications use ordinary linear convolution. The [implementation](../ratepanel/direct_sum.py) uses no Fourier transform and imports no fitting or forecasting routines.

## Conditional masses and controlled truncation

For a single mean $m$ and shape $a$ put $q=m/(a+m)$. Start at

$$
p_0=\exp\left[-a\log(1+m/a)\right],\qquad
\frac{p_{j+1}}{p_j}=r_j=\frac{a q+j q}{j+1}.
$$

If $p_0$ is extremely small, the implementation sums the log ratios up to a mode inside the retained range, or up to the endpoint if the mode lies beyond it. It then recurses away from that anchor. This avoids losing a substantial central mass when the probability of zero underflows.

Since $r_j=q+q(a-1)/(j+1)$, every ratio at or after index $j$ is at most $\rho_j=\max(q,r_j)$. When $\rho_j<1$ the omitted mass obeys

$$
\sum_{l>j}p_l\le p_j\frac{\rho_j}{1-\rho_j}.
$$

For a given area, the largest multiplier suffices to choose the cutoff. One can generate the conditional counts using a common gamma rate factor of shape and rate $a$, then running a Poisson process to time $m$ times that factor. Increasing $m$ cannot decrease the count in this construction. The largest mean therefore has the largest upper-tail probability.

For $n$ areas the implementation shortens each local polynomial only when that tail bound is at most $10^{-16}/n$. A union bound limits the additional mass omitted by these shorter supports to $10^{-16}$ in exact arithmetic for either dependence model. If no such cutoff occurs before the requested limit, the full requested prefix is used. After each convolution coefficients above the limit can be discarded because all later counts are nonnegative.

Three numerical effects matter when comparing results.

- The total can exceed the requested limit even when each area's tail is tiny. This genuine omitted mass can be much larger than the local truncation allowance. Increasing the limit provides a direct check.
- The local allowance concerns absolute probability. It is not a relative accuracy guarantee for very small tail probabilities or a bound on errors in tail moments.
- The arithmetic uses float64. Accumulation error can exceed the analytical truncation allowance, and a near-complete sum may be slightly above one. Very small coefficients can underflow. For a comparison, check the full overlapping prefix and report the retained mass separately.

## Independent moment check

Write $M=\sum_i\mu_i$. Conditional variance in area $i$ is $m+m^2/a_i$. Taking its expectation and then applying the law of total variance gives

$$
B=M+(1+c^2)\sum_i \frac{\mu_i^2}{a_i},
$$

$$
V_{\rm independent}=B+c^2\sum_i\mu_i^2,
\qquad
V_{\rm shared}=B+c^2 M^2.
$$

The increase is $2c^2\sum_{i<j}\mu_i\mu_j$. This identity describes the full distributions. Compare it with numerical moments only after checking that the total-count range is long enough.

[The tests](../tests/test_direct_sum.py) enumerate all 289 pairs of multiplier nodes for a small case using exact rational arithmetic. They also check a common-probability negative binomial sum, a deliberately truncated heavy tail, recovery from underflow, zero exposures and the variance identities.
