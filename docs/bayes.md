# A fully Bayesian reference for unequal exposures

Two authorities can have the same number of fatal collisions and very different amounts of recorded traffic. A rate estimated from a short history may be highly uncertain. This model learns how much information areas share and carries that uncertainty into the distribution of next-period counts.

## Population model

The outcome counts **fatal collisions**. A collision with several deaths contributes once. One exposure unit is one billion motor vehicle miles. Let $S_i$ and $T_i$ be the total count and exposure in the chosen historical window for area $i$. The [model](../ratepanel/bayes.py) assumes a constant latent rate within each area, conditional independence of the counts and exchangeable area rates. All gamma distributions use shape and **rate**.

$$
\begin{aligned}
S_i\mid\lambda_i,T_i &\sim \operatorname{Poisson}(T_i\lambda_i),\\
\lambda_i\mid m,c &\sim \operatorname{Gamma}(a,b),\\
a&=1/c^2,\qquad b=a/m.
\end{aligned}
$$

The population mean $m$ has units of fatal collisions per billion miles. The dimensionless $c$ is the conditional coefficient of variation of area rates. Their conditional variance is $m^2c^2$. The rate parameter $b$ has units of exposure. A common population gives areas equal standing in the rate distribution. A traffic-weighted national rate is a different quantity.

The counts and distances used for a forecast must have been available at the chosen cutoff. The historical check below uses data through year $t-2$ to predict year $t$ and uses distance in $t-2$ as its exposure input. An analysis supplied with actual year-$t$ traffic conditions on information unavailable at that cutoff. Neither scenario estimates uncertainty in the traffic forecast. The model contains no trend, common annual shock, spatial structure or road-type effects. A changing mix of journeys can invalidate a constant-rate forecast.

## Prior sensitivity

The priors on $\log m$ and $\log c$ are independent normals. Each location is the natural log of the corresponding median below. All settings use the same unit of distance. These are modelling assumptions. No rows from a separate historical study inform them.

| Prior | Median of $m$ | SD of $\log m$ | Median of $c$ | SD of $\log c$ |
| --- | --- | --- | --- | --- |
| `wide` | 5 | 1.0 | 0.50 | 0.8 |
| `tight` | 5 | 1.0 | 0.15 | 0.4 |
| `loose` | 5 | 1.0 | 1.00 | 0.4 |
| `low` | 2 | 0.5 | 0.50 | 0.8 |
| `high` | 12 | 0.5 | 0.50 | 0.8 |

The first setting puts roughly 95% prior probability on a population mean from 0.70 to 35.50. At the paired medians, $b$ is 0.80 billion miles under `wide`, 8.89 under `tight` and 0.20 under `loose`. Thus the last two dispersion settings test different degrees of pooling. The location alternatives also narrow the prior on the log mean. A comparison with `wide` changes both location and spread.

## Existing and unseen areas

Given $m,c$ and the training panel $D$, an existing area has posterior shape $A_i=a+S_i$ and rate $B_i=b+T_i$. Its conditional mean is

$$
\frac{A_i}{B_i}
=\frac{T_i}{b+T_i}\frac{S_i}{T_i}+\frac{b}{b+T_i}m.
$$

Average the entire expression over $p(m,c\mid D)$. The posterior mean of $b/(b+T_i)$ is a useful description of pooling. Its product with the posterior mean of $m$ need not equal the average of the last term because $b$ and $m$ can be dependent.

For an unseen area, remove **all its historical rows** before fitting. Set its prediction arguments to $S_i=T_i=0$. This leaves $A_i=a$ and $B_i=b$. A zero count over a positive distance conveys evidence and gives a different posterior. Resetting a row after it helped estimate the shared population would leak information.

For future distance $x_i>0$ the conditional distribution is negative binomial. The full posterior predictive probability averages this mass over the joint hyperposterior.

$$
P(Y_i=y\mid D,x_i)=E\left[
\frac{\Gamma(A_i+y)}{\Gamma(A_i)y!}
\left(\frac{B_i}{B_i+x_i}\right)^{A_i}
\left(\frac{x_i}{B_i+x_i}\right)^y
\right].
$$

With $L_i=A_i/B_i$, the exact moment identities are

$$
\begin{aligned}
E[Y_i\mid D,x_i]&=x_i E[L_i],\\
\operatorname{Var}(Y_i\mid D,x_i)&=x_i E[L_i]+x_i^2\left(E[A_i/B_i^2]+\operatorname{Var}(L_i)\right).
\end{aligned}
$$

The three sources of variance are Poisson noise, residual area-rate uncertainty and variation in the conditional mean across the hyperposterior. The new-area rate variance reduces to $E[m^2c^2]+\operatorname{Var}(m)$. Predictions for different areas share the same population uncertainty. Individual marginal probabilities cannot simply be multiplied to obtain a joint score. Summing marginal variances also misses cross-area covariance.

## Using the fitted object

`fit(total, exposure, prior="wide")` takes one nonnegative integer total and one strictly positive historical distance per training area. Pass one-dimensional arrays in matching order. Each prior setting requires its own fit.

| Method | Output |
| --- | --- |
| `summary()` | Posterior means and standard deviations of $m$ and $c$, log evidence for the group totals, rule, order, retained node count and resolution change |
| `rate(past, past_exposure)` | Vectors of marginal latent rate means and variances |
| `shrinkage(past_exposure)` | Posterior mean population weight by area |
| `risk(past, past_exposure, threshold=None)` | Probability the local latent rate exceeds the population mean at the same posterior node. A scalar or vector supplies a fixed reference instead |
| `predict(past, past_exposure, future, kmax=128)` | Count means, count variances and an array of probabilities with columns 0 through `kmax` inclusive |
| `logpmf(past, past_exposure, future, observed)` | Natural log predictive masses evaluated directly at each observed count |

A zero future distance gives a point mass at zero. The returned PMF does not renormalise the displayed range. Its unreported upper tail is one minus the row sum, up to numerical roundoff. The moments use the entire distribution. The log score avoids truncating large observations to the display limit.

## When two rate comparisons disagree

The [comparison function](../ratepanel/comparison.py) takes `compare(post, s, t, pairs)` with one row of two distinct zero-based area indices per comparison. At each hyperposterior node the scaled variables $B_i\lambda_i$ and $B_j\lambda_j$ are independent gamma variables with unit rate. Their first share of the sum is $\operatorname{Beta}(A_i,A_j)$. Therefore

$$
P(\lambda_i>\lambda_j\mid D)
=E\left[1-I_{B_i/(B_i+B_j)}(A_i,A_j)\right]
=E\left[I_{B_j/(B_i+B_j)}(A_j,A_i)\right].
$$

The code evaluates the second form directly. Using separate draws of the hyperparameters for each area would destroy their shared dependence. The [tests](../tests/test_bayes.py) compare this expression with direct integration of the first gamma density times the second gamma CDF at each shared node.

Under `wide` on the 2015–2019 totals, Isles of Scilly recorded zero fatal collisions in 0.0079 billion miles. West Sussex recorded 114 in 22.1782 billion miles. Their population weights were 99.59% and 8.13%. The first area's posterior mean rate was slightly larger, 5.171 versus 5.144, while its probability of having the higher rate was only 46.86%. This descriptive pair was found by inspecting the comparisons. The uncertain order is a poor basis for assigning either area a safety label.

## Numerical integration

Work in $\eta=\log m$ and $v=\log c$. Integrate out every local rate first. For integer totals, the rising factorial identity yields the following log likelihood including all count and exposure constants.

$$
\log p(S\mid T,m,c)=
\sum_i\left[
S_i\log(T_i m)-\log(S_i!)
+\sum_{j=1}^{S_i-1}\log(1+j/a)
-(a+S_i)\log(1+T_i m/a)
\right].
$$

An empty sum is zero. Counting how many groups have more than $j$ events evaluates the rising terms once per distinct $j$. Computing the last logarithm with `log1p` helps when the population approaches complete pooling. The log evidence refers to the observed vector of **area totals**. The ordered yearly counts would contribute a different constant.

Two optimisation starts locate a posterior mode on the log scales. The negative inverse Hessian supplies a change of coordinates. For at least 20 training groups, use a tensor Gauss–Hermite rule with its local standard deviations inflated by 1.25. Evaluate the actual posterior at every node and correct for the Gaussian integration measure and the transformation Jacobian. The mode and Hessian only position nodes. The calculation retains non-Gaussian posterior shapes.

Compare successive orders 17, 25, 41, 57 and 81 per dimension. For small panels or failure to converge, use composite Gauss–Legendre integration at orders 12, 20, 32 and 48 per segment. The segments cover at least 12 prior and local standard deviations in each direction and become shorter near the mode. Require a change below $10^{-9}$ in log evidence and each log moment of $m,c,m^2,c^2,m^2c^2$. Otherwise stop with an error. This diagnostic measures resolution sensitivity and supplies no universal quadrature error guarantee.

The implementation omits nodes of log mass below −700. When accumulating bounded PMF columns and pair probabilities it skips additional nodes with total mass below $\exp(-46)$. Log scores use all retained nodes. PMF recursion starts at zero and switches to log space when the initial probability could underflow.

## Independent numerical audit

The [second implementation](../scripts/verify_bayes.py) changes variables to $u=\log a$ and $v=\log b$. Then $\log m=u-v$, $\log c=-u/2$ and the absolute Jacobian is $1/2$. It evaluates gamma ratios through the beta function. For fixed $u$ the conditional log density in $v$ is strictly concave. Its derivative is

$$
\sum_i\frac{(a+S_i)T_i}{b+T_i}-\sum_i S_i
+\frac{u-v-\log m_0}{\sigma_m^2}.
$$

Here $m_0$ is the prior median and $\sigma_m$ the standard deviation of $\log m$. Bisection identifies a separate log-rate window for each log-shape value. Following the narrow conditional ridge avoids the failures of a single coarse shape-by-rate rectangle. This implementation uses its own Gauss–Legendre nodes and does not use the main optimiser or its derivatives.

To verify a predictive mass, let $Z(D)$ denote the marginal probability of the area totals. For a new area append its future count and distance to the training panel. The ratio of the two evidences is its predictive mass. For an existing area replace $(S,T)$ by $(S+y,T+x)$ and multiply the ratio by the Poisson splitting probability

$$
\binom{S+y}{y}\left(\frac{T}{T+x}\right)^S
\left(\frac{x}{T+x}\right)^y.
$$

The [audit table](../results/bayes_check.csv) uses only the 199 areas in the first 16 calendar years, 2004–2019. It covers all five priors under each of five settings.

* Check the 2015–2019 posterior as a descriptive calculation. Under `wide` the population mean is 5.192 with posterior SD 0.141. The population CV is 0.316 with posterior SD 0.023. From smallest to median to largest historical traffic, the population weights are 99.59%, 29.47% and 3.89%.
* Predict 2019 using either 2013–2017 or 2017 alone. Select the lowest, median and highest exposure ranks from those histories. Use 2017 traffic as the future-distance input. For each window first include all 199 histories, then withhold all three selected histories and refit on the remaining 196. The actual 2019 counts enter the probability checks only.

At the median exposure, `tight` versus `loose` moves the population weight from 30.64% to 28.08% on the five descriptive years and from 77.25% to 68.20% on 2017 alone. These histories differ in dates as well as length. The calculation illustrates sensitivity without isolating a causal effect of window length.

Across 25 population fits and 60 predictive checks, the largest absolute differences were below $10^{-9}$ in log evidence, $10^{-9}$ in log predictive probability and $2\times10^{-8}$ in predictive variance. The table reports maximum absolute differences within each scenario. This checks the model calculation on historical inputs. It does not measure forecast quality in later years.

Run `python scripts/verify_bayes.py` from the project root to check the stored table. Supply `--data path/to/panel.csv` for a separate ordered copy of the historical panel or `--out new_check.csv` to write a new audit table. Run `python -m unittest discover -s tests -p test_bayes.py` for the algebra and edge cases.
