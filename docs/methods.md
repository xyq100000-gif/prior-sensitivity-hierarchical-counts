# When can a prior change a group ranking?

An earlier analysis reported a rank correlation of 0.996 and nine shared names in two lists of ten. In this design, an exact posterior-mean ranking must agree across the priors. Three groups had the same count at the selection boundary. Finite simulation draws chose different members of that tie.

Changing the observation times creates a genuine reversal. In one example the historical prior favours group A for its expected rate, while B has the better chance of having the higher latent rate. A separate simulation asks when using history improves a forecast for an unseen group.

## Reproduce the study

Run the following from the repository root in an environment with the pinned dependencies. The reference run used Python 3.14.3, NumPy 2.4.2 and SciPy 1.17.1. The command runs the tests, rebuilds the evidence and writes a separate directory.

```sh
python run.py --out reproduced
```

For a new environment, install the dependencies with `python -m pip install -r requirements.txt`. Omitting `--out` creates a new directory under `runs/`. The tests alone run with `python -m unittest discover -s tests`. No fitted object, archived chain, network request or prior output is required.

[The data record](../data/provenance.md) documents both the fixed synthetic example and the separate random experiment. [The simulation specification](design.json) records the main comparison and seeds. The earlier panel was known at design time. The analysis is exploratory and has no external registration.

## Model and assumptions

For group $i$, let $s_i$ be the total number of events over known exposure $t_i>0$. One exposure unit is one observation period in the reference panel. Assume a constant latent rate within each group, conditionally independent counts and exchangeable group rates given shared hyperparameters. All gamma distributions use **shape and rate**.

$$
\begin{aligned}
s_i\mid\lambda_i,t_i &\sim \operatorname{Poisson}(t_i\lambda_i),\\
\lambda_i\mid\mu,\kappa &\sim \operatorname{Gamma}(\kappa\mu,\kappa),\\
\kappa &\sim \operatorname{Gamma}(6,2).
\end{aligned}
$$

The conditional group-rate mean is $\mu$ events per exposure unit and the variance is $\mu/\kappa$. The parameter $\kappa$ has units of exposure. The prior on $\mu$ is independent of $\kappa$.

| Label | Prior on the population rate | Mean | Standard deviation |
| --- | --- | --- | --- |
| `weak` | Gamma(1, 1) | 1 | 1 |
| `historical` | Gamma(36, 6) | 6 | 1 |
| `discounted` | Gamma(3.6, 0.6) | 6 | 3.1623 |

The label historical identifies a hypothetical source of information. No historical sample was observed. The first panel has a mean of 0.976, so centring a concentrated prior at 6 is an intentionally extreme stress test. The weak prior places appreciable density near this panel's scale and penalises large means. Reducing both historical gamma parameters by a factor of ten preserves the prior mean and increases its variance tenfold. This operation has no unique interpretation as a sample size.

## 1. Equal exposure fixes the posterior-mean order

Write $\alpha=\kappa\mu$ and $D$ for the entire panel. Conjugacy gives

$$
\lambda_i\mid D,\mu,\kappa\sim\operatorname{Gamma}(\alpha+s_i,\kappa+t_i).
$$

With the same exposure $t$ for all groups,

$$
\begin{aligned}
E[\lambda_i\mid D]&=A_t+B_t s_i,\\
A_t&=E[\kappa\mu/(\kappa+t)\mid D],\\
B_t&=E[1/(\kappa+t)\mid D]>0.
\end{aligned}
$$

All groups use the same posterior distribution of the hyperparameters. Any common proper hyperprior giving finite posterior means therefore preserves strict order and ties. Spearman correlation with midranks is exactly one whenever there are at least two distinct totals. With all totals tied, correlation is undefined.

The ordering extends beyond the gamma distribution. At fixed hyperparameters and exposure, the posterior for count $s+1$ is the posterior for count $s$ weighted by $\lambda$. Consequently

$$
E_{s+1}[\lambda]-E_s[\lambda]
=\frac{\operatorname{Var}_s(\lambda)}{E_s[\lambda]}.
$$

This is positive for a nondegenerate conditional posterior with a finite second moment and positive mean. Averaging over the same hyperparameter posterior preserves this order. The affine formula uses the gamma assumption. The shared-prior and common-exposure conditions matter for this argument. Group-specific predictors, informative observation times or different expected future exposures can change the relevant ranking.

### Where the earlier lists disagreed

There are 488 events in 50 groups over ten periods each, 22 distinct totals and 51 unordered pairs with equal totals. Nine groups have more than 13 events. Groups G11, G20 and G23 each have 13, sharing positions 10 through 12 with midrank 11. Any one of the three may take the remaining place. Two valid lists can therefore share nine or ten names.

The archived posterior simulations assigned G20, G23 and G11 to tenth place under the historical, discounted and weak priors respectively. There were **zero reversals between unequal totals** in each saved ranking. The earlier sampler generated separate rate draws even for tied groups. Using the conditional means removes this source of numerical variation. The `top10_share` of one third is the inclusion fraction under uniform tie breaking. It says nothing about the chance of a latent rate being among the true top ten.

For example, a group with 14 events has a posterior probability of just 0.5710 of exceeding one with 13 under the weak prior. The probability is 0.5716 under the historical prior. An exact order of point estimates can coexist with considerable uncertainty in the latent order.

### How shrinkage moves

| Prior | Posterior mean of $\mu$ | Equal-tail 95% interval | Posterior mean of $\kappa$ | Pooling weight | Leave-one-group-out loss |
| --- | --- | --- | --- | --- | --- |
| Weak | 0.9743 | 0.7976–1.1783 | 2.6124 | 0.2054 | 3.24932 |
| Historical | 1.3576 | 1.0773–1.7567 | 1.7153 | 0.1447 | 3.33349 |
| Discounted | 1.0036 | 0.8220–1.2163 | 2.5540 | 0.2017 | 3.24964 |
| Equal prior mixture | 0.9743 | 0.7976–1.1783 | 2.6124 | 0.2054 | 3.24932 |

The integrated mean can also be written as $(1-w_t)s_i/t+w_t m_t$, where $w_t=1-tB_t$ and $m_t=A_t/w_t$. This effective target accounts for posterior dependence between $\mu$ and $\kappa$. Under the historical prior it is 1.3255, while $E[\mu\mid D]$ is 1.3576. The smaller pooling weight offsets some of the higher target. A zero-count group actually moves from 0.1989 under the weak prior to 0.1918 under the historical prior.

### Predicting an omitted group

For each group, refit on the other 49 groups and score the entire omitted count over exposure 10. Write $Z_h$ for the complete marginal probability under prior $h$. The loss is

$$
-\log P_h(s_i\mid D_{-i},t_i)=\log Z_h(D_{-i})-\log Z_h(D).
$$

An independent calculation integrates the omitted count probability against the training posterior. Repeated totals have identical refits, so 22 distinct refits recover 50 scores. The last column above is the frequency-weighted mean in **nats per omitted group**. Lower is better. The historical prior has lower loss for the 12 groups with at least 13 events and higher loss for the other 38. For the largest count of 45, its loss is 7.1409 versus 9.3949 under the weak prior.

The original posterior predictive checks reused fitted groups. These refits target a new group and use overlapping training sets. The weak prior was already centred near this example's scale, which limits the interpretation of small differences.

## 2. An unequal-exposure counterexample

Keep the 50-group background. Add group B with 11 events over ten units. Add A with $t_A$ events over $t_A$ units for each integer $t_A$ from one to ten. Refit on all 52 groups at each step. A's raw rate is always 1 and B's is always 1.1. These ten constructed panels illustrate a mechanism. They are dependent comparisons on one background.

At fixed hyperparameters, the sign of the difference between posterior means is the sign of

$$
s_A t_B-s_B t_A+
\kappa\{s_A-s_B+\mu(t_B-t_A)\}.
$$

For $t_A=1$ this reduces to $-1+\kappa(9\mu-10)$. The shorter exposure gives A more sensitivity to the common target. The reported differences integrate the full conditional means, including both denominators.

| Prior | Mean A | Mean B | A minus B | Probability A exceeds B |
| --- | --- | --- | --- | --- |
| Weak | 0.9828 | 1.0734 | −0.0906 | 0.3948 |
| Historical | 1.2035 | 1.1314 | +0.0721 | 0.4871 |
| Discounted | 1.0026 | 1.0794 | −0.0767 | 0.4041 |
| Equal prior mixture | 0.9828 | 1.0734 | −0.0906 | 0.3948 |

Under the historical prior, A has the higher posterior mean at exposures one and two. B leads from three through ten. The other three policies favour B throughout this path.

**The objective changes the choice.** If the payoff is the chosen group's latent rate, the historical posterior at $t_A=1$ favours A by 0.0721 events per exposure unit. If the payoff is one for correctly identifying the larger rate and zero otherwise, B wins with probability 0.5129. The gap in win probability is small.

To compute that probability, set $r_i=\kappa+t_i$. Conditional on the hyperparameters, $r_A\lambda_A$ and $r_B\lambda_B$ have independent gamma distributions with rate one. Their first share of the sum follows a beta distribution. Hence

$$
P(\lambda_A>\lambda_B\mid D,\mu,\kappa)
=1-I_{r_A/(r_A+r_B)}(\alpha+s_A,\alpha+s_B),
$$

where $I$ is the regularised incomplete beta function. Average this expression over the joint posterior. As a separate implementation check, 200,000 direct conditional draws for the historical example gave a mean gap of 0.07162 and probability 0.48651, with Monte Carlo standard errors of 0.00166 and 0.00112.

## 3. Let evidence update the amount of borrowing

The alternatives `mix10`, `mix50` and `mix90` assign initial probabilities 0.1, 0.5 and 0.9 to the historical gamma prior, with the remainder on the weak gamma prior. For initial weight $w$, posterior history mass is

$$
w_D=\frac{w Z_H(D)}{w Z_H(D)+(1-w) Z_W(D)}.
$$

Average conditional posterior means and predictive probabilities with $w_D$. Invert the combined posterior CDF for intervals. Averaging interval endpoints would yield a different answer.

On the reference panel, $\log Z_H-\log Z_W=-29.03165$ and the equal mixture puts only $2.46\times10^{-13}$ posterior mass on the historical component. The gamma normalising constants matter. Dropping them changes this mass to about 0.198, a useful test for a subtle implementation error.

### What the weight can tell us

The likelihood and the prior on $\kappa$ are shared. Once $\mu$ is known, the remaining evidence about the component label comes from the ratio of its prior densities. For equal initial weights the log odds are

$$
\ell(\mu)=36\log 6-\log\Gamma(36)+35\log\mu-5\mu.
$$

Integrating the conditional membership probability $\operatorname{logistic}(\ell(\mu))$ under the mixture posterior recovers $w_D$. This gives a check independent of the marginal likelihood ratio. For other initial weights add the initial log odds before applying the logistic function.

The curve peaks at $\mu=7$. Historical density exceeds weak density only between approximately 3.778 and 11.676. At a known mean of 8, the historical mass is still 0.9942. The weight measures relative support for these two assumed densities. It cannot establish the validity of a historical source. [The curve](../results/borrowing.csv) conditions on a known mean, while the simulation below reports posterior weights from finite panels.

## 4. Repeated panels with known truth

Each of 20 cells contains 2,000 independently generated training panels. All seven methods see the same panel in each repetition. The primary comparison is `mix50` minus `weak` in expected excess log loss, evaluated separately within each cell. Negative differences favour the mixture. The two alternative starting weights test sensitivity. A completely pooled baseline, `pooled`, assigns one common Poisson rate a Gamma(1,1) prior and ignores between-group heterogeneity.

* In the 14 `gamma` cells, the true population mean is 1, 2, 3, 4, 5, 6 or 8. Each panel has 8 or 50 independent groups. Draw each rate from Gamma$(3\mu_*,3)$ and its observed count from Poisson$(2\lambda_i)$.
* The six `extra_zeros` cells use means 1, 4 and 6 with the same two group counts. Set the rate to zero with probability 0.25. Otherwise draw from Gamma$(3\mu_*/0.75,3)$. This preserves the unconditional mean and adds a structural zero component absent from the fitted models.
* Future predictions concern one **new group at exposure one**. The true future distribution is available analytically. In the gamma cells the count has a negative-binomial law with shape $3\mu_*$ and success probability $3/4$. In the other cells use the corresponding active-group shape and mix in the zero mass. Integrating this future distribution gives the exact conditional expected score for each forecast.

The data generator uses the true mean. The fitted models receive the training counts and exposures. The score computation and the later interval diagnostic use the known truth. No prior weight was selected by examining these outcomes.

### A distribution score and a decision

Use six bins for the future count, namely 0, 1, 2, 3, 4 and 5 or more. For true bin probabilities $p$ and predicted probabilities $q$, the excess expected negative log score relative to the true distribution is

$$
D_{\mathrm{KL}}(p\Vert q)=\sum_j p_j\log(p_j/q_j).
$$

This score is in nats per future group. It cannot distinguish different severities above the final cutoff. The separate excess Brier score is $(q_{5+}-p_{5+})^2$ in squared probability units.

Consider a hypothetical alert for at least five events. A false alert costs one unit. A missed event costs two. Correct actions cost zero. Issue an alert when $q_{5+}>1/3$ and stay silent at equality. Under the true probability $p_{5+}$ the two expected costs are $1-p_{5+}$ and $2p_{5+}$. Regret is the expected cost of the chosen action minus the smaller of these two values, measured in hypothetical cost units per future group.

For each repetition, compute both methods' scores before subtracting. The Monte Carlo standard error of the mean difference is the sample standard deviation of these paired differences divided by $\sqrt{2000}$. These errors measure simulation precision conditional on the design. No cell weights, overall winner or simultaneous confidence claim are implied.

### Where borrowing helps and where it hurts

Selected `gamma` cells with eight groups illustrate the trade-off. The full [simulation table](../results/simulation.csv) retains all 140 combinations.

| True mean | Weak excess log loss | Equal mixture | Difference | Paired MCSE | Average history mass | Regret difference |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.03202 | 0.03204 | +0.00002 | 0.000004 | 0.00004 | 0.00000 |
| 3 | 0.03822 | 0.06309 | +0.02488 | 0.00114 | 0.27389 | +0.07619 |
| 4 | 0.04012 | 0.04916 | +0.00903 | 0.00114 | 0.73086 | −0.04345 |
| 6 | 0.03958 | 0.01031 | −0.02927 | 0.00083 | 0.98467 | −0.00412 |

At mean 6 the historical target matches the generating mean and borrowing helps. At mean 3, the fixed discount achieves 0.03103, improving on both the weak prior and the equal mixture. The mixture can attach appreciable weight to a component that pulls the forecast too far. The gap shrinks with more groups in this example. At 50 groups and mean 3 the equal mixture's disadvantage is 0.00064 nats.

At mean 4 the true probability of at least five events is 0.3698, just above the illustrative action threshold. The weak prior issues alerts on 43.45% of panels, compared with 83.15% for the equal mixture. The mixture makes a better decision more often even as its six-bin distribution score deteriorates. Changing the threshold would change this comparison.

### What if a missed event has a different cost?

This exploratory extension holds all 40,000 training panels and all predictions fixed. The original design priced a missed event at two false alarms. We also compute outcomes for costs 0.5, 1, 1.5, 3, 5 and 10. The threshold corresponding to cost c is 1/(1+c). Ties choose silence. These are separate hypothetical loss functions. Only compare models within the same row.

| Miss cost | Alert threshold | Weak regret | Equal mixture regret | Difference | Paired MCSE |
| --- | --- | --- | --- | --- | --- |
| 1 | 50.00% | 0.00781 | 0.08944 | +0.08163 | 0.00270 |
| 1.5 | 40.00% | 0.01498 | 0.05271 | +0.03773 | 0.00084 |
| 2 | 33.33% | 0.06189 | 0.01844 | −0.04345 | 0.00120 |
| 3 | 25.00% | 0.09777 | 0.03690 | −0.06087 | 0.00357 |

Here the true gamma mean is 4 with eight training groups. The future event probability is 0.36981. The optimal action switches at a miss cost around 1.704 because that makes the two expected costs equal. A policy that alerts more often can move from worse to better without any change in the forecast. The six-bin excess log loss gap stays at +0.00903 nats.

The [cost sweep](../results/costs.csv) has 980 rows. For any two policies the per-panel loss difference is the alert indicator difference times 1 − p − cp, where p is the true event probability. If u of n actions change and v is the signed net increase in alerts, the paired squared MCSE is (1 − p − cp)²(un − v²)/(n²(n − 1)). The [independent check](../verify.py) reconstructs these values from the published action frequencies and switch counts. This also covers cases where every panel switches in the same direction.

### Coverage and model mismatch

A follow-up diagnostic reuses the same panels to check coverage of equal-tail 95% posterior intervals for $\mu$. For the pooled model the single common rate is its estimate of the population mean. Coverage is the proportion of panels for which the posterior CDF at the fixed true mean lies in $[0.025,0.975]$. It is distinct from both a posterior predictive interval and an interval for a specific group rate.

| Eight-group population | Weak | Historical | Discounted | Equal mixture |
| --- | --- | --- | --- | --- |
| Gamma, mean 1 | 96.20% | 0.00% | 89.25% | 96.20% |
| Gamma, mean 4 | 92.55% | 76.15% | 96.50% | 85.35% |
| Gamma, mean 6 | 91.35% | 99.10% | 96.20% | 99.00% |
| Extra zeros, mean 4 | 64.50% | 74.90% | 79.95% | 67.20% |

The historical interval missed below its lower endpoint in all 2,000 gamma panels at mean 1. A zero observed fraction has zero plug-in MCSE. The one-sided 95% binomial upper bound for the true coverage in that cell is still $1-0.05^{1/2000}$, about 0.15%. The mismatch is deliberately severe. A 95% Bayesian interval has no general 95% repeated-sampling guarantee at each fixed parameter.

With 50 groups and mean 6, the mixture's excess log loss rises from 0.00362 under gamma rates to 0.30386 with extra zeros. Coverage in the latter case is 99.30%. The contrast shows why estimating a population mean and describing the distribution of future groups require separate checks. This design varies the zero component and the corresponding active-group distribution together. Its conclusions apply to these specified populations, exposure lengths, priors, bins and costs.

## 5. Computation and independent checks

### One-dimensional integration after a finite expansion

The marginal likelihood for one group, conditional on $\mu,\kappa$, is

$$
p(s_i\mid\mu,\kappa)=
\frac{\Gamma(\alpha+s_i)}{\Gamma(\alpha)s_i!}
\left(\frac{\kappa}{\kappa+t_i}\right)^\alpha
\left(\frac{t_i}{\kappa+t_i}\right)^{s_i}.
$$

Since counts are integers, the gamma ratio is a rising factorial. Expand the product over all groups into $\prod_i (\alpha)_{s_i}=\sum_m c_m\alpha^m$. The code multiplies by successive linear factors using exact integers before taking logarithms.

For a Gamma$(a,b)$ prior on $\mu$, let $B=b+\kappa\sum_i\log(1+t_i/\kappa)$. At fixed $\kappa$, the integrated likelihood is

$$
\left[\prod_i \frac{(t_i/(\kappa+t_i))^{s_i}}{s_i!}\right]
\sum_m c_m\kappa^m\,
\frac{b^a\Gamma(a+m)}{\Gamma(a)B^{a+m}}.
$$

Within each term, $\mu$ has a Gamma$(a+m,B)$ posterior. `countlab/collapsed.py` integrates the remaining expression against the gamma prior on $\kappa$ with 256 Gauss–Legendre nodes on $\log\kappa\in[-15,5]$, including the Jacobian. This leaves a finite numerical mixture for posterior means and CDFs. The tests repeat calculations on $[-20,6]$ with 384 nodes. The coefficient construction costs quadratic work in the event total in the worst case. It is practical for the small panels studied here.

The predictive calculation for a new unit-exposure group uses the same expansion. If $A=a+m$ and $d=\kappa\log(1+1/\kappa)$, the tilted moment of order zero is $(B/(B+d))^A$. Obtain moment $j+1$ by multiplying moment $j$ by $\kappa(A+j)/(B+d)$. Combining moments with the rising-factorial coefficients for each outcome gives probabilities for 0 through 4. The remainder is the tail. Unit tests check these probabilities against ratios of marginal likelihoods.

### Separate two-dimensional calculation

`countlab/grid.py` uses $u=\sqrt{\mu}$ and $v=\log(\kappa\mu)$ with absolute Jacobian $2u\kappa$. It evaluates gamma-function ratios directly, without polynomial coefficients. A 256-node Gauss–Legendre rule on $0<u<8$ and 256 midpoint nodes on $-24<v<8$ support the batched simulations. The predictive probabilities use the negative-binomial mass and survival functions. Equal-exposure panels share cached grid calculations. This changes computation only.

For the coverage check a separate 192 by 192 integral ends at $u=\sqrt{\mu_*}$. Its ratio to the full marginal likelihood is the posterior CDF at the true mean. This diagnostic was added after the first score run. The original forecast and decision columns were checked for equality on rerun.

* The two integrations agree on the fixed panel and all ten exposure comparisons. The maximum discrepancy across log evidence, posterior means and affine coefficients was below $3\times10^{-13}$ in the reference run. The direct leave-one-group-out log probabilities agreed to the same tolerance.
* In each simulation cell, check the first panel, the panels with smallest and largest totals and the panel with the most zero groups. Resolve ties with the first index and drop repeated indices. This gave 76 distinct checks. The largest discrepancies in log evidence, posterior means, bin probabilities and the CDF at truth were below $9\times10^{-13}$.
* The program stops if discrepancies exceed $10^{-8}$ on the reference checks or $5\times10^{-7}$ on the selected simulation panels. For the component probability check the error is relative. The direct sampling check uses five Monte Carlo standard errors as a numerical tolerance. Agreement on tested panels does not provide a uniform error bound outside them.

## Reading the output

All probabilities and shares use the 0 to 1 scale. Natural logarithms give scores in nats. CSV numbers use up to 12 significant digits. The archived comparison and mixture-only fields are blank where they do not apply.

| File in `results/` | Row and units |
| --- | --- |
| `balanced.csv` | One prior. `mu`, interval endpoints, `effective_target`, `intercept` and `archived_mu` are events per exposure unit. `slope` is the rate increment per additional event. `kappa` is in exposure units. `pooling_weight` is a fraction. `log_evidence` concerns the full count vector. `new_group_p5` is the probability of at least five events over one exposure unit. `loo_nll` uses an entire ten-unit group. |
| `ranks.csv` | One distinct event total. Labels share the listed positions. `frequency` counts groups. Prior columns give posterior mean rates. |
| `loo.csv` | One distinct omitted total and prior. `predicted_count` is events over ten units. `nll` is loss per group in nats. Weight by `frequency` when aggregating. |
| `exposure.csv` | One exposure experiment and prior. Counts and exposures are separate. `gap` is A minus B in events per exposure unit. `p_a_gt_b` concerns the latent rates. |
| `borrowing.csv` | One known population rate. `log_density_ratio` compares historical with weak. The mixture columns give conditional membership probabilities. |
| `simulation.csv` | One population, group count, fixed mean and policy. Bias is estimate minus truth. Bias and RMSE use events per unit. `truth_below95` and `truth_above95` locate missed intervals. `true_p5` and `mean_p5` refer to at least five events. `history_*` summarise component weights across replicate panels. The score and decision columns use the units in Section 4. Each MCSE has the units of its estimate. |
| `audit.json` | Input hashes, versions, tie counts, simulation sizes, independent numerical differences and the direct sampling check. |

The example can support a claim about the model's mechanics and about performance in the specified simulations. It supplies no empirical basis for estimating the prevalence of prior conflict or the cost of an alert in an operational setting.
