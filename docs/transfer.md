# Can two countries choose a mixture for the third?

**Equal mixing of roads and the intercept had the lowest average log loss.** A conservative weight chosen from the two source countries improved on the pure models but did not beat equal mixing. It did better on ranked probability score and mean absolute error.

This is a post-evaluation exploration. It was prompted by seeing the road model lose narrowly to the intercept in whole-country transfer. The nine rules below were specified before fitting the mixtures. The six evaluation years had already been used for the original comparison. They cannot provide a fresh confirmation of this extension.

## What each country could contribute

For each target year $t$ from 2020 to 2025, withhold one country for **every** year. The other two countries supply outcomes from 2004 through $t-2$. The target supplies only area and jurisdiction identifiers, road length and motor-vehicle mileage at $t-2$. The forecast carries that mileage forward. No outcome from the target country enters feature scaling, common rates, regressions or weight selection.

All three [base regressions](../ratepanel/context.py) use the same exposure and annual level. The intercept has no additional predictors. The inventory model adds log traffic intensity and log road length. Roads adds indicators for Wales, Scotland and London. Inventory uses no jurisdiction indicators, though country membership still defines the validation folds.

Each mixture combines the **predictive probabilities** of the intercept and one feature model. For feature weight $w$ the probability assigned to count $y$ is

$$
p_w(y)=(1-w)p_{\rm intercept}(y)+w p_{\rm feature}(y).
$$

1. Half uses $w=0.5$ without fitting a weight.
2. Average holds out each donor country in turn. For each inner validation year $s$ from 2012 through $t-2$, fit on the other donor through $s-2$ and predict the validation country from its $s-2$ road features. Each donor chooses the weight with the smallest mean negative log probability in its own validation rows. The grid and tie order are 0.50, 0.25, 0.75, 0 and 1. The two votes have equal weight regardless of country size.
3. Shrunk moves the average halfway towards 0.50, giving $w=0.25+0.5\,w_{\rm average}$. This limits the feature weight to 0.25 through 0.75. The shrinkage fraction was fixed.

Both donor countries then contribute to the outer regression. The inner exercise is intentionally difficult. It learns from transfers between two individual countries, whereas the actual prediction uses two training countries together.

## Results

Each of 199 areas contributes six predictions. The first four numeric columns give equal weight to each of these 1,194 area-years. The last column averages the three country means equally. Negative log probability (NLL), ranked probability score (RPS) and mean absolute error (MAE) are better when lower. The NLL change uses the intercept as reference.

| Method | NLL | NLL change | RPS | MAE | Equal-country NLL |
|---|---:|---:|---:|---:|---:|
| Intercept | 2.44668 | 0.00000 | 1.99967 | 2.94110 | 2.34271 |
| Inventory | 2.45565 | +0.00897 | 1.82850 | 2.56299 | 2.30355 |
| Roads | 2.45608 | +0.00941 | 1.83628 | 2.57594 | 2.30513 |
| Half inventory | 2.38283 | −0.06384 | 1.80047 | 2.61241 | 2.27409 |
| Average inventory | 2.45723 | +0.01056 | 1.83511 | 2.56745 | 2.30712 |
| Shrunk inventory | 2.39313 | −0.05355 | 1.79211 | 2.54872 | 2.27827 |
| Half roads | **2.37623** | −0.07045 | 1.79039 | 2.59638 | **2.25685** |
| Average roads | 2.45069 | +0.00401 | 1.82728 | 2.55577 | 2.29161 |
| Shrunk roads | 2.38622 | −0.06046 | **1.78248** | **2.53374** | 2.26078 |

The equal roads mixture beat the intercept in all six annual area-weighted NLL comparisons. Omitting any single year gave changes from −0.08085 to −0.06054. Over 2024 and 2025 alone the shrunk roads mixture was slightly ahead of equal mixing, with changes of −0.09921 and −0.09598 respectively. Giving each country equal weight also reverses the comparison between pure roads and the intercept. England contributes 147 of 199 areas under the main weighting.

## How the mixtures gained and where they failed

These diagnostics were added after scoring. Roads assigned more probability to the observed count than the intercept in 730 of 1,194 rows, yet its mean log loss was higher. The magnitude of individual losses matters. For a single observation let $d$ be the feature model's NLL minus the intercept's NLL. The equal mixture's change is exactly

$$
\Delta_{\rm half}=\frac{d}{2}-\log\cosh\left(\frac{d}{2}\right).
$$

The second term measures how much mixing improves on the average of the two component losses. It is largest when the probabilities assigned to the actual outcome differ sharply. For roads, the mean change is $0.00470-0.07515=-0.07045$. The largest 60 contributions account for 44% of the second term. A mixture's probability for a single observation still lies between the two components' probabilities.

| Held area | Area-years | Roads NLL change | Half roads NLL change |
|---|---:|---:|---:|
| England | 882 | +0.04079 | −0.05975 |
| London within England | 198 | +0.30753 | +0.04422 |
| Rest of England | 684 | −0.03642 | −0.08984 |
| Wales | 132 | −0.06010 | −0.08736 |
| Scotland | 180 | −0.09343 | −0.11048 |

With England withheld, both donors selected full weight on roads in every year. The London indicator is always zero in their training data. The Wales and Scotland indicators also sum to the intercept column. This leaves only four independent columns in the six-column design. The likelihood identifies the two donor baselines $\beta_0+\beta_W$ and $\beta_0+\beta_S$. Separating out $\beta_0$ for England depends on the regression penalty. With the fitted coefficients inside their bounds, minimising $\beta_0^2+4\beta_W^2+4\beta_S^2$ at fixed donor baselines gives $\beta_0=4(\beta_W+\beta_S)$.

For 42 of the 198 London area-years road length also lay outside the donors' observed range. These facts describe limited support. They do not establish why London performed poorly. No London-specific rule was fitted.

Only three countries contribute, observations repeat across years and the same donors are reused. The comparison describes these transfers and offers no guarantee for another geography.

## Replaying the exploration

Run from the project root with a new output directory.

```sh
python -m ratepanel.transfer --out runs/transfer
```

The [implementation](../ratepanel/transfer.py) uses the panel directly. [Tests](../tests/test_transfer.py) change hidden outcomes, future information and permitted road features to check the information boundaries.

- [Summary](../results/transfer.csv) gives all rules by country and both aggregate weightings, including leave-one-year checks.
- [Annual scores](../results/transfer_annual.csv) retain each year separately.
- [Donor votes](../results/transfer_weights.csv) give all five validation losses, the selected vote and both fitted mixture weights. The donor column names the inner validation country.
- [Diagnostics](../results/transfer_diagnostics.csv) give the loss identity and feature support counts. Outside indicates a value beyond the training range. Clipped counts standardised values beyond four training standard deviations. The London rows overlap the England rows.
