# Bayesian group rates

**Would you choose the group with the highest expected rate, or the one most likely to have the higher rate?**

They can be different. In a constructed example, group A has a posterior mean of **1.2035 events per period** against **1.1314** for B. Yet the probability that A has the higher underlying rate is **48.71%**. This study traces the difference to exposure, assumptions about the population and the reward for choosing well.

[Four-page study](reports/Case_Study.pdf) · [Download the bilingual explorer](https://github.com/xyq100000-gif/prior-sensitivity-hierarchical-counts/raw/refs/heads/main/index.html) · [Methods](docs/methods.md) · [Synthetic data](data/provenance.md)

Open the downloaded **index.html** in a browser. Keep the historical prior and move A from one period to three. Then change the price of missing an alert. Switch to **中文** for Chinese. All calculations in the viewer run offline.

![Estimated rates as exposure grows, with a separate decision for each objective](reports/dashboard.png)


## Three comparisons

### A ranking that could never reverse

The archived synthetic panel contains 488 events across 50 groups. Each group has ten periods. The shared gamma-Poisson model gives every group a posterior mean of the form **A + B × total**, with the same positive B. A different common hyperprior cannot reverse two distinct totals in this design.

The old simulation produced several top-ten lists. Nine groups had more than 13 events. Three groups tied at 13, filling ranks 10 through 12. All changes at the selection boundary came from ties. For groups with 14 and 13 events, the higher estimated rate still has only a 57.10% posterior chance of exceeding the other true rate under the weak prior. [Inspect the ordering](results/ranks.csv) and [leave-one-group-out scores](results/loo.csv).

### A genuine reversal after changing exposure

Add A with one event in one period and B with 11 events in ten periods to the original panel. A concentrated hypothetical historical prior centred at six pulls the short observation toward a higher population rate. Increasing A's exposure while preserving its observed rate reverses the expected-rate decision after two periods. With the weak prior, B always leads. All [40 comparisons](results/exposure.csv) are included.

### When is borrowing worth it?

The simulation compares seven forecasting policies on 40,000 independent training panels in 20 scenarios. Each predicts six count probabilities for a **new group**. The numbers below use eight groups, gamma-distributed rates and equal starting weights for the weak and historical components.

| True mean | Change in excess log loss vs weak prior | Paired Monte Carlo SE | Interpretation |
| ---: | ---: | ---: | --- |
| 3 | +0.02488 | 0.00114 | Partial borrowing hurts |
| 4 | +0.00903 | 0.00114 | A worse forecast can still yield a better alert |
| 6 | −0.02927 | 0.00083 | The historical target matches |

Loss is in nats per new group. At a true mean of four, the probability of at least five events is 36.98%. If an unnecessary alert costs one and a miss costs two, the mixture reduces expected regret by 0.04345 units. At equal costs it increases regret by 0.08163. No forecasts change between these comparisons.

The [full simulation](results/simulation.csv) reports every scenario, including structural zeros, a fully pooled comparator and an additional interval-coverage check. The [cost sensitivity](results/costs.csv) reuses these forecasts at seven cost ratios. A finite polynomial expansion and independent two-dimensional quadrature check the numerical integration. See the [design](docs/design.json) and [verification record](results/audit.json).

## Reproduce the evidence

Use Python 3.14 in a fresh environment. The checked Windows run used CPython 3.14.3. After installation, the commands below work offline.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --out replay
.\.venv\Scripts\python.exe verify.py --compare replay
.\.venv\Scripts\python.exe presentation/build.py
```

On macOS or Linux use `python3.14` and `.venv/bin/python`. Choose a new output directory. The study runs 25 tests, evaluates the priors and checks all 980 decision rows using an independent action-count formula. The comparison checks all eight results including a versioned audit record. Software versions and low-order numerical differences can change the reference files. For a quick check, run `python verify.py`.

The final command rebuilds the bilingual viewer in memory and compares it to the published HTML. Add `--out preview.html` to write a new file. For optional interface tests, make Playwright 1.62.1 available to Node.js and run `node presentation/check.cjs runs/browser` with Edge or set `BROWSER_PATH` to a Chromium executable. The [print source](presentation/brief.html) is a fixed narrative snapshot. Use A4, no margins and background graphics.

## Project history

The earlier panel is a fixed synthetic example with no known generating seed. This version includes its sufficient totals, an independent simulation with known truth and a separate sensitivity analysis. Historical information and alert costs are hypothetical. This follow-up was developed with AI assistance.

[Original study](https://github.com/xyq100000-gif/prior-sensitivity-hierarchical-counts/tree/archive-v1-prior-study) · [Original commit](https://github.com/xyq100000-gif/prior-sensitivity-hierarchical-counts/commit/6f1cfb14d888fbb318412943e8b71c0a8b7ec5a7)

