# Can local forecasts add up?

In 2024, two models gave **exactly the same count distribution in each of 199 British areas**. Both expected 1,616 fatal collisions in total. One put its 90% interval at 1,548–1,685. The other put it at 1,491–1,743. The recorded total was **1,502**.

The difference was whether all areas shared one annual fluctuation. A second test in Australia then challenged how much a better model of the total actually helps.

[Read the illustrated study](reports/Case_Study.pdf) · [Download the bilingual explorer](https://github.com/xyq100000-gif/prior-sensitivity-hierarchical-counts/raw/refs/heads/main/index.html) · [Methods](docs/methods.md) · [Data and licences](data/provenance.md)

Open the downloaded **index.html** locally. Try 2024, switch the annual variation to zero and watch the two distributions coincide. In **Two countries**, compare drift first with the five-year product and then with its own mean-matched reference. Switch to **中文** for Chinese. The reader works offline and exports the selected records.

![Forecasts for the same 199 areas, with separate and shared annual shocks](reports/dashboard.png)

## Which findings held up?

| Test | Result | Limitation |
|---|---|---|
| [Use other areas' histories](docs/methods.md) | Five-year hierarchical pooling reduced local log loss from 2.33818 to 2.30968. | Gains concentrated in smaller exposures. The largest 50 areas were slightly worse on average. |
| [Withhold all local collision history](docs/transfer.md) | Adding road and location features to an intercept improved log loss in all six years across five folds. | Withhold one whole country at a time and the average sign reverses. A 50/50 mixture helped overall but still lost in London. |
| [Keep area probabilities fixed](docs/aggregates.md) | With 4% annual variation, sharing reduced mean total RPS from 145.47 to 131.57. | The 90% interval still missed 2020–22. It grew from 135 to 246 counts wide on average. |
| [Check two countries](docs/external.md) | At identical area means the drift forecast beat its matched independent reference in 9 of 12 years in both Britain and Australia. | It **failed** to beat the original five-year benchmark on mean RPS in either country. |
| [Select records for review](results/review.csv) | For 20 places per year, probability ranking found 45 threshold crossings. Ranking by predicted count found one. | The threshold scales with past counts. The exercise measures retrieval on observed records. |

Log loss penalises assigning low probability to the observed count. Ranked probability score (RPS) measures error across the cumulative distribution. Both favour lower values. The calibration, width and performance by year matter alongside the averages.

## From a prior question to a forecast

The [previous study](https://github.com/xyq100000-gif/prior-sensitivity-hierarchical-counts/tree/archive-v2-count-lab) demonstrated a possible reversal between two Bayesian rankings with simulated data. The [earlier version](https://github.com/xyq100000-gif/prior-sensitivity-hierarchical-counts/tree/archive-v1-prior-study) is also preserved. In a real 2015–19 comparison, [136 of 19,701 pairs](results/reversals.csv) reverse. Even the strongest example is close to 50%. A separate [peer experiment](results/peers.csv) shows why prior choice matters more with only eight peers.

The extension uses **reported fatal collisions**. One incident counts once, even if multiple people died. It includes 4,378 harmonised British area-years and 176 Australian state and territory years. It distributes only aggregate data, including a national daily traffic index for a separate update experiment. It does not estimate individual risk, preventable deaths or treatment effects.

### What the models could see

- **British study.** The [analysis plan](docs/design.md) and [development decisions](results/selection.json) separate model selection in 2012–18 from rolling evaluation in 2020–25. Histories stop two years before the target. A workbook layout preview exposed some 2020–23 cells for four areas. Those figures were not used for selection. The [paired table](results/contrasts.csv) also reports 2024–25.
- **Exploratory work.** After seeing the British results, the study challenged model selection, checked geographic extrapolation, combined predictive distributions, evaluated later traffic information and built integer allocations consistent with a forecast total.
- **External check.** A [second plan](docs/replication_plan.md) set the counts-only comparison before constructing the Australian panel. Both countries use the same calendar, 2014–25 targets and separate fits. Earlier public headlines included some national totals. Neither plan has external registration. All inputs use fixed, revised snapshots.

## Reproduce locally

The core uses Python, NumPy and SciPy. Tested with CPython 3.14.3. Install in a clean environment and run from the project root.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python reproduce.py --full
```

The quick run executes 87 tests, verifies input hashes, recomputes summaries and review outcomes, checks the offline reader and generates a historical list without reading its target outcomes. The full run refits the methods, computes the geographic and external challenges, and compares all 29 result CSVs. It uses a temporary directory. Small floating-point differences are checked numerically.

To see every stage, start with a new directory. The first step reads only the development prefix. The second checks the locked choices and first forecasts. The third adds the exploratory analyses.

```sh
python -m ratepanel develop --out runs/study
python -m ratepanel evaluate --out runs/study
python -m ratepanel extend --out runs/study
python -m ratepanel forecast --through 2019 --method roads --rule chance --slots 20 --out runs/list.csv
```

- [Rebuild the public aggregates](data/provenance.md) if you want to audit the original sources. This optional download is over 1.5 GB.
- [Bayesian quadrature](docs/bayes.md) is checked using separate integration coordinates. [Dynamic filtering](docs/dynamic.md) uses a second, finer grid. [Total forecasts](docs/direct_sum.md) are checked by direct convolution.
- For browser tests install Playwright for Node.js alongside Edge or set `BROWSER_PATH` to a Chromium executable. Run `node presentation/check.cjs runs/screens`. No browser or network is needed to fit the models.

**Attribution.** Contains UK Department for Transport public sector information under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Australian sources are BITRE's [Australian Road Deaths Database](https://catalogue.data.infrastructure.gov.au/dataset/australian-road-deaths-database), accessed 18 December 2026, under Creative Commons Attribution. See [source notes and changes](data/provenance.md) for both vintages and archive credit. AI tools assisted with research design, implementation, testing and writing.
