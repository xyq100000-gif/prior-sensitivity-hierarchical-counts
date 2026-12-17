# Data provenance

All observations in this project are synthetic. Group labels are placeholders. Nothing here identifies a person or an operating organisation.

## Fixed reference panel

The earlier project `prior-sensitivity-hierarchical-counts` explicitly described its 50 groups and ten periods as fully simulated in both its README and its methods note. Its script loaded a fixed CSV. It supplied no generator or random seed for those observations. This study treats the earlier panel as a fixed example with an unknown generating distribution.

`balanced_totals.csv` holds one row per synthetic group in the same label order. The field `count` is the sum of `period_1` through `period_10` from `data/simulated_grouped_counts.csv`. Each period contributes one exposure unit. There are 488 events over 500 exposure units. For a group with a constant Poisson rate and known exposures, the likelihood for that rate depends on these two totals. Aggregation discards within-group timing. The data cannot support a temporal backtest.

`legacy_summary.json` records comparison values from the earlier analysis. It supplies no input to the likelihood, prior weights or simulation. The archive used the labels `historical_conflict`, `historical_discounted` and `weakly_informative`. The corresponding labels here are `historical`, `discounted` and `weak`.

* The population means come from the `mu` rows of `hyperparameter_summaries.csv`.
* Pairwise rank correlations and overlap counts come from `rank_stability_pairwise.csv`.
* For each prior, sort `posterior_class_summaries.csv` by decreasing sampled posterior mean. Record the tenth label. For each unordered pair of groups, count a reversal if the group with the larger total has the smaller estimated mean. For equal totals, record the largest absolute gap in estimated means.

The following SHA-256 hashes identify the earlier input and summary files at aggregation time. The archive is unnecessary to rerun this study. The archived Monte Carlo chains and period-level observations are outside this release.

| Archived file | SHA-256 |
| --- | --- |
| `data/simulated_grouped_counts.csv` | `02ec47d21a420096d55440924160ade9cb7a13659f445842ddd844ee8f781e29` |
| `results/tables/hyperparameter_summaries.csv` | `0786835ba41a0170c3905c26c4e25c30989393895fb6ffe6c376b4e9482674d3` |
| `results/tables/rank_stability_pairwise.csv` | `5951994a5cb23ea4dba3ede945c21aaa9eec84c508b393f7b4dc5bd18547376a` |
| `results/tables/posterior_class_summaries.csv` | `76d4be1b9ce391054555c33bb4f00b4763c28f44ce9ecaa3c498bce310f3b247` |

## Constructed comparisons and new simulations

The exposure experiment adds two hypothetical count and exposure pairs to the full reference panel. The pairs are generated in `countlab/reference.py` and have no associated time series.

The repeated-panel study uses only its own model specification. `docs/design.json` records the cell definitions, root seed, prior weights, score and number of repetitions. `countlab/simulation.py` uses NumPy PCG64 with a SeedSequence made from the root seed, group count, true mean and structural-zero percentage. Permuting the cells leaves each stream unchanged. Each simulated panel is shared across the seven policies. The future group probabilities are integrated under the known generating law.

For the direct check of the two-group comparison, `countlab/reference.py` draws from the fitted posterior using a separate PCG64 stream with seed 890617. This check measures integration accuracy. It creates no additional observed groups.

`results/audit.json` records the software versions and SHA-256 hashes of the two bundled evidence files and the simulation design after normalising UTF-8 line endings to LF. All computations run locally. No course attachment, personal record, credential or network connection is needed.
