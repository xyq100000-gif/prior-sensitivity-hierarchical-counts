# An external challenge for the total and allocation method

Written after the British analysis, before constructing or scoring the second panel. This is a local record. Public search results and official reports include some headline national totals, including a 2024 Australian number. The second panel is a new source, not a prospectively collected sample.

The British analysis suggested an alternative to specifying a common shock. Forecast the sum directly and allocate it conditionally across areas. The Australian Road Deaths Database provides an opportunity to test the **forecasting structure** in a different setting. It cannot validate the British road covariates, English boundary choices or country-level transportability of fitted coefficients.

## Matched comparison

Use calendar years 2004–2025 for both datasets. Count one fatal crash per distinct crash identifier in each of the eight Australian states or territories. Never use a count of deaths in place of the crash count. Exclude incomplete 2026. Use Great Britain's 199-area totals on the same calendar. Keep the two panels separate.

Targets are 2014–2025, with the first six and last six reported separately. Use histories through t−2 exclusively. Use the same positive share parameters in every method, each area's last five counts summed plus 0.5. This makes no assumptions about the comparability of exposure denominators abroad. Conditional on total S, use a Dirichlet-multinomial distribution with those parameters.

1. The independent baseline is a product of negative binomials with these shapes and common success probability 5/6. Its aggregate expectation is the sum of shapes divided by five.
2. Predict the total directly from alternate-year log changes, using the same rounded lognormal laws as in [the British stress test](../ratepanel/stability.py). The first holds the log level fixed. The second includes an estimated drift. The **primary** total score comparison is drift versus the independent five-year baseline. Keep the no-drift alternative even if it wins.
3. For each top-down law, also calculate a product of negative binomials having the same shapes and exactly the same total mean. The common success probability is chosen to match that mean. This isolates the effect of changing the total distribution at fixed area means and fixed allocation. Compare drift with its own mean-matched product as a second contrast.

Report ranked probability score (RPS), central 90% interval coverage, width, interval score, aggregate and vector log losses and average log loss of single-area counts. Inspect calendar halves and count annual wins. Differences in full-vector log loss must equal differences in total log loss because all models share the conditional allocation. No tuning, pooling of countries or significance tests. Preserve both negative and positive results.
