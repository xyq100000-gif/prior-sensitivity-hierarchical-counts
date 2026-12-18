"""Exploratory whole-country transfer using nested, lagged donor predictions."""

from dataclasses import dataclass

import numpy as np

from .context import context
from .data import COUNTRIES, FIRST, TEST, load, require, save
from .distribution import gamma_predict, mix

# Feature weights. List order also resolves exact ties.
GRID = np.array([0.50, 0.25, 0.75, 0.0, 1.0])
GRID.flags.writeable = False
FEATURES = ("inventory", "roads")
PURE = ("intercept", *FEATURES)
INNER_START = 2012


@dataclass(frozen=True)
class History:
    codes: tuple
    country: tuple
    year: np.ndarray
    y: np.ndarray
    e: np.ndarray
    length: np.ndarray


@dataclass(frozen=True)
class Query:
    codes: tuple
    country: tuple
    e: np.ndarray
    length: np.ndarray


def _labels(data, use):
    return tuple(data.codes[j] for j in use), tuple(data.country[j] for j in use)


def _indices(data, country, year):
    i = year - FIRST
    require(0 <= i < len(data.year) and data.year[i] == year, "Unavailable transfer year")
    rows = np.flatnonzero(np.asarray(data.country) == country)
    require(len(rows) > 0, "Unknown country")
    return i, rows


def donors(data, held, through):
    """Physically remove the held country and every observation after the cutoff."""
    i, _ = _indices(data, held, through)
    ix = np.flatnonzero(np.asarray(data.country) != held)
    require(len(ix) > 0, "No source country")
    return History(
        *_labels(data, ix),
        data.year[: i + 1].copy(),
        *(a[: i + 1, ix].copy() for a in (data.y, data.e, data.length)),
    )


def query(data, held, through):
    """Only the latest available mileage, length and area identifiers enter a query."""
    i, ix = _indices(data, held, through)
    return Query(*_labels(data, ix), data.e[i, ix].copy(), data.length[i, ix].copy())


def outcome(data, held, year):
    i, ix = _indices(data, held, year)
    return data.y[i, ix].copy()


def predict(history, target):
    """Use the core regressions on a donor-only history and an outcome-free query."""
    require(set(history.country).isdisjoint(target.country), "Target country in training")
    n = len(history.codes)
    test = slice(n, None)
    pad = np.zeros((len(history.year), len(target.codes)))
    mileage = np.column_stack((history.e, pad))
    mileage[-1, test] = target.e
    length = np.column_stack((history.length, pad))
    length[-1, test] = target.length
    combined = History(
        history.codes + target.codes,
        history.country + target.country,
        history.year,
        np.column_stack((history.y, pad)),
        mileage,
        length,
    )
    training = np.arange(len(combined.codes)) < n
    out = {}
    for method in PURE:
        a, b, x, _ = context(
            combined, mileage[-1], training, feature_set="full" if method == "roads" else method
        )
        out[method] = gamma_predict(a[test], b[test], x[test])
    return out


def losses(anchor, feature, actual):
    """Score the probability mixture at each observed count before taking the mean."""
    ix = np.arange(len(actual))
    p = anchor.pmf[ix, actual]
    q = feature.pmf[ix, actual]
    mass = (1 - GRID[:, None]) * p + GRID[:, None] * q
    require(np.all(mass > 0), "Zero validation probability")
    return -np.log(mass).mean(1)


def tune(history):
    """Validate a transfer from one donor country to the other, in each direction."""
    countries = sorted(set(history.country))
    require(len(countries) == 2 and history.year[-1] >= INNER_START, "Need two donor countries")
    errors = {}
    for held in countries:
        scores = {feature: [] for feature in FEATURES}
        for year in range(INNER_START, int(history.year[-1]) + 1):
            fit = predict(donors(history, held, year - 2), query(history, held, year - 2))
            actual = outcome(history, held, year)
            for feature in FEATURES:
                scores[feature].append(losses(fit["intercept"], fit[feature], actual))
        for feature in FEATURES:
            errors[held, feature] = np.mean(scores[feature], axis=0)
    return errors


def choose(first, second):
    """Each donor has one vote. Shrink their mean halfway to equal mixing."""
    require(
        all(np.shape(row) == GRID.shape and np.isfinite(row).all() for row in (first, second)),
        "Expected one validation loss per candidate",
    )
    a, b = (float(GRID[np.argmin(x)]) for x in (first, second))
    raw = (a + b) / 2
    return a, b, raw, 0.25 + 0.5 * raw


def fold(panel, held, year):
    """Forecast without accessing a single collision outcome in the held country."""
    h = donors(panel, held, year - 2)
    error = tune(h)
    fits = predict(h, query(panel, held, year - 2))
    left, right = sorted(set(h.country))
    details = []
    for feature in FEATURES:
        w1, w2, raw, shrunk = choose(error[left, feature], error[right, feature])
        for donor, vote in ((left, w1), (right, w2)):
            losses_by_weight = dict(zip(GRID, error[donor, feature]))
            details.append(
                dict(
                    year=year,
                    held=held,
                    feature=feature,
                    donor=donor,
                    trained_in=right if donor == left else left,
                    through=year - 2,
                    **{f"nll_{int(100*w)}": losses_by_weight[w] for w in sorted(GRID)},
                    selected=vote,
                    average=raw,
                    shrunk=shrunk,
                )
            )
        for rule, weight in (("half", 0.5), ("average", raw), ("shrunk", shrunk)):
            fits[f"{rule}_{feature}"] = mix(
                [fits["intercept"], fits[feature]], [1 - weight, weight]
            )
    return fits, details


METRICS = ("nll", "rps", "mae", "bias")


def _support(panel, held, year):
    """Describe feature support at forecast time. This does not alter any weight."""
    t, ix = _indices(panel, held, year - 2)
    length, miles = panel.length[t], panel.e[t]
    x = np.column_stack([np.log(1000 * miles / length), np.log(length)])
    source = x[np.asarray(panel.country) != held]
    outside = (x[ix] < source.min(0)) | (x[ix] > source.max(0))
    clipped = np.abs(x[ix] - source.mean(0)) > 4 * np.maximum(1e-6, source.std(0))
    return dict(
        country=np.array([held] * len(ix)),
        london=np.array([panel.codes[j].startswith("E09") for j in ix]),
        outside_intensity=outside[:, 0],
        outside_length=outside[:, 1],
        clipped_intensity=clipped[:, 0],
        clipped_length=clipped[:, 1],
    )


def diagnostics(parts):
    """Post-score loss identity and geography checks, with no feedback to model fits."""
    z = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    groups = {
        "all": np.ones(len(z["country"]), bool),
        **{c: z["country"] == c for c in COUNTRIES},
        "London": z["london"],
        "England_ex_London": (z["country"] == "England") & ~z["london"],
    }
    for feature in FEATURES:
        for name, keep in groups.items():
            n = int(keep.sum())
            d = (z[feature] - z["intercept"])[keep]
            half = (z["half_" + feature] - z["intercept"])[keep]
            gain = np.logaddexp(d / 2, -d / 2) - np.log(2)
            require(np.allclose(half, d / 2 - gain, atol=1e-11, rtol=0), "Mixture identity failed")
            k = (n + 19) // 20
            yield dict(
                group=name,
                feature=feature,
                n=n,
                feature_delta=d.mean(),
                half_delta=half.mean(),
                half_minus_feature=(half - d).mean(),
                gain=gain.mean(),
                top_n=k,
                top_share=np.sort(gain)[-k:].sum() / gain.sum() if gain.sum() else 0.0,
                feature_wins=int((d < 0).sum()),
                **{
                    key: int(col[keep].sum())
                    for key, col in z.items()
                    if key.startswith(("outside_", "clipped_"))
                },
            )


def evaluate(panel):
    """Issue forecasts before reading held-country targets. Retain all nine rules."""
    annual, weights, parts = [], [], []
    for year in TEST:
        pieces = []
        for held in COUNTRIES:
            fits, details = fold(panel, held, year)
            weights.extend(details)
            actual = outcome(panel, held, year)
            diag = _support(panel, held, year)
            for name, p in fits.items():
                scores = p.metrics(actual, np.full(len(actual), 10, dtype=int))
                if name in PURE or name.startswith("half_"):
                    diag[name] = scores["nll"]
                pieces.append(
                    dict(
                        year=year,
                        group=held,
                        method=name,
                        n=len(actual),
                        **{m: np.mean(scores[m]) for m in METRICS},
                    )
                )
            parts.append(diag)
        annual.extend(pieces)
        for group in ("all", "equal_country"):
            for method in dict.fromkeys(row["method"] for row in pieces):
                block = [row for row in pieces if row["method"] == method]
                n = [r["n"] for r in block]
                w = n if group == "all" else None
                annual.append(
                    dict(
                        year=year,
                        group=group,
                        method=method,
                        n=sum(n),
                        **{m: np.average([r[m] for r in block], weights=w) for m in METRICS},
                    )
                )
    return annual, weights, list(diagnostics(parts))


def summary(annual):
    """Pair each annual score with its own group's intercept baseline."""
    series = {}
    for row in annual:
        series.setdefault((row["group"], row["method"]), []).append(row)
    for (group, method), block in series.items():
        base = series[group, "intercept"]
        require(
            [r["year"] for r in block] == list(TEST) == [r["year"] for r in base], "Unpaired years"
        )
        diff = np.array([r["nll"] - b["nll"] for r, b in zip(block, base)])
        omitted = (diff.sum() - diff) / (len(diff) - 1)
        yield dict(
            group=group,
            method=method,
            n=sum(r["n"] for r in block),
            **{m: np.mean([r[m] for r in block]) for m in METRICS},
            delta=diff.mean(),
            winning_years=int(np.sum(diff < 0)),
            omit_year_low=omitted.min(),
            omit_year_high=omitted.max(),
            without_2020=diff[1:].mean(),
            last_two=diff[-2:].mean(),
        )


def run(panel, out):
    annual, weights, checks = evaluate(panel)
    save(out / "transfer.csv", summary(annual))
    save(out / "transfer_annual.csv", annual)
    save(out / "transfer_weights.csv", weights)
    save(out / "transfer_diagnostics.csv", checks)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    run(load(), args.out)
