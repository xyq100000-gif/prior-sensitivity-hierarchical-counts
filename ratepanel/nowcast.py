"""Exploratory update from national traffic counts through March, June or September."""

import csv
from datetime import date, timedelta
from pathlib import Path
import numpy as np

from . import joint
from .data import ROOT, TEST, require, save

INDEX = ROOT / "data/traffic_index.csv"
FIRST = date(2020, 3, 1)
ENDS = (3, 6, 9)
SCALES = (0.04, 0.08)


def through(path, year, month):
    """Read the ordered daily file until the last required date, including leap days."""
    require(year in TEST and month in ENDS, "Unstudied origin")
    end = date(year, month + 1, 1)
    current = FIRST
    observed = {}
    with Path(path).open(encoding="utf8", newline="") as source:
        for line in csv.DictReader(source):
            day = date.fromisoformat(line["date"])
            value = float(line["index"])
            require(
                day == current and np.isfinite(value) and 0 < value < 5,
                "Unexpected daily entry",
            )
            observed[day] = value
            current += timedelta(days=1)
            if current == end:
                break
    require(current == end, "Index does not reach cutoff")
    return observed


def ratio(observed, year, month):
    """Match months. The pre-series convention sets every unavailable day to one."""

    def average(y):
        start = date(y, 1, 1)
        n = (date(y, month + 1, 1) - start).days
        days = [start + timedelta(days=i) for i in range(n)]
        return np.mean([observed[d] if d >= FIRST else 1.0 for d in days]), sum(
            d < FIRST for d in days
        )

    x, now = average(year)
    ref, old = average(year - 2)
    return dict(
        index_ratio=x / ref,
        current_mean=x,
        reference_mean=ref,
        current_filled=now,
        reference_filled=old,
    )


def scenarios(history, year, index):
    require(history.year[-1] == year - 2, "Wrong history")
    base = history.e[-1]
    yield ("carry", 0, {}, base)
    for month in ENDS:
        fields = ratio(through(index, year, month), year, month)
        r = fields["index_ratio"]
        yield ("half", month, fields, base * np.sqrt(r))
        yield ("full", month, fields, base * r)


def evaluate(t, out, index=INDEX):
    rows = []
    for year in TEST:
        h = t.history(year)
        shape, mu = joint.roads(h, h.e[-1])
        options = list(scenarios(h, year, index))
        observed = t.y[t.at(year)]
        actual = t.e[t.at(year)]
        # Conditional upper-information reference. Never enters the live-signal rule.
        options.append(("realised", 12, {}, actual))
        for method, month, info, miles in options:
            mean = mu * miles / h.e[-1]
            exposure = miles.sum()
            for cv in SCALES:
                p = joint.marginal(shape, mean, cv)
                loss = p.metrics(observed, h.threshold())
                independent, shared = joint.total(shape, mean, cv)
                row = dict(
                    year=year,
                    update=method,
                    month=month,
                    cv=cv,
                    **{
                        k: info.get(k, "")
                        for k in (
                            "index_ratio",
                            "current_mean",
                            "reference_mean",
                            "current_filled",
                            "reference_filled",
                        )
                    },
                    projected_billion=exposure,
                    actual_billion=actual.sum(),
                    traffic_abs=abs(exposure - actual.sum()),
                    mean=mean.sum(),
                    signed=mean.sum() - observed.sum(),
                    nll=loss["nll"].mean(),
                    area_coverage=loss["coverage"].mean(),
                    independent_rps=joint.score(independent, observed.sum())["rps"]
                )
                rows.append(dict(**row, **joint.score(shared, observed.sum())))
    save(out / "nowcast.csv", rows)
