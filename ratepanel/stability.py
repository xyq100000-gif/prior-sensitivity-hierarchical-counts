"""Exploratory calendar stability and simple forecasts of the aggregate alone."""

import numpy as np
from scipy.special import ndtr

from . import joint
from .data import DEV, TEST, require, read, save
from .models import PILOT, COLD


def select(rows, years, field, choices, measure):
    """Use stored predictions. Deletions remove assessment years only."""

    def loss(x):
        subset = [
            float(r[measure])
            for r in rows
            if str(r[field]) == str(x) and int(r["year"]) in years
        ]
        require(len(subset) == len(years), "Incomplete calendar for selection")
        return np.mean(subset)

    return min(choices, key=loss)


def decisions(study, through):
    years = list(range(DEV[0], through + 1))
    require(through >= 2018, "Insufficient assessment history")
    for deleted in (0, *years):
        kept = [k for k in years if k != deleted]
        yield dict(
            through=through,
            omit=deleted,
            years=len(kept),
            known=select(study["known"], kept, "method", PILOT, "nll"),
            hidden=select(study["hidden"], kept, "method", COLD, "nll"),
            rps_cv=select(study["shared"], kept, "cv", joint.GRID, "rps"),
            interval_cv=select(study["shared"], kept, "cv", joint.GRID, "interval_score"),
        )


def direct(history, trend):
    """Use only aggregate counts ending at the origin, at two-year steps."""
    total = history.y.sum(axis=1)
    recent = total[::-2][::-1]
    require(len(recent) >= 5 and np.all(recent > 0), "Need five positive totals")
    increments = np.diff(np.log(recent))
    shift = increments.mean() if trend else 0.0
    # Include mean-estimation error for the estimated drift, plug in the log variance.
    sd = (
        np.sqrt(np.mean((increments - shift) ** 2))
        if not trend
        else increments.std(ddof=1) * np.sqrt(1 + 1 / len(increments))
    )
    require(sd > 0, "No variation in historical changes")
    scale = np.log(recent[-1]) + shift
    cut = (np.log(np.arange(joint.WIDTH) + 0.5) - scale) / sd
    require(ndtr(-cut[-1]) < 1e-14, "Aggregate grid too narrow")
    return np.diff(np.r_[0.0, ndtr(cut)])


def backlog(out):
    """Organise already recorded year scores. Decisions() strictly limits their dates."""
    dev = read("development", out)
    log = [r for r in read("annual", out) if r["group"] == "all" and r["method"] != "annual"]
    areas = {case: [r for r in dev + log if r["case"] == case] for case in ("known", "hidden")}
    agg = read("aggregate_dev", out) + read("national", out)
    areas["shared"] = [dict(r, cv=float(r["cv"])) for r in agg if r["law"] == "shared"]
    return areas


def evaluate(t, out):
    history = backlog(out)
    votes = []
    checks = []
    for year in TEST:
        h = t.history(year)
        choices = list(decisions(history, year - 2))
        votes.extend(choices)
        a, mu = joint.roads(h, h.e[-1])
        candidates = {cv: joint.total(a, mu, cv)[1] for cv in joint.GRID}
        mixes = [candidates[r["rps_cv"]] for r in choices[1:]]
        forecasts = dict(
            carry_level=direct(h, False),
            carry_drift=direct(h, True),
            fixed4=candidates[0.04],
            fixed8=candidates[0.08],
            rolling=candidates[choices[0]["rps_cv"]],
            deletion_average=np.mean(mixes, axis=0),
            equal_grid=np.mean(list(candidates.values()), axis=0),
        )
        y = int(t.y[t.at(year)].sum())
        for name, p in forecasts.items():
            require(np.min(p) >= 0 and abs(p.sum() - 1) < 1e-10, "Bad combination")
            checks.append(
                dict(
                    year=year,
                    method=name,
                    through=year - 2,
                    mean=np.arange(len(p)) @ p,
                    **joint.score(p, y)
                )
            )
    save(out / "deletions.csv", votes)
    save(out / "benchmarks.csv", checks)
