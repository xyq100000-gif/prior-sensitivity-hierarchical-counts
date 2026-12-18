"""Use the same counts-only forecasts on two separate national panels."""

from types import SimpleNamespace
import numpy as np
from scipy.special import logsumexp
from scipy.stats import nbinom, betabinom

from .data import ROOT, FIRST, require, read, save
from .joint import score, WIDTH
from .reconcile import vector_log
from .stability import direct

STATES = ("ACT", "NSW", "NT", "QLD", "SA", "TAS", "VIC", "WA")


def data(name, last):
    rows = read(name, ROOT / "data")
    require(
        [(int(r["year"]), r["state"]) for r in rows]
        == [(y, c) for y in range(FIRST, last + 1) for c in STATES],
        "Australian keys changed",
    )
    values = np.array([int(r["fatal_crashes"]) for r in rows]).reshape(-1, len(STATES))
    require(np.min(values) >= 0, "Invalid crash count")
    return values


def component(q, a, y):
    """Integrate beta-binomial mass at each observed count, without an area grid."""
    (s,) = np.where(q > 0)
    local = np.empty(len(a))
    for k in range(0, len(a), 20):
        sl = slice(k, k + 20)
        logp = betabinom.logpmf(y[sl, None], s, a[sl, None], (a.sum() - a[sl, None]))
        local[sl] = logsumexp(logp + np.log(q[s]), axis=1)
    require(np.isfinite(local).all(), "Observed count outside support")
    return local


def product(a, mean):
    prob = a.sum() / (a.sum() + mean)
    require(nbinom.sf(WIDTH - 1, a.sum(), prob) < 1e-14, "Negative-binomial grid too narrow")
    q = nbinom.pmf(np.arange(WIDTH), a.sum(), prob)
    require(abs(q.sum() - 1) < 1e-9, "Product mass")
    return q / q.sum(), prob


def rules(y):
    """The only argument is a prefix ending two calendar years before the target."""
    a = y[-5:].sum(axis=0) + 0.5
    choices = {"baseline": product(a, a.sum() / 5)}
    for drift in (False, True):
        name = "drift" if drift else "level"
        q = direct(SimpleNamespace(y=y), drift)
        choices[name] = (q, None)
        choices[name + "_matched"] = product(a, q @ np.arange(WIDTH))
    return a, choices


def forecasts(panel, series):
    for i in range(2014 - FIRST, len(series)):
        year = FIRST + i
        history = series[: i - 1].copy()
        a, options = rules(history)
        y = series[i]
        total = int(y.sum())
        conditional = vector_log(y, a / a.sum(), a.sum())
        for name, (q, prob) in options.items():
            moments = np.arange(len(q))
            mean = q @ moments
            obs = score(q, total)
            require(q[total] > 0, "Zero aggregate mass")
            log_total = np.log(q[total])
            joint = conditional + log_total
            areas = component(q, a, y)
            if prob is not None:
                ref = nbinom.logpmf(y, a, prob)
                require(
                    abs(ref.sum() - joint) < 1e-7 and np.max(abs(areas - ref)) < 1e-7,
                    "Conditional allocation and product disagree",
                )
            yield dict(
                panel=panel,
                year=year,
                through=year - 2,
                n=len(y),
                method=name,
                mean=mean,
                sd=np.sqrt(q @ ((moments - mean) ** 2)),
                nll=-areas.mean(),
                allocation_loss=-conditional,
                total_loss=-log_total,
                joint_loss=-joint,
                **obs
            )


def evaluate(t, out):
    au = data("australia", 2025)
    old = data("vintage", 2022)
    changes = []
    for j, years in enumerate(au[: len(old)] - old):
        for i, delta in enumerate(years):
            changes.append(
                dict(
                    year=FIRST + j,
                    state=STATES[i],
                    old=old[j, i],
                    latest=au[j, i],
                    change=delta,
                )
            )
    rows = []
    for panel, x in (("GB", t.y), ("AU", au), ("AU_2023_release", old)):
        rows.extend(forecasts(panel, x))
        print("Counts only", panel, flush=True)
    save(out / "external.csv", rows)
    save(out / "revisions.csv", changes)
