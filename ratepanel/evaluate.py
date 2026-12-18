"""Temporal evaluation, conditional mileage checks, held areas, and review decisions."""

import numpy as np
from .data import N, TEST, save, require
from .distribution import pit
from .models import forecast, cold
from .review import forecasts, policies
from . import joint

SHORT = ("wide", "direct", "fixed", "intercept", "roads")
DETAIL = ("direct", "wide", "roads", "fixed")
COLS = (
    "nll",
    "rps",
    "mae",
    "bias",
    "coverage",
    "expected_coverage",
    "width",
    "brier",
    "zero_brier",
    "expected_events",
    "events",
)
CONTRASTS = (
    ("known", "wide", "direct"),
    ("known", "one", "wide"),
    ("known", "roads", "wide"),
    ("known", "roads", "intercept"),
    ("known", "roads", "fixed"),
    ("known", "tight", "loose"),
    ("known", "history", "recent"),
    ("known", "annual", "roads"),
    ("known", "slow", "fixed"),
    ("hidden", "roads", "wide"),
    ("hidden", "roads", "intercept"),
    ("hidden", "wide", "pooled"),
    ("hidden", "tight", "loose"),
    ("country", "roads", "wide"),
    ("country", "roads", "intercept"),
)


def model_year(h, year, scale):
    """Generate predictions before accessing the target outcome."""
    f = forecast(h, h.e[-1])
    a, mu = joint.roads(h, h.e[-1])
    f["annual"] = joint.marginal(a, mu, scale)
    missing = cold(h, h.e[-1])
    # A harder geographic transfer, with each entire country absent in turn.
    assignment = np.unique(h.country, return_inverse=True)[1]
    unseen = cold(h, h.e[-1], ("pooled", "wide", "intercept", "inventory", "roads"), assignment)
    require(
        np.max(np.abs(f["annual"].mean - f["roads"].mean)) < 1e-10, "Unexpected mixture mean"
    )
    require(int(h.year[-1]) == year - 2, "Unexpected calendar cutoff")
    return {"known": f, "hidden": missing, "country": unseen}


def extra_scenarios(t, year):
    h = t.history(year)
    y1 = t.history(year, 1)
    actual = t.e[t.at(year)]
    # A geographically local projection of miles from the most recent three observations.
    growth = np.clip(np.log(h.e[-1] / h.e[-3]) / 2, -0.05, 0.05)
    extended = h.e[-1] * np.exp(2 * growth)
    return {
        "mileage": forecast(h, actual, SHORT),
        "projected": forecast(h, extended, SHORT),
        "later": forecast(y1, y1.e[-1], SHORT, horizon=1),
    }


def individual_rows(year, case, method, scores, h):
    # Geography is fixed before evaluation. Exposure groups use the available year.
    masks = h.masks()
    bands = ("all",) if case not in ("known", "hidden", "country") else tuple(masks)
    for group in bands:
        use = masks[group]
        yield dict(
            year=year,
            case=case,
            method=method,
            group=group,
            n=int(use.sum()),
            **{k: np.mean(scores[k][use]) for k in COLS}
        )


def intervals(year, case, method, p, y):
    h = pit(p, y)
    require(np.allclose(h.sum(1), 1, atol=1e-10, rtol=0), "PIT partitions")
    for j in range(10):
        yield dict(
            year=year, case=case, method=method, bin=j + 1, total=len(y), weight=h[:, j].sum()
        )


def summarise(rows):
    groups = {}
    for r in rows:
        key = (r["case"], r["method"], r["group"])
        groups.setdefault(key, []).append(r)
    for (case, method, group), part in groups.items():
        w = np.array([r["n"] for r in part])
        yield dict(
            case=case,
            method=method,
            group=group,
            n=int(w.sum()),
            **{k: np.average([r[k] for r in part], weights=w) for k in COLS}
        )


def seed_contrasts(ledger):
    # Resample whole area series. This describes area composition conditional on years.
    rng = np.random.default_rng(43087)
    draws = rng.multinomial(N, np.full(N, 1 / N), size=10000)
    for case, a, b in CONTRASTS:
        x = np.stack([ledger[yr, case, a] for yr in TEST])
        y = np.stack([ledger[yr, case, b] for yr in TEST])
        d = x - y
        distribution = draws @ d.mean(0) / N
        lo, hi = np.quantile(distribution, [0.025, 0.975])
        leaveout = (d.sum() - d.sum(1)) / (N * (len(TEST) - 1))
        yield dict(
            case=case,
            first=a,
            reference=b,
            loss=d.mean(),
            relative=d.mean() / y.mean(),
            n_years=len(TEST),
            winning_years=int((d.mean(1) < 0).sum()),
            winning_areas=int((d.mean(0) < 0).sum()),
            area_low=lo,
            area_high=hi,
            omit_year_low=leaveout.min(),
            omit_year_high=leaveout.max(),
            without_2020=d[1:].mean(),
            through_2023=d[:-2].mean(),
            last_two=d[-2:].mean(),
        )


def evaluate(t, out, scale, first_forecasts):
    from .protocol import fingerprint

    recorded = []
    decisions = []
    selected = []
    calibration = []
    detail = []
    ledger = {}
    for year in TEST:
        h = t.history(year)
        blocks = model_year(h, year, scale)
        if str(year) in first_forecasts:
            require(
                fingerprint(blocks) == first_forecasts[str(year)],
                "First forecasts changed since development",
            )
        planned = {m: forecasts(h, blocks["known"][m], year, m) for m in DETAIL}
        blocks.update(extra_scenarios(t, year))
        y = t.y[t.at(year)]
        print("Score", year, flush=True)
        for case, models in blocks.items():
            # Threshold for held regions is a fixed ten. Their own event history is unavailable.
            cut = h.threshold() if case not in ("hidden", "country") else np.full(N, 10)
            for name, p in models.items():
                scores = p.metrics(y, cut)
                recorded.extend(individual_rows(year, case, name, scores, h))
                if case in ("known", "hidden", "country"):
                    ledger[year, case, name] = scores["nll"]
                    if name in DETAIL or name in ("annual", "intercept", "pooled"):
                        calibration.extend(intervals(year, case, name, p, y))
                if case == "known" and name in DETAIL:
                    decisions.extend(policies(planned[name], y))
                    for i, r in enumerate(planned[name]):
                        selected.append(dict(**r, observed=int(y[i]), loss=scores["nll"][i]))
        for i, area in enumerate(h.codes):
            detail.append(
                dict(
                    year=year,
                    area=area,
                    **{
                        k + "_" + m: values[i]
                        for (yr, k, m), values in ledger.items()
                        if yr == year
                    }
                )
            )
    save(out / "annual.csv", recorded)
    save(out / "scores.csv", summarise(recorded))
    save(out / "contrasts.csv", seed_contrasts(ledger))
    save(out / "losses.csv", detail)
    save(out / "pit.csv", calibration)
    save(out / "review.csv", decisions)
    save(out / "records.csv", selected)
