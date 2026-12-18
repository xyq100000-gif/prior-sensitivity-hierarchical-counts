"""Review a fixed number of area-year records under two different scoring rules."""

import numpy as np
from .data import require

SLOTS = (5, 10, 20, 40)


def order(score):
    x = np.asarray(score)
    require(x.ndim == 1 and np.all(np.isfinite(x)), "Invalid review score")
    # Codes are sorted. A stable sort breaks exact ties by increasing code.
    return len(x) - 1 - np.argsort(x[::-1], kind="stable")[::-1]


def forecasts(h, pred, year, method):
    """Only the history and the predictive distribution are available here."""
    require(
        year == int(h.year[-1]) + 2 and len(pred.mean) == len(h.codes), "Information boundary"
    )
    cut = h.threshold()
    prob, overshoot = pred.tails(cut)
    lo, hi, _ = pred.intervals()
    scores = {"chance": prob, "excess": overshoot, "count": pred.mean}
    ranks = {k: np.argsort(order(v)) + 1 for k, v in scores.items()}
    records = [
        dict(
            year=year,
            method=method,
            area=area,
            through=year - 2,
            million_miles=h.e[-1, i] * 1000,
            threshold=int(cut[i]),
            mean=pred.mean[i],
            low=int(lo[i]),
            high=int(hi[i]),
            probability=prob[i],
            excess=overshoot[i],
            chance_rank=int(ranks["chance"][i]),
            excess_rank=int(ranks["excess"][i]),
            count_rank=int(ranks["count"][i]),
        )
        for i, area in enumerate(h.codes)
    ]
    return records


def policies(records, y):
    """Compare historical records reached, with no changes to the events themselves."""
    year = records[0]["year"]
    method = records[0]["method"]
    field = lambda k: np.array([row[k] for row in records])
    cut = field("threshold")
    p = field("probability")
    amount = field("excess")
    event = y >= cut
    extra = np.maximum(y - cut + 1, 0)
    for size in SLOTS:
        optimal_prob = field("chance_rank") <= size
        optimal_amount = field("excess_rank") <= size
        for policy in ("chance", "excess", "count"):
            keep = field(policy + "_rank") <= size
            require(keep.sum() == size, "Unexpected review capacity")
            require(
                p[optimal_prob].sum() + 1e-10 >= p[keep].sum()
                and amount[optimal_amount].sum() + 1e-10 >= amount[keep].sum(),
                "Decision optimum",
            )
            yield dict(
                year=year,
                method=method,
                slots=size,
                policy=policy,
                events=int(event.sum()),
                all_extra=int(extra.sum()),
                expected_hits=p[keep].sum(),
                expected_extra=amount[keep].sum(),
                hits=int(event[keep].sum()),
                extra=int(extra[keep].sum()),
                best_hits=min(size, int(event.sum())),
                best_extra=int(np.sort(extra)[-size:].sum()),
                random_hits=size * event.mean(),
                random_extra=size * extra.mean(),
                changes=int((keep & ~optimal_prob).sum()),
            )
