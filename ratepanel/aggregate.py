"""Annual total across the study areas, conditional on the estimated area model."""

import numpy as np
from . import direct_sum, joint
from .data import TEST, save, require

LAWS = ("independent", "shared")


def annual(h, observed, year, cv_modes=joint.GRID, validate=(), histogram=False):
    require(int(h.year[-1]) + 2 == year, "Time boundary")
    a, mu = joint.roads(h, h.e[-1])
    rows, bins, audits = [], [], []
    for cv in cv_modes:
        predicted = joint.total(a, mu, cv)
        mean, *variances = joint.moments(a, mu, cv)
        marginal = joint.marginal(a, mu, cv)
        require(np.max(np.abs(mu - marginal.mean)) < 1e-9, "Marginal mean drift")
        require(abs(marginal.var.sum() - variances[0]) < 1e-7, "Marginal variance drift")
        if cv in validate:
            references = direct_sum.distribution(a, mu, cv, joint.WIDTH - 1)
        for i, (law, p, var) in enumerate(zip(LAWS, predicted, variances)):
            tag = dict(year=year, cv=cv, law=law)
            outcome = joint.score(p, observed)
            rows.append(dict(**tag, mean=mean, sd=np.sqrt(var), **outcome))
            if cv in validate:
                log_bound = joint.alias_log_bound(a, mu, cv, joint.WIDTH)
                ref = references[i]
                delta = np.abs(ref - p)
                require(
                    abs(ref.sum() - 1) < 1e-10 and delta.sum() < 1e-10,
                    "Convolution disagreement",
                )
                check = joint.score(ref, observed)
                require(
                    check["lo"] == outcome["lo"]
                    and check["hi"] == outcome["hi"]
                    and abs(check["rps"] - outcome["rps"]) < 1e-8,
                    "Score disagreement",
                )
                audits.append(
                    dict(
                        **tag,
                        cells=len(p),
                        alias_ln_bound=log_bound,
                        max_abs=f"{delta.max():.6g}",
                        sum_abs=f"{delta.sum():.6g}",
                        mass_error=f"{abs(ref.sum()-1):.6g}",
                        rps_error=f"{abs(check['rps']-outcome['rps']):.6g}",
                    )
                )
            if histogram:
                # Uniform plotting bins, with wider edge bins for all remaining probability.
                edges = [0, *range(500, 3001, 25), len(p)]
                for left, right in zip(edges[:-1], edges[1:]):
                    bins.append(
                        dict(**tag, first=left, last=right - 1, mass=p[left:right].sum())
                    )
    return rows, bins, audits


def evaluate(t, out, scale):
    rows, bins, checks = [], [], []
    for year in TEST:
        log, hist, verified = annual(
            t.history(year),
            int(t.y[t.at(year)].sum()),
            year,
            validate={scale, 0.08},
            histogram=True,
        )
        rows.extend(log)
        bins.extend(hist)
        checks.extend(verified)
        print("Aggregate", year, flush=True)
    save(out / "national.csv", rows)
    save(out / "national_bins.csv", bins)
    save(out / "convolution.csv", checks)
