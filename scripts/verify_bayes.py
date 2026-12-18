"""Independent shape-rate integral for the Gamma-Poisson evidence."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import sys
import math

import numpy as np
from scipy.stats import gamma

from scipy.special import betaln, gammaln, logsumexp, roots_legendre

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ratepanel.bayes import fit


@dataclass
class Integral:
    evidence: float
    weight: np.ndarray
    shape: np.ndarray
    rate: np.ndarray

    def moments(self):
        mean = self.shape / self.rate
        cv = 1 / np.sqrt(self.shape)

        def pair(x):
            m = np.sum(self.weight * x)
            sd = np.sqrt(np.sum(self.weight * (x - m) ** 2))
            return m, sd

        return np.array([*pair(mean), *pair(cv)])

    def local(self, s, t, x):
        a, b = self.shape + s, self.rate + t
        mu = a / b
        m = np.sum(self.weight * mu)
        second = np.sum(self.weight * a * (a + 1) / b**2)
        tail = gamma.sf(self.shape / self.rate, a=a, scale=1 / b)
        return np.array(
            [
                x * m,
                x * m + x * x * (second - m * m),
                np.sum(self.weight * tail),
                np.sum(self.weight * self.rate / b),
            ]
        )


def reference(total, exposure, prior="wide", degree=128):
    """Integrate in log(shape),log(rate) with the one-half Jacobian."""
    med, ls, cv, cs = {
        "wide": (5.0, 1.0, 0.5, 0.8),
        "tight": (5.0, 1.0, 0.15, 0.4),
        "loose": (5.0, 1.0, 1.0, 0.4),
        "low": (2.0, 0.5, 0.5, 0.8),
        "high": (12.0, 0.5, 0.5, 0.8),
    }[prior]
    s, t = np.asarray(total, float), np.asarray(exposure, float)
    u0, v0 = np.log(med), np.log(cv)
    positive = s[s > 0]
    constant = s @ np.log(t) - gammaln(s + 1).sum() - np.log(4 * np.pi * ls * cs)

    def arguments(u):
        # The beta-function identity avoids subtracting two large log Gamma terms.
        a = np.exp(u)
        rising = np.sum(gammaln(positive) - betaln(a[:, None], positive), axis=1)
        shift = constant + rising - 0.5 * ((-0.5 * u - v0) / cs) ** 2
        return a, shift

    def profile(u):
        # For fixed log-shape u, log posterior is strictly concave in log-rate v.
        # Its derivative decreases from positive to negative on this scale.
        a, shift = arguments(u)
        low, high = u - u0 - 24 * ls, u - u0 + 24 * ls
        for _ in range(52):
            v = (low + high) / 2
            derivative = (
                ((a[:, None] + s) * t / (np.exp(v)[:, None] + t)).sum(1)
                - s.sum()
                + (u - v - u0) / ls**2
            )
            low = np.where(derivative > 0, v, low)
            high = np.where(derivative > 0, high, v)

        def height(v):
            b = np.exp(v)[:, None]
            return (
                shift
                - 0.5 * ((u - v - u0) / ls) ** 2
                - a * np.log1p(t / b).sum(1)
                - np.log(t + b) @ s
            )

        return height, v, height(v)

    # Find the supported log-shape band by profiling the other coordinate.
    screen = -2 * v0 + 2 * cs * np.linspace(-12, 12, 257)
    peak = profile(screen)[-1]
    relevant = np.flatnonzero(peak >= peak.max() - 60)
    left, right = (
        screen[max(0, relevant[0] - 3)],
        screen[min(len(screen) - 1, relevant[-1] + 3)],
    )
    nodes, weights = roots_legendre(degree)
    u = (left + right) / 2 + (right - left) / 2 * nodes
    wu = np.log(weights * (right - left) / 2)

    conditional, modes, peak = profile(u)

    # Locate each side of a 55-log-unit conditional window separately.
    def endpoint(direction):
        lo, hi = np.zeros_like(modes), np.full_like(modes, 16 * ls)
        for _ in range(38):
            distance = (lo + hi) / 2
            keep = conditional(modes + direction * distance) > peak - 55
            lo = np.where(keep, distance, lo)
            hi = np.where(keep, hi, distance)
        return modes + direction * hi

    lower, upper = endpoint(-1), endpoint(1)
    half = (upper - lower) / 2
    nodes, weights = roots_legendre(max(60, degree // 2))
    v = (lower + half)[:, None] + half[:, None] * nodes
    scores = (
        np.column_stack([conditional(row) for row in v.T])
        + wu[:, None]
        + np.log(half[:, None] * weights)
    )
    evidence = float(logsumexp(scores))
    weight = np.exp(scores - evidence)
    return Integral(evidence, weight, np.exp(u[:, None]), np.exp(v))


def evidence_logpmf(total, exposure, k, x, y, prior, reference_logz, degree=128):
    """Use a ratio of panel integrals and an exact Poisson splitting factor."""
    s, t = np.array(total, int), np.array(exposure, float)
    split = 0.0
    if k is None:
        s, t = np.r_[s, y], np.r_[t, x]
    else:
        u, e = s[k], t[k]
        s[k] += y
        t[k] += x
        split = (
            gammaln(u + y + 1)
            - gammaln(u + 1)
            - gammaln(y + 1)
            + u * np.log(e / (e + x))
            + y * np.log(x / (e + x))
        )
    return reference(s, t, prior, degree).evidence - reference_logz + split


def training_prefix(path):
    """Take exactly the first 16 years. No lookahead to the next CSV record."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        records = list(islice(csv.DictReader(handle), 16 * 199))
    years = [int(r["year"]) for r in records]
    codes = [r["area"] for r in records]
    first = sorted(set(codes[:199]))
    if (
        years != list(np.repeat(np.arange(2004, 2020), 199))
        or len(first) != 199
        or codes != first * 16
    ):
        raise ValueError("Expected 199 ordered areas per calendar year from 2004 through 2019")
    counts = np.array([int(r["fatal"]) for r in records]).reshape(16, 199)
    miles = np.array([float(r["million_miles"]) / 1000 for r in records]).reshape(16, 199)
    if np.any(counts < 0) or not np.isfinite(miles).all() or np.any(miles <= 0):
        raise ValueError("Check counts and distances in the historical panel")
    return counts, miles


def checks(counts, miles):
    for first, last in ((2015, 2019), (2013, 2017), (2017, 2017)):
        s = counts[first - 2004 : last - 2003].sum(axis=0)
        t = miles[first - 2004 : last - 2003].sum(axis=0)
        three = np.argsort(t, kind="stable")[[0, len(t) // 2, -1]]
        designs = ("descriptive",) if last == 2019 else ("existing", "unseen")
        for design in designs:
            keep = np.ones(len(s), dtype=bool)
            if design == "unseen":
                keep[three] = False
            for prior in ("wide", "tight", "loose", "low", "high"):
                train_s, train_t = s[keep], t[keep]
                f = fit(train_s, train_t, prior)
                r = reference(train_s, train_t, prior)
                z = f.summary()
                moments = [z[k] for k in ("mean_rate", "sd_rate", "mean_cv", "sd_cv")]
                gap = abs(f.log_evidence - r.evidence)
                hyper = float(np.max(abs(moments - r.moments())))
                row = dict(
                    first=first,
                    last=last,
                    design=design,
                    prior=prior,
                    groups=int(keep.sum()),
                    rule=f.rule,
                    order=f.order,
                    mean_rate=moments[0],
                    sd_rate=moments[1],
                    mean_cv=moments[2],
                    sd_cv=moments[3],
                    log_evidence=f.log_evidence,
                    gap_log_evidence=gap,
                    gap_hyper=hyper,
                )
                if max(gap, hyper) > 1e-6:
                    raise ArithmeticError("Independent population integrals disagree")
                # The three exposure ranks use only the specified history.
                h = s[three] * keep[three]
                e = t[three] * keep[three]
                w = f.shrinkage(e)
                row.update(
                    weight_min_exposure=w[0],
                    weight_middle_exposure=w[1],
                    weight_max_exposure=w[2],
                )
                if design == "descriptive":
                    row.update(
                        target="",
                        gap_mean="",
                        gap_variance="",
                        gap_risk="",
                        gap_weight="",
                        gap_log_pmf="",
                        gap_pmf="",
                    )
                else:
                    x = miles[2017 - 2004, three]
                    y = counts[2019 - 2004, three]
                    mean, var, prob = f.predict(h, e, x, kmax=max(128, int(y.max())))
                    risk = f.risk(h, e)
                    logp = f.logpmf(h, e, x, y)
                    independent = np.vstack([r.local(a, b, c) for a, b, c in zip(h, e, x)])
                    local = np.column_stack((mean, var, risk, w))
                    gap_m, gap_v, gap_p, gap_w = np.max(abs(local - independent), axis=0)
                    reference_logp = np.array(
                        [
                            evidence_logpmf(
                                train_s,
                                train_t,
                                k if keep[k] else None,
                                c,
                                d,
                                prior,
                                r.evidence,
                            )
                            for k, c, d in zip(three, x, y)
                        ]
                    )
                    gap_l = float(np.max(abs(logp - reference_logp)))
                    gap_mass = float(
                        np.max(abs(prob[np.arange(3), y] - np.exp(reference_logp)))
                    )
                    if max(gap_m, gap_v, gap_p, gap_w, gap_l, gap_mass) > 2e-6:
                        raise ArithmeticError("Independent predictive integrals disagree")
                    row.update(
                        target=2019,
                        gap_mean=gap_m,
                        gap_variance=gap_v,
                        gap_risk=gap_p,
                        gap_weight=gap_w,
                        gap_log_pmf=gap_l,
                        gap_pmf=gap_mass,
                    )
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data" / "panel.csv", help="Ordered area-year panel"
    )
    parser.add_argument(
        "--out", type=Path, help="Write a new table instead of checking the bundled results"
    )
    args = parser.parse_args()
    rows = list(checks(*training_prefix(args.data)))
    if len(rows) != 25:
        raise ValueError("Incomplete audit table")
    if args.out:
        with args.out.open("x", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: (f"{v:.12g}" if isinstance(v, (float, np.floating)) else v)
                        for k, v in row.items()
                    }
                )
    else:
        with (ROOT / "results" / "bayes_check.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            expected = list(csv.DictReader(handle))
        for i, (row, other) in enumerate(zip(rows, expected, strict=True), 1):
            for k, value in row.items():
                if isinstance(value, (float, np.floating)):
                    ok = math.isclose(value, float(other[k]), abs_tol=1e-7, rel_tol=1e-9)
                else:
                    ok = str(value) == other[k]
                if not ok:
                    raise ValueError(f"Row {i} differs in {k}")
    print(
        "Checked 25 posterior fits and 60 predictive probabilities against separate integrals."
    )


if __name__ == "__main__":
    main()
