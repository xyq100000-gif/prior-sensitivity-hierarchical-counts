"""Check the two-year forecast on a training prefix using a denser, wider grid.

Run at the repository root. The check consumes only rows for 2004 through
2017 and needs no intervening data or outcome at the forecast date.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from itertools import islice
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from ratepanel.dynamic import MODES, _distribution, _filter, predict

AREAS = 199
YEARS = tuple(range(2004, 2018))
KMAX = 128
FINE = np.linspace(-6.0, 6.0, 1201)


def prefix(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(islice(csv.DictReader(f), AREAS * len(YEARS)))
    codes = [r["area"] for r in rows[:AREAS]]
    if len(codes) != AREAS or len(set(codes)) != AREAS:
        raise ValueError("Expected 199 distinct areas at the start")
    for j, year in enumerate(YEARS):
        block = rows[j * AREAS : (j + 1) * AREAS]
        if [r["area"] for r in block] != codes or any(int(r["year"]) != year for r in block):
            raise ValueError("Expected complete 2004 to 2017 records sorted by year and area")
    y = np.array([int(r["fatal"]) for r in rows]).reshape(-1, AREAS)
    e = np.array([float(r["million_miles"]) for r in rows]).reshape(-1, AREAS) / 1000
    return y, e


def check(y, e, mode):
    # Replicate the reference rate in ordinary arithmetic. No forecast-year inputs.
    rates = (y.sum(axis=1) + 0.5) / e.sum(axis=1)
    baseline = e * rates[:, None]
    anchor = math.log((rates[-1] ** 4 * rates[-2] ** 2 * rates[-3]) ** (1 / 7))
    target = e[-1]
    standard = predict(y, e, target, mode, horizon=2, kmax=KMAX)
    weights = _filter(y, baseline, FINE, mode, 2)
    if weights is None or not np.isfinite(weights).all() or weights[:, [0, -1]].max() >= 1e-10:
        raise ArithmeticError("Fine grid truncated the filtering distribution")
    fine = _distribution(weights, FINE, anchor, target, KMAX)
    gaps = [float(np.max(abs(a - b))) for a, b in zip(standard, fine, strict=True)]
    if not np.isfinite(gaps).all() or any(
        x > limit for x, limit in zip(gaps, (1e-8, 1e-7, 1e-10), strict=True)
    ):
        raise ArithmeticError(f"Refinement changed the forecast for {mode}")
    m, v, p = standard
    tail = 1 - p.sum(axis=1)
    if (v < m).any() or (p < 0).any() or tail.min() < -1e-11:
        raise ArithmeticError("Inconsistent marginal distribution")
    return dict(
        mode=mode,
        areas=AREAS,
        first_year=YEARS[0],
        last_year=YEARS[-1],
        exposure_year=YEARS[-1],
        target_year=2019,
        kmax=KMAX,
        fine_nodes=len(FINE),
        mean_max_abs=gaps[0],
        variance_max_abs=gaps[1],
        pmf_max_abs=gaps[2],
        largest_omitted_mass=max(0.0, float(tail.max())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/panel.csv"))
    parser.add_argument("--out", type=Path, help="Optional new CSV path")
    args = parser.parse_args()
    y, e = prefix(args.data)
    rows = []
    for mode in MODES:
        row = check(y, e, mode)
        rows.append(row)
        print(
            f"{mode} | mean {row['mean_max_abs']:.3g} | variance {row['variance_max_abs']:.3g} | "
            f"mass {row['pmf_max_abs']:.3g}",
            flush=True,
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8", newline="") as file:
            writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
