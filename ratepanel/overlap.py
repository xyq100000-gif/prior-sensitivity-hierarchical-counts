"""Exploratory support check for the two continuous inventory predictors.

Use raw natural logs before the model's fold-specific centring, scaling and
clipping. Intensity is annual million vehicle miles per mile of road. Road
length is in miles. Distance is Euclidean in these two log coordinates and
depends on that choice of scale. This diagnostic does not use collisions to
construct the hull or modify any forecasts.
"""

import numpy as np
from scipy.spatial import ConvexHull

from .data import TEST, read, require, save
from .models import fold_indices


def distance(training, query):
    """Distance to a closed two-dimensional convex hull, zero on its boundary."""
    a, b = (np.asarray(x, dtype=float) for x in (training, query))
    require(
        all(x.ndim == 2 and x.shape[1] == 2 and np.isfinite(x).all() for x in (a, b)),
        "Expected finite two-dimensional points",
    )
    require(
        len(a) >= 3 and np.linalg.matrix_rank(a - a.mean(0)) == 2,
        "Training points must span a plane",
    )
    hull = ConvexHull(a)
    # Normalised half-space inequalities include the boundary. Allow for
    # floating-point error in the hull equations at the observed log scale.
    eq = hull.equations
    outside = (b @ eq[:, :2].T + eq[:, 2]).max(axis=1) > 1e-10
    d = np.zeros(len(b))
    if outside.any():
        # Project onto every finite edge. Clamping handles nearest vertices.
        vertices = a[hull.vertices]
        edge = np.roll(vertices, -1, axis=0) - vertices
        offset = b[outside, None, :] - vertices
        t = (offset * edge).sum(axis=2) / (edge * edge).sum(axis=1)
        gap = offset - np.clip(t, 0, 1)[:, :, None] * edge
        d[outside] = np.linalg.norm(gap, axis=2).min(axis=1)
    return d


def evaluate(t, out):
    """Join out-of-fold support flags to previously scored area losses."""
    losses = read("losses", out)
    ledger = {(int(r["year"]), r["area"]): r for r in losses}
    require(
        len(ledger) == len(losses)
        and set(ledger) == {(year, area) for year in TEST for area in t.codes},
        "Missing or duplicate area losses",
    )
    rows = []
    for year in TEST:
        h = t.history(year)
        require(int(h.year[-1]) == year - 2, "Unexpected inventory vintage")
        length = h.length[-1]
        intensity = 1000 * h.e[-1] / length
        points = np.log(np.column_stack((intensity, length)))
        for case, groups in (
            ("hidden", fold_indices(h.codes)),
            ("country", np.asarray(h.country)),
        ):
            distances = np.full(len(points), np.nan)
            sizes = np.zeros(len(points), dtype=int)
            for group in np.unique(groups):
                train = groups != group
                distances[~train] = distance(points[train], points[~train])
                sizes[~train] = train.sum()
            require(np.isfinite(distances).all(), "Incomplete support check")
            for i, area in enumerate(h.codes):
                r = ledger[year, area]
                delta = float(r[case + "_roads"]) - float(r[case + "_intercept"])
                rows.append(
                    dict(
                        year=year,
                        case=case,
                        area=area,
                        country=h.country[i],
                        london=int(area.startswith("E09")),
                        through=year - 2,
                        fold=groups[i],
                        train_n=int(sizes[i]),
                        intensity=intensity[i],
                        road_miles=int(length[i]),
                        x=points[i, 0],
                        y=points[i, 1],
                        outside=int(distances[i] > 0),
                        distance=distances[i],
                        roads_minus_intercept=delta,
                    )
                )
    save(out / "overlap.csv", rows)
