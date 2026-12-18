"""Recreate the development decisions without reading the test outcomes."""

from hashlib import sha256
import json

import numpy as np

from . import aggregate, joint
from .data import ROOT, CUT, DEV, TRAIN_SHA, TEST, N, digest, load, read, require, save
from .evaluate import model_year
from .models import forecast, cold, PILOT, COLD
from .sensitivity import ranking

PREVIEW = TEST[:2]
END = TEST[0] - 2
FILES = ("development", "aggregate_dev", "rates", "reversals")
METHODS = (
    "aggregate",
    "bayes",
    "comparison",
    "context",
    "data",
    "direct_sum",
    "distribution",
    "dynamic",
    "evaluate",
    "joint",
    "models",
    "protocol",
    "review",
    "sensitivity",
)


def sources():
    inputs = ["docs/design.md", "data/build.py", *[f"ratepanel/{name}.py" for name in METHODS]]
    return {p: digest(ROOT / p) for p in inputs}


def fingerprint(blocks):
    """Tag full area predictions for the first two forecast origins on the same machine."""
    h = sha256()
    for case, methods in blocks.items():
        for name, p in methods.items():
            h.update(f"{case}/{name}\n".encode())
            for arr in (p.mean, p.var, p.pmf):
                h.update(np.rint(arr * 1e8).astype("<i8").tobytes())
    return h.hexdigest()


def choices(development, annual):
    def average(rows, col):
        xs = [float(r[col]) for r in rows if int(r["year"]) <= END]
        require(len(xs) == END - DEV[0] + 1, "Missing selection year")
        return sum(xs) / len(xs)

    def model(case, names):
        return min(
            names,
            key=lambda key: average(
                [r for r in development if r["case"] == case and r["method"] == key], "nll"
            ),
        )

    def scale(metric):
        return min(
            joint.GRID,
            key=lambda cv: average(
                [r for r in annual if float(r["cv"]) == cv and r["law"] == "shared"], metric
            ),
        )

    return dict(
        known=model("known", PILOT),
        hidden=model("hidden", COLD),
        shock_cv=scale("rps"),
        secondary_cv=scale("interval_score"),
    )


def choose(out):
    return choices(read("development", out), read("aggregate_dev", out))


def develop(path, out):
    # load(..., CUT) reads exactly a fixed number of complete lines.
    t = load(path, CUT)
    out.mkdir(parents=True, exist_ok=False)
    development = []
    annual = []
    for year in DEV:
        h = t.history(year)
        area = {"known": forecast(h, h.e[-1]), "hidden": cold(h, h.e[-1])}
        y = t.y[t.at(year)]
        for case, methods in area.items():
            threshold = h.threshold() if case == "known" else np.full(N, 10)
            for name, p in methods.items():
                scores = p.metrics(y, threshold)
                development.append(
                    dict(
                        year=year,
                        case=case,
                        method=name,
                        **{
                            k: scores[k].mean()
                            for k in ("nll", "rps", "mae", "coverage", "brier")
                        },
                    )
                )
        annual.extend(aggregate.annual(h, int(y.sum()), year)[0])
        print("Develop", year, flush=True)
    save(out / "development.csv", development)
    save(out / "aggregate_dev.csv", annual)
    ranking(t, out)
    estimates = choose(out)
    preview = {
        str(year): fingerprint(model_year(t.history(year), year, estimates["shock_cv"]))
        for year in PREVIEW
    }
    lock = dict(
        training=TRAIN_SHA,
        selection_years=[DEV[0], END],
        diagnostic=CUT,
        tables={s: digest(out / (s + ".csv")) for s in FILES},
        sources=sources(),
        selected=estimates,
        forecasts=preview,
    )
    with (out / "selection.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(lock, f, indent=2)
        f.write("\n")
    print("Development choices", estimates, flush=True)
    return lock


def verify(out):
    info = json.loads((out / "selection.json").read_text(encoding="utf8"))
    require(
        info["training"] == TRAIN_SHA
        and info["selection_years"] == [DEV[0], END]
        and info["diagnostic"] == CUT,
        "Different calendar or prefix",
    )
    require(info["sources"] == sources(), "Study code differs from the recorded version")
    require(
        info["tables"] == {s: digest(out / (s + ".csv")) for s in FILES},
        "Development snapshot changed",
    )
    require(info["selected"] == choose(out), "Different methods selected")
    require(set(info["forecasts"]) == set(map(str, PREVIEW)), "Forecast tags missing")
    return info
