"""Create a new development directory, score it or replay a historical forecast."""

import argparse
from pathlib import Path
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from .aggregate import evaluate as totals
from .data import LAST, PANEL, load, save
from .evaluate import DETAIL, evaluate
from .models import forecast
from .protocol import develop, verify
from .review import forecasts
from .sensitivity import thin_peers
from . import nowcast, overlap, stability, reconcile, transfer, external


def run(args):
    if args.action == "develop":
        develop(args.data, args.out)
    elif args.action == "evaluate":
        lock = verify(args.out)
        scale = lock["selected"]["shock_cv"]
        t = load(args.data)
        evaluate(t, args.out, scale, lock["forecasts"])
        totals(t, args.out, scale)
        thin_peers(t, args.out)
    elif args.action == "extend":
        verify(args.out)
        t = load(args.data)
        for check in (
            stability.evaluate,
            nowcast.evaluate,
            overlap.evaluate,
            transfer.run,
            reconcile.evaluate,
            external.evaluate,
        ):
            check(t, args.out)
            print(check.__module__, "complete", flush=True)
    else:
        # No published outcome or model choice is read here.
        h = load(args.data, args.through)
        pred = forecast(h, h.e[-1], (args.method,))[args.method]
        rows = forecasts(h, pred, args.through + 2, args.method)
        field = args.rule + "_rank"
        for r in rows:
            r["review"] = int(r[field] <= args.slots)
        save(args.out, sorted(rows, key=lambda r: r[field]))
        print(
            f"Through {args.through}, target {args.through+2}. {args.slots} of {len(rows)} historical records marked."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("develop", "evaluate", "extend", "forecast"):
        p = actions.add_parser(name)
        p.add_argument("--data", default=PANEL, type=Path)
        p.add_argument(
            "--out",
            required=True,
            type=Path,
            help="New forecast CSV, new development directory or existing study directory for evaluation or extensions",
        )
        if name == "forecast":
            p.add_argument("--through", type=int, choices=range(2010, LAST - 1), required=True)
            p.add_argument("--slots", type=int, default=20)
            p.add_argument("--method", choices=DETAIL, default="roads")
            p.add_argument("--rule", choices=("chance", "excess", "count"), default="chance")
    args = parser.parse_args()
    if args.action == "forecast" and not 1 <= args.slots <= 199:
        parser.error("Choose 1 to 199 review slots")
    run(args)


if __name__ == "__main__":
    main()
