"""Run the numerical checks and rebuild the complete grouped-count study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
import unittest
from pathlib import Path

# Set these before the first NumPy import in the standalone command.
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import scipy

from countlab import reference, simulation
from countlab.grid import Grid

ROOT = Path(__file__).resolve().parent


def digest(path):
    """Canonical UTF-8 with LF endings across checkouts."""
    return hashlib.sha256(path.read_text(encoding="utf8").encode("utf8")).hexdigest()


def scalar(value):
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite output")
        return format(value, ".12g")
    return value


def build():
    data = ROOT / "data"
    design = ROOT / "docs" / "design.json"
    plan = json.loads(design.read_text(encoding="utf8"))
    grid = Grid()
    tables, anchor, numeric = reference.run(data, grid)
    print("Verified the balanced panel and exposure comparisons", flush=True)
    cost_rows = []
    rows, cross_check = simulation.run(grid, plan, cost_rows=cost_rows)
    tables["costs"] = cost_rows
    original = {(a["population"], a["groups"], a["true_mu"], a["prior"]): a for a in rows}
    for row in cost_rows:
        if row["miss_cost"] == 2:
            key = row["population"], row["groups"], row["true_mu"], row["prior"]
            for k, j in (("regret","regret"), ("change_vs_weak","delta_regret_vs_weak"),
                         ("mcse","delta_regret_mcse"), ("alert_rate","alert_rate")):
                if abs(row[k] - original[key][j]) > 1e-10:
                    raise ValueError("Inconsistent action loss")
    tables["simulation"] = rows
    cells = {(row["population"], row["groups"], row["true_mu"]) for row in rows}
    audit = dict(
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
        ),
        inputs_sha256={
            path.name: digest(path)
            for path in (
                design,
                data / "balanced_totals.csv",
                data / "legacy_summary.json",
            )
        },
        reference=anchor,
        reference_checks=numeric,
        simulation=dict(
            cells=len(cells),
            panels_per_cell=plan["replicates_per_cell"],
            panels=len(cells) * plan["replicates_per_cell"],
            policies=sorted({row["prior"] for row in rows}),
        ),
        simulation_checks=cross_check,
    )
    return tables, audit


def write_results(directory, tables, audit):
    directory.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        with (directory / f"{name}.csv").open("w", encoding="utf8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: scalar(v) for k, v in row.items()} for row in rows)
    (directory / "audit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=ROOT / "runs" / str(time.time_ns()),
        type=Path,
        help="New output directory. Existing directories are never overwritten.",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    if (
        suite.countTestCases() == 0
        or not unittest.TextTestRunner().run(suite).wasSuccessful()
    ):
        raise SystemExit("Tests did not pass")
    tables, audit = build()
    write_results(args.out, tables, audit)
    print(f"Finished {audit['simulation']['panels']:,} paired panels and all checks.")


if __name__ == "__main__":
    main()
