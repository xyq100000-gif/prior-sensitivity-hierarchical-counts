"""Offline analysis from public aggregates. Use --full to refit every forecast."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def run(*args):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
    )
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


def compare(left, right):
    with left.open(encoding="utf8", newline="") as first, right.open(
        encoding="utf8", newline=""
    ) as second:
        count = 0
        for i, (a, b) in enumerate(zip(csv.reader(first), csv.reader(second), strict=True), 1):
            for j, (u, v) in enumerate(zip(a, b, strict=True), 1):
                if u == v:
                    continue
                # Labels, keys and all integer counters must match exactly.
                try:
                    ok = not (u.isdigit() and v.isdigit()) and math.isclose(
                        float(u), float(v), rel_tol=2e-8, abs_tol=1e-7
                    )
                except ValueError:
                    ok = False
                if not ok:
                    raise ValueError(f"Different {left.name} at row {i}, column {j}")
            count += 1
        return count - 1


def refit(work):
    out = work / "tables"
    for action in ("develop", "evaluate", "extend"):
        run("-m", "ratepanel", action, "--out", out)
    for script, name in (("verify_bayes", "bayes_check"), ("check_dynamic", "dynamic_grid")):
        run("scripts/" + script + ".py", "--out", out / (name + ".csv"))
    expected = {p.name for p in RESULTS.glob("*.csv")}
    if expected != {p.name for p in out.glob("*.csv")}:
        raise ValueError("Different table inventory")
    rows = sum(compare(RESULTS / name, out / name) for name in sorted(expected))
    print(f"Matched all {len(expected)} CSV files, {rows:,} rows.", flush=True)
    # Recompute local fingerprints before scoring. Only immutable decisions and
    # code/input hashes are compared between environments.
    a, b = (
        json.loads((f / "selection.json").read_text(encoding="utf8")) for f in (RESULTS, out)
    )
    for key in ("training", "sources", "selected", "selection_years", "diagnostic"):
        if a[key] != b[key]:
            raise ValueError(f"Selection differs in {key}")
    print("Forecast tags within this run and model choices across runs agree.")


def exercise(work):
    path = work / "forecast.csv"
    run(
        "-m",
        "ratepanel",
        "forecast",
        "--through",
        "2019",
        "--rule",
        "chance",
        "--slots",
        "20",
        "--out",
        path,
    )
    with path.open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    if len(records) != 199 or any(
        "observed" in r or int(r["review"]) != int(i < 20) for i, r in enumerate(records)
    ):
        raise ValueError("Forecast interface")
    with (RESULTS / "records.csv").open(encoding="utf8", newline="") as f:
        real = {
            r["area"]: r
            for r in csv.DictReader(f)
            if r["method"] == "roads" and r["year"] == "2021"
        }
    for r in records:
        base = real[r["area"]]
        for k in r:
            if k == "review":
                continue
            if k in ("method", "area"):
                if r[k] != base[k]:
                    raise ValueError("Replay key")
                continue
            if not math.isclose(float(r[k]), float(base[k]), abs_tol=1e-8, rel_tol=1e-9):
                raise ValueError("Replay differs in " + k)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true")
    ap.add_argument(
        "--sources", type=Path, help="Verify cached raw sources outside the repository"
    )
    ap.add_argument(
        "--download", action="store_true", help="Fetch missing snapshots, requires --sources"
    )
    a = ap.parse_args()
    if a.download and not a.sources:
        ap.error("Specify --sources and a cache location")
    start = perf_counter()
    if a.sources:
        args = ["--cache", a.sources.resolve()] + (["--download"] if a.download else [])
        for name in ("build", "traffic_index", "australia", "vintage"):
            run("data/" + name + ".py", *args)
        run("scripts/official.py", *args, "--area-check")
    run("-m", "unittest", "discover", "-s", "tests")
    run("scripts/audit_results.py")
    run("presentation/build.py")
    with TemporaryDirectory(prefix="rates-") as tmp:
        exercise(Path(tmp))
        if a.full:
            refit(Path(tmp))
    print(f"Checks passed in {perf_counter()-start:.1f}s.")


if __name__ == "__main__":
    main()
