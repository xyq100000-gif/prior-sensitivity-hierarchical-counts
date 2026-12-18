"""Cross-foot the public tables independently of the fitting routines."""

from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ratepanel.data import RESULTS, TEST, N, read, require, digest, load
from ratepanel.protocol import verify


def group(rows, *fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[f] for f in fields)].append(row)
    return out


def eq(a, b, eps=1e-7):
    require(
        math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=eps), f"{a} differs from {b}"
    )


def sources():
    base = ROOT / "data"
    hashes = json.loads((base / "checksums.json").read_text(encoding="utf8"))
    require(set(hashes) == {p.name for p in base.glob("*.csv")}, "Unexpected data table")
    for name, stamp in hashes.items():
        require(digest(base / name) == stamp, "Data hash mismatch for " + name)
    t = load()
    unassigned = read("unassigned", base)
    for i, (a, r) in enumerate(zip(unassigned, read("reconciliation", base), strict=True)):
        year = t.year[i]
        require(year == int(a["year"]) == int(r["year"]), "Unexpected year")
        for arr, k in ((t.y, "fatal"), (t.all, "all_collisions")):
            eq(arr[i].sum() + int(a[k]), r[k])
        eq(1000 * t.e[i].sum(), r["panel_million_miles"])
        eq(
            float(r["panel_million_miles"]) - float(r["region_million_miles"]),
            r["gap_million_miles"],
        )
        require(abs(float(r["gap_million_miles"])) <= 2, "Reference mileage")
    require(i + 1 == len(t.year), "Reconciliation years")
    return t


def local():
    annual = group(read("annual"), "case", "method", "group")
    scores = read("scores")
    require(len(scores) == len(annual) == 260, "Comparison size")
    for r in scores:
        parts = annual[r["case"], r["method"], r["group"]]
        require([int(q["year"]) for q in parts] == TEST, "Calendar mismatch")
        eq(sum(int(x["n"]) for x in parts), r["n"])
        for col in list(r)[4:]:
            eq(sum(int(s["n"]) * float(s[col]) for s in parts) / int(r["n"]), r[col])
    losses = read("losses")
    require(
        len(losses) == len({(r["year"], r["area"]) for r in losses}) == N * len(TEST),
        "Loss keys",
    )
    for key in list(losses[0])[2:]:
        case, method = key.split("_", 1)
        for year in TEST:
            rows = [row for row in losses if int(row["year"]) == year]
            eq(
                mean(float(e[key]) for e in rows),
                annual[case, method, "all"][year - TEST[0]]["nll"],
            )
    for r in read("contrasts"):
        diff = [
            float(row[r["case"] + "_" + r["first"]])
            - float(row[r["case"] + "_" + r["reference"]])
            for row in losses
        ]
        eq(mean(diff), r["loss"])
        eq(mean(diff[-2 * N :]), r["last_two"])
        eq(mean(diff[N:]), r["without_2020"])
        yearly = [mean(diff[i : i + N]) for i in range(0, len(diff), N)]
        eq(sum(x < 0 for x in yearly), r["winning_years"])
        delete = [mean(yearly[:j] + yearly[j + 1 :]) for j in range(len(yearly))]
        eq(min(delete), r["omit_year_low"])
        eq(max(delete), r["omit_year_high"])
    for block in group(read("pit"), "case", "method", "year").values():
        eq(sum(float(q["weight"]) for q in block), N)
    print("41,790 local losses, 260 summaries and paired contrasts agree.")


def review(t):
    plans = group(read("records"), "year", "method")
    require(len(plans) == 24, "Forecast records")
    ledger = {(r["year"], r["area"]): r for r in read("losses")}
    for (year, method), rows in plans.items():
        date = int(year)
        require(tuple(r["area"] for r in rows) == t.codes, "Area order")
        origin = t.at(date - 2)
        for i, r in enumerate(rows):
            eq(r["through"], date - 2)
            eq(r["observed"], t.y[t.at(date), i])
            eq(
                r["threshold"],
                max(3, math.ceil(3 * int(t.y[origin - 4 : origin + 1, i].sum()) / 10)),
            )
            eq(r["loss"], ledger[year, r["area"]]["known_" + method])
        for field, metric in (
            ("chance_rank", "probability"),
            ("count_rank", "mean"),
            ("excess_rank", "excess"),
        ):
            ordered = sorted(rows, key=lambda row: int(row[field]))
            require(
                [int(x[field]) for x in ordered] == list(range(1, N + 1)), "Rank permutation"
            )
            require(
                all(float(u[metric]) >= float(v[metric]) for u, v in zip(ordered, ordered[1:])),
                "Ranking",
            )
    summary = read("review")
    require(len(summary) == 288, "Incomplete review table")
    for r in summary:
        n = int(r["slots"])
        rows = plans[r["year"], r["method"]]
        chosen = [s for s in rows if int(s[r["policy"] + "_rank"]) <= n]
        eq(len(chosen), n)
        extra = lambda u: max(0, int(u["observed"]) - int(u["threshold"]) + 1)
        eq(sum(extra(x) > 0 for x in chosen), r["hits"])
        eq(sum(map(extra, chosen)), r["extra"])
        eq(sum(float(x["probability"]) for x in chosen), r["expected_hits"])
        eq(sum(float(x["excess"]) for x in chosen), r["expected_extra"])
        eq(n * sum(extra(x) > 0 for x in rows) / N, r["random_hits"])
    print("Rebuilt 288 review lists from ranks and checked observed counts.")


def total(t):
    totals = read("national")
    hist = group(read("national_bins"), "year", "cv", "law")
    require(len(totals) == len(hist) == 60, "National experiments")
    for r in totals:
        y = int(r["year"])
        eq(t.y[t.at(y)].sum(), r["observed"])
        eq(sum(float(q["mass"]) for q in hist[r["year"], r["cv"], r["law"]]), 1)
        l, u, w = map(int, (r["lo"], r["hi"], r["observed"]))
        eq(u - l + 20 * max(l - w, 0, w - u), r["interval_score"])
        eq(int(l <= w <= u), r["covered"])
    for r in read("convolution"):
        require(float(r["sum_abs"]) < 1e-10 and float(r["alias_ln_bound"]) < -32, "Convolution")
    for name in ("coherence", "external"):
        for r in read(name):
            eq(float(r["total_loss"]) + float(r["allocation_loss"]), r["joint_loss"])
    for (year,), rows in group(read("coherence"), "year").items():
        by = {r["method"]: r for r in rows}
        for cv in ("4", "8"):
            a, b = by["independent" + cv], by["shared" + cv]
            eq(a["mean"], b["mean"])
            eq(a["nll"], b["nll"])
            eq(float(a["nll"]) * N, a["joint_loss"])
    external = group(read("external"), "panel", "year")
    require(len(external) == 33, "Replication years")
    for key, rows in external.items():
        by = {r["method"]: r for r in rows}
        require(
            len(by) == 5 and len(set(r["allocation_loss"] for r in rows)) == 1,
            "Different conditional laws",
        )
        for family in ("level", "drift"):
            eq(by[family]["mean"], by[family + "_matched"]["mean"])
    print("National histograms, identical marginals, reconciliation and matched means agree.")


def main():
    verify(RESULTS)
    t = sources()
    local()
    review(t)
    total(t)


if __name__ == "__main__":
    main()
