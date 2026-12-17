"""Check the exported cost sensitivity table from counts of action switches."""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify(folder):
    with (folder / "costs.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 980:
        raise ValueError("Check seven costs for each of 140 comparisons")
    keys = ("population", "groups", "true_mu", "miss_cost")
    weak = {tuple(r[k] for k in keys): r for r in rows if r["prior"] == "weak"}
    if len(weak) != 140:
        raise ValueError("Unexpected baselines")
    for r in rows:
        ref = weak[tuple(r[k] for k in keys)]
        n, p, cost = int(r["panels"]), float(r["true_p5"]), float(r["miss_cost"])
        freq = float(r["alert_rate"])
        # Reconstruct the action difference distribution without sampling probabilities.
        net = round(n * (freq - float(ref["alert_rate"])))
        changed = int(r["changes"])
        if abs(net) > changed or changed > n or (net + changed) % 2:
            raise ValueError("Impossible pair counts")
        weight = 1 - p - cost * p
        loss = (1 - p) * freq + cost * p * (1 - freq)
        # Integer subtraction avoids cancellation when actions always switch.
        var = (changed * n - net**2) / (n*n*(n-1))
        checks = dict(loss=loss, change_vs_weak=net * weight / n,
                      regret=loss - min(1-p, cost*p), mcse=abs(weight)*math.sqrt(var))
        for field, score in checks.items():
            if not math.isclose(score, float(r[field]), abs_tol=1e-10, rel_tol=0):
                raise ValueError(f"Mismatch in {field}")
    print("Verified 980 policy and cost combinations using paired action counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="Directory containing a new run")
    folder = parser.parse_args().compare
    ref = ROOT / "results"
    verify(folder or ref)
    if folder:
        differences = [p.name for p in ref.iterdir() if p.is_file() and
                       (folder / p.name).read_text(encoding="utf8") != p.read_text(encoding="utf8")]
        if differences:
            raise SystemExit("Inspect differences in " + ", ".join(differences))
        print("All reference outputs matched.")
