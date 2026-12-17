"""Embed the public result tables in an offline, dependency-free reader."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "presentation"
RESULTS = ROOT / "results"


def read_csv(name):
    def number(x):
        if x is None or x == "":
            return None
        try:
            return int(x)
        except ValueError:
            try:
                return float(x)
            except ValueError:
                return x

    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def payload():
    data = {k: read_csv(k + ".csv") for k in ("exposure", "balanced", "ranks", "loo", "borrowing", "simulation")}
    data["costs"] = [[r[k] for k in ("population", "groups", "true_mu", "prior", "miss_cost",
                                     "alert_rate", "regret", "change_vs_weak", "mcse")]
                     for r in read_csv("costs.csv")]
    return data


def build():
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for key, name in [("APP", "views.js"), ("BASE", "common.js"), ("STYLE", "views.css")]:
        html = html.replace("__" + key + "__", (HERE / name).read_text(encoding="utf-8"))
    raw = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = html.replace("__PAYLOAD__", raw.replace("<", "\\u003c"))
    return html.encode("utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Write to a new file. Default verifies index.html.")
    out = ap.parse_args().out
    result = build()
    if out is None:
        if result != (ROOT / "index.html").read_bytes().replace(b"\r\n", b"\n"):
            raise SystemExit("Viewer differs from index.html")
        print("Offline viewer matches.")
    else:
        with out.open("xb") as f:
            f.write(result)
        print(f"Wrote {len(result)} bytes.")
