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
    def rows(key):
        return read_csv(key+".csv")
    data={key:rows(key) for key in ("national","coherence","external","revisions","transfer","nowcast","scores","reversals","review","contrasts")}
    data["bins"]={str(r["year"])+"_"+str(round(100*r["cv"]))+"_"+r["law"]:[] for r in data["national"]}
    for r in rows("national_bins"):
        data["bins"][str(r["year"])+"_"+str(round(100*r["cv"]))+"_"+r["law"]].append(r["mass"])
    data["areas"]={}
    with (ROOT/"data/panel.csv").open(encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            if r["year"]!="2004":break
            data["areas"][r["area"]]=r["name"]
    for key in ("overlap","records","rates"):
        values=rows(key)
        data[key]={"fields":list(values[0]),"values":[list(row.values()) for row in values]}
    data["peers"]=[]
    for size in (8,32,"all"):
        for name in ("wide","loose","tight","low","high"):
            sample=[r for r in rows("peers") if r["prior"]==name and r["available"]==size]
            data["peers"].append(dict(available=size,prior=name,nll=sum(r["nll"]*r["held"] for r in sample)/sum(r["held"] for r in sample)))
    data["pit"]={}
    for r in rows("pit"):
        samples=data["pit"].setdefault(r["case"]+"_"+r["method"],[0.]*10)
        samples[r["bin"]-1]+=r["weight"]/1194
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
