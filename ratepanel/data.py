"""Input contracts. Forecasting functions receive only an explicitly sliced history."""

from dataclasses import dataclass, fields
from pathlib import Path
import csv
import hashlib
import io
import numbers
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIRST = 2004
LAST = 2025
N = 199
PANEL = ROOT / "data/panel.csv"
CUT = 2019
DEV = list(range(2012, 2020))
TEST = list(range(2020, 2026))
K = 128
TRAIN_SHA = "d7ce850b2a3d95a9b996df6a382ae4ef4016d050abe103ca8ec7a09d0f904e8b"
COUNTRIES = ("England", "Wales", "Scotland")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(f):
    return hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def save(path, rows):
    rows = list(rows)
    require(rows, "Missing " + str(path))
    headers = list(rows[0])
    path.parent.mkdir(exist_ok=True, parents=True)

    def number(v):
        if isinstance(v, (float, np.floating)):
            require(np.isfinite(v), "Invalid number in " + path.name)
            s = f"{v:.10f}"
            return "0.0000000000" if s == "-0.0000000000" else s
        return v

    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers)
        for r in rows:
            require(list(r) == headers, "Unexpected record schema in " + path.name)
            writer.writerow([number(v) for v in r.values()])


def read(name, folder=RESULTS):
    with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@dataclass(frozen=True)
class Panel:
    codes: tuple
    names: tuple
    country: tuple
    year: np.ndarray
    y: np.ndarray
    e: np.ndarray
    length: np.ndarray
    all: np.ndarray
    rural: np.ndarray
    fast: np.ndarray
    motorway: np.ndarray

    def __post_init__(self):
        for f in fields(self):
            x = getattr(self, f.name)
            if isinstance(x, np.ndarray):
                x.flags.writeable = False

    def until(self, last):
        n = last - FIRST + 1
        require(0 < n <= len(self.year), "Requested history out of range")
        # copy the slice so that a consumer cannot see a suffix via array.base
        return Panel(
            **{
                f.name: (
                    getattr(self, f.name)[:n].copy()
                    if isinstance(getattr(self, f.name), np.ndarray)
                    else getattr(self, f.name)
                )
                for f in fields(self)
            }
        )

    def history(self, target, horizon=2):
        require(horizon in (1, 2) and target - horizon >= 2010, "Insufficient history")
        return self.until(target - horizon)

    def by(self, area):
        return self.codes.index(area)

    def at(self, year):
        require(year in self.year, "Year unavailable")
        return year - FIRST

    def totals(self, w):
        require(
            isinstance(w, numbers.Integral) and 0 < w <= len(self.year), "Invalid time window"
        )
        return self.y[-w:].sum(axis=0), self.e[-w:].sum(axis=0)

    def threshold(self):
        # At least 50% above the five-year mean, with a minimum count of three.
        return np.maximum(3, (3 * self.totals(5)[0] + 9) // 10)

    def masks(self):
        v = np.arange(N)
        order = np.lexsort((np.asarray(self.codes), self.e[-1]))
        rank = np.argsort(order)
        return {
            "all": v >= 0,
            "small": rank < 50,
            "middle": (rank >= 50) & (rank < 149),
            "large": rank >= 149,
            **{s: np.asarray(self.country) == s for s in COUNTRIES},
        }


def prefix(path, last):
    need = (last - FIRST + 1) * N
    with Path(path).open("rb") as f:
        raw = b"".join(f.readline() for _ in range(need + 1)).replace(b"\r\n", b"\n")
        if last == LAST:
            require(not f.read(1), "Unexpected additional rows")
    return raw


def load(path=PANEL, last=LAST):
    require(FIRST <= last <= LAST, "Unexpected data horizon")
    raw = prefix(path, last)
    if last >= CUT:
        require(
            hashlib.sha256(prefix(path, CUT)).hexdigest() == TRAIN_SHA,
            "Training prefix changed",
        )
    records = list(csv.DictReader(io.StringIO(raw.decode("utf8"))))
    years = np.arange(FIRST, last + 1)
    require(len(records) == len(years) * N, "Incomplete panel")
    labels = [(r["area"], r["name"], r["country"]) for r in records[:N]]
    codes, names, country = map(tuple, zip(*labels))
    require(tuple(sorted(set(codes))) == codes and set(country) == set(COUNTRIES), "Area keys")
    require(
        all(
            (r["area"], r["name"], r["country"]) == labels[i % N]
            and int(r["year"]) == years[i // N]
            for i, r in enumerate(records)
        ),
        "Rows out of order",
    )

    def array(k, cast=int):
        return np.array([cast(r[k]) for r in records]).reshape(-1, N)

    t = Panel(
        codes,
        names,
        country,
        years,
        array("fatal"),
        array("million_miles", float) / 1000,
        array("road_miles"),
        array("all_collisions"),
        array("rural_collisions"),
        array("fast_collisions"),
        array("motorway_collisions"),
    )
    require(np.all((t.e > 0) & np.isfinite(t.e) & (t.length > 0)), "Missing exposure")
    for a in (t.y, t.fast, t.rural, t.motorway):
        require(np.all((0 <= a) & (a <= t.all)), "Inconsistent counts")
    return t
