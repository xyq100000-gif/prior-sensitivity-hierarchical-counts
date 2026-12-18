"""Build an annual area panel from two fixed DfT sources. Run from the repository root."""

import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIRST = 2004
LAST = 2025
SOURCES = {
    "collisions.csv": (
        "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-1979-latest-published-year.csv",
        "7b80a3a8d9df7b54633a4019e73c8512ca052b166ca2afac0fff4d1448565edc",
    ),
    "local_authority_traffic.csv": (
        "https://storage.googleapis.com/dft-statistics/road-traffic/downloads/data-gov-uk/local_authority_traffic.csv",
        "058a61b9f6f7d07a9363c339829c6723fdecc4270f500611d1790eae6da7b9fc",
    ),
}
# Alternatives are whole sets of codes, never fractional assignments.
UNIONS = {
    "E-BEDS": ("Bedford and Central Bedfordshire", "E10000001", "E06000055 E06000056"),
    "E-CHES": ("Cheshire East and West", "E10000004", "E06000049 E06000050"),
    "E-DORS": (
        "Dorset including Bournemouth, Christchurch and Poole",
        "E06000028 E06000029 E10000009",
        "E06000058 E06000059",
    ),
    "E-NORT": ("North and West Northamptonshire", "E10000021", "E06000061 E06000062"),
    "E-CUMB": ("Cumbria", "E10000006", "E06000063 E06000064"),
    "E-BASH": ("Barnsley and Sheffield", "E08000016 E08000019", "E08000038 E08000039"),
    "S-GNLA": ("Glasgow City and North Lanarkshire", "S12000049 S12000050"),
    "S-FPK": ("Fife and Perth and Kinross", "S12000047 S12000048"),
}
MAPPING = {
    k: area
    for area, (_, *alternatives) in UNIONS.items()
    for item in alternatives
    for k in item.split()
}
COLUMNS = [
    "year",
    "area",
    "name",
    "country",
    "fatal",
    "all_collisions",
    "million_miles",
    "road_miles",
    "rural_collisions",
    "fast_collisions",
    "motorway_collisions",
]
COUNT_KEYS = [
    "fatal",
    "all_collisions",
    "rural_collisions",
    "fast_collisions",
    "motorway_collisions",
]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def source(cache, name, download):
    url, want = SOURCES[name]
    f = cache / name
    if not f.is_file() and download:
        cache.mkdir(exist_ok=True, parents=True)
        # The collision CSV is large. Stream into a new file and verify its contents.
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with urlopen(url, timeout=180) as r, path.open("wb") as out:
                while block := r.read(1024**2):
                    out.write(block)
            with path.open("rb") as stream:
                require(
                    hashlib.file_digest(stream, "sha256").hexdigest() == want,
                    "Source vintage changed",
                )
            require(not f.exists(), "New file already exists")
            path.rename(f)
        finally:
            path.unlink(missing_ok=True)
    with f.open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == want,
            "Unexpected source SHA-256",
        )
    return f


def zone(code):
    return MAPPING.get(code, code)


def check_parts(codes, year):
    for key, (_, *choices) in UNIONS.items():
        selected = {code for code in codes if zone(code) == key}
        require(
            any(selected == set(item.split()) for item in choices),
            f"Incomplete {key} in {year}",
        )


def traffic(path, through):
    data = defaultdict(Counter)
    codes = defaultdict(set)
    names = {key: row[0] for key, row in UNIONS.items()}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            y = int(r["year"])
            if y < FIRST or y > through:
                continue
            code = r["local_authority_code"]
            require(
                code not in codes[y] and len(code) == 9 and code[0] in "ESW",
                "Repeated or missing traffic key",
            )
            codes[y].add(code)
            area = zone(code)
            names.setdefault(area, r["local_authority_name"])
            units = Decimal(r["all_motor_vehicles"]) / 100000
            require(
                units == int(units) and units > 0,
                "Expected positive multiples of 100,000 miles",
            )
            item = data[y, area]
            item["tenths"] += int(units)
            item["road_miles"] += int(r["link_length_miles"])
    for y in range(FIRST, through + 1):
        check_parts(codes[y], y)
    return names, data


def collisions(path, through):
    data = defaultdict(Counter)
    codes = defaultdict(set)
    omitted = defaultdict(Counter)
    with path.open(encoding="utf-8-sig", newline="", buffering=2**22) as f:
        lines = csv.reader(f)
        h = next(lines)
        year, current, sev, urban, speed, road = (
            h.index(k)
            for k in (
                "collision_year",
                "local_authority_highway_current",
                "collision_severity",
                "urban_or_rural_area",
                "speed_limit",
                "first_road_class",
            )
        )
        for fields in lines:
            y = int(fields[year])
            if y < FIRST or y > through:
                continue
            code = fields[current]
            require(
                len(fields) == len(h) and fields[sev] in ("1", "2", "3"),
                "Unexpected STATS19 record",
            )
            if code == "-1":
                bucket = omitted[y]
            else:
                codes[y].add(code)
                bucket = data[y, zone(code)]
            bucket["all_collisions"] += 1
            bucket["fatal"] += fields[sev] == "1"
            bucket["rural_collisions"] += fields[urban] == "2"
            bucket["fast_collisions"] += fields[speed] in ("50", "60", "70")
            bucket["motorway_collisions"] += fields[road] in ("1", "2")
    for y in range(FIRST, through + 1):
        check_parts(codes[y], y)
    return data, omitted


def dump(cols, rows):
    s = io.StringIO()
    writer = csv.writer(s, lineterminator="\n")
    writer.writerow(cols)
    writer.writerows(rows)
    return s.getvalue().encode()


def assemble(names, miles, events, missing, through):
    rows = []
    unmatched = []
    areas = sorted(names)
    years = range(FIRST, through + 1)
    expected = {(y, k) for y in years for k in areas}
    require(len(areas) == 199 and set(miles) == expected, "Incomplete traffic panel")
    require(set(events) <= expected, "Unmatched event code")
    for y, k in sorted(expected):
        t = miles[y, k]
        s = events.get((y, k), Counter())
        require(t["road_miles"] > 0 and t["tenths"] > 0, "Invalid exposure")
        country = {"E": "England", "W": "Wales", "S": "Scotland"}[k[0]]
        rows.append(
            [
                y,
                k,
                names[k],
                country,
                s["fatal"],
                s["all_collisions"],
                f"{t['tenths']//10}.{t['tenths']%10}",
                t["road_miles"],
                s["rural_collisions"],
                s["fast_collisions"],
                s["motorway_collisions"],
            ]
        )
    for y in years:
        unmatched.append([y, missing[y]["fatal"], missing[y]["all_collisions"]])
    return {
        "panel.csv": dump(COLUMNS, rows),
        "unassigned.csv": dump(["year", "fatal", "all_collisions"], unmatched),
    }


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument(
        "--cache", required=True, type=Path, help="Source directory outside this repository"
    )
    options.add_argument(
        "--download", action="store_true", help="Retrieve missing files, about 1.54 GB"
    )
    options.add_argument("--through", type=int, default=LAST)
    options.add_argument(
        "--out", type=Path, help="New output directory. Default checks the published rows."
    )
    args = options.parse_args()
    if args.cache.resolve().is_relative_to(ROOT):
        options.error("Keep raw sources outside the project")
    if not FIRST <= args.through <= LAST:
        options.error("Year outside study")
    sources = {k: source(args.cache, k, args.download) for k in SOURCES}
    names, m = traffic(sources["local_authority_traffic.csv"], args.through)
    events, missing = collisions(sources["collisions.csv"], args.through)
    outputs = assemble(names, m, events, missing, args.through)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for name, data in outputs.items():
        if args.out:
            with (args.out / name).open("xb") as f:
                f.write(data)
        else:
            expected = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
            if args.through < LAST:
                expected = (
                    b"\n".join(
                        [expected.splitlines()[0]]
                        + [r for r in expected.splitlines()[1:] if int(r[:4]) <= args.through]
                    )
                    + b"\n"
                )
            require(expected == data, f"Different content in {name}")
        print(name, len(data.splitlines()) - 1, "rows", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
