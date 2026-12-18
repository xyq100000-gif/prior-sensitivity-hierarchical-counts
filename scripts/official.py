"""Reconcile GB collision and mileage totals and optional local DfT counts.

Counts include unassigned collisions. Mileage is checked in tenths of a
million vehicle miles. The only network action is an optional download of
missing, digest-pinned public files into the chosen cache.
"""

import argparse
import csv
import sys
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1] / "data"
START = 2004
AREA_START = 2016
REGIONS = {f"E1200000{i}" for i in range(1, 10)} | {"S92000003", "W92000004"}
# The DfT workbook already uses current boundaries for all displayed years.
# The pairs below are the only composite areas in the project panel.
PAIRS = {
    "E-BASH": ("E08000038", "E08000039"),
    "E-BEDS": ("E06000055", "E06000056"),
    "E-CHES": ("E06000049", "E06000050"),
    "E-CUMB": ("E06000063", "E06000064"),
    "E-DORS": ("E06000058", "E06000059"),
    "E-NORT": ("E06000061", "E06000062"),
    "S-FPK": ("S12000047", "S12000048"),
    "S-GNLA": ("S12000049", "S12000050"),
}
# Operational check fixed on the development years. This is not a worst-case
# rounding bound. The two published geographic levels round separately.
MILEAGE_LIMIT = 20  # 2 million miles, in units of 100,000 miles
ODS = "ras0101.ods"
LOCAL = "ras0403.ods"
TRAFFIC = "region_traffic_by_vehicle_type.csv"
SOURCES = {
    ODS: (
        "https://assets.publishing.service.gov.uk/media/6a6398df9a419980593b2bdf/ras0101.ods",
        "42bd995c22367a9ef45e4679d85f6dcd4bf91330e9498ed336cade69e4085f2a",
    ),
    LOCAL: (
        "https://assets.publishing.service.gov.uk/media/6b00343af31a4724a4765701/ras0403.ods",
        "17e2f812b29c26cd266eda4b561819e76d1317e058d04e5a617c3c02a11c65f3",
    ),
    TRAFFIC: (
        "https://storage.googleapis.com/dft-statistics/road-traffic/downloads/"
        "data-gov-uk/region_traffic_by_vehicle_type.csv",
        "2db1cc2ac20f6a0cce917207b9f8c8d310119393b67e7bdc94dcb1adfa19d480",
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source(cache, filename, download):
    path = cache / filename
    url, expected = SOURCES[filename]
    if path.exists():
        raw = path.read_bytes()
    else:
        if not download:
            raise FileNotFoundError(
                f"Missing {filename}. Supply the snapshot or use --download."
            )
        with urlopen(url, timeout=90) as response:
            raw = response.read()
    require(sha256(raw).hexdigest() == expected, f"Snapshot digest mismatch for {filename}")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    return raw


def integral(value):
    n = Decimal(value)
    require(n.is_finite() and n == n.to_integral_value(), "Expected an integer")
    return int(n)


def collision_rows(raw, width):
    """Read a left-hand prefix of each row on the Collisions sheet."""
    table = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
    office = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
    active = False
    with ZipFile(BytesIO(raw)) as archive, archive.open("content.xml") as xml:
        for event, node in ET.iterparse(xml, events=("start", "end")):
            if node.tag == table + "table":
                if event == "start":
                    active = node.get(table + "name") == "Collisions"
                elif active:
                    break
            if event != "end" or node.tag != table + "table-row":
                continue
            if active:
                cells = []
                for cell in node:
                    if cell.tag not in (table + "table-cell", table + "covered-table-cell"):
                        continue
                    repeat = int(cell.get(table + "number-columns-repeated", "1"))
                    value = cell.get(office + "value") or "".join(cell.itertext()).strip()
                    cells.extend([value] * min(repeat, width - len(cells)))
                    if len(cells) == width:
                        break
                yield cells
            node.clear()


def gb_collisions(raw, through):
    """Read the Year, Fatal and All collisions columns in the Collisions sheet."""
    result = {}
    header = False
    for cells in collision_rows(raw, 5):
        if not header:
            header = (
                len(cells) == 5
                and cells[:2] == ["Year", "Fatal"]
                and cells[4] == "All collisions"
            )
        elif cells and cells[0].isdigit():
            year = int(cells[0])
            if START <= year <= through:
                require(year not in result, f"Duplicate RAS0101 year {year}")
                result[year] = integral(cells[1]), integral(cells[4])
            if year >= through:
                break
    require(set(result) == set(range(START, through + 1)), "Missing RAS0101 collision rows")
    return result


def rows(stream, through):
    """All three CSVs have year first. Filter that field before parsing metrics."""
    header = next(stream)
    require(header.partition(",")[0].strip('"') == "year", "Expected year in the first column")

    def selected():
        yield header
        for line in stream:
            year = int(line.partition(",")[0].strip('"'))
            if year >= START and (through is None or year <= through):
                yield line

    return csv.DictReader(selected())


def gb_traffic(raw, through):
    by_year = {year: {} for year in range(START, through + 1)}
    for row in rows(StringIO(raw.decode("utf-8-sig")), through):
        year, code = int(row["year"]), row["region_ons_code"]
        require(code in REGIONS and code not in by_year[year], f"Bad regional key for {year}")
        value = integral(Decimal(row["all_motor_vehicles"]) / 100_000)
        require(value > 0, f"Non-positive regional mileage in {year}")
        by_year[year][code] = value
    for year, regions in by_year.items():
        require(set(regions) == REGIONS, f"Missing traffic region in {year}")
    return {year: sum(values.values()) for year, values in by_year.items()}


def counts(row):
    fatal, total = int(row["fatal"]), int(row["all_collisions"])
    require(0 <= fatal <= total, "Invalid collision counts")
    return fatal, total


def assigned_rows(data, through):
    assigned = {}
    with (data / "panel.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in rows(stream, through):
            year, area = int(row["year"]), row["area"]
            group = assigned.setdefault(year, {})
            require(area and area not in group, f"Invalid or duplicate area in {year}")
            tenths = integral(Decimal(row["million_miles"]) * 10)
            require(tenths > 0, f"Non-positive mileage in {year}")
            group[area] = (*counts(row), tenths)
    require(assigned, "No panel rows")
    end = max(assigned) if through is None else through
    years = set(range(START, end + 1))
    require(set(assigned) == years, "Incomplete panel years")
    for year in years:
        require(assigned[year].keys() == assigned[START].keys(), f"Area set changed in {year}")
    return assigned


def panel_totals(data, through):
    assigned = assigned_rows(data, through)
    end = max(assigned)
    years = set(assigned)
    extra = {}
    with (data / "unassigned.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in rows(stream, end):
            year = int(row["year"])
            require(year not in extra, f"Duplicate unassigned row for {year}")
            extra[year] = counts(row)
    require(set(extra) == years, "Incomplete unassigned series")
    out = {}
    for year in sorted(years):
        area = assigned[year]
        fatal, total, miles = map(sum, zip(*area.values()))
        out[year] = fatal + extra[year][0], total + extra[year][1], miles
    return out


def local_counts(raw, through):
    """Read only the left-hand count table in RAS0403, excluding its rate table."""
    require(through >= AREA_START, "RAS0403 starts in 2016")
    years = list(range(AREA_START, through + 1))
    counts_by_type = {"Fatal": {}, "All collisions": {}}
    ready = False
    for cells in collision_rows(raw, 5 + len(years)):
        if not ready:
            if cells and cells[0] == "ONS code Region":
                require(cells[2] == "ONS code Local authority", "Missing ONS code column")
                require(cells[4].startswith("Severity"), "Missing severity column")
                require(
                    [c.split()[0] for c in cells[5:]] == list(map(str, years)),
                    "Unexpected RAS0403 years",
                )
                ready = True
            continue
        if len(cells) < 5 or cells[4] not in counts_by_type:
            continue
        group, code = counts_by_type[cells[4]], cells[2]
        require(cells[0] in REGIONS and code and code not in group, f"Bad RAS0403 key {code}")
        require(len(cells) == 5 + len(years), f"Missing RAS0403 counts for {code}")
        group[code] = dict(zip(years, map(integral, cells[5:])))
    require(ready, "Missing RAS0403 count table")
    return counts_by_type


def check_areas(data, cache, through, download=False):
    """Require exact agreement for all assigned area-years and both count types."""
    panel = assigned_rows(data, through)
    official = local_counts(source(cache, LOCAL, download), through)
    members = {a: PAIRS.get(a, (a,)) for a in panel[through]}
    codes = [c for pair in members.values() for c in pair]
    require(len(codes) == len(set(codes)), "Overlapping area definitions")
    require(set(PAIRS) <= set(members), "Missing grouped areas")
    errors = []
    for i, label in enumerate(("Fatal", "All collisions")):
        reference = official[label]
        require(set(reference) == set(codes), f"RAS0403 geography mismatch for {label}")
        for year in range(AREA_START, through + 1):
            for area, parts in sorted(members.items()):
                observed = panel[year][area][i]
                published = sum(reference[c][year] for c in parts)
                if observed != published:
                    errors.append(f"{year},{area},{label},{observed},{published}")
    if errors:
        raise ValueError(
            "RAS0403 discrepancies (year,area,series,panel,reference)\n" + "\n".join(errors)
        )
    return len(members) * (through - AREA_START + 1)


def verify(data, cache, through=None, download=False):
    panel = panel_totals(data, through)
    end = max(panel)
    official = gb_collisions(source(cache, ODS, download), end)
    traffic = gb_traffic(source(cache, TRAFFIC, download), end)
    result = []
    for year, (fatal, total, miles) in panel.items():
        require((fatal, total) == official[year], f"GB collision discrepancy in {year}")
        gap = miles - traffic[year]
        require(abs(gap) <= MILEAGE_LIMIT, f"GB motor-traffic discrepancy in {year}")
        result.append((year, fatal, total, miles, traffic[year], gap))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing snapshots")
    parser.add_argument(
        "--area-check", action="store_true", help="Also check RAS0403 from 2016"
    )
    parser.add_argument(
        "--through", type=int, help="Last included year, defaults to end of panel"
    )
    parser.add_argument(
        "--data", default=DATA, type=Path, help="Directory containing the two panel CSVs"
    )
    args = parser.parse_args()
    results = verify(args.data, args.cache, args.through, args.download)
    if args.area_check:
        n = check_areas(args.data, args.cache, results[-1][0], args.download)
        print(f"RAS0403 matched both counts in {n} area-years.", file=sys.stderr)
    print(
        "year,fatal,all_collisions,panel_million_miles,region_million_miles,gap_million_miles"
    )
    for year, fatal, total, miles, region, gap in results:
        print(f"{year},{fatal},{total},{miles/10:.1f},{region/10:.1f},{gap/10:.1f}")


if __name__ == "__main__":
    main()
