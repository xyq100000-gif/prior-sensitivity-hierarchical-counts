"""Rebuild annual Australian crash counts. Extract no individual attributes."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET
from zipfile import ZipFile

URL = "https://aueprod01ckanstg.blob.core.windows.net/public-catalogue/0faa594e-b846-45d9-9fdf-d5f1dfa27628/bitre_fatalities_sep2026.xlsx"
ARCHIVE = "https://publicdata.au/d/au-road-deaths/v/2026-10-20/source.xlsx"
STAMP = "c5bf739b3bfefae013537e134f21e4bb1e2a3e361aa61d888f2419af69bbd890"
HERE = Path(__file__).resolve().parent
YEARS = range(2004, 2026)
STATES = ("ACT", "NSW", "NT", "QLD", "SA", "TAS", "VIC", "WA")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def rows(book, idx, header, columns):
    """This fixed workbook uses inline strings and numeric cells."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with book.open(f"xl/worksheets/sheet{idx}.xml") as stream:
        for _, node in ET.iterparse(stream):
            if node.tag != ns + "row":
                continue
            pos = int(node.attrib["r"])
            if pos >= header:
                cells = list(node)[:4]
                check(
                    [c.get("r") for c in cells] == [x + str(pos) for x in "ABCD"],
                    "Unrecognised columns",
                )
                record = tuple("".join(c.itertext()).strip() for c in cells)
                if pos == header:
                    check(record == columns, "Unexpected column names")
                else:
                    yield record
            node.clear()


def extract(raw):
    check(sha256(raw).hexdigest() == STAMP, "Different workbook release")
    events = {}
    people = Counter()
    daily = Counter()
    yearly = Counter()
    with ZipFile(BytesIO(raw)) as book:
        for cid, state, m, y in rows(book, 1, 5, ("Crash ID", "State", "Month", "Year")):
            year = int(y)
            if year not in YEARS:
                continue
            check(
                cid and cid != "-9" and state in STATES and 1 <= int(m) <= 12,
                "Unconfirmed crash key",
            )
            key = state, year, int(m)
            check(
                events.setdefault(cid, key) == key,
                "A crash maps to inconsistent locations or dates",
            )
            people[year] += 1
        for _, n, k, y in rows(
            book, 2, 4, ("Date", "Number fatalities", "Number of fatal crashes", "Year")
        ):
            year = int(y)
            if year not in YEARS:
                continue
            daily[year] += int(n)
            yearly[year] += int(k)
    counts = Counter((year, state) for state, year, _ in events.values())
    check(people == daily, "Row count differs from daily fatality totals")
    check(
        Counter(year for _, year, _ in events.values()) == yearly,
        "Distinct events disagree with daily crash totals",
    )
    check(len(counts) == len(STATES) * len(YEARS), "State-year missing")
    body = ["year,state,fatal_crashes"]
    for year in YEARS:
        for state in STATES:
            body.append(f"{year},{state},{counts[year,state]}")
    return ("\n".join(body) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Use the byte-identical archived original when downloading",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.cache.resolve().is_relative_to(HERE.parent):
        parser.error("Store raw inputs outside the project")
    source = args.cache / "au-primary.xlsx"
    if args.download and not source.exists():
        args.cache.mkdir(parents=True, exist_ok=True)
        with urlopen(ARCHIVE if args.archive else URL, timeout=90) as reply:
            raw = reply.read()
        check(sha256(raw).hexdigest() == STAMP, "Check the release")
        with source.open("xb") as f:
            f.write(raw)
    result = extract(source.read_bytes())
    if args.out:
        with args.out.open("xb") as f:
            f.write(result)
    else:
        check(
            (HERE / "australia.csv").read_bytes().replace(b"\r\n", b"\n") == result,
            "Panel mismatch",
        )
    print(
        "Both annual checks agree in",
        len(YEARS),
        "years,",
        len(result.splitlines()) - 1,
        "state-years",
        sha256(result).hexdigest(),
    )


if __name__ == "__main__":
    main()
