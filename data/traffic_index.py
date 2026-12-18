"""Extract one DfT national index from the dated release, using no collision records."""

from argparse import ArgumentParser
from csv import DictReader
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

URL = "https://assets.publishing.service.gov.uk/media/6b18185d2272dd0224bc7f4f/domestic-transport-use-by-mode-statistics.csv"
SHA = "f9fc17bff9d9df0c36274f8cbd8d2a4f0800e0f733d2f7d991b8f58e0bf2da46"
HERE = Path(__file__).resolve().parent


def extract(raw):
    if sha256(raw).hexdigest() != SHA:
        raise ValueError("Source snapshot differs. Inspect the release before rebuilding.")
    keep = {}
    start = date(2020, 3, 1)
    end = date(2026, 1, 1)
    for row in DictReader(raw.decode("utf-8-sig").splitlines()):
        if row["transport_type"] != "all_motor_vehicles":
            continue
        day = date.fromisoformat(row["date"])
        if start <= day < end:
            value = Decimal(row["value"])
            if day in keep or not 0 < value < 5:
                raise ValueError("Invalid daily value")
            keep[day] = value
    if len(keep) != (end - start).days:
        raise ValueError("Daily coverage incomplete")
    rows = ["date,index"]
    for day, x in sorted(keep.items()):
        rows.append(f"{day},{x}")
    return ("\n".join(rows) + "\n").encode()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.cache.resolve().is_relative_to(HERE.parent):
        parser.error("Store the raw snapshot outside the project")
    source = args.cache / "daily.csv"
    if args.download and not source.exists():
        args.cache.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=90) as response:
            raw = response.read()
        extract(raw)
        with source.open("xb") as f:
            f.write(raw)
    result = extract(source.read_bytes())
    if args.out:
        with args.out.open("xb") as f:
            f.write(result)
    elif result != (HERE / "traffic_index.csv").read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("Index differs from bundled data")
    print(len(result.splitlines()) - 1, "days", sha256(result).hexdigest())


if __name__ == "__main__":
    main()
