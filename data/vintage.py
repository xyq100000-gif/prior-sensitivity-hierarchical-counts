"""Older Australian release for a separate revision check. Keep only annual counts."""

import argparse
from collections import Counter
from csv import DictReader
from hashlib import sha256
from io import StringIO
from urllib.request import urlopen
from australia import HERE, STATES, check
from pathlib import Path

URL = "https://data.gov.au/data/dataset/5b530fb8-526e-4fbf-b0f6-aa24e84e4277/resource/d54f7465-74b8-4fff-8653-37e724d0ebbb/download/ardd_fatal_crashes.csv"
STAMP = "e260840f99b6d3fde27104ee34674b4453a2e1f95448baddf058c4a378713555"


def extract(raw):
    check(sha256(raw).hexdigest() == STAMP, "Different 2023 source")
    codes = set()
    counts = Counter()
    for r in DictReader(StringIO(raw.decode("cp1252"), newline="")):
        year = int(r["Year"])
        if 2004 <= year <= 2022:
            code = r["Crash ID"]
            state = r["State"].upper()
            check(code and code not in codes and state in STATES, "Unexpected 2023 crash key")
            codes.add(code)
            counts[year, state] += 1
    check(len(counts) == len(STATES) * 19, "Gap in the 2023 release")
    body = ["year,state,fatal_crashes"]
    for (year, state), n in sorted(counts.items()):
        body.append(f"{year},{state},{n}")
    return ("\n".join(body) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.cache.resolve().is_relative_to(HERE.parent):
        parser.error("Keep source outside the project")
    path = args.cache / "auold.csv"
    if args.download and not path.exists():
        args.cache.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=90) as response:
            raw = response.read()
        check(sha256(raw).hexdigest() == STAMP, "Check the 2023 release")
        with path.open("xb") as f:
            f.write(raw)
    result = extract(path.read_bytes())
    if args.out:
        with args.out.open("xb") as f:
            f.write(result)
    else:
        check(
            result == (HERE / "vintage.csv").read_bytes().replace(b"\r\n", b"\n"),
            "Older counts differ",
        )
    print("Extracted 152 cells", sha256(result).hexdigest())


if __name__ == "__main__":
    main()
