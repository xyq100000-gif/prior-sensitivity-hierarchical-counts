"""Small offline tests of the DfT workbook and reconciliation rules."""

from io import BytesIO, StringIO
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

SPEC = spec_from_file_location(
    "official", Path(__file__).resolve().parents[1] / "scripts" / "official.py"
)
audit = module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def workbook(rows):
    payload = BytesIO()
    text = [
        '<t:table xmlns:t="urn:oasis:names:tc:opendocument:xmlns:table:1.0" t:name="Collisions">'
    ]
    for row in rows:
        text.append("<t:table-row>")
        text.extend(f"<t:table-cell>{item}</t:table-cell>" for item in row)
        text.append("</t:table-row>")
    text.append("</t:table>")
    with ZipFile(payload, "w") as archive:
        archive.writestr("content.xml", "".join(text))
    return payload.getvalue()


class OfficialTests(TestCase):
    def test_unassigned_is_added_once_and_duplicate_areas_fail(self):
        panel = "year,area,fatal,all_collisions,million_miles\n2004,X,3,25,88.7\n"
        missing = "year,fatal,all_collisions\n2004,1,4\n"
        with patch.object(Path, "open", side_effect=[StringIO(panel), StringIO(missing)]):
            self.assertEqual(audit.panel_totals(Path("data"), 2004), {2004: (4, 29, 887)})
        with patch.object(Path, "open", return_value=StringIO(panel + "2004,X,3,25,88.7\n")):
            with self.assertRaisesRegex(ValueError, "duplicate area"):
                audit.panel_totals(Path("data"), 2004)

    def test_annual_sheet_stops_at_requested_year(self):
        raw = workbook(
            [
                ["Year", "Fatal", "ignored", "ignored", "All collisions"],
                [2004, 8, 20, 23, 39],
                [2005, "unavailable", "", "", "unavailable"],
            ]
        )
        self.assertEqual(audit.gb_collisions(raw, 2004), {2004: (8, 39)})

    def test_region_units_coverage_and_duplicates(self):
        body = "year,region_ons_code,all_motor_vehicles\n"
        body += "".join(f"2004,{key},1.2e+6\n" for key in sorted(audit.REGIONS))
        self.assertEqual(audit.gb_traffic(body.encode(), 2004), {2004: 132})
        with self.assertRaises(ValueError):
            audit.gb_traffic(body.split("2004,W92000004")[0].encode(), 2004)
        with self.assertRaises(ValueError):
            audit.gb_traffic((body + "2004,W92000004,1.2e+6\n").encode(), 2004)

    def test_area_sheet_uses_counts_only_and_detects_swaps(self):
        rows = [
            [
                "ONS code Region",
                "",
                "ONS code Local authority",
                "",
                "Severity [note 1]",
                "2016",
                "2017",
            ],
        ]
        for i, pair in enumerate(audit.PAIRS.values(), 1):
            for code in pair:
                for label, value in (("Fatal", i), ("All collisions", 20)):
                    rows.append(["E12000001", "region", code, "", label, value, "ignored"])
        panel = {2016: {area: (2 * i, 40, 1) for i, area in enumerate(audit.PAIRS, 1)}}
        with patch.object(audit, "source", return_value=workbook(rows)), patch.object(
            audit, "assigned_rows", return_value=panel
        ):
            self.assertEqual(audit.check_areas(None, None, 2016), len(audit.PAIRS))
            a, b = tuple(audit.PAIRS)[:2]
            panel[2016][a], panel[2016][b] = panel[2016][b], panel[2016][a]
            with self.assertRaisesRegex(ValueError, "RAS0403 discrepancies"):
                audit.check_areas(None, None, 2016)

    def test_national_mileage_limit_is_inclusive(self):
        with patch.object(
            audit, "panel_totals", return_value={2004: (10, 500, 1000)}
        ), patch.object(audit, "source", return_value=b""), patch.object(
            audit, "gb_collisions", return_value={2004: (10, 500)}
        ), patch.object(
            audit, "gb_traffic", return_value={2004: 980}
        ) as traffic:
            self.assertEqual(audit.verify(None, None)[0][-1], 20)
            traffic.return_value = {2004: 979}
            with self.assertRaisesRegex(ValueError, "traffic discrepancy"):
                audit.verify(None, None)
