# Checking the panel against DfT tables

The [audit script](../scripts/official.py) uses the Python standard library. From the project root, run the following command for the development years.

```sh
python scripts/official.py --cache ../source-cache --download --area-check --through 2019
```

Omit `--through 2019` to check through the last panel year. Omit `--download` to use an existing cache offline. The optional `--area-check` adds the local workbook and requires at least 2016. The script writes annual reconciliation results to standard output and the local check summary to standard error. A failed check stops the run.

The audit fetches only missing files. It checks SHA-256 digests before accepting cached or downloaded bytes. A new DfT release can replace an upstream file at the same URL. A changed digest calls for reviewing the new source or restoring the original snapshot. The date filter controls the observations included in the checks. It does not recreate a historical publication vintage.

## What the tables check

| Input | Layout and rule |
|---|---|
| [RAS0101](https://assets.publishing.service.gov.uk/media/6a6398df9a419980593b2bdf/ras0101.ods) | The `Collisions` sheet contains a row per year. Use columns A, B and E for year, fatal collisions and all reported injury collisions. Sum assigned areas and add `unassigned.csv` once. Require exact agreement in both counts each year from 2004. |
| [Regional traffic by vehicle type](https://storage.googleapis.com/dft-statistics/road-traffic/downloads/data-gov-uk/region_traffic_by_vehicle_type.csv) | Sum `all_motor_vehicles` in vehicle miles across the nine English regions, Scotland and Wales. Require one row for each region. Compare with the sum of area mileage in the panel. |
| [RAS0403](https://assets.publishing.service.gov.uk/media/6b00343af31a4724a4765701/ras0403.ods) | On `Collisions`, use the left-hand count table with headers in row 7. Column C gives the local authority code and E gives severity. Annual counts start at F in 2016. Select `Fatal` and `All collisions`. Ignore the adjacent rate table and sheets restricted to locally managed roads. Compare assigned areas only. Require exact agreement for each count in every area and year. |

The input mileage values have a resolution of 100,000 miles in these snapshots. The local and regional sums can differ at that precision. The audit retains tenths of a million for arithmetic and uses a preselected absolute discrepancy limit of two million vehicle miles per year across Great Britain. This operational tolerance is separate from the exact collision checks. It does not bound traffic estimation error. DfT [recommends rounding presented mileage](https://roadtraffic.dft.gov.uk/downloads) to the nearest million miles.

For 2004 to 2025, the annual GB counts agree exactly after adding back 447 records without an assigned area, including two fatal collisions. Annual local mileage minus published regional mileage ranges from −0.8 to +0.9 million miles. In 2016 to 2025 both local counts match in all 1,990 area-years. The DfT tables and the panel draw on the same underlying systems. Agreement checks extraction, coding and aggregation. Missing police reports can remain missing in both sources.

## Comparing areas through time

DfT's [open data guide](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data) describes `local_authority_highway_current` in the `2024_code_list` sheet. It maps recorded collision locations back to 2004 using current ONS boundaries. Note 2 in RAS0403 explains why newer authorities have counts for earlier years. The panel groups those codes where historic mileage covered larger areas or boundaries shifted. Each code pair in the table is summed before comparing the result with its panel area.

| Panel area | Current codes | Interpretation |
|---|---|---|
| E-BASH | E08000038 and E08000039 | Barnsley and Sheffield. The traffic lookup uses E08000016 and E08000019. |
| E-BEDS | E06000055 and E06000056 | Bedford and Central Bedfordshire, excluding Luton. |
| E-CHES | E06000049 and E06000050 | Cheshire East and Cheshire West and Chester, excluding Halton and Warrington. |
| E-CUMB | E06000063 and E06000064 | Cumberland and Westmorland and Furness. |
| E-DORS | E06000058 and E06000059 | Dorset and Bournemouth, Christchurch and Poole. The combined area retains Christchurch across the 2019 transfer. |
| E-NORT | E06000061 and E06000062 | North and West Northamptonshire. |
| S-FPK | S12000047 and S12000048 | Fife and Perth and Kinross. |
| S-GNLA | S12000049 and S12000050 | Glasgow City and North Lanarkshire. |

Other codes map directly. The check rejects overlapping codes, omitted authorities or extra codes in either count table. The 207 current codes form 199 study areas. Each London borough and the City of London remains distinct. This check does not rebuild historic road geometry from network links. Matching identifiers alone cannot exclude small residual boundary differences.

See the [ONS account of English reorganisation](https://www.ons.gov.uk/methodology/geography/ukgeographies/administrativegeography/ourchanginggeography/localgovernmentrestructuring), [Barnsley and Sheffield boundary order](https://www.legislation.gov.uk/uksi/2024/1328/made), [ONS code lookup](https://www.data.gov.uk/dataset/290ca0ac-dc62-4b9a-a5f3-6065e46d7138/local-authority-district-april-2025-to-lau1-to-itl3-to-itl2-to-itl1-january-2025-lookup-in-the-) and the [Scottish Government boundary history](https://www.gov.scot/publications/revising-small-area-statistics-geographies-data-zones-intermediate-zones-consultation-document/pages/4/).

## Interpretation and source credit

A fatal collision counts one event, even when it causes multiple deaths. [DfT's definitions](https://www.gov.uk/government/publications/road-accidents-and-safety-statistics-notes-and-definitions/reported-road-casualties-in-great-britain-notes-definitions-symbols-and-conventions) assign severity from the most severely injured casualty. The fatality definition covers deaths from collision injuries less than 30 days after the collision and excludes confirmed suicides.

The [STATS19 coverage rules](https://www.gov.uk/government/publications/reported-road-casualty-statistics-background-quality-report/reported-road-casualty-statistics-background-quality-report) include police-reported injury collisions on public roads, including some without any motor vehicle. Motor-vehicle mileage excludes pedal cycles. It is an area-level exposure proxy. An area rate cannot establish an individual driver's risk. DfT's [known issues](https://www.gov.uk/government/publications/reported-road-casualty-statistics-background-quality-report/road-casualty-statistics-known-data-issues) include incomplete police reporting in Staffordshire and data transfer issues in Avon and Somerset. The effect on fatal counts is uncertain. [Historic minor-road mileage revisions](https://www.gov.uk/government/statistics/road-traffic-estimates-in-great-britain-2021/minor-road-traffic-estimates-review-technical-report) also limit interpretation of the panel as information available in real time.

Sources include the Department for Transport's [road safety tables](https://www.gov.uk/government/statistical-data-sets/road-safety-statistics-data-tables), [road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data) and [road traffic downloads](https://roadtraffic.dft.gov.uk/downloads). Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The grouping choices and validation thresholds are the project's own.
