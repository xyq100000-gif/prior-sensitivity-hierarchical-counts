# Sources and construction

All underlying series are public. Source files were accessed on **18 December 2026**. Changes here include aggregation, recoding of areas, filtering of dates and construction of model inputs. The analysis is independent of the data providers. Raw source files stay outside the repository. [Checksums](checksums.json) identify the six derived CSVs after conversion to LF. The extraction scripts also require the original file hashes. The analysis can run fully offline on the derived data.

## Great Britain

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Sources are the UK Department for Transport (DfT), [road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data), [published tables](https://www.gov.uk/government/statistical-data-sets/road-safety-statistics-data-tables) and [road traffic estimates](https://roadtraffic.dft.gov.uk/downloads).

### Assigned areas

[build.py](build.py) combines the 1979 to latest-published-year STATS19 collision extract with local authority motor traffic. Keep 2004–25. The outcome is a police-reported injury collision classified as fatal. A multiple-fatality crash counts once. The analysis excludes Northern Ireland. It contains no road user, vehicle, casualty or location-level microdata.

| Field in [panel.csv](panel.csv) | Construction |
|---|---|
| `year`, `area`, `name`, `country` | One row per calendar year and harmonised area. `local_authority_highway_current` is the collision key. Traffic joins on `local_authority_code` after grouping. |
| `fatal` | Count records where `collision_severity` is 1. |
| `all_collisions` | All three recorded injury-severity groups combined. |
| `million_miles` | Motor vehicle miles summed before conversion, in millions. Use billions for rate calculations. |
| `road_miles` | Sum of `link_length_miles` in the annual road inventory. |
| `rural_collisions` | All injury records coded rural, field `urban_or_rural_area` equal to 2. |
| `fast_collisions` | Records whose posted limit is 50, 60 or 70 mph. This is a speed-limit proxy. |
| `motorway_collisions` | First road class coded 1 or 2, including A(M). |

Composition counts can overlap and are used only in the `history` alternative. Traffic is an area-level exposure proxy. The collision series includes some crashes without a motor vehicle. Fine-grained traffic is estimated and sensitive to local revisions. Follow DfT guidance on rounding displayed mileage. Machine-readable inputs retain the supplied resolution.

The [open data guide](https://assets.publishing.service.gov.uk/media/6ab2a71d997a4b2950cced58/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx) supports the current-boundary series from 2004. Eight area unions reconcile historic reorganisations or boundary changes across the two systems. See the [codes and reference checks](../docs/official.md). The code rejects duplicate traffic keys, incomplete unions, missing exposure and unexpected severity codes. The resulting **4,378** area-years contain **41,618** assigned fatal collisions.

[Unassigned records](unassigned.csv) include 447 collisions coded −1, two fatal. They enter [the national reconciliation](reconciliation.csv) exactly once and stay out of both model fitting and forecast scoring. In 2021 the model target is 1,473 and the GB reference count is 1,474. [The reference script](../scripts/official.py) matched both outcomes in 22 national years and 1,990 area-years from 2016. The greatest absolute gap in summed local versus regional mileage was 0.9 million miles. This checks the processing of related official sources, with no guarantee that police reporting was complete. See [DfT's known issues](https://www.gov.uk/government/publications/reported-road-casualty-statistics-background-quality-report/road-casualty-statistics-known-data-issues), including Staffordshire and Avon and Somerset.

### Daily index used only in the update experiment

[traffic_index.py](traffic_index.py) extracts `all_motor_vehicles` from DfT's [daily domestic transport use](https://www.gov.uk/government/statistics/daily-domestic-transport-use-by-mode) [CSV snapshot](https://assets.publishing.service.gov.uk/media/6b18185d2272dd0224bc7f4f/domestic-transport-use-by-mode-statistics.csv). [The series](traffic_index.csv) has one strictly positive value on every day from 1 March 2020 through 31 December 2025. The [definition](https://www.gov.uk/government/statistics/daily-domestic-transport-use-by-mode/covid-19-transport-data-methodology-note) compares each day with its weekday in the first week of February 2020. A value of one denotes the reference. This is an indicator of change, with no claim that it measures local traffic volumes. These are revised data. A cutoff on dates does not reconstruct originally released values.

## Australia

Bureau of Infrastructure and Transport Research Economics (BITRE), [Australian Road Deaths Database](https://catalogue.data.infrastructure.gov.au/dataset/australian-road-deaths-database), accessed 18 December 2026. The source is preliminary and subject to revision. The catalogue identifies a Creative Commons Attribution licence. The [dated archive](https://publicdata.au/d/au-road-deaths/v/2026-10-20/) maintained by National Digital at publicdata.au identifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The analysis uses the [publisher's September 2026 workbook](https://aueprod01ckanstg.blob.core.windows.net/public-catalogue/0faa594e-b846-45d9-9fdf-d5f1dfa27628/bitre_fatalities_sep2026.xlsx). The [archived original](https://publicdata.au/d/au-road-deaths/v/2026-10-20/source.xlsx) had identical bytes and is an alternative source.

[The data dictionary](https://datahub.roadsafety.gov.au/sites/default/files/documents/Australian%20Road%20Deaths%20Database%20Data%20Dictionary%20December%202025.pdf) and [BITRE's discontinuation notice](https://datahub.roadsafety.gov.au/sites/default/files/documents/Discontinued%20ARDD%20Fatal%20Crashes%20table%20Notice.pdf) explain how to recover fatal crashes from the fatalities table. [australia.py](australia.py) counts distinct crash IDs after checking agreement on state, month and year. It reconciles both the number of rows and number of distinct crashes to the daily counts sheet for each year. Across 2004–25, 28,906 fatality rows represent 26,488 crashes. [australia.csv](australia.csv) contains only year, state or territory, and aggregate crash count. Incomplete 2026 is excluded. Source definitions and reporting practices can differ between countries.

[The October 2023 release](https://data.gov.au/data/dataset/5b530fb8-526e-4fbf-b0f6-aa24e84e4277) by BITRE is licensed under [CC BY 3.0 Australia](https://creativecommons.org/licenses/by/3.0/au/). [vintage.py](vintage.py) aggregates its separate fatal crashes table, checks key uniqueness and uses complete years through 2022. [vintage.csv](vintage.csv) is for revision analysis only. Five of 152 state-year totals changed between releases. Retaining these differences makes it possible to test the direction of the paired scores on the same years.

## Rebuild and audit

Use a new directory **outside** the checkout. The following commands retrieve missing files, including a collision download of about 1.54 GB. Running without `--download` checks an existing cache. The first command also runs the ordinary offline checks.

```sh
python reproduce.py --sources ../source-cache --download
python scripts/official.py --cache ../source-cache --area-check
```

If the Australian workbook has moved, use `python data/australia.py --cache ../source-cache --download --archive`. A future DfT update may replace a release at the same URL. Never silently substitute that release for the hashed original. The bundled aggregate tables remain sufficient for the full statistical reproduction.
