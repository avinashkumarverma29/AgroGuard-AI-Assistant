# Dataset Documentation

## Repository data

The source registry is `datasets/dataset_manifest.csv`. It records relative
paths, domains, source type, source name and notes.

The packaged files currently include:

- Soil Health Card RKVY nutrient observations
- State/UT Soil Health Card issuance observations
- 2024-25 soil nutrient and soil-condition observations
- 2021-2025 Bihar CPCB/National Water Data Portal observations
- 2018-19 through 2022-23 inland fish-production observations

## Demonstration data

`datasets/demonstration/agroguard_demonstration_template.csv` is synthetic test
data. It is labeled in-row and must never be presented as research or observed
data.

## Available versus missing fields

Available fields depend on the selected source. Complete rainfall, fertilizer,
fish-density, water-chestnut-yield and linked farm/pond data are not guaranteed
in the packaged datasets.

Missing fields remain `Not found` or `Unavailable`; AGROGUARD does not estimate
them as real observations.

## Upload format

Supported formats:

- CSV (`.csv`)
- Excel (`.xlsx`, `.xls`)

Limits:

- 250,000 rows
- 200 MB per file

No uploaded file is executed. Data is read into Pandas and validated before
SQLite storage or model use.
