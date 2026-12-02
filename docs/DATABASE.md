# Database Documentation

AGROGUARD AI uses SQLite at `data/agroguard.db`.

## Tables

| Table | Purpose |
|---|---|
| `uploads` | Upload name, domain, source classification, row/column counts and time |
| `uploaded_records` | JSON representation of cleaned uploaded rows |
| `farms` | Farm identifiers and location metadata |
| `ponds` | Pond identifiers and location metadata |
| `soil_records` | Soil pH, EC, NPK, organic carbon and source |
| `water_quality_records` | Pond pH, oxygen, turbidity, nitrate, ammonia, temperature and source |
| `fertilizer_usage` | Fertilizer application quantities and units |
| `fish_farming_records` | Species, area and production records |
| `water_chestnut_farming_records` | Area and yield records |
| `analysis_runs` | Stored model metrics and target metadata |
| `prediction_history` | Model input, prediction and metrics history |
| `recommendations` | Generated recommendation text and source inputs |

## Safety and integrity

- Inserts use SQLite placeholders and never concatenate user values.
- Foreign keys are enabled.
- Upload content is stored as JSON rather than interpreted or executed.
- SQLite is appropriate for local/prototype use. A multi-user deployment should
  use a server database, authentication and database-level access controls.

## Backup

Stop the application before copying `data/agroguard.db`. Restore it by replacing
the database file only when it is not in use.
