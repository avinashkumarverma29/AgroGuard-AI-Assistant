import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


class AgroDatabase:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS uploads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    rows INTEGER NOT NULL,
                    columns INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS uploaded_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    upload_id INTEGER NOT NULL,
                    record_json TEXT NOT NULL,
                    FOREIGN KEY (upload_id) REFERENCES uploads(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS analysis_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_type TEXT NOT NULL,
                    target_column TEXT,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS farms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    external_id TEXT,
                    name TEXT,
                    state TEXT,
                    district TEXT,
                    block TEXT,
                    village TEXT,
                    latitude REAL,
                    longitude REAL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS ponds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    external_id TEXT,
                    name TEXT,
                    state TEXT,
                    district TEXT,
                    village TEXT,
                    latitude REAL,
                    longitude REAL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS soil_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    farm_id INTEGER,
                    recorded_at TEXT,
                    ph REAL,
                    ec REAL,
                    nitrogen REAL,
                    phosphorus REAL,
                    potassium REAL,
                    organic_carbon REAL,
                    source TEXT,
                    raw_json TEXT,
                    FOREIGN KEY (farm_id) REFERENCES farms(id)
                );
                CREATE TABLE IF NOT EXISTS water_quality_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pond_id INTEGER,
                    recorded_at TEXT,
                    ph REAL,
                    dissolved_oxygen REAL,
                    turbidity REAL,
                    nitrate REAL,
                    ammonia REAL,
                    temperature REAL,
                    source TEXT,
                    raw_json TEXT,
                    FOREIGN KEY (pond_id) REFERENCES ponds(id)
                );
                CREATE TABLE IF NOT EXISTS fertilizer_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    farm_id INTEGER,
                    applied_at TEXT,
                    fertilizer_name TEXT,
                    quantity REAL,
                    unit TEXT,
                    application_method TEXT,
                    source TEXT,
                    FOREIGN KEY (farm_id) REFERENCES farms(id)
                );
                CREATE TABLE IF NOT EXISTS fish_farming_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pond_id INTEGER,
                    record_year TEXT,
                    species TEXT,
                    area REAL,
                    area_unit TEXT,
                    production REAL,
                    production_unit TEXT,
                    source TEXT,
                    raw_json TEXT,
                    FOREIGN KEY (pond_id) REFERENCES ponds(id)
                );
                CREATE TABLE IF NOT EXISTS water_chestnut_farming_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pond_id INTEGER,
                    record_year TEXT,
                    area REAL,
                    area_unit TEXT,
                    yield REAL,
                    yield_unit TEXT,
                    source TEXT,
                    raw_json TEXT,
                    FOREIGN KEY (pond_id) REFERENCES ponds(id)
                );
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_type TEXT NOT NULL,
                    target_column TEXT,
                    input_json TEXT NOT NULL,
                    prediction_json TEXT NOT NULL,
                    metrics_json TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS app_settings (
                    setting_key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS saved_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    content_html TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Setting key must be a non-empty string.")
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE setting_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row[0])
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"Stored setting {key!r} is not valid JSON.") from exc

    def save_setting(self, key: str, value: Any) -> None:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Setting key must be a non-empty string.")
        value_json = json.dumps(value, ensure_ascii=False)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings(setting_key, value_json)
                VALUES (?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key, value_json),
            )

    def save_report(self, name: str, content_html: str) -> int:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Report name must be a non-empty string.")
        if not isinstance(content_html, str) or not content_html.strip():
            raise ValueError("Report content must be a non-empty HTML string.")
        with self.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO saved_reports(name, content_html) VALUES (?, ?)",
                (name.strip(), content_html),
            )
            return int(cursor.lastrowid)

    def list_saved_reports(self, limit: int = 100) -> pd.DataFrame:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Saved report limit must be a positive integer.")
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT id, name, created_at FROM saved_reports "
                "ORDER BY created_at DESC, id DESC LIMIT ?",
                conn,
                params=(limit,),
            )

    def load_saved_report(self, report_id: int) -> str | None:
        if not isinstance(report_id, int) or isinstance(report_id, bool) or report_id < 1:
            raise ValueError("Report ID must be a positive integer.")
        with self.connect() as conn:
            row = conn.execute(
                "SELECT content_html FROM saved_reports WHERE id = ?",
                (report_id,),
            ).fetchone()
        return None if row is None else str(row[0])

    def save_upload(
        self,
        name: str,
        domain: str,
        source_type: str,
        df: pd.DataFrame,
    ) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO uploads(name, domain, source_type, rows, columns) "
                "VALUES (?, ?, ?, ?, ?)",
                (name, domain, source_type, len(df), len(df.columns)),
            )
            upload_id = int(cursor.lastrowid)
            records = (
                json.dumps(record, ensure_ascii=False, default=str)
                for record in df.to_dict(orient="records")
            )
            conn.executemany(
                "INSERT INTO uploaded_records(upload_id, record_json) VALUES (?, ?)",
                ((upload_id, record) for record in records),
            )
        return upload_id

    def list_uploads(self) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT id, name, domain, source_type, rows, columns, created_at "
                "FROM uploads ORDER BY created_at DESC",
                conn,
            )

    def load_upload(self, upload_id: int) -> pd.DataFrame:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT record_json FROM uploaded_records WHERE upload_id = ?",
                (upload_id,),
            ).fetchall()
        return pd.DataFrame([json.loads(row[0]) for row in rows])

    def load_upload_preview(self, upload_id: int, limit: int = 5000) -> pd.DataFrame:
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 5000:
            raise ValueError("Upload preview limit must be between 1 and 5,000 rows.")
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT record_json FROM uploaded_records "
                "WHERE upload_id = ? ORDER BY id LIMIT ?",
                (upload_id, limit),
            ).fetchall()
        return pd.DataFrame([json.loads(row[0]) for row in rows])

    def save_analysis(self, run_type: str, target: str | None, metrics: dict[str, Any]) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO analysis_runs(run_type, target_column, metrics_json) "
                "VALUES (?, ?, ?)",
                (run_type, target, json.dumps(metrics, ensure_ascii=False, default=str)),
            )
            return int(cursor.lastrowid)

    def list_recent_results(self, limit: int = 10) -> pd.DataFrame:
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("Result limit must be a positive integer.")
        with self.connect() as conn:
            return pd.read_sql_query(
                """
                SELECT result_type, result_key, title, target_column,
                       result_json, input_json, created_at
                FROM (
                    SELECT
                        'Model analysis' AS result_type,
                        'analysis:' || id AS result_key,
                        run_type AS title,
                        target_column,
                        metrics_json AS result_json,
                        NULL AS input_json,
                        created_at
                    FROM analysis_runs
                    UNION ALL
                    SELECT
                        'Prediction' AS result_type,
                        'prediction:' || id AS result_key,
                        model_type AS title,
                        target_column,
                        prediction_json AS result_json,
                        input_json,
                        created_at
                    FROM prediction_history
                    UNION ALL
                    SELECT
                        'Recommendation' AS result_type,
                        'recommendation:' || id AS result_key,
                        domain AS title,
                        NULL AS target_column,
                        recommendation AS result_json,
                        input_json,
                        created_at
                    FROM recommendations
                )
                ORDER BY created_at DESC, result_key DESC
                LIMIT ?
                """,
                conn,
                params=(limit,),
            )

    def save_recommendation(self, domain: str, inputs: dict[str, Any], text: str) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO recommendations(domain, input_json, recommendation) "
                "VALUES (?, ?, ?)",
                (domain, json.dumps(inputs, ensure_ascii=False, default=str), text),
            )
            return int(cursor.lastrowid)

    def list_recommendations(self) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT id, domain, input_json, recommendation, created_at "
                "FROM recommendations ORDER BY created_at DESC",
                conn,
            )

    def save_prediction(
        self,
        model_type: str,
        target_column: str | None,
        inputs: dict[str, Any],
        prediction: dict[str, Any],
        metrics: dict[str, Any] | None = None,
    ) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO prediction_history"
                "(model_type, target_column, input_json, prediction_json, metrics_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    model_type,
                    target_column,
                    json.dumps(inputs, ensure_ascii=False, default=str),
                    json.dumps(prediction, ensure_ascii=False, default=str),
                    json.dumps(metrics or {}, ensure_ascii=False, default=str),
                ),
            )
            return int(cursor.lastrowid)

    def list_predictions(self) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT id, model_type, target_column, input_json, "
                "prediction_json, metrics_json, created_at "
                "FROM prediction_history ORDER BY created_at DESC",
                conn,
            )

    def insert_farm(self, **values: Any) -> int:
        allowed = {
            "external_id", "name", "state", "district", "block",
            "village", "latitude", "longitude",
        }
        values = {key: value for key, value in values.items() if key in allowed}
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self.connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO farms ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
            return int(cursor.lastrowid)

    def insert_pond(self, **values: Any) -> int:
        allowed = {
            "external_id", "name", "state", "district",
            "village", "latitude", "longitude",
        }
        values = {key: value for key, value in values.items() if key in allowed}
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self.connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO ponds ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
            return int(cursor.lastrowid)

    def insert_soil_record(self, **values: Any) -> int:
        allowed = {
            "farm_id", "recorded_at", "ph", "ec", "nitrogen",
            "phosphorus", "potassium", "organic_carbon", "source", "raw_json",
        }
        values = {key: value for key, value in values.items() if key in allowed}
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self.connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO soil_records ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
            return int(cursor.lastrowid)

    def insert_water_record(self, **values: Any) -> int:
        allowed = {
            "pond_id", "recorded_at", "ph", "dissolved_oxygen",
            "turbidity", "nitrate", "ammonia", "temperature", "source", "raw_json",
        }
        values = {key: value for key, value in values.items() if key in allowed}
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self.connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO water_quality_records ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
            return int(cursor.lastrowid)

    def insert_fertilizer_usage(self, **values: Any) -> int:
        allowed = {
            "farm_id", "applied_at", "fertilizer_name", "quantity",
            "unit", "application_method", "source",
        }
        values = {key: value for key, value in values.items() if key in allowed}
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self.connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO fertilizer_usage ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
            return int(cursor.lastrowid)

    def insert_fish_record(self, **values: Any) -> int:
        allowed = {
            "pond_id", "record_year", "species", "area", "area_unit",
            "production", "production_unit", "source", "raw_json",
        }
        values = {key: value for key, value in values.items() if key in allowed}
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self.connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO fish_farming_records ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
            return int(cursor.lastrowid)

    def insert_water_chestnut_record(self, **values: Any) -> int:
        allowed = {
            "pond_id", "record_year", "area", "area_unit",
            "yield", "yield_unit", "source", "raw_json",
        }
        values = {key: value for key, value in values.items() if key in allowed}
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self.connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO water_chestnut_farming_records ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
            return int(cursor.lastrowid)

    def table_counts(self) -> dict[str, int]:
        tables = [
            "farms", "ponds", "soil_records", "water_quality_records",
            "fertilizer_usage", "fish_farming_records",
            "water_chestnut_farming_records", "prediction_history",
            "recommendations", "app_settings", "saved_reports",
        ]
        counts = {}
        with self.connect() as conn:
            for table in tables:
                counts[table] = int(
                    conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                )
        return counts
