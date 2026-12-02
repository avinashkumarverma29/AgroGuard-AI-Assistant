from io import BytesIO
from pathlib import Path
import re

import pandas as pd
from pandas.api.types import is_numeric_dtype, is_datetime64_any_dtype


MAX_UPLOAD_ROWS = 250_000
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def read_upload(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    suffix = Path(file_name).suffix.lower()
    safe_name = Path(file_name).name
    if safe_name != file_name or "\x00" in file_name:
        raise ValueError("Invalid upload filename.")
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file format. Upload only CSV, XLSX or XLS.")
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"The uploaded file exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
        )
    if suffix == ".csv":
        return pd.read_csv(BytesIO(file_bytes))
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(BytesIO(file_bytes), sheet_name=0)
    raise ValueError("Only CSV, XLSX and XLS files are supported.")


def read_multiple_uploads(files) -> list[dict]:
    loaded = []
    for uploaded in files:
        try:
            df = read_upload(uploaded.name, uploaded.getvalue())
            loaded.append({
                "name": uploaded.name,
                "data": df,
                "error": None,
            })
        except Exception as exc:
            loaded.append({
                "name": uploaded.name,
                "data": pd.DataFrame(),
                "error": str(exc),
            })
    return loaded


def normalize_column_name(column: object) -> str:
    return (
        re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower())
        .strip("_")
    )


def identify_available_fields(df: pd.DataFrame) -> dict:
    normalized = {normalize_column_name(column): column for column in df.columns}
    aliases = {
        "farm_id": ("farm_id", "farm", "farm code"),
        "pond_id": ("pond_id", "station", "station id"),
        "date": ("date", "recorded_at", "data acquisition time", "year"),
        "season": ("season", "cycle"),
        "nitrogen": ("nitrogen", "n"),
        "phosphorus": ("phosphorus", "phosphate", "p"),
        "potassium": ("potassium", "k"),
        "soil_ph": ("soil_ph", "p_h", "potential of hydrogen"),
        "soil_ec": ("soil_ec", "ec", "electrical conductivity"),
        "organic_carbon": ("organic_carbon", "oc"),
        "water_ph": ("water_ph", "potential_of_hydrogen"),
        "dissolved_oxygen": ("dissolved_oxygen",),
        "temperature": ("temperature", "water_temperature"),
        "turbidity": ("turbidity",),
        "nitrate": ("nitrate",),
        "phosphate": ("phosphate", "total phosphorus"),
        "ammonia": ("ammonia",),
        "fertilizer_type": ("fertilizer_type",),
        "fertilizer_quantity": ("fertilizer_quantity", "fertilizer"),
        "chemical_usage": ("chemical_usage", "pesticide"),
        "rainfall": ("rainfall", "precipitation"),
        "fish_density": ("fish_density",),
        "water_chestnut_coverage": ("water_chestnut_coverage",),
        "pond_depth": ("pond_depth",),
        "fish_yield": ("fish_yield", "yield"),
        "chestnut_yield": ("chestnut_yield", "water_chestnut_yield"),
    }
    matched = {}
    for field, possible_names in aliases.items():
        found = None
        for possible in possible_names:
            normalized_possible = normalize_column_name(possible)
            if normalized_possible in normalized:
                found = normalized[normalized_possible]
                break
            for normalized_column, original in normalized.items():
                if normalized_possible in normalized_column:
                    found = original
                    break
            if found:
                break
        matched[field] = found
    return matched


def describe_columns(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in df.columns:
        series = df[column]
        if is_numeric_dtype(series):
            detected = "Numeric"
        elif is_datetime64_any_dtype(series):
            detected = "Date"
        else:
            detected = "Categorical/Text"
        rows.append({
            "Column": str(column),
            "Detected Type": detected,
            "Pandas Type": str(series.dtype),
            "Non-null": int(series.notna().sum()),
            "Missing": int(series.isna().sum()),
            "Unique": int(series.nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def validate_dataframe(df: pd.DataFrame) -> dict:
    issues = []
    if df.empty:
        issues.append("The uploaded dataset has no rows.")
    if len(df.columns) == 0:
        issues.append("The uploaded dataset has no columns.")
    if len(df) > MAX_UPLOAD_ROWS:
        issues.append(f"Dataset exceeds the {MAX_UPLOAD_ROWS:,}-row upload limit.")
    duplicate_count = int(df.duplicated().sum())
    missing_count = int(df.isna().sum().sum())
    unnamed = [column for column in df.columns if str(column).startswith("Unnamed:")]
    if unnamed:
        issues.append("The file contains unnamed columns; add descriptive headers.")
    return {
        "valid": not issues,
        "issues": issues,
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": duplicate_count,
        "missing_cells": missing_count,
        "numeric_columns": len(df.select_dtypes(include="number").columns),
    }


UNIT_HINTS = {
    "ph": {"allowed": {"ph", "p h", "potential of hydrogen"}},
    "dissolved_oxygen": {"allowed": {"mg/l", "mg l", "mg/l dissolved oxygen"}},
    "turbidity": {"allowed": {"ntu", "fnu"}},
    "nitrate": {"allowed": {"mg/l", "mg/l nitrate", "ppm"}},
    "ammonia": {"allowed": {"mg/l", "mg/l ammonia", "ppm"}},
    "ec": {"allowed": {"ds/m", "ms/cm", "µs/cm"}},
    "nitrogen": {"allowed": {"kg/ha", "mg/kg", "ppm", "%"}},
    "phosphorus": {"allowed": {"kg/ha", "mg/kg", "ppm", "%"}},
    "potassium": {"allowed": {"kg/ha", "mg/kg", "ppm", "%"}},
}


def validate_expected_units(df: pd.DataFrame, unit_map: dict[str, str]) -> dict:
    issues = []
    checks = {}
    for column, unit in unit_map.items():
        normalized_unit = re.sub(r"\s+", " ", str(unit).strip().lower())
        if column not in df.columns:
            issues.append(f"Required column '{column}' is missing.")
            checks[column] = "missing column"
            continue
        if not is_numeric_dtype(df[column]):
            numeric = pd.to_numeric(df[column], errors="coerce")
            if numeric.isna().sum() == len(df):
                issues.append(f"Column '{column}' does not contain numeric values.")
        hint = UNIT_HINTS.get(column.lower())
        if hint and normalized_unit not in hint["allowed"]:
            issues.append(
                f"Unit '{unit}' is not configured for '{column}'. "
                f"Allowed units: {sorted(hint['allowed'])}"
            )
        checks[column] = unit
    return {"valid": not issues, "issues": issues, "checks": checks}


def validate_column_types(
    df: pd.DataFrame,
    numeric_columns: list[str] | None = None,
    date_columns: list[str] | None = None,
) -> dict:
    issues = []
    for column in numeric_columns or []:
        if column not in df.columns:
            issues.append(f"Numeric column '{column}' is missing.")
        elif not is_numeric_dtype(df[column]):
            converted = pd.to_numeric(df[column], errors="coerce")
            if converted.isna().any():
                issues.append(
                    f"Numeric column '{column}' contains values that cannot be converted."
                )
    for column in date_columns or []:
        if column not in df.columns:
            issues.append(f"Date column '{column}' is missing.")
        else:
            parsed = pd.to_datetime(df[column], errors="coerce")
            if parsed.isna().any():
                issues.append(
                    f"Date column '{column}' contains unrecognized date values."
                )
    return {"valid": not issues, "issues": issues}
