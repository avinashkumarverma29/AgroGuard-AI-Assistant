import numpy as np
import pandas as pd


def clean_dataframe(
    df: pd.DataFrame,
    remove_duplicates: bool = True,
    numeric_imputation: str = "median",
    categorical_imputation: str = "mode",
) -> tuple[pd.DataFrame, dict]:
    cleaned = df.copy()
    initial_rows = len(cleaned)
    initial_duplicates = int(cleaned.duplicated().sum())
    if remove_duplicates:
        cleaned = cleaned.drop_duplicates()

    numeric = cleaned.select_dtypes(include="number").columns
    for column in numeric:
        if cleaned[column].isna().any():
            if numeric_imputation == "median":
                cleaned[column] = cleaned[column].fillna(cleaned[column].median())
            elif numeric_imputation == "mean":
                cleaned[column] = cleaned[column].fillna(cleaned[column].mean())
            else:
                cleaned[column] = cleaned[column].fillna(0)

    categorical = cleaned.select_dtypes(exclude="number").columns
    for column in categorical:
        if cleaned[column].isna().any():
            if categorical_imputation == "mode":
                mode = cleaned[column].mode(dropna=True)
                cleaned[column] = cleaned[column].fillna(
                    mode.iloc[0] if len(mode) else "Unknown"
                )
            else:
                cleaned[column] = cleaned[column].fillna("Unknown")

    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    report = {
        "initial_rows": initial_rows,
        "final_rows": len(cleaned),
        "duplicates_removed": initial_duplicates if remove_duplicates else 0,
        "missing_before": int(df.isna().sum().sum()),
        "missing_after": int(cleaned.isna().sum().sum()),
    }
    return cleaned, report


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Column": df.columns,
        "Missing": [int(df[column].isna().sum()) for column in df.columns],
        "Missing %": [
            round(df[column].isna().mean() * 100, 2) for column in df.columns
        ],
    }).sort_values("Missing", ascending=False)


def duplicate_report(df: pd.DataFrame) -> pd.DataFrame:
    duplicate_mask = df.duplicated(keep=False)
    return df.loc[duplicate_mask].copy()


def identify_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "iqr",
) -> tuple[pd.DataFrame, dict]:
    candidates = columns or df.select_dtypes(include="number").columns.tolist()
    outlier_mask = pd.Series(False, index=df.index)
    summary = {}
    for column in candidates:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce")
        if values.dropna().empty:
            summary[column] = 0
            continue
        if method == "zscore":
            mean = values.mean()
            std = values.std(ddof=0)
            mask = (values - mean).abs() > 3 * std if std and std > 0 else pd.Series(False, index=df.index)
        else:
            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1
            mask = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
        outlier_mask |= mask.fillna(False)
        summary[column] = int(mask.fillna(False).sum())
    return df.loc[outlier_mask].copy(), summary


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    engineered = df.copy()
    created = []
    lower_columns = {str(column).lower(): column for column in engineered.columns}

    def find(*names: str) -> str | None:
        for name in names:
            if name in lower_columns:
                return lower_columns[name]
        for column in engineered.columns:
            if any(name in str(column).lower() for name in names):
                return column
        return None

    ph = find("ph", "potential of hydrogen")
    oxygen = find("dissolved oxygen")
    nitrate = find("nitrate")
    ammonia = find("ammonia")
    nitrogen = find("nitrogen")
    phosphorus = find("phosphorus")
    potassium = find("potassium")

    if ph:
        engineered["ph_within_broad_monitoring_range"] = (
            pd.to_numeric(engineered[ph], errors="coerce").between(6.0, 8.5)
        ).astype("Int64")
        created.append("ph_within_broad_monitoring_range")
    if oxygen:
        engineered["low_dissolved_oxygen"] = (
            pd.to_numeric(engineered[oxygen], errors="coerce") < 5
        ).astype("Int64")
        created.append("low_dissolved_oxygen")
    nutrient_columns = [
        column for column in (nitrogen, phosphorus, potassium)
        if column is not None
    ]
    if len(nutrient_columns) >= 2:
        engineered["nutrient_measurement_count"] = engineered[nutrient_columns].apply(
            pd.to_numeric, errors="coerce"
        ).count(axis=1)
        created.append("nutrient_measurement_count")
    if nitrate:
        engineered["nitrate_above_configured_50"] = (
            pd.to_numeric(engineered[nitrate], errors="coerce") > 50
        ).astype("Int64")
        created.append("nitrate_above_configured_50")
    if ammonia:
        engineered["ammonia_above_configured_0_5"] = (
            pd.to_numeric(engineered[ammonia], errors="coerce") > 0.5
        ).astype("Int64")
        created.append("ammonia_above_configured_0_5")
    return engineered, created
