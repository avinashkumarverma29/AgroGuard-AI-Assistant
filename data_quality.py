import pandas as pd

def analyze_dataset(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_rows = len(df)

    for column in df.columns:
        missing = int(df[column].isna().sum())
        unique = int(df[column].nunique(dropna=True))
        rows.append({
            "Column": column,
            "Data Type": str(df[column].dtype),
            "Missing Values": missing,
            "Missing Percentage": round(
                missing / total_rows * 100, 2
            ) if total_rows else 0.0,
            "Unique Values": unique,
            "Constant Column": bool(total_rows > 0 and unique <= 1),
        })

    return pd.DataFrame(rows, columns=[
        "Column", "Data Type", "Missing Values",
        "Missing Percentage", "Unique Values", "Constant Column"
    ])

def dataset_summary(df: pd.DataFrame) -> dict:
    return {
        "Total Rows": len(df),
        "Total Columns": len(df.columns),
        "Duplicate Rows": int(df.duplicated().sum()),
        "Missing Cells": int(df.isna().sum().sum()),
        "Numeric Columns": len(df.select_dtypes(include="number").columns),
    }
