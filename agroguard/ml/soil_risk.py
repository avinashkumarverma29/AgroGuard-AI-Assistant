import pandas as pd
from agroguard.model_store import ModelStore
from agroguard.ml.classifiers import build_classifier_comparison


def derive_soil_risk_label(df: pd.DataFrame, ph_column: str | None = None) -> pd.Series:
    candidates = [column for column in df.columns if "ph" in column.lower()]
    ph_column = ph_column or (candidates[0] if candidates else None)
    if ph_column is None:
        raise ValueError("No pH column is available to derive a soil-risk class.")
    ph = pd.to_numeric(df[ph_column], errors="coerce")
    return pd.Series(
        ph.apply(
            lambda value: "high"
            if pd.isna(value) or value < 6 or value > 8.5
            else "low"
        ),
        index=df.index,
        name="soil_risk",
    )


def train_soil_risk_model(
    df: pd.DataFrame,
    model_store: ModelStore | None = None,
) -> dict:
    frame = df.copy()
    y = derive_soil_risk_label(frame)
    frame["soil_risk"] = y
    ph_columns = [column for column in frame.columns if "ph" in column.lower()]
    comparison = build_classifier_comparison(
        frame,
        "soil_risk",
        excluded_features=ph_columns,
    )
    metrics = comparison["results"]
    labels = comparison["labels"]
    if model_store:
        model_store.save(
            "soil_risk",
            comparison["trained"][comparison["best_model"]],
            {
                "features": comparison["features"],
                "labels": labels,
                "target_derivation": "broad pH 6.0–8.5; configurable",
                "best_model": comparison["best_model"],
            },
        )
    return {
        "usable": True,
        "features": comparison["features"],
        "best_model": comparison["best_model"],
        "results": metrics,
        "metrics": metrics,
    }
