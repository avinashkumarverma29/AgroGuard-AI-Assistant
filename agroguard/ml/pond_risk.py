import pandas as pd
from agroguard.model_store import ModelStore
from agroguard.ml.classifiers import build_classifier_comparison


def derive_pond_risk_label(
    df: pd.DataFrame,
    ph_column: str = "Potential of Hydrogen (pH)",
    oxygen_column: str = "Dissolved oxygen (mg/L)",
    ph_bounds: tuple[float, float] = (6.5, 8.5),
    oxygen_minimum: float = 5.0,
) -> pd.Series:
    ph = pd.to_numeric(df[ph_column], errors="coerce") if ph_column in df.columns else pd.Series(float("nan"), index=df.index)
    oxygen = pd.to_numeric(df[oxygen_column], errors="coerce") if oxygen_column in df.columns else pd.Series(float("nan"), index=df.index)
    return pd.Series(
        [
            "high"
            if pd.isna(value_ph) or pd.isna(value_oxygen)
            or value_ph < ph_bounds[0] or value_ph > ph_bounds[1]
            or value_oxygen < oxygen_minimum
            else "low"
            for value_ph, value_oxygen in zip(ph, oxygen)
        ],
        index=df.index,
        name="pond_risk",
    )


def train_pond_risk_model(
    df: pd.DataFrame,
    model_store: ModelStore | None = None,
    ph_bounds: tuple[float, float] = (6.5, 8.5),
    oxygen_minimum: float = 5.0,
) -> dict:
    y = derive_pond_risk_label(
        df,
        ph_bounds=ph_bounds,
        oxygen_minimum=oxygen_minimum,
    )
    frame = df.copy()
    frame["pond_risk"] = y
    excluded = [
        ph_column
        for ph_column in (
            "Potential of Hydrogen (pH)",
            "Dissolved oxygen (mg/L)",
        )
        if ph_column in frame.columns
    ]
    comparison = build_classifier_comparison(
        frame,
        "pond_risk",
        excluded_features=excluded,
    )
    labels = comparison["labels"]
    if model_store:
        model_store.save(
            "pond_risk",
            comparison["trained"][comparison["best_model"]],
            {
                "features": comparison["features"],
                "labels": labels,
                "ph_bounds": ph_bounds,
                "oxygen_minimum": oxygen_minimum,
                "best_model": comparison["best_model"],
            },
        )
    return {
        "usable": True,
        "features": comparison["features"],
        "best_model": comparison["best_model"],
        "results": comparison["results"],
        "metrics": comparison["results"],
    }
