import pandas as pd


def get_feature_importance(estimator, feature_names: list[str]) -> pd.DataFrame | None:
    model = estimator.named_steps.get("model") if hasattr(estimator, "named_steps") else estimator
    values = getattr(model, "feature_importances_", None)
    if values is None:
        coefficients = getattr(model, "coef_", None)
        if coefficients is None:
            return None
        import numpy as np
        values = np.abs(coefficients).mean(axis=0) if getattr(coefficients, "ndim", 1) > 1 else np.abs(coefficients)
    return pd.DataFrame({
        "Feature": feature_names,
        "Importance": values,
    }).sort_values("Importance", ascending=False)
