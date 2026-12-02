from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_validate

from agroguard.model_store import ModelStore


def train_yield_models(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    model_store: ModelStore | None = None,
) -> dict:
    frame = df.dropna(subset=[target]).copy()
    y = pd.to_numeric(frame[target], errors="coerce").dropna()
    frame = frame.loc[y.index].copy()
    X = frame.drop(columns=[target]).select_dtypes(include="number").copy()
    if len(frame) < 20:
        raise ValueError("Yield prediction requires at least 20 observations.")
    if X.shape[1] == 0:
        raise ValueError("Yield prediction requires at least one numeric feature.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    results = {}
    for name, estimator in models.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        mse = float(mean_squared_error(y_test, prediction))
        cv = cross_validate(
            pipeline,
            X,
            y,
            cv=KFold(n_splits=min(5, len(frame)),
                     shuffle=True,
                     random_state=42),
            scoring={
                "MAE": "neg_mean_absolute_error",
                "RMSE": "neg_root_mean_squared_error",
                "R2": "r2",
            },
        )
        results[name] = {
            "MAE": round(float(mean_absolute_error(y_test, prediction)), 6),
            "MSE": round(mse, 6),
            "RMSE": round(mse ** 0.5, 6),
            "R2": round(float(r2_score(y_test, prediction)), 6),
            "CV MAE": round(float(-cv["test_MAE"].mean()), 6),
            "CV RMSE": round(float(-cv["test_RMSE"].mean()), 6),
            "CV R2": round(float(cv["test_R2"].mean()), 6),
        }
    best_name = min(results, key=lambda name: results[name]["RMSE"])
    if model_store:
        model_store.save(
            "yield_prediction",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", models[best_name]),
            ]).fit(X, y),
            {
                "target": target,
                "features": X.columns.tolist(),
                "best_model": best_name,
                "metrics": results[best_name],
            },
        )
    return {
        "usable": True,
        "target": target,
        "features": X.columns.tolist(),
        "best_model": best_name,
        "results": results,
    }


def predict_yield(model_store: ModelStore, inputs: dict) -> dict:
    loaded = model_store.load("yield_prediction")
    if loaded is None:
        raise ValueError("No trained yield model is available. Retrain the model first.")
    estimator, metadata = loaded
    features = metadata["features"]
    missing = [feature for feature in features if feature not in inputs]
    if missing:
        raise ValueError(f"Missing yield prediction inputs: {missing}")
    frame = pd.DataFrame([{feature: inputs[feature] for feature in features}])
    prediction = estimator.predict(frame)[0]
    return {
        "prediction": float(prediction),
        "model": metadata["best_model"],
        "target": metadata["target"],
    }
