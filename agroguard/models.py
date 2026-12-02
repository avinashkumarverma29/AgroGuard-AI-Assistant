from dataclasses import dataclass
from typing import Literal

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


@dataclass
class ModelResult:
    name: str
    metrics: dict
    estimator: object
    predictions: pd.Series | None = None


def suitability_check(df: pd.DataFrame, target: str, mode: Literal["regression", "classification"]) -> dict:
    if target not in df.columns:
        return {"usable": False, "reason": "The selected target column is not in the dataset."}
    if len(df) < 20:
        return {"usable": False, "reason": "At least 20 complete observations are recommended."}
    target_missing = int(df[target].isna().sum())
    usable_rows = int(df.dropna(subset=[target]).shape[0])
    if usable_rows < 20:
        return {"usable": False, "reason": "There are fewer than 20 records with a target value."}
    if mode == "classification":
        valid_counts = df[target].dropna().nunique()
        if valid_counts < 2:
            return {"usable": False, "reason": "Classification needs at least two target classes."}
        if valid_counts > usable_rows * 0.5:
            return {"usable": False, "reason": "The target appears continuous or too highly unique for reliable classification."}
    return {"usable": True, "reason": "The basic data-sufficiency checks passed.", "target_missing": target_missing}


def train_regression_models(df: pd.DataFrame, target: str, test_size: float = 0.2):
    frame = df.dropna(subset=[target]).copy()
    X = frame.drop(columns=[target])
    y = frame[target]
    X = X.select_dtypes(include=["number"]).copy()
    if X.shape[1] == 0:
        raise ValueError("At least one numeric feature is required.")
    if len(frame) < 20:
        raise ValueError("At least 20 complete observations are required.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    models = [
        ("Linear Regression", LinearRegression()),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=150, random_state=42)),
        ("Gradient Boosting Regressor", GradientBoostingRegressor(random_state=42)),
    ]
    results = []
    for name, estimator in models:
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = {
            "MAE": round(float(mean_absolute_error(y_test, predictions)), 4),
            "R2": round(float(r2_score(y_test, predictions)), 4),
        }
        results.append(ModelResult(name, metrics, pipeline, pd.Series(predictions)))
    return results, list(X.columns)


def train_classification_models(df: pd.DataFrame, target: str, test_size: float = 0.2):
    frame = df.dropna(subset=[target]).copy()
    X = frame.drop(columns=[target]).select_dtypes(include=["number"]).copy()
    y = frame[target]
    if X.shape[1] == 0:
        raise ValueError("At least one numeric feature is required.")
    if y.nunique() < 2:
        raise ValueError("The target needs at least two classes.")
    counts = y.value_counts()
    if counts.min() < 2:
        raise ValueError("Every target class needs at least two observations.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    models = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Decision Tree", DecisionTreeClassifier(random_state=42, max_depth=6)),
        ("Random Forest Classifier", RandomForestClassifier(n_estimators=150, random_state=42)),
    ]
    results = []
    for name, estimator in models:
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = {
            "Accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "Macro F1": round(float(f1_score(y_test, predictions, average="macro", zero_division=0)), 4),
        }
        results.append(ModelResult(name, metrics, pipeline))
    return results, list(X.columns)


def run_kmeans(df: pd.DataFrame, feature_columns: list[str], clusters: int = 3):
    features = df[feature_columns].select_dtypes(include=["number"]).copy()
    features = features.dropna()
    if len(features) < clusters:
        raise ValueError("Not enough complete rows for the selected number of clusters.")
    if clusters < 2 or clusters > min(10, len(features)):
        raise ValueError("Choose between 2 and 10 clusters, without exceeding row count.")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    scaled = pipeline.fit_transform(features)
    model = KMeans(n_clusters=clusters, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)
    score = silhouette_score(scaled, labels) if clusters < len(scaled) else None
    output = features.copy()
    output["cluster"] = labels
    return output, {
        "Silhouette Score": None if score is None else round(float(score), 4),
        "Inertia": round(float(model.inertia_), 4),
    }, model


def feature_importance(estimator: object, feature_names: list[str]) -> pd.DataFrame | None:
    model = estimator.named_steps.get("model")
    values = getattr(model, "feature_importances_", None)
    if values is None:
        return None
    return pd.DataFrame({
        "Feature": feature_names,
        "Importance": values,
    }).sort_values("Importance", ascending=False)
