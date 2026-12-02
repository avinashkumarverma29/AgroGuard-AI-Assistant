from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_classifier_comparison(
    df: pd.DataFrame,
    target: str,
    excluded_features: Iterable[str] = (),
) -> dict:
    frame = df.dropna(subset=[target]).copy()
    y = frame[target].astype(str)
    excluded = set(excluded_features)
    X = frame.drop(columns=[target], errors="ignore").select_dtypes(include="number")
    X = X.drop(columns=[column for column in X.columns if column in excluded], errors="ignore")
    if X.shape[1] == 0:
        raise ValueError("Classification requires at least one numeric feature outside the target derivation inputs.")
    if y.nunique() < 2:
        raise ValueError("Classification requires at least two target classes.")
    counts = y.value_counts()
    if counts.min() < 2:
        raise ValueError("Each target class needs at least two observations.")
    cv_splits = min(5, int(counts.min()))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=6, min_samples_leaf=3),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }
    results = {}
    trained = {}
    labels = sorted(y.unique())
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    for name, estimator in estimators.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        cv_result = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"],
        )
        results[name] = {
            "Accuracy": round(float(accuracy_score(y_test, prediction)), 6),
            "Precision": round(float(precision_score(y_test, prediction, average="weighted", zero_division=0)), 6),
            "Recall": round(float(recall_score(y_test, prediction, average="weighted", zero_division=0)), 6),
            "F1": round(float(f1_score(y_test, prediction, average="weighted", zero_division=0)), 6),
            "CV Accuracy": round(float(cv_result["test_accuracy"].mean()), 6),
            "CV Precision": round(float(cv_result["test_precision_weighted"].mean()), 6),
            "CV Recall": round(float(cv_result["test_recall_weighted"].mean()), 6),
            "CV F1": round(float(cv_result["test_f1_weighted"].mean()), 6),
            "Confusion Matrix": confusion_matrix(y_test, prediction, labels=labels).tolist(),
            "Labels": labels,
        }
        trained[name] = pipeline
    best_name = max(results, key=lambda name: results[name]["CV F1"])
    return {
        "usable": True,
        "features": X.columns.tolist(),
        "labels": labels,
        "best_model": best_name,
        "results": results,
        "trained": trained,
    }
