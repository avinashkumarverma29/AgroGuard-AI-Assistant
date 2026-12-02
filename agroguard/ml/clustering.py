import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from agroguard.model_store import ModelStore


def cluster_records(
    df: pd.DataFrame,
    feature_columns: list[str],
    cluster_count: int = 3,
    model_store: ModelStore | None = None,
    model_type: str = "farm_pond_clusters",
) -> dict:
    if len(feature_columns) < 2:
        raise ValueError("Clustering requires at least two feature columns.")
    missing = [column for column in feature_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing clustering columns: {missing}")
    features = df[feature_columns].apply(pd.to_numeric, errors="coerce").dropna()
    if len(features) < cluster_count:
        raise ValueError("There are not enough complete rows for the requested cluster count.")
    if cluster_count < 2 or cluster_count > min(10, len(features)):
        raise ValueError("Cluster count must be between 2 and 10 and not exceed row count.")
    scaler = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    scaled = scaler.fit_transform(features)
    estimator = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    labels = estimator.fit_predict(scaled)
    score = silhouette_score(scaled, labels) if cluster_count < len(scaled) else None
    output = features.copy()
    output["cluster"] = labels
    if model_store:
        model_store.save(
            model_type,
            {"scaler": scaler, "kmeans": estimator},
            {"features": feature_columns, "cluster_count": cluster_count},
        )
    return {
        "clustered": output,
        "Silhouette Score": None if score is None else round(float(score), 6),
        "Inertia": round(float(estimator.inertia_), 6),
        "Distribution": output["cluster"].value_counts().sort_index().to_dict(),
        "Characteristics": output.groupby("cluster")[feature_columns].mean().round(6).to_dict("index"),
    }
