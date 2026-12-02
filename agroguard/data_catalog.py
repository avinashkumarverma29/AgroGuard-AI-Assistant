from pathlib import Path

import pandas as pd


REQUIRED_MANIFEST_COLUMNS = {
    "relative_path",
    "domain",
    "data_type",
    "source",
    "notes",
}


def load_dataset_manifest(root: Path) -> pd.DataFrame:
    manifest_path = Path(root) / "datasets" / "dataset_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    manifest = pd.read_csv(manifest_path)
    missing_columns = REQUIRED_MANIFEST_COLUMNS.difference(manifest.columns)
    if missing_columns:
        raise ValueError(
            "Dataset manifest is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if manifest["relative_path"].duplicated().any():
        raise ValueError("Dataset manifest contains duplicate relative paths.")
    return manifest


def resolve_registered_csv(root: Path, relative_path: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("Dataset path must be a non-empty relative path.")

    source_path = Path(relative_path)
    if source_path.is_absolute():
        raise ValueError("Registered dataset paths must be relative.")

    project_root = Path(root).resolve()
    processed_root = (project_root / "datasets" / "processed").resolve()
    resolved_path = (project_root / source_path).resolve()
    if not resolved_path.is_relative_to(processed_root):
        raise ValueError("Registered dataset path must stay inside datasets/processed.")
    if resolved_path.suffix.lower() != ".csv":
        raise ValueError("Only registered CSV datasets can be opened here.")
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Registered dataset not found: {relative_path}")
    return resolved_path
