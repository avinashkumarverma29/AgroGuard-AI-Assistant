import json
import joblib
from pathlib import Path
from typing import Any


class ModelStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, model_type: str) -> Path:
        safe_name = "".join(
            character.lower() if character.isalnum() else "_"
            for character in model_type
        ).strip("_")
        return self.root / f"{safe_name}.joblib"

    def save(self, model_type: str, estimator: Any, metadata: dict | None = None) -> Path:
        model_path = self.path_for(model_type)
        joblib.dump(
            {
                "estimator": estimator,
                "metadata": metadata or {},
            },
            model_path,
        )
        return model_path

    def load(self, model_type: str) -> tuple[Any, dict] | None:
        model_path = self.path_for(model_type)
        if not model_path.exists():
            return None
        payload = joblib.load(model_path)
        return payload["estimator"], payload.get("metadata", {})

    def exists(self, model_type: str) -> bool:
        return self.path_for(model_type).exists()
