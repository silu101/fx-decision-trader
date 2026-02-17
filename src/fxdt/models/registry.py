from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import joblib


@dataclass
class ModelArtifact:
    model_type: str
    feature_cols: List[str]
    metrics: Dict[str, Any]
    config: Dict[str, Any]


def save_artifact(out_dir: str, name: str, model_obj, artifact: ModelArtifact) -> str:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model_path = str(Path(out_dir) / f"{name}.joblib")
    meta_path = str(Path(out_dir) / f"{name}.json")

    joblib.dump(model_obj, model_path)

    with open(meta_path, "w") as f:
        json.dump(asdict(artifact), f, indent=2)

    return model_path

