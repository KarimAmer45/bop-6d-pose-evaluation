"""Typed YAML configuration for reproducible benchmark runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    path: str
    split: str = "test"
    scene_ids: list[int] | None = None
    object_ids: list[int] | None = None
    max_images: int | None = None


@dataclass(frozen=True)
class BenchmarkConfig:
    dataset: DatasetConfig
    estimator: str = "geometric_icp"
    output_dir: str = "artifacts/eval"
    seed: int = 0
    geometric_icp: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> BenchmarkConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping")
    allowed = {"dataset", "estimator", "output_dir", "seed", "geometric_icp"}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
    dataset_raw = raw.get("dataset")
    if not isinstance(dataset_raw, dict) or "path" not in dataset_raw:
        raise ValueError("Configuration requires dataset.path")
    dataset_allowed = {"path", "split", "scene_ids", "object_ids", "max_images"}
    dataset_unknown = set(dataset_raw) - dataset_allowed
    if dataset_unknown:
        raise ValueError(f"Unknown dataset keys: {', '.join(sorted(dataset_unknown))}")
    return BenchmarkConfig(
        dataset=DatasetConfig(**dataset_raw),
        estimator=str(raw.get("estimator", "geometric_icp")),
        output_dir=str(raw.get("output_dir", "artifacts/eval")),
        seed=int(raw.get("seed", 0)),
        geometric_icp=dict(raw.get("geometric_icp", {})),
    )
