"""Stable interfaces for plugging pose estimators into the benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Detection:
    """A pose-only region of interest supplied to an estimator.

    The v1 benchmark creates this from ground-truth BOP annotations.  Ground-truth
    pose is deliberately not included, so estimators cannot accidentally consume it.
    """

    object_id: int
    bbox_xywh: tuple[int, int, int, int]
    mask: BoolArray


@dataclass(frozen=True)
class ObjectModel:
    """Sampled model geometry and metadata, expressed in millimetres."""

    object_id: int
    points_mm: FloatArray
    diameter_mm: float
    is_symmetric: bool = False


@dataclass(frozen=True)
class PoseResult:
    """An object-to-camera pose and measured stage latencies."""

    rotation: FloatArray
    translation_mm: FloatArray
    score: float
    latency_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation, dtype=np.float64)
        translation = np.asarray(self.translation_mm, dtype=np.float64).reshape(3)
        if rotation.shape != (3, 3):
            raise ValueError("rotation must have shape (3, 3)")
        if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
            raise ValueError("pose values must be finite")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
            raise ValueError("rotation must be orthonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4):
            raise ValueError("rotation must have determinant +1")
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation_mm", translation)


@runtime_checkable
class PoseEstimator(Protocol):
    """Model-agnostic contract implemented by every evaluated method."""

    def estimate(
        self,
        rgb: NDArray[np.uint8],
        depth_mm: FloatArray,
        camera_matrix: FloatArray,
        detection: Detection,
        model: ObjectModel,
    ) -> PoseResult:
        """Estimate the object-to-camera transform for one detection."""
