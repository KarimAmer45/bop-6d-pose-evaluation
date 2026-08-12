"""Rigid-pose rotation and translation errors."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]


def rotation_error_deg(rotation_est: FloatArray, rotation_gt: FloatArray) -> float:
    """Geodesic SO(3) error in degrees, with numerical clipping."""

    estimated = np.asarray(rotation_est, dtype=np.float64)
    ground_truth = np.asarray(rotation_gt, dtype=np.float64)
    if estimated.shape != (3, 3) or ground_truth.shape != (3, 3):
        raise ValueError("rotations must have shape (3, 3)")
    relative = estimated @ ground_truth.T
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def translation_error_mm(translation_est: FloatArray, translation_gt: FloatArray) -> float:
    """Euclidean translation error in millimetres."""

    estimated = np.asarray(translation_est, dtype=np.float64).reshape(3)
    ground_truth = np.asarray(translation_gt, dtype=np.float64).reshape(3)
    return float(np.linalg.norm(estimated - ground_truth))


def five_cm_five_deg_success(rotation_deg: float, translation_mm: float) -> bool:
    """Whether both strict 5 degree and 50 mm thresholds are met."""

    return rotation_deg < 5.0 and translation_mm < 50.0


def five_cm_five_deg_recall(
    rotation_errors_deg: Iterable[float], translation_errors_mm: Iterable[float]
) -> float:
    """Fraction of paired pose errors satisfying the 5 cm / 5 degree criterion."""

    rotations = np.asarray(list(rotation_errors_deg), dtype=np.float64)
    translations = np.asarray(list(translation_errors_mm), dtype=np.float64)
    if rotations.shape != translations.shape:
        raise ValueError("rotation and translation error collections must have equal length")
    if rotations.size == 0:
        return 0.0
    return float(np.mean((rotations < 5.0) & (translations < 50.0)))
