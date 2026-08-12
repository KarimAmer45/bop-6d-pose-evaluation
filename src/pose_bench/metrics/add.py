"""ADD and ADD-S surface-distance metrics."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

FloatArray = NDArray[np.floating[Any]]


def transform_points(
    points: FloatArray, rotation: FloatArray, translation: FloatArray
) -> FloatArray:
    """Apply an object-to-camera transform to row-vector model points."""

    pts = np.asarray(points, dtype=np.float64)
    rot = np.asarray(rotation, dtype=np.float64)
    trans = np.asarray(translation, dtype=np.float64).reshape(3)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if rot.shape != (3, 3):
        raise ValueError("rotation must have shape (3, 3)")
    return pts @ rot.T + trans


def add(
    points: FloatArray,
    rotation_est: FloatArray,
    translation_est: FloatArray,
    rotation_gt: FloatArray,
    translation_gt: FloatArray,
) -> float:
    """Average Distance of Model Points (ADD), in the input point unit."""

    estimated = transform_points(points, rotation_est, translation_est)
    ground_truth = transform_points(points, rotation_gt, translation_gt)
    return float(np.linalg.norm(estimated - ground_truth, axis=1).mean())


def adds(
    points: FloatArray,
    rotation_est: FloatArray,
    translation_est: FloatArray,
    rotation_gt: FloatArray,
    translation_gt: FloatArray,
) -> float:
    """Symmetry-aware ADD-S using estimated-to-GT nearest-neighbour distance."""

    estimated = transform_points(points, rotation_est, translation_est)
    ground_truth = transform_points(points, rotation_gt, translation_gt)
    distances, _ = cKDTree(ground_truth).query(estimated, k=1)
    return float(np.asarray(distances).mean())


def add_or_adds(
    points: FloatArray,
    rotation_est: FloatArray,
    translation_est: FloatArray,
    rotation_gt: FloatArray,
    translation_gt: FloatArray,
    *,
    is_symmetric: bool,
) -> float:
    """Select ADD-S for symmetric objects and ADD otherwise."""

    metric = adds if is_symmetric else add
    return metric(points, rotation_est, translation_est, rotation_gt, translation_gt)


def recall_at_diameter(errors: Iterable[float], diameter: float, fraction: float = 0.1) -> float:
    """Fraction of errors strictly below ``fraction * diameter``."""

    values = np.asarray(list(errors), dtype=np.float64)
    if values.size == 0:
        return 0.0
    if diameter <= 0 or fraction <= 0:
        raise ValueError("diameter and fraction must be positive")
    return float(np.mean(values < fraction * diameter))


def accuracy_threshold_auc(errors_mm: Iterable[float], max_threshold_mm: float = 100.0) -> float:
    """Normalized area under the accuracy/threshold curve from 0 to max threshold.

    This is equivalent to the mean clipped per-sample contribution
    ``max(0, 1 - error/max_threshold)`` and returns a value in [0, 1].
    """

    values = np.asarray(list(errors_mm), dtype=np.float64)
    if values.size == 0:
        return 0.0
    if max_threshold_mm <= 0:
        raise ValueError("max_threshold_mm must be positive")
    return float(np.mean(np.clip(1.0 - values / max_threshold_mm, 0.0, 1.0)))
