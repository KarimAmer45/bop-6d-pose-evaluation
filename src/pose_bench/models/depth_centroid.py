"""Tiny deterministic smoke-test estimator used by the committed fixture."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from pose_bench.models.base import Detection, FloatArray, ObjectModel, PoseResult


class DepthCentroidEstimator:
    """Estimate translation from the masked depth centroid and assume identity rotation.

    This intentionally limited method exists only to exercise the complete evaluation
    stack in CI without Open3D. It is not the real-data baseline.
    """

    def estimate(
        self,
        rgb: NDArray[np.uint8],
        depth_mm: FloatArray,
        camera_matrix: FloatArray,
        detection: Detection,
        model: ObjectModel,
    ) -> PoseResult:
        del rgb, model
        started = perf_counter()
        valid = detection.mask & np.isfinite(depth_mm) & (depth_mm > 0)
        rows, columns = np.nonzero(valid)
        if rows.size == 0:
            raise ValueError("Detection has no valid masked depth pixels")
        z = float(np.median(depth_mm[valid]))
        u = float(np.mean(columns))
        v = float(np.mean(rows))
        fx, fy = float(camera_matrix[0, 0]), float(camera_matrix[1, 1])
        cx, cy = float(camera_matrix[0, 2]), float(camera_matrix[1, 2])
        translation = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])
        elapsed = (perf_counter() - started) * 1000.0
        return PoseResult(
            rotation=np.eye(3),
            translation_mm=translation,
            score=1.0,
            latency_ms={"preprocess": elapsed, "total": elapsed},
        )
