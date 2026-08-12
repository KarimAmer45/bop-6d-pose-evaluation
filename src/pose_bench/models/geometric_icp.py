"""Open3D FPFH/RANSAC global registration followed by point-to-plane ICP."""

from __future__ import annotations

import os
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pose_bench.models.base import Detection, FloatArray, ObjectModel, PoseResult


@dataclass(frozen=True)
class GeometricICPConfig:
    voxel_size_mm: float = 5.0
    normal_radius_mm: float = 10.0
    feature_radius_mm: float = 25.0
    ransac_distance_mm: float = 7.5
    icp_distance_mm: float = 5.0
    ransac_iterations: int = 50_000
    ransac_confidence: float = 0.999
    seed: int = 0
    omp_num_threads: int = 1


def _open3d() -> Any:
    try:
        import open3d as o3d
    except ImportError as error:
        raise RuntimeError(
            "The geometric baseline requires Open3D. Install with `pip install -e '.[geometric]'`."
        ) from error
    return o3d


def _backproject(depth_mm: FloatArray, mask: NDArray[np.bool_], camera: FloatArray) -> FloatArray:
    valid = mask & np.isfinite(depth_mm) & (depth_mm > 0)
    rows, columns = np.nonzero(valid)
    if rows.size < 10:
        raise ValueError(f"At least 10 valid masked depth pixels are required; got {rows.size}")
    z = depth_mm[valid].astype(np.float64)
    fx, fy = float(camera[0, 0]), float(camera[1, 1])
    cx, cy = float(camera[0, 2]), float(camera[1, 2])
    x = (columns.astype(np.float64) - cx) * z / fx
    y = (rows.astype(np.float64) - cy) * z / fy
    return np.column_stack((x, y, z))


def _is_plausible_alignment(
    transformation: FloatArray,
    source_points: FloatArray,
    target_points: FloatArray,
    diameter_mm: float,
) -> bool:
    """Reject numerically divergent transforms without consulting ground truth."""

    transform = np.asarray(transformation, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        return False
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        return False
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4):
        return False
    transformed_source_center = source_points.mean(axis=0) @ rotation.T + transform[:3, 3]
    center_distance = np.linalg.norm(transformed_source_center - target_points.mean(axis=0))
    return bool(center_distance <= max(2.0 * diameter_mm, 200.0))


class GeometricICPEstimator:
    """Classical RGB-D baseline; no learned weights and no GT pose access."""

    def __init__(self, config: GeometricICPConfig | None = None) -> None:
        self.config = config or GeometricICPConfig()
        if self.config.voxel_size_mm <= 0:
            raise ValueError("voxel_size_mm must be positive")
        if self.config.omp_num_threads <= 0:
            raise ValueError("omp_num_threads must be positive")

    def estimate(
        self,
        rgb: NDArray[np.uint8],
        depth_mm: FloatArray,
        camera_matrix: FloatArray,
        detection: Detection,
        model: ObjectModel,
    ) -> PoseResult:
        del rgb
        # Parallel RANSAC can vary with scheduling despite a fixed Open3D seed.
        # This must be set before the deferred Open3D import.
        os.environ["OMP_NUM_THREADS"] = str(self.config.omp_num_threads)
        o3d = _open3d()
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
        o3d.utility.random.seed(self.config.seed)
        total_started = perf_counter()

        stage_started = perf_counter()
        target_points = _backproject(depth_mm, detection.mask, camera_matrix)
        source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(model.points_mm))
        target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target_points))
        source_down = source.voxel_down_sample(self.config.voxel_size_mm)
        target_down = target.voxel_down_sample(self.config.voxel_size_mm)
        if len(source_down.points) < 10 or len(target_down.points) < 10:
            raise ValueError("Voxel downsampling left fewer than 10 model or observed points")
        normal_search = o3d.geometry.KDTreeSearchParamHybrid(
            radius=self.config.normal_radius_mm, max_nn=30
        )
        source_down.estimate_normals(normal_search)
        target_down.estimate_normals(normal_search)
        target.estimate_normals(normal_search)
        feature_search = o3d.geometry.KDTreeSearchParamHybrid(
            radius=self.config.feature_radius_mm, max_nn=100
        )
        source_features = o3d.pipelines.registration.compute_fpfh_feature(
            source_down, feature_search
        )
        target_features = o3d.pipelines.registration.compute_fpfh_feature(
            target_down, feature_search
        )
        preprocess_ms = (perf_counter() - stage_started) * 1000.0

        stage_started = perf_counter()
        global_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source_down,
            target_down,
            source_features,
            target_features,
            True,
            self.config.ransac_distance_mm,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            3,
            [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                    self.config.ransac_distance_mm
                ),
            ],
            o3d.pipelines.registration.RANSACConvergenceCriteria(
                self.config.ransac_iterations, self.config.ransac_confidence
            ),
        )
        global_ms = (perf_counter() - stage_started) * 1000.0

        stage_started = perf_counter()
        refined = o3d.pipelines.registration.registration_icp(
            source,
            target,
            self.config.icp_distance_mm,
            global_result.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        )
        icp_ms = (perf_counter() - stage_started) * 1000.0
        total_ms = (perf_counter() - total_started) * 1000.0
        refined_transform = np.asarray(refined.transformation, dtype=np.float64)
        global_transform = np.asarray(global_result.transformation, dtype=np.float64)
        if _is_plausible_alignment(
            refined_transform, model.points_mm, target_points, model.diameter_mm
        ):
            transformation = refined_transform
            score = float(refined.fitness)
        elif _is_plausible_alignment(
            global_transform, model.points_mm, target_points, model.diameter_mm
        ):
            transformation = global_transform
            score = float(global_result.fitness)
        else:
            raise ValueError("Global registration and ICP both produced implausible alignments")
        return PoseResult(
            rotation=transformation[:3, :3],
            translation_mm=transformation[:3, 3],
            score=score,
            latency_ms={
                "preprocess": preprocess_ms,
                "global_registration": global_ms,
                "icp": icp_ms,
                "total": total_ms,
            },
        )
