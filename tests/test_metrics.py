from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose_bench.metrics import (
    accuracy_threshold_auc,
    add,
    add_or_adds,
    adds,
    five_cm_five_deg_recall,
    recall_at_diameter,
    rotation_error_deg,
    translation_error_mm,
)
from pose_bench.models import PoseResult


def test_add_equals_translation_offset() -> None:
    points = np.array([[0.0, 0.0, 0.0], [10.0, 5.0, -2.0]])
    error = add(points, np.eye(3), np.array([3.0, 4.0, 0.0]), np.eye(3), np.zeros(3))
    assert error == pytest.approx(5.0)


def test_adds_handles_discrete_symmetry() -> None:
    points = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    half_turn = Rotation.from_euler("z", 180, degrees=True).as_matrix()
    assert add(points, half_turn, np.zeros(3), np.eye(3), np.zeros(3)) == pytest.approx(2.0)
    assert adds(points, half_turn, np.zeros(3), np.eye(3), np.zeros(3)) == pytest.approx(0.0)
    assert add_or_adds(
        points,
        half_turn,
        np.zeros(3),
        np.eye(3),
        np.zeros(3),
        is_symmetric=True,
    ) == pytest.approx(0.0)


def test_rotation_and_translation_errors() -> None:
    quarter_turn = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    assert rotation_error_deg(quarter_turn, np.eye(3)) == pytest.approx(90.0)
    assert translation_error_mm(np.array([30.0, 40.0, 0.0]), np.zeros(3)) == pytest.approx(50.0)


def test_rotation_error_clips_roundoff() -> None:
    slightly_invalid = np.eye(3) * (1.0 + 1e-12)
    assert rotation_error_deg(slightly_invalid, np.eye(3)) == pytest.approx(0.0)


def test_recalls_use_strict_thresholds() -> None:
    assert recall_at_diameter([9.0, 10.0, 11.0], diameter=100.0) == pytest.approx(1 / 3)
    assert five_cm_five_deg_recall([4.9, 5.0], [49.9, 10.0]) == pytest.approx(0.5)


def test_auc_known_answer() -> None:
    assert accuracy_threshold_auc([0.0, 50.0, 100.0, 200.0]) == pytest.approx(0.375)


def test_empty_aggregates_are_defined() -> None:
    assert recall_at_diameter([], diameter=100.0) == 0.0
    assert accuracy_threshold_auc([]) == 0.0
    assert five_cm_five_deg_recall([], []) == 0.0


def test_pose_result_rejects_non_rigid_rotation() -> None:
    with pytest.raises(ValueError, match="orthonormal"):
        PoseResult(np.eye(3) * 2.0, np.zeros(3), 1.0)
