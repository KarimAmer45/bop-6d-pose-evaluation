from __future__ import annotations

from pathlib import Path

import pytest

from pose_bench.datasets import BOPDataset
from pose_bench.eval import evaluate
from pose_bench.models import DepthCentroidEstimator

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "bop_tiny"


def test_fixture_runs_end_to_end() -> None:
    results = evaluate(
        BOPDataset(FIXTURE_ROOT),
        DepthCentroidEstimator(),
        estimator_name="depth_centroid_fixture",
        config={"dataset": str(FIXTURE_ROOT)},
    )
    assert len(results["samples"]) == 1
    assert results["samples"][0]["status"] == "ok"
    assert results["summary"]["overall"]["add_or_adds_recall_0.1d"] == pytest.approx(1.0)
    assert results["summary"]["overall"]["five_cm_five_deg_recall"] == pytest.approx(1.0)
