from __future__ import annotations

from pathlib import Path

import numpy as np

from pose_bench.datasets import BOPDataset
from pose_bench.datasets.bop_loader import load_ply_vertices

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "bop_tiny"


def test_loads_tiny_bop_scene() -> None:
    samples = list(BOPDataset(FIXTURE_ROOT, scene_ids=[1], object_ids=[1]))
    assert len(samples) == 1
    sample = samples[0]
    assert (sample.scene_id, sample.image_id, sample.instance_id) == (1, 0, 0)
    assert sample.rgb.shape == (4, 4, 3)
    assert sample.depth_mm.shape == (4, 4)
    assert sample.detection.mask.sum() == 4
    assert sample.detection.bbox_xywh == (1, 1, 2, 2)
    assert sample.model.points_mm.shape == (8, 3)
    assert sample.model.is_symmetric is False
    np.testing.assert_allclose(sample.ground_truth.translation_mm, [0.0, 0.0, 1000.0])


def test_max_images_caps_dataset() -> None:
    assert len(list(BOPDataset(FIXTURE_ROOT, max_images=1))) == 1


def test_loads_binary_little_endian_ply(tmp_path: Path) -> None:
    import struct

    path = tmp_path / "points.ply"
    header = (
        b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
        b"property float x\nproperty float y\nproperty float z\nend_header\n"
    )
    path.write_bytes(header + struct.pack("<6f", 1.0, 2.0, 3.0, -4.0, 5.0, 6.0))
    np.testing.assert_allclose(load_ply_vertices(path), [[1, 2, 3], [-4, 5, 6]])
