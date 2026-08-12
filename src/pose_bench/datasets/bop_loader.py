"""Small, strict reader for the BOP scene subset used by this benchmark."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from pose_bench.models.base import Detection, FloatArray, ObjectModel


@dataclass(frozen=True)
class GroundTruthPose:
    rotation: FloatArray
    translation_mm: FloatArray


@dataclass(frozen=True)
class BOPSample:
    scene_id: int
    image_id: int
    instance_id: int
    rgb: NDArray[np.uint8]
    depth_mm: FloatArray
    camera_matrix: FloatArray
    detection: Detection
    model: ObjectModel
    ground_truth: GroundTruthPose


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required BOP file is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _find_image(directory: Path, stem: str) -> Path:
    for suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pgm", ".ppm"):
        candidate = directory / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No supported image named {stem} in {directory}")


def load_ply_vertices(path: Path) -> FloatArray:
    """Load ASCII or binary PLY vertices without pulling in a mesh stack."""

    with path.open("rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")
        vertex_count: int | None = None
        properties: list[tuple[str, str]] = []
        in_vertex = False
        encoding: str | None = None
        while True:
            raw_line = handle.readline()
            line = raw_line.decode("ascii")
            if not line:
                raise ValueError(f"Truncated PLY header: {path}")
            tokens = line.strip().split()
            if tokens and tokens[0] == "format":
                encoding = tokens[1]
                continue
            if tokens[:2] == ["element", "vertex"]:
                vertex_count = int(tokens[2])
                in_vertex = True
                continue
            if tokens and tokens[0] == "element" and tokens[1] != "vertex":
                in_vertex = False
                continue
            if in_vertex and tokens and tokens[0] == "property":
                if tokens[1] == "list":
                    raise ValueError(f"List-valued vertex properties are unsupported: {path}")
                properties.append((tokens[-1], tokens[1]))
            if tokens == ["end_header"]:
                break
        if vertex_count is None:
            raise ValueError(f"PLY has no vertex element: {path}")
        if encoding is None:
            raise ValueError(f"PLY has no format declaration: {path}")
        try:
            names = [name for name, _ in properties]
            indices = [names.index(axis) for axis in ("x", "y", "z")]
        except ValueError as error:
            raise ValueError(f"PLY vertex properties must include x, y and z: {path}") from error

        if encoding == "ascii":
            rows = []
            for _ in range(vertex_count):
                values = handle.readline().split()
                if len(values) < len(properties):
                    raise ValueError(f"Truncated vertex data in {path}")
                rows.append([float(values[index]) for index in indices])
            return np.asarray(rows, dtype=np.float64)

        byte_order = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(encoding)
        if byte_order is None:
            raise ValueError(f"Unsupported PLY encoding {encoding!r}: {path}")
        scalar_types = {
            "char": "i1",
            "int8": "i1",
            "uchar": "u1",
            "uint8": "u1",
            "short": "i2",
            "int16": "i2",
            "ushort": "u2",
            "uint16": "u2",
            "int": "i4",
            "int32": "i4",
            "uint": "u4",
            "uint32": "u4",
            "float": "f4",
            "float32": "f4",
            "double": "f8",
            "float64": "f8",
        }
        try:
            dtype = np.dtype(
                [(name, byte_order + scalar_types[data_type]) for name, data_type in properties]
            )
        except KeyError as error:
            raise ValueError(f"Unsupported PLY scalar type {error.args[0]!r}: {path}") from error
        payload = handle.read(vertex_count * dtype.itemsize)
        if len(payload) != vertex_count * dtype.itemsize:
            raise ValueError(f"Truncated binary vertex data in {path}")
        vertices = np.frombuffer(payload, dtype=dtype, count=vertex_count)
        return np.column_stack([vertices[axis] for axis in ("x", "y", "z")]).astype(np.float64)


def _is_symmetric(model_info: dict[str, Any]) -> bool:
    return bool(model_info.get("symmetries_discrete") or model_info.get("symmetries_continuous"))


class BOPDataset:
    """Iterable over annotated instances in selected BOP scenes.

    Depth is converted to millimetres using each image's ``depth_scale``. The
    loader intentionally uses visible ground-truth masks/detections: v1 evaluates
    pose estimation in isolation.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: str = "test",
        scene_ids: list[int] | None = None,
        object_ids: list[int] | None = None,
        max_images: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.scene_ids = scene_ids
        self.object_ids = set(object_ids) if object_ids is not None else None
        self.max_images = max_images
        if max_images is not None and max_images <= 0:
            raise ValueError("max_images must be positive")

        model_dir = self.root / "models_eval"
        if not model_dir.is_dir():
            model_dir = self.root / "models"
        self.model_dir = model_dir
        raw_info = _read_json(model_dir / "models_info.json")
        self._models: dict[int, ObjectModel] = {}
        for key, info in raw_info.items():
            object_id = int(key)
            if self.object_ids is not None and object_id not in self.object_ids:
                continue
            model_path = model_dir / f"obj_{object_id:06d}.ply"
            self._models[object_id] = ObjectModel(
                object_id=object_id,
                points_mm=load_ply_vertices(model_path),
                diameter_mm=float(info["diameter"]),
                is_symmetric=_is_symmetric(info),
            )

    def _scene_directories(self) -> list[Path]:
        split_dir = self.root / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"BOP split directory is missing: {split_dir}")
        if self.scene_ids is None:
            return sorted(
                path for path in split_dir.iterdir() if path.is_dir() and path.name.isdigit()
            )
        directories = [split_dir / f"{scene_id:06d}" for scene_id in self.scene_ids]
        missing = [str(path) for path in directories if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"Requested BOP scenes are missing: {', '.join(missing)}")
        return directories

    def __iter__(self) -> Iterator[BOPSample]:
        images_seen = 0
        for scene_dir in self._scene_directories():
            scene_id = int(scene_dir.name)
            ground_truth = _read_json(scene_dir / "scene_gt.json")
            camera = _read_json(scene_dir / "scene_camera.json")
            ground_truth_info = _read_json(scene_dir / "scene_gt_info.json")
            for image_key in sorted(ground_truth, key=int):
                if self.max_images is not None and images_seen >= self.max_images:
                    return
                image_id = int(image_key)
                annotations = ground_truth[image_key]
                info_rows = ground_truth_info[image_key]
                selected = [
                    (index, annotation)
                    for index, annotation in enumerate(annotations)
                    if self.object_ids is None or int(annotation["obj_id"]) in self.object_ids
                ]
                if not selected:
                    continue

                camera_row = camera[image_key]
                camera_matrix = np.asarray(camera_row["cam_K"], dtype=np.float64).reshape(3, 3)
                depth_scale = float(camera_row.get("depth_scale", 1.0))
                rgb = np.asarray(
                    Image.open(_find_image(scene_dir / "rgb", f"{image_id:06d}")).convert("RGB")
                )
                depth = (
                    np.asarray(
                        Image.open(_find_image(scene_dir / "depth", f"{image_id:06d}")),
                        dtype=np.float64,
                    )
                    * depth_scale
                )

                for instance_id, annotation in selected:
                    object_id = int(annotation["obj_id"])
                    info = info_rows[instance_id]
                    mask_path = _find_image(
                        scene_dir / "mask_visib", f"{image_id:06d}_{instance_id:06d}"
                    )
                    mask = np.asarray(Image.open(mask_path).convert("L")) > 0
                    raw_bbox = info["bbox_visib"]
                    if len(raw_bbox) != 4:
                        raise ValueError(
                            f"bbox_visib must have 4 entries, got {len(raw_bbox)} in {scene_dir}"
                        )
                    bbox = (
                        int(raw_bbox[0]),
                        int(raw_bbox[1]),
                        int(raw_bbox[2]),
                        int(raw_bbox[3]),
                    )
                    yield BOPSample(
                        scene_id=scene_id,
                        image_id=image_id,
                        instance_id=instance_id,
                        rgb=rgb,
                        depth_mm=depth,
                        camera_matrix=camera_matrix,
                        detection=Detection(object_id=object_id, bbox_xywh=bbox, mask=mask),
                        model=self._models[object_id],
                        ground_truth=GroundTruthPose(
                            rotation=np.asarray(annotation["cam_R_m2c"], dtype=np.float64).reshape(
                                3, 3
                            ),
                            translation_mm=np.asarray(annotation["cam_t_m2c"], dtype=np.float64),
                        ),
                    )
                images_seen += 1
