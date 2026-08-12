"""Evaluation loop and stable JSON result schema."""

from __future__ import annotations

import json
import platform
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from pose_bench.datasets import BOPSample
from pose_bench.metrics import add_or_adds, rotation_error_deg, translation_error_mm
from pose_bench.models import PoseEstimator


def _mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(records)
    successes = [record for record in records if record["status"] == "ok"]
    if count == 0:
        return {
            "count": 0,
            "successful": 0,
            "add_or_adds_recall_0.1d": 0.0,
            "add_or_adds_auc_0_100mm": 0.0,
            "five_cm_five_deg_recall": 0.0,
            "mean_rotation_error_deg": None,
            "mean_translation_error_mm": None,
            "mean_latency_ms": {},
        }
    add_recall_hits = sum(
        float(record["add_or_adds_error_mm"]) < 0.1 * float(record["diameter_mm"])
        for record in successes
    )
    auc_sum = sum(
        max(0.0, 1.0 - float(record["add_or_adds_error_mm"]) / 100.0) for record in successes
    )
    five_hits = sum(
        float(record["rotation_error_deg"]) < 5.0 and float(record["translation_error_mm"]) < 50.0
        for record in successes
    )
    present_stages = {stage for record in successes for stage in record["latency_ms"]}
    preferred_stages = ["preprocess", "global_registration", "icp", "total"]
    stages = [stage for stage in preferred_stages if stage in present_stages]
    stages.extend(sorted(present_stages - set(preferred_stages)))
    latency = {
        stage: float(
            np.mean(
                [
                    record["latency_ms"][stage]
                    for record in successes
                    if stage in record["latency_ms"]
                ]
            )
        )
        for stage in stages
    }
    return {
        "count": count,
        "successful": len(successes),
        "add_or_adds_recall_0.1d": add_recall_hits / count,
        "add_or_adds_auc_0_100mm": auc_sum / count,
        "five_cm_five_deg_recall": five_hits / count,
        "mean_rotation_error_deg": _mean_or_none(
            [float(record["rotation_error_deg"]) for record in successes]
        ),
        "mean_translation_error_mm": _mean_or_none(
            [float(record["translation_error_mm"]) for record in successes]
        ),
        "mean_latency_ms": latency,
    }


def evaluate(
    samples: Iterable[BOPSample],
    estimator: PoseEstimator,
    *,
    estimator_name: str,
    config: dict[str, Any],
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate an estimator; estimator failures are recorded as recall misses."""

    np.random.seed(seed)
    records: list[dict[str, Any]] = []
    for sample in samples:
        identity = {
            "scene_id": sample.scene_id,
            "image_id": sample.image_id,
            "instance_id": sample.instance_id,
            "object_id": sample.model.object_id,
            "diameter_mm": sample.model.diameter_mm,
            "metric": "ADD-S" if sample.model.is_symmetric else "ADD",
        }
        started = perf_counter()
        try:
            pose = estimator.estimate(
                sample.rgb,
                sample.depth_mm,
                sample.camera_matrix,
                sample.detection,
                sample.model,
            )
            wall_ms = (perf_counter() - started) * 1000.0
            latencies = {key: float(value) for key, value in pose.latency_ms.items()}
            latencies.setdefault("total", wall_ms)
            records.append(
                {
                    **identity,
                    "status": "ok",
                    "score": float(pose.score),
                    "rotation": pose.rotation.tolist(),
                    "translation_mm": pose.translation_mm.tolist(),
                    "add_or_adds_error_mm": add_or_adds(
                        sample.model.points_mm,
                        pose.rotation,
                        pose.translation_mm,
                        sample.ground_truth.rotation,
                        sample.ground_truth.translation_mm,
                        is_symmetric=sample.model.is_symmetric,
                    ),
                    "rotation_error_deg": rotation_error_deg(
                        pose.rotation, sample.ground_truth.rotation
                    ),
                    "translation_error_mm": translation_error_mm(
                        pose.translation_mm, sample.ground_truth.translation_mm
                    ),
                    "latency_ms": latencies,
                }
            )
        except Exception as error:  # A batch benchmark must preserve later samples.
            records.append(
                {
                    **identity,
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                    "score": None,
                    "rotation": None,
                    "translation_mm": None,
                    "add_or_adds_error_mm": None,
                    "rotation_error_deg": None,
                    "translation_error_mm": None,
                    "latency_ms": {"total": (perf_counter() - started) * 1000.0},
                }
            )

    by_object: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_object[int(record["object_id"])].append(record)
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "estimator": estimator_name,
        "seed": seed,
        "hardware": {
            "device": "cpu",
            "platform": platform.platform(),
            "processor": platform.processor() or "unreported",
        },
        "config": config,
        "samples": records,
        "summary": {
            "overall": _summarize(records),
            "per_object": {
                str(object_id): _summarize(object_records)
                for object_id, object_records in sorted(by_object.items())
            },
        },
    }


def write_results(results: dict[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return output
