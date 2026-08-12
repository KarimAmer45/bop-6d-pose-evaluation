"""Command-line entry point for fixture and real-data evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from pose_bench.config import BenchmarkConfig, DatasetConfig, load_config
from pose_bench.datasets import BOPDataset
from pose_bench.eval import evaluate, write_results
from pose_bench.models import DepthCentroidEstimator, GeometricICPConfig, GeometricICPEstimator
from pose_bench.report import render_report


def _estimator(config: BenchmarkConfig) -> Any:
    if config.estimator == "geometric_icp":
        parameters = dict(config.geometric_icp)
        parameters.setdefault("seed", config.seed)
        return GeometricICPEstimator(GeometricICPConfig(**parameters))
    if config.estimator == "depth_centroid":
        return DepthCentroidEstimator()
    raise ValueError(f"Unknown estimator: {config.estimator}")


def _run(config: BenchmarkConfig) -> Path:
    dataset = BOPDataset(
        config.dataset.path,
        split=config.dataset.split,
        scene_ids=config.dataset.scene_ids,
        object_ids=config.dataset.object_ids,
        max_images=config.dataset.max_images,
    )
    results = evaluate(
        dataset,
        _estimator(config),
        estimator_name=config.estimator,
        config=config.to_dict(),
        seed=config.seed,
    )
    output_dir = Path(config.output_dir)
    results_path = write_results(results, output_dir / "results.json")
    render_report(results_path, output_dir)
    return results_path


def _demo(args: argparse.Namespace) -> int:
    repository_root = Path(__file__).resolve().parents[2]
    fixture = repository_root / "tests" / "fixtures" / "bop_tiny"
    checkout_fixture = Path.cwd() / "tests" / "fixtures" / "bop_tiny"
    if not fixture.is_dir() and checkout_fixture.is_dir():
        fixture = checkout_fixture
    if not fixture.is_dir():
        raise FileNotFoundError(
            "The demo fixture is unavailable. Run this command from an editable source checkout."
        )
    config = BenchmarkConfig(
        dataset=DatasetConfig(path=str(fixture), scene_ids=[1], object_ids=[1]),
        estimator="depth_centroid",
        output_dir=str(Path(args.output)),
        seed=0,
    )
    results_path = _run(config)
    print(f"Fixture evaluation complete: {results_path}")
    print(f"Static report: {results_path.parent / 'report.html'}")
    return 0


def _eval(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    results_path = _run(config)
    with results_path.open("r", encoding="utf-8") as handle:
        results = json.load(handle)
    failed = results["summary"]["overall"]["count"] - results["summary"]["overall"]["successful"]
    print(f"Evaluation complete: {results_path}")
    print(f"Static report: {results_path.parent / 'report.html'}")
    if failed:
        print(f"WARNING: {failed} sample(s) failed; they count as recall misses.")
        return 2
    return 0


def _report(args: argparse.Namespace) -> int:
    source = Path(args.results)
    destination = Path(args.output) if args.output else source.parent
    if source.parent.resolve() != destination.resolve():
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination / "results.json")
        source = destination / "results.json"
    paths = render_report(source, destination)
    print("Report artifacts:")
    for path in paths:
        print(f"  {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pose-eval", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="Run the committed no-download fixture")
    demo.add_argument("--output", default="artifacts/demo", help="Artifact directory")
    demo.set_defaults(function=_demo)

    evaluate_parser = subparsers.add_parser("eval", help="Run a YAML-configured BOP subset")
    evaluate_parser.add_argument("--config", required=True, help="Benchmark YAML path")
    evaluate_parser.set_defaults(function=_eval)

    report = subparsers.add_parser("report", help="Regenerate a report from results JSON")
    report.add_argument("results", help="Path to results.json")
    report.add_argument("--output", help="Optional report directory")
    report.set_defaults(function=_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
