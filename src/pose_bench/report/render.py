"""Static, dependency-light benchmark report generation."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _load_results(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Results JSON must be an object: {path}")
    if value.get("schema_version") != 1:
        raise ValueError("Unsupported or missing result schema_version")
    return value


def _write_object_table(results: dict[str, Any], output_dir: Path) -> Path:
    output = output_dir / "per_object_metrics.csv"
    columns = [
        "object_id",
        "count",
        "successful",
        "add_or_adds_recall_0.1d",
        "add_or_adds_auc_0_100mm",
        "five_cm_five_deg_recall",
        "mean_rotation_error_deg",
        "mean_translation_error_mm",
        "mean_total_latency_ms",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for object_id, summary in results["summary"]["per_object"].items():
            writer.writerow(
                {
                    "object_id": object_id,
                    "count": summary["count"],
                    "successful": summary["successful"],
                    "add_or_adds_recall_0.1d": summary["add_or_adds_recall_0.1d"],
                    "add_or_adds_auc_0_100mm": summary["add_or_adds_auc_0_100mm"],
                    "five_cm_five_deg_recall": summary["five_cm_five_deg_recall"],
                    "mean_rotation_error_deg": summary["mean_rotation_error_deg"],
                    "mean_translation_error_mm": summary["mean_translation_error_mm"],
                    "mean_total_latency_ms": summary["mean_latency_ms"].get("total"),
                }
            )
    return output


def _plot_errors(results: dict[str, Any], output_dir: Path) -> Path:
    successful = [sample for sample in results["samples"] if sample["status"] == "ok"]
    output = output_dir / "error_distributions.png"
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    fields = [
        ("add_or_adds_error_mm", "ADD(-S) error (mm)"),
        ("rotation_error_deg", "Rotation error (deg)"),
        ("translation_error_mm", "Translation error (mm)"),
    ]
    for axis, (field, label) in zip(axes, fields, strict=True):
        values = [float(sample[field]) for sample in successful]
        if values:
            bins = min(20, max(1, len(values)))
            axis.hist(values, bins=bins, color="#2f6f9f", edgecolor="white")
        else:
            axis.text(0.5, 0.5, "No successful samples", ha="center", va="center")
        axis.set_xlabel(label)
        axis.set_ylabel("Samples")
        axis.grid(alpha=0.2)
    figure.suptitle("Pose error distributions")
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output


def _plot_latency(results: dict[str, Any], output_dir: Path) -> Path:
    successful = [sample for sample in results["samples"] if sample["status"] == "ok"]
    present_stages = {stage for sample in successful for stage in sample["latency_ms"]}
    preferred_stages = ["preprocess", "global_registration", "icp", "total"]
    stages = [stage for stage in preferred_stages if stage in present_stages]
    stages.extend(sorted(present_stages - set(preferred_stages)))
    means = [
        float(
            np.mean(
                [
                    sample["latency_ms"][stage]
                    for sample in successful
                    if stage in sample["latency_ms"]
                ]
            )
        )
        for stage in stages
    ]
    output = output_dir / "latency_by_stage.png"
    figure, axis = plt.subplots(figsize=(7, 3.8))
    if stages:
        axis.bar(stages, means, color="#d9772b")
        axis.tick_params(axis="x", rotation=20)
    else:
        axis.text(0.5, 0.5, "No successful samples", ha="center", va="center")
    axis.set_ylabel("Mean latency (ms)")
    axis.set_title(f"Measured latency — {results['hardware']['device'].upper()}")
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output


def _format(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return html.escape(str(value))


def render_report(results_path: str | Path, output_dir: str | Path | None = None) -> list[Path]:
    """Write CSV, two measured plots, and a self-contained index page."""

    source = Path(results_path)
    results = _load_results(source)
    destination = Path(output_dir) if output_dir is not None else source.parent
    destination.mkdir(parents=True, exist_ok=True)
    table_path = _write_object_table(results, destination)
    error_path = _plot_errors(results, destination)
    latency_path = _plot_latency(results, destination)

    rows = []
    for object_id, summary in results["summary"]["per_object"].items():
        rows.append(
            "<tr>"
            f"<td>{html.escape(object_id)}</td>"
            f"<td>{summary['successful']}/{summary['count']}</td>"
            f"<td>{_format(summary['add_or_adds_recall_0.1d'])}</td>"
            f"<td>{_format(summary['add_or_adds_auc_0_100mm'])}</td>"
            f"<td>{_format(summary['five_cm_five_deg_recall'])}</td>"
            f"<td>{_format(summary['mean_rotation_error_deg'])}</td>"
            f"<td>{_format(summary['mean_translation_error_mm'])}</td>"
            "</tr>"
        )
    report_path = destination / "report.html"
    report_path.write_text(
        """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>BOP pose benchmark report</title><style>
body{font:15px system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17212b}
table{border-collapse:collapse;width:100%}th,td{padding:.55rem;border-bottom:1px solid #ccd4dc;text-align:right}
th:first-child,td:first-child{text-align:left}.plots{display:grid;grid-template-columns:2fr 1fr;gap:1rem}.plots img{width:100%}
code{background:#eef2f5;padding:.15rem .3rem}@media(max-width:800px){.plots{grid-template-columns:1fr}}
</style></head><body>
<h1>BOP 6D pose benchmark</h1>
<p><strong>Estimator:</strong> """
        + html.escape(str(results["estimator"]))
        + " — <strong>measured device:</strong> "
        + html.escape(str(results["hardware"]["device"]))
        + " — <strong>generated:</strong> "
        + html.escape(str(results["created_utc"]))
        + "</p><p>This report evaluates pose only using ground-truth detections. ADD-S is used only for objects marked symmetric.</p>"
        + "<table><thead><tr><th>Object</th><th>Success</th><th>ADD(-S) recall @ 0.1d</th><th>AUC 0–100 mm</th><th>5 cm / 5°</th><th>Rot. deg</th><th>Trans. mm</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table><div class='plots'><img src='error_distributions.png' alt='Error distributions'><img src='latency_by_stage.png' alt='Latency by stage'></div>"
        + "<p>Machine-readable artifacts: <a href='results.json'>results.json</a> · <a href='per_object_metrics.csv'>per_object_metrics.csv</a></p></body></html>\n",
        encoding="utf-8",
    )
    return [report_path, table_path, error_path, latency_path]
