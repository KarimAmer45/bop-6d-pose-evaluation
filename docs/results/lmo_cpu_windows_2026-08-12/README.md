# LM-O CPU baseline — measured 2026-08-12

This is a **real LM-O subset run**, not the synthetic fixture and not a BOP
leaderboard submission. It used pose-only ground-truth detections/masks and the
classical Open3D FPFH + RANSAC + point-to-plane ICP baseline.

```powershell
pose-eval eval --config configs/lmo_subset.yaml
```

Measured device: CPU, Intel64 Family 6 Model 165, Windows 11, one OpenMP thread.
Open3D's legacy registration implementation was CPU-only in this run; no CUDA number
is reported. The exact OS string, seed, full config, per-instance results, and raw
stage timings are preserved in `results.json`.

| Hardware target | Registration support in this environment | Measured total latency |
|---|---|---:|
| Intel CPU, 1 OpenMP thread | Yes | 467.90 ms |
| NVIDIA GeForce RTX 3080 | No — Open3D 0.19 reported CUDA unavailable / 0 devices | Not reported |

The GPU capability check was:

```powershell
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python -c "import open3d as o3d; print(o3d.core.cuda.is_available(), o3d.core.cuda.device_count())"
```

It returned `NVIDIA GeForce RTX 3080, 610.62` and `False 0`. This is not a GPU
benchmark result.

| Samples | Successful | ADD(-S) recall @ 0.1d | AUC 0–100 mm | 5 cm / 5° recall | Mean total latency |
|---:|---:|---:|---:|---:|---:|
| 391 | 376 | 0.3657 | 0.5314 | 0.1176 | 467.90 ms |

Nine estimates failed because extremely occluded visible masks contained fewer than
10 valid depth points after validity filtering/downsampling; six more failed the
estimator's ground-truth-independent rigid/centroid plausibility check after both
RANSAC and ICP. All remain in the denominator as recall misses. High rotation error,
especially for ambiguous geometry, and modest recalls are expected from this untuned
classical partial-to-full registration baseline. These numbers are evidence that the
pipeline was measured, not a claim of competitive pose quality.

Artifacts:

- `results.json`: authoritative machine-readable run, including all 391 samples;
- `per_object_metrics.csv`: per-object table;
- `error_distributions.png`: real-run error histograms;
- `latency_by_stage.png`: measured CPU stage means;
- `report.html`: static report tying the artifacts together.
