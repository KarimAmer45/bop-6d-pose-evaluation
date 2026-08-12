# BOP 6-DoF Pose Benchmark

A reproducible, model-agnostic harness for evaluating 6D object-pose estimators on a
small BOP-format RGB-D subset. The included real-data method is a **classical
FPFH + RANSAC + ICP baseline, not a SOTA pose system**. Version 1 evaluates pose
quality in isolation with **ground-truth visible masks and bounding boxes**.

The primary real-data configuration targets the LM-O test scene, objects
`[1, 5, 6, 8, 9, 10, 11, 12]`, capped at 50 images. It is a subset benchmark and
must not be compared directly with BOP leaderboard results.

## Two-command review

```bash
pip install -e .
pose-eval demo --output artifacts/demo
```

The demo reads the committed synthetic BOP fixture—no network or Open3D required—and
writes `results.json`, `per_object_metrics.csv`, `error_distributions.png`,
`latency_by_stage.png`, and `report.html`. It uses a deliberately simple masked-depth
centroid estimator to test the full loader → estimator → metrics → report path. Its
numbers are fixture smoke-test numbers, not real-dataset results.

Run the real classical baseline:

```bash
pip install -e ".[geometric]"
python scripts/download_bop.py --manifest data/manifest.json --output data
pose-eval eval --config configs/lmo_subset.yaml
```

The download is approximately 123 MB, verifies all pinned archive sizes and SHA-256
digests, and extracts to the gitignored `data/lmo/`. The evaluation writes its
measured artifacts to `artifacts/lmo_cpu/`. A failed estimate is retained in JSON and
counts as a recall miss; the command exits with status 2 if any samples fail.

To regenerate presentation artifacts without rerunning an estimator:

```bash
pose-eval report artifacts/lmo_cpu/results.json
```

## What is evaluated

Every model point and BOP translation is expressed in millimetres.

- **ADD:** mean Euclidean distance between corresponding model points transformed by
  estimated and ground-truth poses.
- **ADD-S:** mean nearest-neighbour distance from estimated transformed points to
  ground-truth transformed points. It is selected only when `models_info.json`
  contains `symmetries_discrete` or `symmetries_continuous`.
- **ADD(-S) recall @ 0.1d:** fraction with the selected error strictly below 10% of
  that object's BOP diameter.
- **ADD(-S) AUC (0–100 mm):** normalized area under the accuracy/threshold curve,
  equivalently the mean of `clip(1 - error_mm / 100, 0, 1)`.
- **Rotation error:** SO(3) geodesic angle
  `acos(clip((trace(R_est R_gt^T) - 1) / 2, -1, 1))`, in degrees.
- **Translation error:** Euclidean norm `||t_est - t_gt||`, in millimetres.
- **5 cm / 5° recall:** fraction satisfying both strict thresholds: translation
  below 50 mm and rotation below 5 degrees.

ADD-S handles indistinguishable model-point permutations; the test suite contains a
known 180° symmetric case. This is intentionally not the official BOP AR protocol:
VSD, MSSD, and MSPD are out of scope rather than reimplemented incompletely. The
[official BOP toolkit](https://github.com/thodan/bop_toolkit) should be used when those
metrics are required.

## Baseline and integration interface

New methods implement one protocol:

```python
class PoseEstimator(Protocol):
    def estimate(self, rgb, depth_mm, camera_matrix, detection, model) -> PoseResult: ...
```

`PoseResult` contains a 3×3 object-to-camera rotation, a 3-vector translation in mm,
a score, and measured per-stage latency. The included `GeometricICPEstimator`:

1. back-projects masked depth through the BOP camera intrinsics;
2. voxel-downsamples observed and model point clouds;
3. computes FPFH descriptors and finds a global pose with feature-matching RANSAC;
4. refines it using point-to-plane ICP.

Open3D's legacy registration pipeline executes on CPU. The default pins
`omp_num_threads: 1` before Open3D import because parallel RANSAC scheduling can vary
despite a fixed RNG seed; change it explicitly if throughput matters more than strict
repeatability. This repo does not label or fabricate a CUDA/Jetson result. If a future
estimator genuinely runs on CUDA, its measured device and stages should be emitted
through the same `PoseResult` fields.

## Output schema

`results.json` records the exact config, seed, platform, per-instance pose and errors,
failure text, raw per-stage latency, and per-object/overall summaries. JSON is written
with non-finite values forbidden. Reports contain:

- a per-object CSV with ADD(-S) recall, AUC, 5 cm / 5° recall, mean errors, and total
  latency;
- an error-distribution plot;
- a measured stage-latency plot;
- a static HTML index linking the machine-readable artifacts.

The CLI always labels the measured device. Only CPU is currently supported by the
provided baseline, so no CPU-vs-GPU comparison is claimed.

On the included-run host, `nvidia-smi` detected an RTX 3080 but the Open3D 0.19
wheel reported CUDA unavailable and zero CUDA devices. The run README therefore
shows CPU latency and an explicit “not reported” GPU row, not an invented comparison.

A measured Windows CPU run is included in
[`docs/results/lmo_cpu_windows_2026-08-12`](docs/results/lmo_cpu_windows_2026-08-12/README.md):
391 annotated instances, 376 successful estimates, 0.3657 ADD(-S) recall at 0.1d,
and 467.90 ms mean total estimator latency on one deterministic OpenMP thread. These
are untuned subset-baseline numbers, not leaderboard-comparable results. Fifteen
low-depth or implausible-registration instances failed and remain recall misses. The
directory contains the exact JSON, per-object CSV, two plots, report, hardware label,
and reproduction command.

## Dataset provenance and versioning

LM-O is obtained from the official [BOP dataset distribution](https://bop.felk.cvut.cz/datasets/)
mirrored under `bop-benchmark/lmo`. `data/manifest.json` pins the exact base, model,
and test archives by URL, byte size, and SHA-256. Dataset payloads are excluded by
`.gitignore`.

Optional DVC use is reproducible and explicit:

```bash
pip install -e ".[data]"
dvc repro download-lmo
git add dvc.lock
```

LM-O is distributed under CC BY-SA 4.0; check the dataset's own documentation before
redistribution. [Open3D](https://github.com/isl-org/Open3D) is an MIT-licensed optional
dependency. The benchmark code does not vendor either project.

T-LESS is the deliberate stretch dataset because its texture-less, symmetric
industrial parts stress ADD-S and align with robotic manipulation. It is documented,
not implemented in v1.

## Development and reproducibility

```bash
pip install -e ".[dev]"
ruff check .
pytest
pose-eval demo --output artifacts/demo
```

Build and run the Linux image (Open3D included):

```bash
docker build -t bop-pose-bench .
docker run --rm -v "$(pwd)/artifacts:/workspace/artifacts" bop-pose-bench
```

CI runs Ruff, unit tests, and the complete fixture evaluation on Python 3.11/Linux,
then uploads the fixture report. Seeds are fixed in YAML and echoed in results.

## Scope and limitations

- This is an evaluation harness and classical baseline, not a trained pose network.
- V1 is LM-O-only, subset-only, RGB-D-only, and pose-only with GT detections/masks.
- ADD-S uses model-point nearest neighbours based on BOP symmetry metadata. It does
  not enumerate symmetry transforms for rotation error; rotation error remains the
  direct geodesic pose difference and should be interpreted separately for symmetric
  objects.
- The baseline assumes valid registered depth within the visible mask. Low visible
  point counts or degenerate geometry can make registration fail; failures remain in
  the denominator.
- FPFH/ICP hyperparameters are one fixed baseline configuration, not tuned per object.
- No SOTA, leaderboard equivalence, detector quality, ROS 2 integration, multi-dataset,
  multi-GPU, or unmeasured embedded-hardware claim is made.

## DLR requirement mapping

| Computer Vision & Robotics Infrastructure need | Evidence in this repository |
|---|---|
| Evaluate 6D pose | Native ADD/ADD-S, rotation/translation, AUC, and 5 cm / 5° metrics |
| Implement, test, and adapt methods | Typed, model-agnostic `PoseEstimator` plus two concrete adapters |
| Integrate new methods | One class implementing one stable method signature |
| Bridge research code to testbeds | Deterministic CLI, Docker, CI, typed YAML config, and pytest |
| Curate and version-control datasets | BOP loader, verified manifest/downloader, gitignore, and DVC stage |
| Performance analytics | Per-stage measured latency in JSON, CSV, plot, and HTML |
| Python/OpenCV research ecosystem | NumPy/SciPy/Open3D Python implementation with BOP/OpenCV coordinates |
| Linux and git delivery | Python 3.11 slim image and GitHub Actions Linux workflow |

## Repository map

```text
src/pose_bench/datasets/   BOP scene, mask, depth, camera, model loading
src/pose_bench/models/     estimator protocol, fixture estimator, FPFH+ICP baseline
src/pose_bench/metrics/    native ADD(-S), AUC, rotation, translation, recalls
src/pose_bench/eval/       failure-aware loop and JSON result schema
src/pose_bench/report/     CSV, plots, and static HTML
tests/fixtures/bop_tiny/   committed no-download synthetic BOP scene
scripts/download_bop.py    verified LM-O acquisition
configs/lmo_subset.yaml    fixed real-data subset and hyperparameters
```

## License

Benchmark code is released under the [MIT License](LICENSE). Dataset and dependency
licenses remain their own.
