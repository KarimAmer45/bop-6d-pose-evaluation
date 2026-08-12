# Dataset working tree

No BOP images or models are committed. From the repository root, run:

```bash
python scripts/download_bop.py --manifest data/manifest.json --output data
```

This verifies SHA-256 and byte size before extracting `data/lmo/`. The manifest
pins the exact BOP-hosted Hugging Face artifacts. The official BOP 2019 LM-O test
subset archive is downloaded, while `configs/lmo_subset.yaml` caps evaluation further
to 50 images.

For DVC provenance, install `.[data]` and run `dvc repro download-lmo`. DVC treats
`data/lmo` as the stage output; commit `dvc.lock` after the first verified download
if the remote artifacts are intentionally updated.
