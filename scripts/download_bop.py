#!/usr/bin/env python3
"""Download, checksum, and safely extract the pinned BOP LM-O archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "pose-bench/0.1"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)


def verify(path: Path, entry: dict[str, Any]) -> None:
    expected_size = int(entry["size_bytes"])
    if path.stat().st_size != expected_size:
        raise ValueError(
            f"Size mismatch for {path.name}: got {path.stat().st_size}, expected {expected_size}"
        )
    actual = sha256(path)
    if actual != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}: got {actual}")


def safe_extract(archive: Path, output: Path) -> None:
    output_root = output.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (output / member.filename).resolve()
            if target != output_root and output_root not in target.parents:
                raise ValueError(f"Unsafe archive path in {archive.name}: {member.filename}")
        bundle.extractall(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--keep-archives", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bop-download-") as temporary:
        temporary_path = Path(temporary)
        for entry in manifest["archives"]:
            archive = temporary_path / entry["name"]
            print(f"Downloading {entry['name']} ({entry['size_bytes']} bytes)")
            download(entry["url"], archive)
            verify(archive, entry)
            print(f"Verified {entry['sha256']}")
            extract_root = args.output / str(entry.get("extract_to", "."))
            extract_root.mkdir(parents=True, exist_ok=True)
            safe_extract(archive, extract_root)
            if args.keep_archives:
                archive_store = args.output / "archives"
                archive_store.mkdir(exist_ok=True)
                shutil.copy2(archive, archive_store / archive.name)
    marker = args.output / ".bop_manifest.json"
    shutil.copy2(args.manifest, marker)
    print(f"Ready: {args.output / manifest['dataset']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
