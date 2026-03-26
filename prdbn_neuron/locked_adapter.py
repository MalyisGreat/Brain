from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import torch
from torch import Tensor


def _load_manifest(manifest_path: Path) -> Dict[str, Any]:
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _resolve_split_path(manifest_path: Path, split_path: str) -> Path:
    path = Path(split_path)
    if path.is_absolute():
        return path
    return manifest_path.parent / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_shared_benchmark(
    manifest_path: Path,
    device: str = "cpu",
) -> tuple[Dict[str, Any], Dict[str, Dict[str, Tensor]]]:
    """
    Load the locked shared benchmark splits without mutating the source files.
    """
    manifest_path = Path(manifest_path)
    manifest = _load_manifest(manifest_path)
    splits: Dict[str, Dict[str, Tensor]] = {}
    for split_name, meta in manifest["splits"].items():
        split_path = _resolve_split_path(manifest_path, meta["path"])
        observed_sha = _sha256(split_path)
        expected_sha = meta.get("sha256")
        if expected_sha and observed_sha != expected_sha:
            raise ValueError(
                f"Locked split checksum mismatch for {split_name}: "
                f"expected {expected_sha}, got {observed_sha}"
            )
        payload = torch.load(split_path, map_location=device)
        splits[split_name] = {
            "x": payload["x"].to(device),
            "context": payload["context"].to(device),
            "y": payload["y"].to(device),
            "size": meta["size"],
            "seed": meta["seed"],
            "path": str(split_path),
            "sha256": observed_sha,
        }
    return manifest, splits
