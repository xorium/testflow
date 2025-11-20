#!/usr/bin/env python3
"""Utility script to download and validate workflow weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, Tuple

import requests
from huggingface_hub import snapshot_download
from rich.console import Console
from rich.logging import RichHandler

LOGGER = logging.getLogger("weight_downloader")
console = Console()

WEIGHTS_ROOT = Path("models")


class WeightArtifact:
    """Represents a single downloadable artifact."""

    def __init__(self, name: str, target: Path, source: str, is_hf: bool) -> None:
        self.name = name
        self.target = target
        self.source = source
        self.is_hf = is_hf


class WeightGroup:
    """Grouping of related artifacts with manifest management."""

    def __init__(
        self,
        group_name: str,
        artifacts: Iterable[WeightArtifact],
        version: str = "0.1.0",
    ) -> None:
        self.group_name = group_name
        self.artifacts = list(artifacts)
        self.version = version
        self.group_dir = WEIGHTS_ROOT / group_name
        self.manifest_path = self.group_dir / "manifest.json"

    def ensure_dir(self) -> None:
        self.group_dir.mkdir(parents=True, exist_ok=True)

    def manifest(self) -> Dict[str, str]:
        if not self.manifest_path.exists():
            return {}
        try:
            return json.loads(self.manifest_path.read_text())
        except json.JSONDecodeError:
            return {}

    def write_manifest(self, checksums: Dict[str, str]) -> None:
        payload = {
            "version": self.version,
            "artifacts": checksums,
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2))


WEIGHT_GROUPS: Dict[str, WeightGroup] = {}


def sha256sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path) -> None:
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    handle.write(chunk)


def ensure_weight(
    group: WeightGroup, artifact: WeightArtifact, force: bool
) -> Tuple[bool, str]:
    group.ensure_dir()
    target_path = artifact.target
    expected_manifest = group.manifest().get("artifacts", {})
    expected_checksum = expected_manifest.get(artifact.name)

    should_download = force or not target_path.exists() or not expected_checksum
    if not should_download:
        actual_checksum = sha256sum(target_path)
        if actual_checksum == expected_checksum:
            LOGGER.info("%s is up-to-date", target_path)
            return False, actual_checksum
        LOGGER.warning("Checksum mismatch for %s, redownloading", target_path)
        should_download = True

    if should_download:
        LOGGER.info("Downloading %s", artifact.source)
        if artifact.is_hf:
            snapshot_download(
                repo_id=artifact.source,
                local_dir=str(group.group_dir),
                local_dir_use_symlinks=False,
            )
        else:
            download_file(artifact.source, target_path)

    checksum = sha256sum(target_path) if target_path.exists() else ""
    return True, checksum


def process_group(group_name: str, force: bool) -> None:
    group = WEIGHT_GROUPS[group_name]
    checksums: Dict[str, str] = {}
    for artifact in group.artifacts:
        updated, checksum = ensure_weight(group, artifact, force)
        if updated:
            LOGGER.info("Fetched %s", artifact.name)
        if checksum:
            checksums[artifact.name] = checksum
    if checksums:
        group.write_manifest(checksums)
        LOGGER.info("Updated manifest for %s", group_name)


def build_manifest() -> None:
    WEIGHT_GROUPS.clear()

    def artifact(group: str, filename: str, source: str, is_hf: bool) -> WeightArtifact:
        return WeightArtifact(filename, WEIGHTS_ROOT / group / filename, source, is_hf)

    WEIGHT_GROUPS.update(
        {
            "sdxl_base": WeightGroup(
                "sdxl_base",
                [
                    artifact(
                        "sdxl_base", "model.safetensors", "stabilityai/sdxl-base", True
                    )
                ],
            ),
            "insightface_buffalo_l": WeightGroup(
                "insightface_buffalo_l",
                [
                    artifact(
                        "insightface_buffalo_l",
                        "model.zip",
                        "antelopev2/buffalo_l",
                        True,
                    )
                ],
            ),
            "inswapper_128": WeightGroup(
                "inswapper_128",
                [
                    artifact(
                        "inswapper_128",
                        "inswapper_128.onnx",
                        "https://example.com/inswapper_128.onnx",
                        False,
                    )
                ],
            ),
            "wan2_1": WeightGroup(
                "wan2_1",
                [
                    artifact(
                        "wan2_1",
                        "wan2_1.ckpt",
                        "https://example.com/wan2_1.ckpt",
                        False,
                    )
                ],
            ),
            "film": WeightGroup(
                "film",
                [artifact("film", "film.pth", "google/film", True)],
            ),
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download workflow weights")
    parser.add_argument(
        "--weights",
        nargs="*",
        help="Optional subset of weight groups to download",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if checksum matches",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False, show_time=False)],
    )
    build_manifest()
    args = parse_args()

    selected = args.weights or list(WEIGHT_GROUPS.keys())

    for group_name in selected:
        if group_name not in WEIGHT_GROUPS:
            LOGGER.error("Unknown weight group: %s", group_name)
            continue
        try:
            process_group(group_name, args.force)
        except Exception as err:  # noqa: BLE001
            LOGGER.exception("Failed to process %s: %s", group_name, err)


if __name__ == "__main__":
    main()
