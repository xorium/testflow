"""Temporary artifact manager for workflow stages."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Dict

LOGGER = logging.getLogger(__name__)


class TempArtifactManager:
    """Context manager that provisions and cleans up /tmp stage directories."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self._provided_base = Path(base_dir) if base_dir else None
        self.root: Path | None = None
        self._owns_root = False
        self._stage_cache: Dict[str, Path] = {}

    def __enter__(self) -> "TempArtifactManager":
        if self._provided_base is not None:
            self.root = self._provided_base
            self.root.mkdir(parents=True, exist_ok=True)
            self._owns_root = False
        else:
            self.root = Path(tempfile.mkdtemp(prefix="video-workflow-", dir="/tmp"))
            self._owns_root = True
        LOGGER.debug("TempArtifactManager initialized at %s", self.root)
        return self

    def __exit__(self, exc_type, exc, exc_tb) -> None:  # noqa: D401, ANN001
        self.cleanup()

    def stage_dir(self, stage_name: str) -> Path:
        """Return (and create) a deterministic directory for a stage."""
        if self.root is None:
            raise RuntimeError("TempArtifactManager must be entered before use")
        if stage_name not in self._stage_cache:
            stage_path = self.root / stage_name
            stage_path.mkdir(parents=True, exist_ok=True)
            self._stage_cache[stage_name] = stage_path
            LOGGER.debug("Created stage directory %s", stage_path)
        return self._stage_cache[stage_name]

    def cleanup(self) -> None:
        """Remove the temporary root directory when owned by the manager."""
        if self.root and self._owns_root and self.root.exists():
            LOGGER.debug("Cleaning up temporary artifacts at %s", self.root)
            shutil.rmtree(self.root, ignore_errors=True)
        self._stage_cache.clear()
        self.root = None
        self._owns_root = False

    def path_for(self, stage_name: str, filename: str) -> Path:
        """Helper to build a path inside a stage directory."""
        return self.stage_dir(stage_name) / filename
