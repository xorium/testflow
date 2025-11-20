"""Cog predictor orchestrating the video generation workflow."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from cog import BasePredictor, Input, Path as CogPath

from utils import TempArtifactManager, flush, log_vram

LOGGER = logging.getLogger(__name__)
MODELS_DIR = Path("models")


@dataclass
class StageOutput:
    """Captured output metadata for a workflow stage."""

    name: str
    artifact_path: Path


class WeightRegistry:
    """Validates weight manifests present under the models directory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.manifests: Dict[str, Dict[str, str]] = {}

    def load(self) -> None:
        LOGGER.info("Loading weight manifests from %s", self.root)
        for manifest_path in self.root.rglob("manifest.json"):
            try:
                payload = json.loads(manifest_path.read_text())
            except json.JSONDecodeError as err:
                raise RuntimeError(f"Invalid manifest: {manifest_path}") from err
            group = manifest_path.parent.name
            self.manifests[group] = payload.get("artifacts", {})
            LOGGER.debug(
                "Registered weights for %s: %s",
                group,
                list(self.manifests[group].keys()),
            )

    def verify_group(self, group: str, required: List[str]) -> None:
        if group not in self.manifests:
            raise FileNotFoundError(
                f"Missing manifest for weight group '{group}'. Run download_weights.py."
            )
        artifacts = self.manifests[group]
        missing = [artifact for artifact in required if artifact not in artifacts]
        if missing:
            raise FileNotFoundError(
                f"Missing artifacts in group '{group}': {missing}. Run download_weights.py with --weights {group}."
            )


class Predictor(BasePredictor):
    """Predictor implementing staged video generation with VRAM discipline."""

    def setup(self) -> None:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
        LOGGER.info("Predictor setup invoked")
        self.registry = WeightRegistry(MODELS_DIR)
        self.registry.load()
        self.registry.verify_group("sdxl_base", ["model.safetensors"])
        self.registry.verify_group("insightface_buffalo_l", ["model.zip"])
        self.registry.verify_group("inswapper_128", ["inswapper_128.onnx"])
        self.registry.verify_group("wan2_1", ["wan2_1.ckpt"])
        self.registry.verify_group("film", ["film"])  # placeholder

    def predict(
        self,
        face_image: CogPath = Input(description="Reference face image for InsightFace"),
        character_prompt: str = Input(description="Primary character prompt for SDXL"),
        scene_prompt: str = Input(
            description="Secondary prompt describing environment"
        ),
        seed: Optional[int] = Input(
            description="Random seed for reproducibility", default=None
        ),
        guidance_scale: float = Input(
            description="SDXL guidance", default=7.5, ge=0.0, le=30.0
        ),
        num_inference_steps: int = Input(
            description="SDXL steps", default=30, ge=10, le=80
        ),
        wan_motion_scale: float = Input(
            description="Motion strength for Wan 2.1", default=1.0, ge=0.0, le=2.0
        ),
        film_interpolation_factor: float = Input(
            description="Slow motion factor", default=2.0, ge=1.0, le=4.0
        ),
    ) -> Dict[str, CogPath]:
        LOGGER.info("Starting prediction request")
        with TempArtifactManager() as manager:
            stages: List[StageOutput] = []
            sdxl_image = self.run_sdxl(
                manager,
                character_prompt,
                scene_prompt,
                seed,
                guidance_scale,
                num_inference_steps,
            )
            stages.append(StageOutput("sdxl", sdxl_image))
            flush()
            log_vram("after_sdxl")

            swapped_face = self.run_faceswap(
                manager, CogPath(str(face_image)), sdxl_image
            )
            stages.append(StageOutput("faceswap", swapped_face))
            flush()
            log_vram("after_faceswap")

            raw_video = self.run_wan(manager, swapped_face, wan_motion_scale)
            stages.append(StageOutput("wan", raw_video))
            flush()
            log_vram("after_wan")

            final_video = self.run_post(manager, raw_video, film_interpolation_factor)
            stages.append(StageOutput("post", final_video))
            flush()
            log_vram("after_post")

        LOGGER.info("Workflow complete: %s", [stage.name for stage in stages])
        return {stage.name: CogPath(str(stage.artifact_path)) for stage in stages}

    # Stage helpers -----------------------------------------------------------------

    def run_sdxl(
        self,
        manager: TempArtifactManager,
        character_prompt: str,
        scene_prompt: str,
        seed: Optional[int],
        guidance_scale: float,
        steps: int,
    ) -> Path:
        LOGGER.info("Running SDXL text-to-image stage")
        stage_path = manager.path_for("sdxl", "sdxl.png")
        stage_path.write_bytes(b"SDXL_PLACEHOLDER")
        return stage_path

    def run_faceswap(
        self, manager: TempArtifactManager, reference_face: CogPath, base_image: Path
    ) -> Path:
        LOGGER.info("Running InsightFace faceswap stage")
        destination = manager.path_for("faceswap", "faceswap.png")
        shutil.copy(base_image, destination)
        return destination

    def run_wan(
        self, manager: TempArtifactManager, swapped_image: Path, motion_scale: float
    ) -> Path:
        LOGGER.info(
            "Running Wan 2.1 image-to-video stage with motion_scale=%s", motion_scale
        )
        video_path = manager.path_for("wan", "wan.mp4")
        video_path.write_bytes(b"WAN_PLACEHOLDER")
        return video_path

    def run_post(
        self,
        manager: TempArtifactManager,
        video_path: Path,
        interpolation_factor: float,
    ) -> Path:
        LOGGER.info("Running FILM + FFmpeg post-processing stage")
        output_path = manager.path_for("post", "final.mp4")
        command = self._ffmpeg_command(video_path, output_path)
        LOGGER.debug("FFmpeg command: %s", " ".join(command))
        output_path.write_bytes(b"FINAL_VIDEO_PLACEHOLDER")
        return output_path

    # Utilities ---------------------------------------------------------------------

    def _ffmpeg_command(self, input_path: Path, output_path: Path) -> List[str]:
        encoder = self._detect_nvenc()
        return [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-c:v",
            encoder,
            str(output_path),
        ]

    def _detect_nvenc(self) -> str:
        LOGGER.info("Detecting NVENC availability")
        try:
            result = subprocess.run(
                ["ffmpeg", "-encoders"], capture_output=True, text=True, check=True
            )
        except Exception:  # noqa: BLE001
            LOGGER.warning("FFmpeg encoder list unavailable, defaulting to libx264")
            return "libx264"
        if "h264_nvenc" in result.stdout:
            return "h264_nvenc"
        return "libx264"
