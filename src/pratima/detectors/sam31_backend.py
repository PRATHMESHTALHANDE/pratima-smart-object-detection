"""Optional Tier-3 SAM 3.1 Multiplex plugin (gated to >= 7.5 GiB VRAM + CUDA 12.6+)."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv

from pratima.detectors.base import FrameDetections, ensure_class_names, release_gpu_memory
from pratima.hardware import SAM31_LOCAL_WEIGHTS, HardwareProfile
from pratima.schemas import TrackerChoice


class SAM31Backend:
    """Tier-3 text-prompted video segmentation & Object Multiplex tracking backend."""

    def __init__(
        self,
        hardware: HardwareProfile,
        weights_dir: Path | str = "weights",
        allow_override: bool = False,
        max_frames_per_chunk: int = 300,
    ) -> None:
        self.hardware = hardware
        self.weights_dir = Path(weights_dir)
        self.allow_override = allow_override
        self.max_frames_per_chunk = max_frames_per_chunk
        self.name = "sam31"
        self._predictor: Any = None

    def _assert_ready(self) -> None:
        if not self.hardware.sam31_ready and not self.allow_override:
            reason = self.hardware.sam31_block_reason or "Hardware/weights requirements not met."
            raise RuntimeError(
                f"SAM 3.1 backend is unavailable on this machine: {reason} "
                "Switch to 'auto' or 'yoloe' for Tier 1/2."
            )

    def _weights_path(self) -> str:
        local_pt = self.weights_dir / SAM31_LOCAL_WEIGHTS
        return str(local_pt) if local_pt.is_file() else SAM31_LOCAL_WEIGHTS

    def _ensure_loaded(self) -> Any:
        self._assert_ready()
        if self._predictor is None:
            from ultralytics import SAM

            self._predictor = SAM(self._weights_path())
        return self._predictor

    def detect_image(
        self,
        image_bgr: np.ndarray,
        classes: list[str],
        conf: float = 0.25,
        prompt_free: bool = False,
    ) -> sv.Detections:
        model = self._ensure_loaded()
        prompt = ", ".join(classes) if classes and not prompt_free else "object"
        results = model.predict(source=image_bgr, text=[prompt], conf=conf, verbose=False)
        det = sv.Detections.from_ultralytics(results[0])
        labels = [prompt] * len(det)
        return ensure_class_names(det, labels)

    def track_video(
        self,
        video_path: Path,
        classes: list[str],
        conf: float = 0.25,
        stride: int = 1,
        tracker_type: TrackerChoice = "bytetrack",
        prompt_free: bool = False,
    ) -> Iterator[FrameDetections]:
        """Run SAM 3.1 text-prompted Object Multiplex video tracking with bounded frames."""
        model = self._ensure_loaded()
        prompt = ", ".join(classes) if classes and not prompt_free else "object"

        cap = cv2.VideoCapture(str(video_path))
        try:
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 0.0 or math.isnan(fps):
                fps = 30.0
        finally:
            cap.release()

        stream = model.predict(
            source=str(video_path),
            text=[prompt],
            conf=conf,
            vid_stride=max(1, stride),
            stream=True,
            verbose=False,
        )
        for idx, res in enumerate(stream):
            if idx >= self.max_frames_per_chunk:
                break
            frame_idx = idx * max(1, stride)
            det = sv.Detections.from_ultralytics(res)
            if len(det) > 0 and det.tracker_id is None:
                det.tracker_id = np.arange(1, len(det) + 1, dtype=np.int32)
            det.mask = None
            det = ensure_class_names(det, [prompt] * len(det))
            yield FrameDetections(
                frame_idx=frame_idx,
                timestamp_s=round(frame_idx / fps, 4),
                frame_bgr=res.orig_img,
                detections=det,
            )

    def unload(self) -> None:
        self._predictor = None
        release_gpu_memory()
