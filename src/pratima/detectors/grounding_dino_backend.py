"""Grounding DINO Tiny (Apache-2.0) backend for nuanced phrase detection."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv
from PIL import Image

from pratima.detectors.base import (
    FrameDetections,
    create_tracker,
    ensure_class_names,
    release_gpu_memory,
    update_tracker,
)
from pratima.schemas import TrackerChoice


class GroundingDINOBackend:
    """Zero-shot phrase-rich detector using IDEA-Research/grounding-dino-tiny."""

    MODEL_ID = "IDEA-Research/grounding-dino-tiny"

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.name = "grounding_dino"
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is None or self._processor is None:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self._processor = AutoProcessor.from_pretrained(self.MODEL_ID)
            self._model = (
                AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.MODEL_ID, torch_dtype=dtype
                )
                .to(self.device)
                .eval()
            )
        return self._processor, self._model

    @staticmethod
    def _format_prompt(classes: list[str]) -> str:
        cleaned = [c.strip().lower().rstrip(".") for c in classes if c.strip()]
        if not cleaned:
            cleaned = ["object", "person", "vehicle"]
        return " . ".join(cleaned) + " ."

    def detect_image(
        self,
        image_bgr: np.ndarray,
        classes: list[str],
        conf: float = 0.25,
        prompt_free: bool = False,
    ) -> sv.Detections:
        import torch

        processor, model = self._ensure_loaded()
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        prompt = self._format_prompt([] if prompt_free else classes)

        inputs = processor(images=pil_img, text=prompt, return_tensors="pt").to(self.device)
        if self.device.startswith("cuda"):
            for k, v in list(inputs.items()):
                if torch.is_floating_point(v):
                    inputs[k] = v.to(torch.float16)

        with torch.inference_mode():
            outputs = model(**inputs)

        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=conf,
            text_threshold=conf,
            target_sizes=[(pil_img.height, pil_img.width)],
        )[0]

        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        labels = [str(lbl).strip() for lbl in results.get("labels", [])]

        if len(boxes) == 0:
            return ensure_class_names(sv.Detections.empty(), [])

        class_map = {c.strip().lower(): i for i, c in enumerate(classes) if c.strip()}
        class_ids = np.asarray([class_map.get(lbl.lower(), 0) for lbl in labels], dtype=np.int32)
        det = sv.Detections(
            xyxy=boxes.astype(np.float32),
            confidence=scores.astype(np.float32),
            class_id=class_ids,
        )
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
        cap = cv2.VideoCapture(str(video_path))
        try:
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 0.0 or math.isnan(fps):
                fps = 30.0
            tracker = create_tracker(tracker_type, max(1.0, fps / max(1, stride)), conf=conf)

            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame_idx % stride == 0:
                    det = self.detect_image(frame, classes, conf=conf, prompt_free=prompt_free)
                    tracked = update_tracker(tracker, det, frame)
                    yield FrameDetections(
                        frame_idx=frame_idx,
                        timestamp_s=round(frame_idx / fps, 4),
                        frame_bgr=frame,
                        detections=tracked,
                    )
                frame_idx += 1
        finally:
            cap.release()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()
