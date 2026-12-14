"""YOLOE-26s-seg and prompt-free YOLOE-26s-seg-pf backend via Ultralytics."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from pratima.detectors.base import (
    FrameDetections,
    create_tracker,
    ensure_class_names,
    release_gpu_memory,
    update_tracker,
)
from pratima.schemas import TrackerChoice


class YOLOEBackend:
    """Real-time open-vocabulary and prompt-free segmenter/detector for Tier 1 & Tier 2."""

    def __init__(
        self,
        device: str = "cpu",
        weights_dir: Path | str = "weights",
        use_prompt_free: bool = False,
    ) -> None:
        self.device = device
        self.weights_dir = Path(weights_dir)
        self._default_prompt_free = use_prompt_free
        self._loaded_pf = use_prompt_free
        self.name = "yoloe_pf" if use_prompt_free else "yoloe"
        self._model: object | None = None
        self._active_classes: tuple[str, ...] = ()

    def _model_path(self, prompt_free: bool) -> str:
        filename = "yoloe-26s-seg-pf.pt" if prompt_free else "yoloe-26s-seg.pt"
        local_candidate = self.weights_dir / filename
        return str(local_candidate) if local_candidate.is_file() else filename

    def _ensure_loaded(self, classes: list[str], prompt_free: bool) -> object:
        want_pf = bool(prompt_free or self._default_prompt_free or not classes)
        if self._model is not None and want_pf != self._loaded_pf:
            self.unload()

        self._loaded_pf = want_pf
        self.name = "yoloe_pf" if want_pf else "yoloe"

        if self._model is None:
            from ultralytics import YOLOE

            self._model = YOLOE(self._model_path(want_pf))

        if not want_pf and classes:
            key = tuple(c.strip().lower() for c in classes if c.strip())
            if key and key != self._active_classes:
                self._model.set_classes(list(key))  # type: ignore[attr-defined]
                self._active_classes = key
        return self._model

    @staticmethod
    def _to_detections(result: object) -> sv.Detections:
        det = sv.Detections.from_ultralytics(result)
        names_map = getattr(result, "names", {}) or {}
        if len(det) > 0 and det.class_id is not None:
            labels = [str(names_map.get(int(cid), f"class_{int(cid)}")) for cid in det.class_id]
        else:
            labels = []
        return ensure_class_names(det, labels)

    def detect_image(
        self,
        image_bgr: np.ndarray,
        classes: list[str],
        conf: float = 0.25,
        prompt_free: bool = False,
    ) -> sv.Detections:
        model = self._ensure_loaded(classes, prompt_free)
        predict_kwargs: dict[str, object] = {
            "source": image_bgr,
            "conf": conf,
            "imgsz": 640,
            "device": self.device,
            "verbose": False,
        }
        if self.device.startswith("cuda"):
            predict_kwargs["half"] = True
        results = model.predict(**predict_kwargs)  # type: ignore[attr-defined]
        return self._to_detections(results[0])

    def track_video(
        self,
        video_path: Path,
        classes: list[str],
        conf: float = 0.25,
        stride: int = 1,
        tracker_type: TrackerChoice = "bytetrack",
        prompt_free: bool = False,
    ) -> Iterator[FrameDetections]:
        model = self._ensure_loaded(classes, prompt_free)
        use_half = self.device.startswith("cuda")

        cap = cv2.VideoCapture(str(video_path))
        try:
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 0.0 or math.isnan(fps):
                fps = 30.0
            eff_fps = max(1.0, fps / max(1, stride))
            tracker = create_tracker(tracker_type, eff_fps, conf=conf)

            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame_idx % stride == 0:
                    predict_kwargs: dict[str, object] = {
                        "source": frame,
                        "conf": conf,
                        "imgsz": 640,
                        "device": self.device,
                        "verbose": False,
                    }
                    if use_half:
                        predict_kwargs["half"] = True
                    results = model.predict(**predict_kwargs)  # type: ignore[attr-defined]
                    det = self._to_detections(results[0])
                    det.mask = None  # Free per-frame mask tensor immediately for 4 GB VRAM safety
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
        self._active_classes = ()
        release_gpu_memory()
