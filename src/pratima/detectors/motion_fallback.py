"""Class-agnostic OpenCV MOG2 motion fallback for fixed-camera unknown objects."""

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
    update_tracker,
)
from pratima.schemas import TrackerChoice


class MotionFallbackBackend:
    """Detects moving foreground blobs on fixed cameras when open-vocab classes miss."""

    def __init__(self, min_area_px: int = 450) -> None:
        self.min_area_px = min_area_px
        self.name = "motion"

    def detect_image(
        self,
        image_bgr: np.ndarray,
        classes: list[str],
        conf: float = 0.25,
        prompt_free: bool = False,
    ) -> sv.Detections:
        return ensure_class_names(sv.Detections.empty(), [])

    def track_video(
        self,
        video_path: Path,
        classes: list[str],
        conf: float = 0.25,
        stride: int = 1,
        tracker_type: TrackerChoice = "bytetrack",
        prompt_free: bool = False,
    ) -> Iterator[FrameDetections]:
        subtractor = cv2.createBackgroundSubtractorMOG2(
            history=250, varThreshold=32, detectShadows=True
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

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

                fg_mask = subtractor.apply(frame)
                if frame_idx % stride == 0:
                    _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
                    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
                    clean = cv2.dilate(clean, kernel, iterations=2)
                    contours, _ = cv2.findContours(
                        clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )

                    boxes = []
                    for cnt in contours:
                        if cv2.contourArea(cnt) < self.min_area_px:
                            continue
                        x, y, w, h = cv2.boundingRect(cnt)
                        boxes.append([x, y, x + w, y + h])

                    if boxes:
                        det = sv.Detections(
                            xyxy=np.asarray(boxes, dtype=np.float32),
                            confidence=np.full(len(boxes), 0.75, dtype=np.float32),
                            class_id=np.zeros(len(boxes), dtype=np.int32),
                        )
                        det = ensure_class_names(det, ["moving_object"] * len(boxes))
                        tracked = update_tracker(tracker, det, frame)
                    else:
                        tracked = ensure_class_names(sv.Detections.empty(), [])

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
        return None
