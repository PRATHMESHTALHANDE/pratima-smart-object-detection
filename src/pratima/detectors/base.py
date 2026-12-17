"""Base contracts, tracker factory, and VRAM-safe ModelManager."""

from __future__ import annotations

import gc
import importlib.util
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import supervision as sv

from pratima.schemas import TrackerChoice


@dataclass
class FrameDetections:
    """Unified output yielded per processed video frame across all backends."""

    frame_idx: int
    timestamp_s: float
    frame_bgr: np.ndarray
    detections: sv.Detections


class BaseVisionBackend(Protocol):
    """Unified contract for image detection and tracked video inference."""

    name: str

    def detect_image(
        self,
        image_bgr: np.ndarray,
        classes: list[str],
        conf: float = 0.25,
        prompt_free: bool = False,
    ) -> sv.Detections: ...

    def track_video(
        self,
        video_path: Path,
        classes: list[str],
        conf: float = 0.25,
        stride: int = 1,
        tracker_type: TrackerChoice = "bytetrack",
        prompt_free: bool = False,
    ) -> Iterator[FrameDetections]: ...

    def unload(self) -> None: ...


def ensure_class_names(detections: sv.Detections, class_names: list[str]) -> sv.Detections:
    """Attach normalized string class names to detections.data['class_name']."""
    if len(detections) == 0:
        detections.data["class_name"] = np.asarray([], dtype=object)
        return detections
    detections.data["class_name"] = np.asarray([str(c) for c in class_names], dtype=object)
    return detections


def release_gpu_memory() -> None:
    """Trigger Python GC and CUDA cache flush when torch is installed."""
    gc.collect()
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except OSError:
            pass


def create_tracker(
    tracker_type: TrackerChoice, frame_rate: float, conf: float = 0.25, stride: int = 1
) -> Any:
    """Instantiate a tracker from roboflow/trackers aligned with detector conf and stride."""
    import trackers

    fps = max(1, int(round(frame_rate)))
    act_thresh = max(0.15, min(0.55, conf))
    high_thresh = max(act_thresh + 0.05, min(0.65, conf + 0.10))
    min_frames = 1 if stride > 1 else 3
    lost_buffer = max(30, fps * 3)

    if tracker_type == "botsort" and hasattr(trackers, "BoTSORTTracker"):
        try:
            return trackers.BoTSORTTracker(
                lost_track_buffer=lost_buffer,
                frame_rate=fps,
                track_activation_threshold=act_thresh,
                high_conf_det_threshold=high_thresh,
                minimum_consecutive_frames=min_frames,
            )
        except TypeError:
            return trackers.BoTSORTTracker()

    if hasattr(trackers, "ByteTrackTracker"):
        try:
            return trackers.ByteTrackTracker(
                lost_track_buffer=lost_buffer,
                frame_rate=fps,
                track_activation_threshold=act_thresh,
                high_conf_det_threshold=high_thresh,
                minimum_consecutive_frames=min_frames,
            )
        except TypeError:
            return trackers.ByteTrackTracker()

    return sv.ByteTrack(frame_rate=fps)


def update_tracker(tracker: Any, detections: sv.Detections, frame_bgr: np.ndarray) -> sv.Detections:
    """Call tracker uniformly, preserve class_name, and drop unactivated (tracker_id < 0) rows."""
    if len(detections) == 0:
        return ensure_class_names(sv.Detections.empty(), [])

    saved_names = detections.data.get("class_name")
    if hasattr(tracker, "update"):
        tracker_name = type(tracker).__name__.lower()
        if "botsort" in tracker_name:
            tracked = tracker.update(detections, frame=frame_bgr)
        else:
            tracked = tracker.update(detections)
    else:
        tracked = tracker.update_with_detections(detections)

    if len(tracked) == 0:
        return ensure_class_names(tracked, [])

    if "class_name" not in tracked.data and saved_names is not None:
        if len(saved_names) == len(tracked):
            tracked.data["class_name"] = saved_names
        elif len(detections.xyxy) > 0:
            # Match each tracked box to closest input detection by IoU/center distance
            matched_names: list[str] = []
            in_centers = (detections.xyxy[:, :2] + detections.xyxy[:, 2:4]) * 0.5
            for box in tracked.xyxy:
                tc = (box[:2] + box[2:4]) * 0.5
                dists = np.linalg.norm(in_centers - tc, axis=1)
                best = int(np.argmin(dists))
                matched_names.append(str(saved_names[best]))
            tracked.data["class_name"] = np.asarray(matched_names, dtype=object)

    if tracked.tracker_id is not None:
        valid_mask = tracked.tracker_id >= 0
        if not bool(np.all(valid_mask)):
            tracked = tracked[valid_mask]
            if len(tracked) == 0:
                return ensure_class_names(tracked, [])
    return tracked


class ModelManager:
    """Ensures at most one heavy vision backend occupies GPU VRAM at a time."""

    def __init__(self) -> None:
        self._active: BaseVisionBackend | None = None

    @property
    def active_name(self) -> str | None:
        return self._active.name if self._active is not None else None

    def activate(self, backend: BaseVisionBackend) -> BaseVisionBackend:
        if self._active is not None and self._active.name != backend.name:
            self._active.unload()
            self._active = None
            release_gpu_memory()
        self._active = backend
        return backend

    def unload_all(self) -> None:
        if self._active is not None:
            self._active.unload()
            self._active = None
            release_gpu_memory()
