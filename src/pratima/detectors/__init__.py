"""Swappable vision detector & tracker backends."""

from pratima.detectors.base import BaseVisionBackend, FrameDetections, ModelManager
from pratima.detectors.grounding_dino_backend import GroundingDINOBackend
from pratima.detectors.motion_fallback import MotionFallbackBackend
from pratima.detectors.sam31_backend import SAM31Backend
from pratima.detectors.yolo_dml_backend import YOLODmlBackend
from pratima.detectors.yoloe_backend import YOLOEBackend

__all__ = [
    "BaseVisionBackend",
    "FrameDetections",
    "GroundingDINOBackend",
    "ModelManager",
    "MotionFallbackBackend",
    "SAM31Backend",
    "YOLODmlBackend",
    "YOLOEBackend",
]
