"""Oriented frame readers and normalized [0, 1] <-> pixel coordinate utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from pratima.schemas import DrawnShape, NormalizedPoint


def read_oriented_image(image_path: Path | str) -> np.ndarray:
    """Read an image applying EXIF orientation and returning BGR uint8 ndarray."""
    with Image.open(image_path) as img:
        oriented = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.asarray(oriented, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def read_oriented_first_frame(video_path: Path | str) -> tuple[np.ndarray, float, int, int]:
    """Read the first video frame (BGR), fps, width, and height deterministically."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Could not read first frame from video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0.0 or math.isnan(fps):
            fps = 30.0
        height, width = frame.shape[:2]
        return frame, fps, int(width), int(height)
    finally:
        cap.release()


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _apply_konva_transform(
    pts: list[tuple[float, float]], obj: dict[str, Any]
) -> list[tuple[float, float]]:
    """Apply Konva node affine transforms (x, y, scaleX, scaleY, rotation) to local points."""
    tx = float(obj.get("x", 0.0) or 0.0)
    ty = float(obj.get("y", 0.0) or 0.0)
    sx = float(obj.get("scaleX", 1.0) or 1.0)
    sy = float(obj.get("scaleY", 1.0) or 1.0)
    rot_deg = float(obj.get("rotation", 0.0) or 0.0)
    rad = math.radians(rot_deg)
    cos_r = math.cos(rad)
    sin_r = math.sin(rad)

    transformed: list[tuple[float, float]] = []
    for px, py in pts:
        lx, ly = px * sx, py * sy
        rx = lx * cos_r - ly * sin_r + tx
        ry = lx * sin_r + ly * cos_r + ty
        transformed.append((rx, ry))
    return transformed


def konva_objects_to_shapes(
    konva_data: dict[str, Any] | list[dict[str, Any]] | None,
    canvas_w: int,
    canvas_h: int,
) -> list[DrawnShape]:
    """Convert Konva canvas JSON objects into normalized DrawnShape instances."""
    if not konva_data or canvas_w <= 0 or canvas_h <= 0:
        return []

    if isinstance(konva_data, dict):
        objects = konva_data.get("objects") or konva_data.get("children") or []
    else:
        objects = konva_data

    shapes: list[DrawnShape] = []
    for idx, obj in enumerate(objects):
        if not isinstance(obj, dict):
            continue
        raw_type = str(obj.get("type") or obj.get("className") or "").lower()
        shape_id = str(obj.get("id") or f"shape_{idx + 1}")
        label = obj.get("label") or obj.get("name")

        if raw_type in {"line", "arrow"}:
            flat = obj.get("points") or []
            if len(flat) < 4:
                continue
            local_pts = [(float(flat[i]), float(flat[i + 1])) for i in range(0, len(flat) - 1, 2)]
            world_pts = _apply_konva_transform(local_pts, obj)
            shape_type = "line" if len(world_pts) == 2 else "freehand"
            norm_pts = [
                NormalizedPoint(x=_clamp01(x / canvas_w), y=_clamp01(y / canvas_h))
                for x, y in world_pts
            ]
            shapes.append(DrawnShape(id=shape_id, type=shape_type, points=norm_pts, label=label))

        elif raw_type in {"freedraw", "freehand", "path"}:
            flat = obj.get("points") or []
            if len(flat) < 4:
                continue
            local_pts = [(float(flat[i]), float(flat[i + 1])) for i in range(0, len(flat) - 1, 2)]
            world_pts = _apply_konva_transform(local_pts, obj)
            norm_pts = [
                NormalizedPoint(x=_clamp01(x / canvas_w), y=_clamp01(y / canvas_h))
                for x, y in world_pts
            ]
            shapes.append(DrawnShape(id=shape_id, type="freehand", points=norm_pts, label=label))

        elif raw_type in {"rect", "rectangle"}:
            w = float(obj.get("width", 0.0) or 0.0)
            h = float(obj.get("height", 0.0) or 0.0)
            if abs(w) < 1.0 or abs(h) < 1.0:
                continue
            local_pts = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
            world_pts = _apply_konva_transform(local_pts, obj)
            norm_pts = [
                NormalizedPoint(x=_clamp01(x / canvas_w), y=_clamp01(y / canvas_h))
                for x, y in world_pts
            ]
            shapes.append(DrawnShape(id=shape_id, type="rect", points=norm_pts, label=label))

        elif raw_type == "circle":
            r = float(obj.get("radius", 0.0) or 0.0)
            if r < 1.0:
                continue
            steps = 32
            local_pts = [
                (r * math.cos(2.0 * math.pi * k / steps), r * math.sin(2.0 * math.pi * k / steps))
                for k in range(steps)
            ]
            world_pts = _apply_konva_transform(local_pts, obj)
            norm_pts = [
                NormalizedPoint(x=_clamp01(x / canvas_w), y=_clamp01(y / canvas_h))
                for x, y in world_pts
            ]
            shapes.append(DrawnShape(id=shape_id, type="circle", points=norm_pts, label=label))

        elif raw_type in {"polygon", "poly"}:
            flat = obj.get("points") or []
            if len(flat) < 6:
                continue
            local_pts = [(float(flat[i]), float(flat[i + 1])) for i in range(0, len(flat) - 1, 2)]
            world_pts = _apply_konva_transform(local_pts, obj)
            norm_pts = [
                NormalizedPoint(x=_clamp01(x / canvas_w), y=_clamp01(y / canvas_h))
                for x, y in world_pts
            ]
            shapes.append(DrawnShape(id=shape_id, type="polygon", points=norm_pts, label=label))

    return shapes


def scale_shape_to_pixels(shape: DrawnShape, frame_w: int, frame_h: int) -> np.ndarray:
    """Scale a normalized DrawnShape into clamped int32 pixel coordinates (N, 2)."""
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError("Frame width and height must be positive.")

    pts = []
    for pt in shape.points:
        px = int(round(pt.x * (frame_w - 1)))
        py = int(round(pt.y * (frame_h - 1)))
        px = max(0, min(frame_w - 1, px))
        py = max(0, min(frame_h - 1, py))
        pts.append([px, py])
    return np.asarray(pts, dtype=np.int32)
