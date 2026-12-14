"""Spatial geometry normalization, line crossing, and polygon zone tracking."""

from pratima.geometry.coordinates import (
    konva_objects_to_shapes,
    read_oriented_first_frame,
    read_oriented_image,
    scale_shape_to_pixels,
)
from pratima.geometry.zones import (
    FreehandLineCounter,
    GeometryEngine,
    GeometryEvent,
    ZoneStateTracker,
)

__all__ = [
    "FreehandLineCounter",
    "GeometryEngine",
    "GeometryEvent",
    "ZoneStateTracker",
    "konva_objects_to_shapes",
    "read_oriented_first_frame",
    "read_oriented_image",
    "scale_shape_to_pixels",
]
