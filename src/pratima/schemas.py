"""Pydantic schemas for geometries, agentic actions, and tracked events."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

ShapeType = Literal["line", "polygon", "rect", "circle", "freehand"]
DirectionFilter = Literal["any", "in", "out", "left", "right", "up", "down"]
TrackerChoice = Literal["bytetrack", "botsort"]
BackendChoice = Literal["auto", "yoloe", "yoloe_pf", "grounding_dino", "sam31", "motion"]


class NormalizedPoint(BaseModel):
    """Point in normalized [0.0, 1.0] image coordinates."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class DrawnShape(BaseModel):
    """Canonical representation of any UI-drawn line, polygon, rect, circle, or freehand curve."""

    id: str = Field(min_length=1, max_length=64)
    type: ShapeType
    points: list[NormalizedPoint] = Field(default_factory=list)
    label: str | None = None

    @model_validator(mode="after")
    def validate_point_count(self) -> DrawnShape:
        if self.type == "line" and len(self.points) != 2:
            raise ValueError("Line shape must have exactly 2 normalized points.")
        if self.type in {"polygon", "rect", "circle"} and len(self.points) < 3:
            raise ValueError(f"{self.type} shape must have at least 3 polygon points.")
        if self.type == "freehand" and len(self.points) < 2:
            raise ValueError("Freehand shape must have at least 2 points.")
        return self


class DetectImageAction(BaseModel):
    """Agent action for single-image object detection/segmentation."""

    action: Literal["detect_image"] = "detect_image"
    classes: list[str] = Field(default_factory=list)
    prompt_free: bool = False
    attribute_filter: str | None = None
    shape_ids: list[str] = Field(default_factory=list)
    backend: BackendChoice = "auto"
    conf: float = Field(default=0.25, ge=0.05, le=0.95)


class TrackVideoAction(BaseModel):
    """Agent action for video tracking, line crossing, and zone analytics."""

    action: Literal["track_video"] = "track_video"
    classes: list[str] = Field(default_factory=list)
    prompt_free: bool = False
    attribute_filter: str | None = None
    direction_filter: DirectionFilter = "any"
    shape_ids: list[str] = Field(default_factory=list)
    tracker: TrackerChoice = "bytetrack"
    backend: BackendChoice = "auto"
    stride: int = Field(default=1, ge=1, le=10)
    conf: float = Field(default=0.25, ge=0.05, le=0.95)


class QueryEventsAction(BaseModel):
    """Agent action for read-only conversational analytics over past run events."""

    action: Literal["query_events"] = "query_events"
    question: str = Field(min_length=1)
    run_id: str | None = None


AgentAction = DetectImageAction | TrackVideoAction | QueryEventsAction


class ShapeStats(BaseModel):
    """Aggregated counts and dwell metrics for one shape in a run."""

    shape_id: str
    shape_type: ShapeType
    in_count: int = 0
    out_count: int = 0
    current_count: int = 0
    total_crossings: int = 0
    avg_dwell_s: float = 0.0
    max_dwell_s: float = 0.0


class RunSummary(BaseModel):
    """Summary returned by VisionPipeline after processing an image or video."""

    run_id: str
    media_type: Literal["image", "video"]
    backend_used: str
    tier_used: str
    total_unique_tracks: int = 0
    total_detections: int = 0
    frames_processed: int = 0
    elapsed_s: float = 0.0
    shape_stats: list[ShapeStats] = Field(default_factory=list)
    annotated_media_path: str | None = None
    csv_path: str | None = None
    db_path: str | None = None
    warnings: list[str] = Field(default_factory=list)
