"""Deterministic spatial counters for straight lines, freehand curves, and polygons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import supervision as sv
from shapely.geometry import LineString, MultiPoint, Point

from pratima.geometry.coordinates import scale_shape_to_pixels
from pratima.schemas import DirectionFilter, DrawnShape, ShapeStats

ScreenDirection = Literal["left", "right", "up", "down", "stationary"]


@dataclass(frozen=True)
class GeometryEvent:
    """Single spatial crossing or zone dwell event emitted by GeometryEngine."""

    frame_idx: int
    timestamp_s: float
    tracker_id: int
    base_class: str
    shape_id: str
    event_type: Literal["cross_in", "cross_out", "enter", "exit", "end_of_video_inside"]
    screen_direction: ScreenDirection
    dwell_s: float | None = None


def compute_screen_direction(
    prev_xy: tuple[float, float], curr_xy: tuple[float, float]
) -> ScreenDirection:
    """Classify dominant screen-space motion vector between two anchor positions."""
    dx = curr_xy[0] - prev_xy[0]
    dy = curr_xy[1] - prev_xy[1]
    if abs(dx) < 1.5 and abs(dy) < 1.5:
        return "stationary"
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def _anchor_bottom_center(xyxy: np.ndarray) -> tuple[float, float]:
    return (float((xyxy[0] + xyxy[2]) * 0.5), float(xyxy[3]))


class FreehandLineCounter:
    """Polyline/freehand crossing counter using local segment normals and cooldown debounce."""

    def __init__(
        self,
        shape_id: str,
        pixel_points: np.ndarray,
        cooldown_frames: int = 3,
        simplify_tolerance: float = 2.0,
    ) -> None:
        self.shape_id = shape_id
        self.cooldown_frames = cooldown_frames
        self.in_count = 0
        self.out_count = 0

        deduped: list[tuple[float, float]] = []
        for pt in pixel_points:
            cand = (float(pt[0]), float(pt[1]))
            if not deduped or (
                abs(cand[0] - deduped[-1][0]) > 1e-3 or abs(cand[1] - deduped[-1][1]) > 1e-3
            ):
                deduped.append(cand)
        if len(deduped) < 2:
            raise ValueError(f"Freehand line {shape_id} requires at least 2 distinct points.")

        raw_line = LineString(deduped)
        simplified = raw_line.simplify(simplify_tolerance, preserve_topology=True)
        coords = list(simplified.coords) if len(simplified.coords) >= 2 else deduped
        self.line = LineString(coords)
        self._segments: list[tuple[tuple[float, float], tuple[float, float]]] = [
            (coords[i], coords[i + 1]) for i in range(len(coords) - 1)
        ]
        self._last_cross_frame: dict[int, int] = {}

    def _local_normal_sign(
        self, prev_xy: tuple[float, float], curr_xy: tuple[float, float], hit: Point
    ) -> str:
        """Compute cross product relative to the closest polyline segment normal."""
        best_seg = self._segments[0]
        best_dist = float("inf")
        for a, b in self._segments:
            seg = LineString([a, b])
            d = seg.distance(hit)
            if d < best_dist:
                best_dist = d
                best_seg = (a, b)

        ax, ay = best_seg[0]
        bx, by = best_seg[1]
        sx, sy = bx - ax, by - ay
        mx, my = curr_xy[0] - prev_xy[0], curr_xy[1] - prev_xy[1]
        cross = sx * my - sy * mx
        return "cross_in" if cross >= 0 else "cross_out"

    @staticmethod
    def _extract_hit_point(geom: object) -> Point | None:
        if isinstance(geom, Point):
            return geom
        if isinstance(geom, MultiPoint) and len(geom.geoms) > 0:
            return geom.geoms[0]
        if isinstance(geom, LineString) and not geom.is_empty:
            coords = list(geom.coords)
            return Point(coords[0])
        if hasattr(geom, "geoms"):
            for sub in geom.geoms:
                pt = FreehandLineCounter._extract_hit_point(sub)
                if pt is not None:
                    return pt
        return None

    def update(
        self,
        frame_idx: int,
        prev_anchors: dict[int, tuple[float, float]],
        curr_anchors: dict[int, tuple[float, float]],
    ) -> dict[int, Literal["cross_in", "cross_out"]]:
        """Check trajectory segments against the freehand curve."""
        crossings: dict[int, Literal["cross_in", "cross_out"]] = {}
        for tid, curr_xy in curr_anchors.items():
            prev_xy = prev_anchors.get(tid)
            if prev_xy is None:
                continue
            if abs(curr_xy[0] - prev_xy[0]) < 1e-4 and abs(curr_xy[1] - prev_xy[1]) < 1e-4:
                continue
            last_f = self._last_cross_frame.get(tid, -10_000)
            if frame_idx - last_f < self.cooldown_frames:
                continue

            traj = LineString([prev_xy, curr_xy])
            if not self.line.intersects(traj):
                continue

            hit_geom = self.line.intersection(traj)
            hit_pt = self._extract_hit_point(hit_geom)
            if hit_pt is None:
                continue

            direction = self._local_normal_sign(prev_xy, curr_xy, hit_pt)
            self._last_cross_frame[tid] = frame_idx
            if direction == "cross_in":
                self.in_count += 1
                crossings[tid] = "cross_in"
            else:
                self.out_count += 1
                crossings[tid] = "cross_out"
        return crossings


class ZoneStateTracker:
    """Tracks per-ID entry, exit, and dwell duration for PolygonZone shapes."""

    def __init__(
        self,
        shape_id: str,
        shape_type: Literal["polygon", "rect", "circle"],
        polygon_px: np.ndarray,
        exit_grace_frames: int = 3,
    ) -> None:
        self.shape_id = shape_id
        self.shape_type = shape_type
        self.polygon_px = polygon_px
        self.exit_grace_frames = exit_grace_frames
        self.zone = sv.PolygonZone(
            polygon=polygon_px,
            triggering_anchors=[sv.Position.BOTTOM_CENTER],
        )
        self.in_count = 0
        self.out_count = 0
        self.current_count = 0
        self._entered_info: dict[int, tuple[float, str]] = {}
        self._absent_streak: dict[int, int] = {}
        self._dwell_durations: list[float] = []

    def update(
        self,
        frame_idx: int,
        timestamp_s: float,
        detections: sv.Detections,
        screen_dirs: dict[int, ScreenDirection],
    ) -> list[GeometryEvent]:
        events: list[GeometryEvent] = []
        inside_mask = (
            self.zone.trigger(detections=detections)
            if len(detections) > 0
            else np.asarray([], dtype=bool)
        )
        self.current_count = int(np.sum(inside_mask)) if len(inside_mask) > 0 else 0

        class_names = detections.data.get("class_name", [])
        currently_inside: set[int] = set()
        detected_tids: set[int] = set()

        if len(detections) > 0 and detections.tracker_id is not None:
            for idx, tid_raw in enumerate(detections.tracker_id):
                tid = int(tid_raw)
                if tid < 0:
                    continue
                detected_tids.add(tid)
                is_in = bool(inside_mask[idx])
                cls_name = str(class_names[idx]) if idx < len(class_names) else "object"
                s_dir = screen_dirs.get(tid, "stationary")

                if is_in:
                    currently_inside.add(tid)
                    self._absent_streak[tid] = 0
                    if tid not in self._entered_info:
                        self._entered_info[tid] = (timestamp_s, cls_name)
                        self.in_count += 1
                        events.append(
                            GeometryEvent(
                                frame_idx=frame_idx,
                                timestamp_s=timestamp_s,
                                tracker_id=tid,
                                base_class=cls_name,
                                shape_id=self.shape_id,
                                event_type="enter",
                                screen_direction=s_dir,
                                dwell_s=0.0,
                            )
                        )

        missing = [tid for tid in list(self._entered_info) if tid not in currently_inside]
        for tid in missing:
            # Explicit out-of-zone detection exits immediately; occluded/missing tracks wait grace frames
            if tid not in detected_tids:
                streak = self._absent_streak.get(tid, 0) + 1
                self._absent_streak[tid] = streak
                if streak < self.exit_grace_frames:
                    continue
            self._absent_streak.pop(tid, None)
            enter_ts, cls_name = self._entered_info.pop(tid)
            dwell = max(0.0, timestamp_s - enter_ts)
            self._dwell_durations.append(dwell)
            self.out_count += 1
            events.append(
                GeometryEvent(
                    frame_idx=frame_idx,
                    timestamp_s=timestamp_s,
                    tracker_id=tid,
                    base_class=cls_name,
                    shape_id=self.shape_id,
                    event_type="exit",
                    screen_direction=screen_dirs.get(tid, "stationary"),
                    dwell_s=dwell,
                )
            )
        return events

    def flush_end_of_video(self, frame_idx: int, timestamp_s: float) -> list[GeometryEvent]:
        """Emit end_of_video_inside events so open dwells are never dropped."""
        events: list[GeometryEvent] = []
        for tid, (enter_ts, cls_name) in list(self._entered_info.items()):
            dwell = max(0.0, timestamp_s - enter_ts)
            self._dwell_durations.append(dwell)
            events.append(
                GeometryEvent(
                    frame_idx=frame_idx,
                    timestamp_s=timestamp_s,
                    tracker_id=tid,
                    base_class=cls_name,
                    shape_id=self.shape_id,
                    event_type="end_of_video_inside",
                    screen_direction="stationary",
                    dwell_s=dwell,
                )
            )
        self._entered_info.clear()
        return events

    def stats(self) -> ShapeStats:
        avg_d = (
            float(sum(self._dwell_durations) / len(self._dwell_durations))
            if self._dwell_durations
            else 0.0
        )
        max_d = float(max(self._dwell_durations)) if self._dwell_durations else 0.0
        return ShapeStats(
            shape_id=self.shape_id,
            shape_type=self.shape_type,
            in_count=self.in_count,
            out_count=self.out_count,
            current_count=self.current_count,
            total_crossings=self.in_count + self.out_count,
            avg_dwell_s=round(avg_d, 2),
            max_dwell_s=round(max_d, 2),
        )


class GeometryEngine:
    """Evaluates all drawn lines, curves, and polygon zones over tracked detections."""

    def __init__(
        self,
        shapes: list[DrawnShape],
        frame_w: int,
        frame_h: int,
        minimum_crossing_threshold: int = 2,
    ) -> None:
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.shapes = shapes
        self._prev_anchors: dict[int, tuple[float, float]] = {}

        self._line_zones: dict[str, tuple[sv.LineZone, np.ndarray]] = {}
        self._freehand_lines: dict[str, tuple[FreehandLineCounter, np.ndarray]] = {}
        self._polygon_zones: dict[str, ZoneStateTracker] = {}
        self._filtered_in: dict[str, int] = {s.id: 0 for s in shapes}
        self._filtered_out: dict[str, int] = {s.id: 0 for s in shapes}

        for shape in shapes:
            px_pts = scale_shape_to_pixels(shape, frame_w, frame_h)
            if shape.type == "line":
                zone = sv.LineZone(
                    start=sv.Point(x=int(px_pts[0][0]), y=int(px_pts[0][1])),
                    end=sv.Point(x=int(px_pts[1][0]), y=int(px_pts[1][1])),
                    triggering_anchors=[sv.Position.BOTTOM_CENTER],
                    minimum_crossing_threshold=minimum_crossing_threshold,
                )
                self._line_zones[shape.id] = (zone, px_pts)
            elif shape.type == "freehand":
                counter = FreehandLineCounter(shape_id=shape.id, pixel_points=px_pts)
                self._freehand_lines[shape.id] = (counter, px_pts)
            else:
                self._polygon_zones[shape.id] = ZoneStateTracker(
                    shape_id=shape.id,
                    shape_type=shape.type,
                    polygon_px=px_pts,
                )

    @staticmethod
    def _matches_direction(
        event_type: str, screen_dir: ScreenDirection, direction_filter: DirectionFilter
    ) -> bool:
        if direction_filter == "any":
            return True
        if direction_filter == "in":
            return event_type in {"cross_in", "enter"}
        if direction_filter == "out":
            return event_type in {"cross_out", "exit"}
        return screen_dir == direction_filter

    def step(
        self,
        frame_idx: int,
        timestamp_s: float,
        detections: sv.Detections,
        allowed_track_ids: set[int] | None = None,
        direction_filter: DirectionFilter = "any",
    ) -> list[GeometryEvent]:
        """Process one frame's tracked detections and emit GeometryEvents."""
        if len(detections) > 0 and detections.tracker_id is not None:
            valid = detections.tracker_id >= 0
            if allowed_track_ids is not None:
                valid = valid & np.array(
                    [int(t) in allowed_track_ids for t in detections.tracker_id], dtype=bool
                )
            detections = detections[valid]
        else:
            detections = sv.Detections.empty()

        curr_anchors: dict[int, tuple[float, float]] = {}
        screen_dirs: dict[int, ScreenDirection] = {}
        class_by_tid: dict[int, str] = {}
        class_names = detections.data.get("class_name", [])

        if len(detections) > 0 and detections.tracker_id is not None:
            for idx, tid_raw in enumerate(detections.tracker_id):
                tid = int(tid_raw)
                xy = _anchor_bottom_center(detections.xyxy[idx])
                curr_anchors[tid] = xy
                prev_xy = self._prev_anchors.get(tid)
                screen_dirs[tid] = (
                    compute_screen_direction(prev_xy, xy) if prev_xy else "stationary"
                )
                class_by_tid[tid] = str(class_names[idx]) if idx < len(class_names) else "object"

        events: list[GeometryEvent] = []

        if len(detections) > 0 and detections.tracker_id is not None:
            for shape_id, (line_zone, _) in self._line_zones.items():
                crossed_in, crossed_out = line_zone.trigger(detections=detections)
                for idx, tid_raw in enumerate(detections.tracker_id):
                    tid = int(tid_raw)
                    s_dir = screen_dirs.get(tid, "stationary")
                    cls_name = class_by_tid.get(tid, "object")
                    if crossed_in[idx] and self._matches_direction(
                        "cross_in", s_dir, direction_filter
                    ):
                        self._filtered_in[shape_id] = self._filtered_in.get(shape_id, 0) + 1
                        events.append(
                            GeometryEvent(
                                frame_idx=frame_idx,
                                timestamp_s=timestamp_s,
                                tracker_id=tid,
                                base_class=cls_name,
                                shape_id=shape_id,
                                event_type="cross_in",
                                screen_direction=s_dir,
                            )
                        )
                    if crossed_out[idx] and self._matches_direction(
                        "cross_out", s_dir, direction_filter
                    ):
                        self._filtered_out[shape_id] = self._filtered_out.get(shape_id, 0) + 1
                        events.append(
                            GeometryEvent(
                                frame_idx=frame_idx,
                                timestamp_s=timestamp_s,
                                tracker_id=tid,
                                base_class=cls_name,
                                shape_id=shape_id,
                                event_type="cross_out",
                                screen_direction=s_dir,
                            )
                        )

            for shape_id, (fh_counter, _) in self._freehand_lines.items():
                crossings = fh_counter.update(frame_idx, self._prev_anchors, curr_anchors)
                for tid, ev_type in crossings.items():
                    s_dir = screen_dirs.get(tid, "stationary")
                    if self._matches_direction(ev_type, s_dir, direction_filter):
                        if ev_type == "cross_in":
                            self._filtered_in[shape_id] = self._filtered_in.get(shape_id, 0) + 1
                        else:
                            self._filtered_out[shape_id] = self._filtered_out.get(shape_id, 0) + 1
                        events.append(
                            GeometryEvent(
                                frame_idx=frame_idx,
                                timestamp_s=timestamp_s,
                                tracker_id=tid,
                                base_class=class_by_tid.get(tid, "object"),
                                shape_id=shape_id,
                                event_type=ev_type,
                                screen_direction=s_dir,
                            )
                        )

        for shape_id, tracker in self._polygon_zones.items():
            poly_events = tracker.update(frame_idx, timestamp_s, detections, screen_dirs)
            for ev in poly_events:
                if self._matches_direction(ev.event_type, ev.screen_direction, direction_filter):
                    if ev.event_type == "enter":
                        self._filtered_in[shape_id] = self._filtered_in.get(shape_id, 0) + 1
                    elif ev.event_type == "exit":
                        self._filtered_out[shape_id] = self._filtered_out.get(shape_id, 0) + 1
                    events.append(ev)

        self._prev_anchors.update(curr_anchors)
        return events

    def finalize(self, last_frame_idx: int, last_timestamp_s: float) -> list[GeometryEvent]:
        """Flush any open zone dwells at end of video."""
        flushed: list[GeometryEvent] = []
        for tracker in self._polygon_zones.values():
            flushed.extend(tracker.flush_end_of_video(last_frame_idx, last_timestamp_s))
        return flushed

    def annotate(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Draw lines, freehand curves, and polygons onto frame_bgr."""
        out = frame_bgr.copy()
        for shape_id, (_, px_pts) in self._line_zones.items():
            p1 = (int(px_pts[0][0]), int(px_pts[0][1]))
            p2 = (int(px_pts[1][0]), int(px_pts[1][1]))
            cv2.line(out, p1, p2, (0, 220, 120), 3)
            in_c = self._filtered_in.get(shape_id, 0)
            out_c = self._filtered_out.get(shape_id, 0)
            cv2.putText(
                out,
                f"{shape_id}: in={in_c} out={out_c}",
                (p1[0], max(24, p1[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 220, 120),
                2,
            )

        for shape_id, (_, px_pts) in self._freehand_lines.items():
            cv2.polylines(out, [px_pts.reshape(-1, 1, 2)], False, (255, 190, 0), 3)
            p0 = (int(px_pts[0][0]), int(px_pts[0][1]))
            in_c = self._filtered_in.get(shape_id, 0)
            out_c = self._filtered_out.get(shape_id, 0)
            cv2.putText(
                out,
                f"{shape_id}: in={in_c} out={out_c}",
                (p0[0], max(24, p0[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 190, 0),
                2,
            )

        for shape_id, tracker in self._polygon_zones.items():
            cv2.polylines(out, [tracker.polygon_px.reshape(-1, 1, 2)], True, (70, 140, 255), 3)
            p0 = (int(tracker.polygon_px[0][0]), int(tracker.polygon_px[0][1]))
            in_c = self._filtered_in.get(shape_id, 0)
            cv2.putText(
                out,
                f"{shape_id}: now={tracker.current_count} in={in_c}",
                (p0[0], max(24, p0[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (70, 140, 255),
                2,
            )
        return out

    def get_stats(self) -> list[ShapeStats]:
        """Collect current filtered stats across all shapes."""
        stats: list[ShapeStats] = []
        for shape_id in self._line_zones:
            in_c = self._filtered_in.get(shape_id, 0)
            out_c = self._filtered_out.get(shape_id, 0)
            stats.append(
                ShapeStats(
                    shape_id=shape_id,
                    shape_type="line",
                    in_count=in_c,
                    out_count=out_c,
                    total_crossings=in_c + out_c,
                )
            )
        for shape_id in self._freehand_lines:
            in_c = self._filtered_in.get(shape_id, 0)
            out_c = self._filtered_out.get(shape_id, 0)
            stats.append(
                ShapeStats(
                    shape_id=shape_id,
                    shape_type="freehand",
                    in_count=in_c,
                    out_count=out_c,
                    total_crossings=in_c + out_c,
                )
            )
        for shape_id, tracker in self._polygon_zones.items():
            st_obj = tracker.stats()
            in_c = self._filtered_in.get(shape_id, 0)
            out_c = self._filtered_out.get(shape_id, 0)
            st_obj.in_count = in_c
            st_obj.out_count = out_c
            st_obj.total_crossings = in_c + out_c
            stats.append(st_obj)
        return stats
