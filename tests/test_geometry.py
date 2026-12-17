"""Tests for coordinate normalization, straight lines, freehand curves, and polygon dwell."""

import numpy as np
import supervision as sv

from pratima.geometry.coordinates import konva_objects_to_shapes, scale_shape_to_pixels
from pratima.geometry.zones import GeometryEngine
from pratima.schemas import DrawnShape, NormalizedPoint


def _det(xyxy: list[list[float]], track_ids: list[int], classes: list[str]) -> sv.Detections:
    det = sv.Detections(
        xyxy=np.asarray(xyxy, dtype=np.float32),
        confidence=np.full(len(xyxy), 0.9, dtype=np.float32),
        class_id=np.zeros(len(xyxy), dtype=np.int32),
        tracker_id=np.asarray(track_ids, dtype=np.int32),
    )
    det.data["class_name"] = np.asarray(classes, dtype=object)
    return det


def test_konva_transform_and_scaling() -> None:
    konva_json = {
        "objects": [
            {
                "id": "l1",
                "type": "line",
                "x": 100,
                "y": 50,
                "scaleX": 2,
                "scaleY": 1,
                "points": [0, 0, 100, 0],
            },
            {"id": "c1", "type": "circle", "x": 200, "y": 150, "radius": 50},
        ]
    }
    shapes = konva_objects_to_shapes(konva_json, canvas_w=400, canvas_h=300)
    assert len(shapes) == 2
    assert shapes[0].type == "line"
    px = scale_shape_to_pixels(shapes[0], frame_w=1920, frame_h=1080)
    assert px.shape == (2, 2)
    assert 0 <= px[0][0] < 1920 and 0 <= px[1][0] < 1920
    assert shapes[1].type == "circle"
    assert len(shapes[1].points) == 32


def test_straight_line_and_freehand_crossing() -> None:
    straight = DrawnShape(
        id="line_1",
        type="line",
        points=[NormalizedPoint(x=0.5, y=0.0), NormalizedPoint(x=0.5, y=1.0)],
    )
    freehand = DrawnShape(
        id="curve_1",
        type="freehand",
        points=[
            NormalizedPoint(x=0.7, y=0.0),
            NormalizedPoint(x=0.75, y=0.5),
            NormalizedPoint(x=0.7, y=1.0),
        ],
    )
    engine = GeometryEngine(
        [straight, freehand], frame_w=1000, frame_h=1000, minimum_crossing_threshold=2
    )

    events = []
    xs = [300, 420, 560, 620, 780, 860]
    for idx, cx in enumerate(xs):
        dets = _det([[cx - 20, 400, cx + 20, 500]], [1], ["car"])
        events.extend(engine.step(idx, idx * 0.1, dets))

    stats = {s.shape_id: s for s in engine.get_stats()}
    assert stats["line_1"].total_crossings == 1
    assert stats["curve_1"].total_crossings == 1
    assert any(ev.screen_direction == "right" for ev in events)


def test_polygon_zone_enter_exit_and_eof_flush() -> None:
    poly = DrawnShape(
        id="zone_1",
        type="rect",
        points=[
            NormalizedPoint(x=0.2, y=0.2),
            NormalizedPoint(x=0.6, y=0.2),
            NormalizedPoint(x=0.6, y=0.6),
            NormalizedPoint(x=0.2, y=0.6),
        ],
    )
    engine = GeometryEngine([poly], frame_w=1000, frame_h=1000)

    # Track 1 enters at t=1.0, exits at t=3.0; Track 2 enters at t=2.0 and stays until EOF t=5.0
    frames = [
        (0, 0.0, [[50, 50, 90, 90]], [1]),
        (1, 1.0, [[350, 300, 400, 400]], [1]),
        (2, 2.0, [[350, 300, 400, 400], [360, 310, 410, 410]], [1, 2]),
        (3, 3.0, [[800, 800, 850, 850], [360, 310, 410, 410]], [1, 2]),
    ]
    events = []
    for fidx, ts, boxes, tids in frames:
        events.extend(engine.step(fidx, ts, _det(boxes, tids, ["person"] * len(tids))))
    events.extend(engine.finalize(last_frame_idx=4, last_timestamp_s=5.0))

    stats = engine.get_stats()[0]
    assert stats.in_count == 2
    assert stats.out_count == 1
    assert any(
        ev.event_type == "exit" and ev.tracker_id == 1 and ev.base_class == "person"
        for ev in events
    )
    assert any(
        ev.event_type == "end_of_video_inside"
        and ev.tracker_id == 2
        and ev.base_class == "person"
        and ev.dwell_s == 3.0
        for ev in events
    )


def test_empty_frame_triggers_zone_exit_and_direction_stats_align() -> None:
    poly = DrawnShape(
        id="zone_1",
        type="rect",
        points=[
            NormalizedPoint(x=0.1, y=0.1),
            NormalizedPoint(x=0.9, y=0.1),
            NormalizedPoint(x=0.9, y=0.9),
            NormalizedPoint(x=0.1, y=0.9),
        ],
    )
    engine = GeometryEngine([poly], frame_w=100, frame_h=100)
    ev1 = engine.step(0, 0.0, _det([[20, 20, 50, 50]], [1], ["dog"]))
    assert len(ev1) == 1 and ev1[0].event_type == "enter"

    # 1-frame dropout does not prematurely exit; 3 consecutive empty frames trigger exit
    assert engine.step(1, 1.0, sv.Detections.empty()) == []
    assert engine.step(2, 2.0, sv.Detections.empty()) == []
    ev2 = engine.step(3, 3.0, sv.Detections.empty())
    assert len(ev2) == 1 and ev2[0].event_type == "exit" and ev2[0].base_class == "dog"
    assert engine.get_stats()[0].current_count == 0
