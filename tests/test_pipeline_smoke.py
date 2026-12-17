"""End-to-end synthetic smoke test for VisionPipeline and accuracy evaluator."""

from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from pratima.detectors.base import ensure_class_names
from pratima.pipeline import VisionPipeline
from pratima.schemas import DetectImageAction, DrawnShape, NormalizedPoint, TrackVideoAction
from scripts.evaluate_accuracy import score_predictions


class _SyntheticTrackerBackend:
    """Deterministic test backend yielding one car crossing x=0.5 from left to right."""

    name = "synthetic"

    def detect_image(self, image_bgr, classes, conf=0.25, prompt_free=False):
        det = sv.Detections(
            xyxy=np.asarray([[40, 40, 120, 120]], dtype=np.float32),
            confidence=np.asarray([0.92], dtype=np.float32),
            class_id=np.asarray([0], dtype=np.int32),
        )
        return ensure_class_names(det, [classes[0] if classes else "cat"])

    def track_video(
        self, video_path, classes, conf=0.25, stride=1, tracker_type="bytetrack", prompt_free=False
    ):
        from pratima.detectors.base import FrameDetections

        cap = cv2.VideoCapture(str(video_path))
        try:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                cx = 40 + idx * 30
                det = sv.Detections(
                    xyxy=np.asarray([[cx - 20, 80, cx + 20, 140]], dtype=np.float32),
                    confidence=np.asarray([0.9], dtype=np.float32),
                    class_id=np.asarray([0], dtype=np.int32),
                    tracker_id=np.asarray([7], dtype=np.int32),
                )
                det = ensure_class_names(det, ["car"])
                yield FrameDetections(idx, idx / 10.0, frame, det)
                idx += 1
        finally:
            cap.release()

    def unload(self) -> None:
        return None


def test_pipeline_image_and_video_smoke(tmp_path: Path) -> None:
    img_path = tmp_path / "cat.png"
    cv2.imwrite(str(img_path), np.zeros((200, 200, 3), dtype=np.uint8))

    vid_path = tmp_path / "road_odd.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (321, 241))
    for _ in range(8):
        writer.write(np.zeros((241, 321, 3), dtype=np.uint8))
    writer.release()

    pipeline = VisionPipeline(
        output_dir=tmp_path / "outputs",
        custom_backends={"auto": _SyntheticTrackerBackend()},
    )
    img_res = pipeline.run_image(
        img_path, DetectImageAction(classes=["cat"]), shapes=[], prompt_text="detect cat"
    )
    assert img_res.total_detections == 1
    assert Path(img_res.annotated_media_path or "").is_file()

    line = DrawnShape(
        id="line_1",
        type="line",
        points=[NormalizedPoint(x=0.5, y=0.0), NormalizedPoint(x=0.5, y=1.0)],
    )
    vid_res = pipeline.run_video(
        vid_path, TrackVideoAction(classes=["car"], shape_ids=["line_1"]), [line]
    )
    assert vid_res.total_unique_tracks == 1
    assert vid_res.shape_stats[0].total_crossings == 1
    assert Path(vid_res.csv_path or "").is_file()
    assert Path(vid_res.annotated_media_path or "").is_file()

    score = score_predictions(
        {
            "line_1": {
                "in": vid_res.shape_stats[0].in_count,
                "out": vid_res.shape_stats[0].out_count,
            }
        },
        [s.model_dump() for s in vid_res.shape_stats],
    )
    assert score["mae"] == 0.0

    # No drawn shapes: defaults to full_frame polygon zone so events & stats are populated
    full_res = pipeline.run_video(vid_path, TrackVideoAction(classes=["car"]), [])
    assert len(full_res.shape_stats) == 1
    assert full_res.shape_stats[0].shape_id == "full_frame"
    assert full_res.shape_stats[0].in_count >= 1
    assert Path(full_res.annotated_media_path or "").is_file()


def test_stitch_occluded_tracks_merges_same_box(tmp_path: Path) -> None:
    from pratima.pipeline import _FrameRecord, _stitch_occluded_tracks

    def _det(tid: int, box: list[float]) -> sv.Detections:
        d = sv.Detections(
            xyxy=np.asarray([box], dtype=np.float32),
            confidence=np.asarray([0.9], dtype=np.float32),
            class_id=np.asarray([0], dtype=np.int32),
        )
        d.tracker_id = np.asarray([tid], dtype=np.int32)
        d.data["class_name"] = np.asarray(["car"], dtype=object)
        return d

    records = [
        _FrameRecord(0, 0.0, _det(0, [100, 100, 200, 200])),
        _FrameRecord(5, 0.2, _det(0, [102, 100, 202, 200])),
        _FrameRecord(15, 0.6, _det(5, [104, 102, 204, 202])),
        _FrameRecord(25, 1.0, _det(9, [400, 100, 500, 200])),
    ]
    track_classes = {0: "car", 5: "car", 9: "car"}
    best_conf = {0: 0.85, 5: 0.92, 9: 0.88}
    best_crop = {0: tmp_path / "c0.jpg", 5: tmp_path / "c5.jpg", 9: tmp_path / "c9.jpg"}

    remap = _stitch_occluded_tracks(records, track_classes, best_conf, best_crop)
    assert remap == {5: 0}
    assert set(track_classes.keys()) == {0, 9}
    assert best_conf[0] == 0.92
    assert int(records[2].detections.tracker_id[0]) == 0  # type: ignore[index]
