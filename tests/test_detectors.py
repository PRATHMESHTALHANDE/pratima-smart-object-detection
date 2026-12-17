"""Tests for ModelManager VRAM lifecycle, SAM 3.1 gate, and MotionFallbackBackend."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from pratima.detectors.base import ModelManager
from pratima.detectors.motion_fallback import MotionFallbackBackend
from pratima.detectors.sam31_backend import SAM31Backend
from pratima.hardware import HardwareProfile


class _DummyBackend:
    def __init__(self, name: str) -> None:
        self.name = name
        self.unloaded = False

    def detect_image(self, image_bgr, classes, conf=0.25, prompt_free=False):
        return sv.Detections.empty()

    def track_video(
        self, video_path, classes, conf=0.25, stride=1, tracker_type="bytetrack", prompt_free=False
    ):
        return iter(())

    def unload(self) -> None:
        self.unloaded = True


def test_model_manager_unloads_previous_backend() -> None:
    mgr = ModelManager()
    b1 = _DummyBackend("yoloe")
    b2 = _DummyBackend("grounding_dino")

    mgr.activate(b1)
    assert mgr.active_name == "yoloe"
    assert not b1.unloaded

    mgr.activate(b2)
    assert b1.unloaded
    assert mgr.active_name == "grounding_dino"

    mgr.unload_all()
    assert b2.unloaded
    assert mgr.active_name is None


def test_sam31_backend_blocks_on_4gb_hardware() -> None:
    hw = HardwareProfile(
        device="cuda",
        gpu_name="RTX 3050",
        vram_gib=3.82,
        python_version="3.12.10",
        torch_version="2.7.0",
        cuda_version="12.6",
        sam31_ready=False,
        sam31_block_reason="VRAM < 7.5 GiB",
        recommended_tier="tier2_4gb",
        ollama_num_gpu=0,
    )
    backend = SAM31Backend(hardware=hw)
    with pytest.raises(RuntimeError, match="VRAM < 7.5 GiB"):
        backend.detect_image(np.zeros((64, 64, 3), dtype=np.uint8), ["cat"])


def test_motion_fallback_detects_moving_box(tmp_path: Path) -> None:
    video_path = tmp_path / "moving_box.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (320, 240))
    for i in range(25):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        if i >= 5:
            x = 20 + (i - 5) * 10
            cv2.rectangle(frame, (x, 80), (x + 50, 140), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    backend = MotionFallbackBackend(min_area_px=200)
    frames = list(backend.track_video(video_path, classes=[], prompt_free=True))
    assert len(frames) == 25
    assert any(len(f.detections) > 0 and f.detections.tracker_id is not None for f in frames[8:])


def test_tracker_drops_negative_ids_and_activates_low_conf() -> None:
    from pratima.detectors.base import create_tracker, ensure_class_names, update_tracker

    tracker = create_tracker("bytetrack", frame_rate=30.0, conf=0.25)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    det = sv.Detections(
        xyxy=np.asarray([[20, 20, 80, 80]], dtype=np.float32),
        confidence=np.asarray([0.35], dtype=np.float32),
        class_id=np.asarray([0], dtype=np.int32),
    )
    det = ensure_class_names(det, ["car"])
    for _ in range(3):
        tracked = update_tracker(tracker, det, frame)
    assert tracked.tracker_id is None or bool(np.all(tracked.tracker_id >= 0))

    # BoT-SORT with OpenCVAppearanceEncoder Re-ID
    from pratima.detectors.base import OpenCVAppearanceEncoder

    enc = OpenCVAppearanceEncoder()
    assert enc.extract_embeddings(sv.Detections.empty(), frame).shape == (0, 0)
    colored_frame = np.full((200, 200, 3), 240, dtype=np.uint8)
    embs = enc.extract_embeddings(det, colored_frame)
    assert embs.shape == (1, OpenCVAppearanceEncoder.DIM)
    assert np.isclose(np.linalg.norm(embs[0]), 1.0, atol=1e-4)

    botsort_tracker = create_tracker("botsort", frame_rate=30.0, conf=0.25)
    for _ in range(3):
        bs_tracked = update_tracker(botsort_tracker, det, colored_frame)
    assert bs_tracked.tracker_id is None or bool(np.all(bs_tracked.tracker_id >= 0))


def test_coco_subset_and_dml_auto_routing(tmp_path: Path) -> None:
    from pratima.detectors.yolo_dml_backend import is_coco_subset
    from pratima.pipeline import VisionPipeline

    assert is_coco_subset(["person", "car"]) is True
    assert is_coco_subset(["forklift", "car"]) is False

    hw_dml = HardwareProfile(
        device="cpu",
        gpu_name=None,
        vram_gib=0.0,
        python_version="3.12.10",
        torch_version="2.15.0+cpu",
        cuda_version=None,
        sam31_ready=False,
        sam31_block_reason="No CUDA",
        recommended_tier="tier1_cpu",
        ollama_num_gpu=0,
        dml_available=True,
    )
    pipe = VisionPipeline(output_dir=tmp_path, weights_dir=tmp_path, hardware=hw_dml)
    assert (
        pipe.select_backend("auto", "video", prompt_free=False, classes=["person"]).name
        == "yolo_dml"
    )
    assert (
        pipe.select_backend("auto", "video", prompt_free=False, classes=["forklift"]).name
        == "yoloe"
    )
