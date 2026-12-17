"""End-to-end Pratima VisionPipeline orchestrator."""

from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv

from pratima.agent.attribute_verifier import verify_track_attributes
from pratima.agent.ollama_client import OllamaClientWrapper
from pratima.detectors.base import BaseVisionBackend, ModelManager
from pratima.detectors.grounding_dino_backend import GroundingDINOBackend
from pratima.detectors.motion_fallback import MotionFallbackBackend
from pratima.detectors.sam31_backend import SAM31Backend
from pratima.detectors.yolo_dml_backend import YOLODmlBackend, is_coco_subset
from pratima.detectors.yoloe_backend import YOLOEBackend
from pratima.geometry.coordinates import read_oriented_first_frame, read_oriented_image
from pratima.geometry.zones import GeometryEngine
from pratima.hardware import HardwareProfile, detect_hardware
from pratima.schemas import (
    BackendChoice,
    DetectImageAction,
    DrawnShape,
    NormalizedPoint,
    RunSummary,
    TrackVideoAction,
)
from pratima.storage.event_store import EventStore


def _default_full_frame_shape() -> DrawnShape:
    """Fallback full-frame polygon when the user did not draw any line or zone."""
    return DrawnShape(
        id="full_frame",
        type="rect",
        points=[
            NormalizedPoint(x=0.0, y=0.0),
            NormalizedPoint(x=1.0, y=0.0),
            NormalizedPoint(x=1.0, y=1.0),
            NormalizedPoint(x=0.0, y=1.0),
        ],
        label="full_frame",
    )


@dataclass
class _FrameRecord:
    frame_idx: int
    timestamp_s: float
    detections: sv.Detections


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _stitch_occluded_tracks(
    records: list[_FrameRecord],
    track_classes: dict[int, str],
    best_conf: dict[int, float],
    best_crop: dict[int, Path],
    min_iou: float = 0.25,
) -> dict[int, int]:
    """Merge non-overlapping same-class tracks that re-appear at the same spatial box after occlusion."""
    spans: dict[int, list[Any]] = {}
    for rec in records:
        dets = rec.detections
        if dets.tracker_id is None:
            continue
        for i, raw_tid in enumerate(dets.tracker_id):
            tid = int(raw_tid)
            box = dets.xyxy[i]
            if tid not in spans:
                spans[tid] = [rec.frame_idx, rec.frame_idx, box, box]
            else:
                spans[tid][1] = rec.frame_idx
                spans[tid][3] = box

    remap: dict[int, int] = {}
    for tid in sorted(spans, key=lambda t: spans[t][0]):
        start_f, _, first_box, _ = spans[tid]
        cls_name = track_classes.get(tid)
        best_root: int | None = None
        best_score = min_iou
        for cand, (_, cand_end, _, cand_last_box) in spans.items():
            if cand == tid or cand_end >= start_f:
                continue
            if track_classes.get(cand) != cls_name:
                continue
            score = _box_iou(cand_last_box, first_box)
            if score >= best_score:
                best_score = score
                best_root = remap.get(cand, cand)
        if best_root is not None:
            remap[tid] = best_root
            # Extend root span to cover merged tail for subsequent chained occlusions
            spans[best_root][1] = max(spans[best_root][1], spans[tid][1])
            spans[best_root][3] = spans[tid][3]

    if not remap:
        return remap

    for rec in records:
        dets = rec.detections
        if dets.tracker_id is not None and len(dets.tracker_id) > 0:
            dets.tracker_id = np.asarray(
                [remap.get(int(t), int(t)) for t in dets.tracker_id], dtype=np.int32
            )

    for old_tid, root_tid in remap.items():
        if best_conf.get(old_tid, 0.0) > best_conf.get(root_tid, 0.0):
            best_conf[root_tid] = best_conf[old_tid]
            if old_tid in best_crop:
                best_crop[root_tid] = best_crop[old_tid]
        track_classes.pop(old_tid, None)
        best_conf.pop(old_tid, None)
        best_crop.pop(old_tid, None)

    return remap


def _save_padded_crop(
    frame_bgr: np.ndarray, xyxy: np.ndarray, out_path: Path, pad_ratio: float = 0.05
) -> Path:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px1 = max(0, int(round(x1 - bw * pad_ratio)))
    py1 = max(0, int(round(y1 - bh * pad_ratio)))
    px2 = min(w, int(round(x2 + bw * pad_ratio)))
    py2 = min(h, int(round(y2 + bh * pad_ratio)))
    crop = frame_bgr[py1:py2, px1:px2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop)
    return out_path


class _H264VideoWriter:
    """Writes browser-compatible H.264 MP4 via PyAV, or OpenCV + system ffmpeg fallback."""

    def __init__(self, out_path: Path, fps: float, width: int, height: int) -> None:
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._even_w = width if width % 2 == 0 else width + 1
        self._even_h = height if height % 2 == 0 else height + 1
        self._av_container: Any = None
        self._av_stream: Any = None
        self._cv_writer: Any = None
        self._cv_raw_path: Path | None = None

        try:
            import av

            self._av_container = av.open(str(out_path), mode="w")
            self._av_stream = self._av_container.add_stream("libx264", rate=max(1, int(round(fps))))
            self._av_stream.width = self._even_w
            self._av_stream.height = self._even_h
            self._av_stream.pix_fmt = "yuv420p"
            self._av_stream.options = {"preset": "veryfast", "crf": "23"}
        except Exception:
            if self._av_container is not None:
                self._av_container.close()
                self._av_container = None
                self._av_stream = None
            ffmpeg_exe = shutil.which("ffmpeg")
            target = out_path.with_name(f"{out_path.stem}_raw.mp4") if ffmpeg_exe else out_path
            self._cv_raw_path = target if ffmpeg_exe else None
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(str(target), fourcc, max(1.0, fps), (width, height))

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._av_container is not None and self._av_stream is not None:
            import av

            fh, fw = frame_bgr.shape[:2]
            if fw != self._even_w or fh != self._even_h:
                frame_bgr = cv2.copyMakeBorder(
                    frame_bgr,
                    0,
                    max(0, self._even_h - fh),
                    0,
                    max(0, self._even_w - fw),
                    cv2.BORDER_CONSTANT,
                    value=(0, 0, 0),
                )
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            av_frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            for packet in self._av_stream.encode(av_frame):
                self._av_container.mux(packet)
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        if self._av_container is not None and self._av_stream is not None:
            for packet in self._av_stream.encode():
                self._av_container.mux(packet)
            self._av_container.close()
            self._av_container = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None
            if self._cv_raw_path is not None and self._cv_raw_path.is_file():
                ffmpeg_exe = shutil.which("ffmpeg")
                if ffmpeg_exe:
                    proc = subprocess.run(
                        [
                            ffmpeg_exe,
                            "-y",
                            "-i",
                            str(self._cv_raw_path),
                            "-vf",
                            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                            "-c:v",
                            "libx264",
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            str(self.out_path),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode == 0 and self.out_path.is_file():
                        self._cv_raw_path.unlink(missing_ok=True)
                    else:
                        self._cv_raw_path.replace(self.out_path)
                else:
                    self._cv_raw_path.replace(self.out_path)


class VisionPipeline:
    """Coordinates hardware-tiered backends, tracking, geometry, VLM filtering, and storage."""

    def __init__(
        self,
        output_dir: Path | str = "outputs",
        weights_dir: Path | str = "weights",
        hardware: HardwareProfile | None = None,
        ollama_client: OllamaClientWrapper | None = None,
        custom_backends: dict[str, BaseVisionBackend] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.weights_dir = Path(weights_dir)
        self.hardware = hardware or detect_hardware(weights_dir=self.weights_dir)
        self.ollama = ollama_client
        self.model_manager = ModelManager()
        self.store = EventStore(self.output_dir / "pratima_events.sqlite")
        self._custom_backends = custom_backends or {}

    def select_backend(
        self,
        choice: BackendChoice,
        media_type: str,
        prompt_free: bool,
        classes: list[str] | None = None,
    ) -> BaseVisionBackend:
        if choice in self._custom_backends:
            return self.model_manager.activate(self._custom_backends[choice])

        device = self.hardware.device
        resolved = choice
        dml_ready = (
            self.hardware.dml_available
            or (self.weights_dir / YOLODmlBackend.DEFAULT_ONNX).is_file()
        )
        if resolved == "auto":
            if (
                self.hardware.recommended_tier == "tier3_sam31"
                and media_type == "video"
                and not prompt_free
            ):
                resolved = "sam31"
            elif prompt_free:
                resolved = "yoloe_pf"
            elif dml_ready and is_coco_subset(classes or []):
                resolved = "yolo_dml"
            elif media_type == "image" and self.hardware.recommended_tier == "tier1_cpu":
                resolved = "grounding_dino"
            else:
                resolved = "yoloe"

        if resolved == "sam31":
            backend: BaseVisionBackend = SAM31Backend(
                hardware=self.hardware, weights_dir=self.weights_dir
            )
        elif resolved == "yolo_dml":
            backend = YOLODmlBackend(weights_dir=self.weights_dir)
        elif resolved == "grounding_dino":
            backend = GroundingDINOBackend(device=device)
        elif resolved == "motion":
            backend = MotionFallbackBackend()
        elif resolved == "yoloe_pf":
            backend = YOLOEBackend(
                device=device, weights_dir=self.weights_dir, use_prompt_free=True
            )
        else:
            backend = YOLOEBackend(
                device=device, weights_dir=self.weights_dir, use_prompt_free=False
            )

        return self.model_manager.activate(backend)

    @staticmethod
    def _annotate_detections(frame_bgr: np.ndarray, detections: sv.Detections) -> np.ndarray:
        if len(detections) == 0:
            return frame_bgr
        box_annotator = sv.BoxAnnotator(thickness=2)
        label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
        names = detections.data.get("class_name", [])
        labels = []
        for i in range(len(detections)):
            cls_name = str(names[i]) if i < len(names) else "obj"
            conf_str = (
                f" {detections.confidence[i]:.2f}" if detections.confidence is not None else ""
            )
            tid_str = (
                f" #{int(detections.tracker_id[i])}" if detections.tracker_id is not None else ""
            )
            labels.append(f"{cls_name}{tid_str}{conf_str}")
        annotated = box_annotator.annotate(scene=frame_bgr.copy(), detections=detections)
        return label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

    def run_image(
        self,
        image_path: Path | str,
        action: DetectImageAction,
        shapes: list[DrawnShape],
        prompt_text: str = "",
    ) -> RunSummary:
        run_id = uuid.uuid4().hex[:12]
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        img_bgr = read_oriented_image(image_path)
        h, w = img_bgr.shape[:2]
        backend = self.select_backend(
            action.backend, "image", action.prompt_free, classes=action.classes
        )
        detections = backend.detect_image(
            img_bgr, classes=action.classes, conf=action.conf, prompt_free=action.prompt_free
        )

        selected_shapes = [s for s in shapes if not action.shape_ids or s.id in action.shape_ids]
        if not selected_shapes:
            selected_shapes = [_default_full_frame_shape()]
        self.store.create_run(
            run_id=run_id,
            media_path=str(image_path),
            backend_name=backend.name,
            tier=self.hardware.recommended_tier,
            prompt=prompt_text,
            fps=1.0,
            frame_width=w,
            frame_height=h,
            stride=1,
            tracker_type="none",
            shapes=selected_shapes,
        )

        if len(detections) > 0:
            detections.tracker_id = np.arange(1, len(detections) + 1, dtype=np.int32)

        warnings: list[str] = []
        verdicts: dict[int, tuple[bool, str]] = {}
        if action.attribute_filter and len(detections) > 0 and detections.tracker_id is not None:
            crops: dict[int, Path] = {}
            for i, tid in enumerate(detections.tracker_id):
                crops[int(tid)] = _save_padded_crop(
                    img_bgr, detections.xyxy[i], run_dir / "crops" / f"id_{int(tid)}.jpg"
                )
            verdicts = verify_track_attributes(crops, action.attribute_filter, self.ollama)
            if self.ollama is None:
                warnings.append("Ollama offline; attribute filter kept base-class detections.")
            allowed_ids = {tid for tid, (ok, _) in verdicts.items() if ok}
            mask = np.array([int(t) in allowed_ids for t in detections.tracker_id], dtype=bool)
            detections = detections[mask]

        if len(detections) > 0 and detections.tracker_id is not None:
            names = detections.data.get("class_name", [])
            for i, tid_raw in enumerate(detections.tracker_id):
                tid = int(tid_raw)
                cls_name = str(names[i]) if i < len(names) else "object"
                conf_val = (
                    float(detections.confidence[i]) if detections.confidence is not None else 0.5
                )
                self.store.upsert_tracked_object(run_id, tid, cls_name, conf_val, None)
                if tid in verdicts:
                    ok_v, rat = verdicts[tid]
                    self.store.save_attribute_result(
                        run_id, tid, action.attribute_filter or "", ok_v, rat
                    )

        geom = GeometryEngine(selected_shapes, frame_w=w, frame_h=h, minimum_crossing_threshold=1)
        img_events = geom.step(0, 0.0, detections)
        img_events.extend(geom.finalize(0, 0.0))
        self.store.append_events(run_id, img_events)
        annotated = geom.annotate(self._annotate_detections(img_bgr, detections))

        out_img = run_dir / "annotated.png"
        cv2.imwrite(str(out_img), annotated)

        return RunSummary(
            run_id=run_id,
            media_type="image",
            backend_used=backend.name,
            tier_used=self.hardware.recommended_tier,
            total_unique_tracks=len(detections),
            total_detections=len(detections),
            shape_stats=geom.get_stats(),
            annotated_media_path=str(out_img),
            db_path=str(self.store.db_path),
            warnings=warnings,
        )

    def run_video(
        self,
        video_path: Path | str,
        action: TrackVideoAction,
        shapes: list[DrawnShape],
        prompt_text: str = "",
        max_video_width: int = 1280,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> RunSummary:
        t_start = time.perf_counter()
        run_id = uuid.uuid4().hex[:12]
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        orig_vpath = Path(video_path)
        vpath = orig_vpath

        _, fps, width, height = read_oriented_first_frame(orig_vpath)
        cap_meta = cv2.VideoCapture(str(orig_vpath))
        try:
            raw_frame_count = max(1, int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        finally:
            cap_meta.release()

        expected_steps = max(1, (raw_frame_count + action.stride - 1) // action.stride)
        if progress_callback:
            progress_callback(0, expected_steps, "Preparing video & loading vision model...")

        # Downscale oversized (>1280px, e.g., 4K) videos into a temp working clip for fast CPU/4GB I/O
        if max_video_width > 0 and width > max_video_width:
            scale = max_video_width / float(width)
            new_w = max_video_width if max_video_width % 2 == 0 else max_video_width - 1
            new_h = max(2, int(round(height * scale)))
            if new_h % 2 != 0:
                new_h -= 1
            ffmpeg_exe = shutil.which("ffmpeg")
            scaled_path = run_dir / "scaled_input.mp4"
            if ffmpeg_exe:
                proc = subprocess.run(
                    [
                        ffmpeg_exe,
                        "-y",
                        "-i",
                        str(orig_vpath),
                        "-vf",
                        f"scale={new_w}:{new_h}",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "20",
                        str(scaled_path),
                    ],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0 and scaled_path.is_file():
                    vpath = scaled_path
                    width, height = new_w, new_h

        backend = self.select_backend(
            action.backend, "video", action.prompt_free, classes=action.classes
        )
        selected_shapes = [s for s in shapes if not action.shape_ids or s.id in action.shape_ids]
        if not selected_shapes:
            selected_shapes = [_default_full_frame_shape()]
        crossing_thresh = 1 if action.stride > 1 else 2
        geom = GeometryEngine(
            selected_shapes,
            frame_w=width,
            frame_h=height,
            minimum_crossing_threshold=crossing_thresh,
        )

        self.store.create_run(
            run_id=run_id,
            media_path=str(orig_vpath),
            backend_name=backend.name,
            tier=self.hardware.recommended_tier,
            prompt=prompt_text,
            fps=fps,
            frame_width=width,
            frame_height=height,
            stride=action.stride,
            tracker_type=action.tracker,
            shapes=selected_shapes,
        )

        best_conf: dict[int, float] = {}
        best_crop: dict[int, Path] = {}
        track_classes: dict[int, str] = {}
        records: list[_FrameRecord] = []
        total_dets = 0
        frames_processed = 0
        last_frame_idx = 0
        last_ts = 0.0

        out_video = run_dir / "annotated.mp4"
        writer = (
            None
            if action.attribute_filter
            else _H264VideoWriter(out_video, fps / action.stride, width, height)
        )

        try:
            for fd in backend.track_video(
                video_path=vpath,
                classes=action.classes,
                conf=action.conf,
                stride=action.stride,
                tracker_type=action.tracker,
                prompt_free=action.prompt_free,
            ):
                frames_processed += 1
                last_frame_idx = fd.frame_idx
                last_ts = fd.timestamp_s
                dets = fd.detections
                total_dets += len(dets)

                if len(dets) > 0 and dets.tracker_id is not None:
                    valid_mask = dets.tracker_id >= 0
                    if not bool(np.all(valid_mask)):
                        dets = dets[valid_mask]
                    names = dets.data.get("class_name", [])
                    for i, tid_raw in enumerate(dets.tracker_id):
                        tid = int(tid_raw)
                        conf_val = float(dets.confidence[i]) if dets.confidence is not None else 0.5
                        cls_name = str(names[i]) if i < len(names) else "object"
                        track_classes[tid] = cls_name
                        if conf_val > best_conf.get(tid, -1.0):
                            best_conf[tid] = conf_val
                            crop_path = run_dir / "crops" / f"id_{tid}.jpg"
                            _save_padded_crop(fd.frame_bgr, dets.xyxy[i], crop_path)
                            best_crop[tid] = crop_path

                if action.attribute_filter:
                    records.append(_FrameRecord(fd.frame_idx, fd.timestamp_s, dets))
                else:
                    events = geom.step(
                        fd.frame_idx,
                        fd.timestamp_s,
                        dets,
                        direction_filter=action.direction_filter,
                    )
                    self.store.append_events(run_id, events)
                    annotated = geom.annotate(self._annotate_detections(fd.frame_bgr, dets))
                    if writer is not None:
                        writer.write(annotated)

                if progress_callback:
                    progress_callback(
                        min(frames_processed, expected_steps),
                        expected_steps,
                        f"Tracking frame {frames_processed}/{expected_steps} "
                        f"({total_dets} detections, {len(track_classes)} tracks)...",
                    )
        finally:
            if writer is not None:
                if progress_callback:
                    progress_callback(
                        expected_steps, expected_steps, "Finalizing H.264 output video..."
                    )
                writer.close()

        if action.attribute_filter and records:
            _stitch_occluded_tracks(records, track_classes, best_conf, best_crop)

        for tid, cls_name in track_classes.items():
            self.store.upsert_tracked_object(
                run_id=run_id,
                tracker_id=tid,
                base_class=cls_name,
                best_conf=best_conf.get(tid, 0.0),
                crop_path=str(best_crop[tid]) if tid in best_crop else None,
            )

        warnings: list[str] = []
        reported_tracks = len(track_classes)
        reported_dets = total_dets

        if action.attribute_filter:
            # If shapes are drawn, only VLM-verify tracks that actually cross/enter a shape
            crops_to_verify = best_crop
            if selected_shapes:
                probe_geom = GeometryEngine(
                    selected_shapes,
                    frame_w=width,
                    frame_h=height,
                    minimum_crossing_threshold=crossing_thresh,
                )
                candidate_ids: set[int] = set()
                for rec in records:
                    for ev in probe_geom.step(
                        rec.frame_idx,
                        rec.timestamp_s,
                        rec.detections,
                        direction_filter=action.direction_filter,
                    ):
                        candidate_ids.add(ev.tracker_id)
                crops_to_verify = {tid: p for tid, p in best_crop.items() if tid in candidate_ids}

            # Sort candidates by highest detection confidence so clearest subjects are verified first
            sorted_tids = sorted(
                crops_to_verify.keys(),
                key=lambda tid: best_conf.get(tid, 0.0),
                reverse=True,
            )
            ordered_crops = {tid: crops_to_verify[tid] for tid in sorted_tids}

            verdicts = verify_track_attributes(
                ordered_crops,
                action.attribute_filter,
                self.ollama,
                max_crops=50,
                progress_callback=progress_callback,
            )
            if self.ollama is None:
                warnings.append("Ollama offline; attribute filter kept base-class tracks.")
            if len(ordered_crops) > 50:
                warnings.append("Tracked object count exceeded max_crops=50 VLM verification cap.")
            allowed_ids: set[int] = set()
            for tid, (matched, rationale) in verdicts.items():
                self.store.save_attribute_result(
                    run_id, tid, action.attribute_filter, matched, rationale
                )
                if matched:
                    allowed_ids.add(tid)
            reported_tracks = len(allowed_ids)
            reported_dets = 0

            rec_by_frame = {rec.frame_idx: rec for rec in records}
            writer2 = _H264VideoWriter(out_video, fps / action.stride, width, height)
            cap = cv2.VideoCapture(str(vpath))
            try:
                if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
                idx = 0
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    rec = rec_by_frame.get(idx)
                    if rec is not None:
                        events = geom.step(
                            rec.frame_idx,
                            rec.timestamp_s,
                            rec.detections,
                            allowed_track_ids=allowed_ids,
                            direction_filter=action.direction_filter,
                        )
                        self.store.append_events(run_id, events)
                        dets_view = rec.detections
                        if len(dets_view) > 0 and dets_view.tracker_id is not None:
                            mask = np.array(
                                [int(t) in allowed_ids for t in dets_view.tracker_id], dtype=bool
                            )
                            dets_view = dets_view[mask]
                        reported_dets += len(dets_view)
                        annotated = geom.annotate(self._annotate_detections(frame, dets_view))
                        writer2.write(annotated)
                    idx += 1
            finally:
                cap.release()
                writer2.close()

        flushed = geom.finalize(last_frame_idx, last_ts)
        self.store.append_events(run_id, flushed)
        csv_path = self.store.export_events_csv(run_id, run_dir / "events.csv")
        if vpath != orig_vpath and vpath.is_file():
            vpath.unlink(missing_ok=True)
        elapsed_s = round(time.perf_counter() - t_start, 2)

        return RunSummary(
            run_id=run_id,
            media_type="video",
            backend_used=backend.name,
            tier_used=self.hardware.recommended_tier,
            total_unique_tracks=reported_tracks,
            total_detections=reported_dets,
            frames_processed=frames_processed,
            elapsed_s=elapsed_s,
            shape_stats=geom.get_stats(),
            annotated_media_path=str(out_video),
            csv_path=str(csv_path),
            db_path=str(self.store.db_path),
            warnings=warnings,
        )
