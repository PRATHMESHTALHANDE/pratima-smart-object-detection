"""High-accuracy YOLO11m ONNX backend accelerated by DirectML GPU on Windows."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv

from pratima.detectors.base import (
    FrameDetections,
    create_tracker,
    ensure_class_names,
    update_tracker,
)
from pratima.schemas import TrackerChoice

COCO_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)
COCO_CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(COCO_CLASSES)}


def is_coco_subset(classes: list[str]) -> bool:
    """Return True when non-empty classes all map directly to COCO-80 labels."""
    cleaned = [c.strip().lower() for c in classes if c.strip()]
    return bool(cleaned) and all(c in COCO_CLASS_TO_ID for c in cleaned)


def _letterbox(
    image_bgr: np.ndarray, target_size: int = 640
) -> tuple[np.ndarray, float, float, float]:
    h, w = image_bgr.shape[:2]
    scale = min(target_size / float(w), target_size / float(h))
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (target_size - new_w) / 2.0
    pad_h = (target_size - new_h) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, scale, float(left), float(top)


class YOLODmlBackend:
    """YOLO11m ONNX detector running on DirectML GPU (or CPU ORT fallback)."""

    DEFAULT_ONNX = "yolo11m.onnx"
    DEFAULT_PT = "yolo11m.pt"

    def __init__(self, weights_dir: Path | str = "weights", imgsz: int = 640) -> None:
        self.weights_dir = Path(weights_dir)
        self.imgsz = imgsz
        self.name = "yolo_dml"
        self._session: Any = None
        self._input_name: str = "images"

    def _ensure_onnx_path(self) -> Path:
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = self.weights_dir / self.DEFAULT_ONNX
        if onnx_path.is_file():
            return onnx_path

        from ultralytics import YOLO

        pt_path = self.weights_dir / self.DEFAULT_PT
        model = YOLO(str(pt_path) if pt_path.is_file() else self.DEFAULT_PT)
        exported = Path(model.export(format="onnx", imgsz=self.imgsz, simplify=False))
        if exported.resolve() != onnx_path.resolve() and exported.is_file():
            exported.replace(onnx_path)
        return onnx_path

    def _ensure_session(self) -> Any:
        if self._session is None:
            import onnxruntime as ort

            onnx_path = self._ensure_onnx_path()
            available = ort.get_available_providers()
            providers = [
                p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in available
            ]
            self._session = ort.InferenceSession(
                str(onnx_path), providers=providers or ["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
        return self._session

    def detect_image(
        self,
        image_bgr: np.ndarray,
        classes: list[str],
        conf: float = 0.25,
        prompt_free: bool = False,
    ) -> sv.Detections:
        sess = self._ensure_session()
        orig_h, orig_w = image_bgr.shape[:2]
        padded, scale, pad_x, pad_y = _letterbox(image_bgr, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

        raw_out = sess.run(None, {self._input_name: blob})[0]
        preds = raw_out[0].T  # (8400, 84) -> cx, cy, w, h, 80 class probs
        boxes_cxcywh = preds[:, :4]
        scores_mat = preds[:, 4:]

        target_ids: set[int] | None = None
        if not prompt_free and classes:
            target_ids = {
                COCO_CLASS_TO_ID[c.strip().lower()]
                for c in classes
                if c.strip().lower() in COCO_CLASS_TO_ID
            }
            if not target_ids:
                return ensure_class_names(sv.Detections.empty(), [])

        class_ids = np.argmax(scores_mat, axis=1)
        max_scores = scores_mat[np.arange(len(preds)), class_ids]
        keep = max_scores >= conf
        if target_ids is not None:
            keep = keep & np.isin(class_ids, list(target_ids))

        if not bool(np.any(keep)):
            return ensure_class_names(sv.Detections.empty(), [])

        f_boxes = boxes_cxcywh[keep]
        f_scores = max_scores[keep]
        f_cids = class_ids[keep]

        # Convert center xywh in letterboxed space to original image xyxy
        x1 = (f_boxes[:, 0] - f_boxes[:, 2] * 0.5 - pad_x) / scale
        y1 = (f_boxes[:, 1] - f_boxes[:, 3] * 0.5 - pad_y) / scale
        x2 = (f_boxes[:, 0] + f_boxes[:, 2] * 0.5 - pad_x) / scale
        y2 = (f_boxes[:, 1] + f_boxes[:, 3] * 0.5 - pad_y) / scale
        x1 = np.clip(x1, 0, orig_w)
        y1 = np.clip(y1, 0, orig_h)
        x2 = np.clip(x2, 0, orig_w)
        y2 = np.clip(y2, 0, orig_h)

        nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, f_scores.tolist(), conf, 0.45)
        if len(indices) == 0:
            return ensure_class_names(sv.Detections.empty(), [])

        idx_arr = np.asarray(indices).reshape(-1)
        xyxy = np.stack([x1[idx_arr], y1[idx_arr], x2[idx_arr], y2[idx_arr]], axis=1).astype(
            np.float32
        )
        sel_scores = f_scores[idx_arr].astype(np.float32)
        sel_cids = f_cids[idx_arr].astype(np.int32)
        labels = [COCO_CLASSES[int(cid)] for cid in sel_cids]

        det = sv.Detections(xyxy=xyxy, confidence=sel_scores, class_id=sel_cids)
        return ensure_class_names(det, labels)

    def track_video(
        self,
        video_path: Path,
        classes: list[str],
        conf: float = 0.25,
        stride: int = 1,
        tracker_type: TrackerChoice = "bytetrack",
        prompt_free: bool = False,
    ) -> Iterator[FrameDetections]:
        self._ensure_session()
        cap = cv2.VideoCapture(str(video_path))
        try:
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 0.0 or math.isnan(fps):
                fps = 30.0
            eff_fps = max(1.0, fps / max(1, stride))
            tracker = create_tracker(tracker_type, eff_fps, conf=conf, stride=stride)

            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame_idx % stride == 0:
                    det = self.detect_image(frame, classes, conf=conf, prompt_free=prompt_free)
                    tracked = update_tracker(tracker, det, frame)
                    yield FrameDetections(
                        frame_idx=frame_idx,
                        timestamp_s=round(frame_idx / fps, 4),
                        frame_bgr=frame,
                        detections=tracked,
                    )
                frame_idx += 1
        finally:
            cap.release()

    def unload(self) -> None:
        self._session = None
