# Architecture — Pratima

## 1. Core Design Principle
Pratima separates **language reasoning**, **visual perception**, and **spatial counting**:
1. **Language Reasoning (`qwen3.5:4b`)** converts user chat + drawn shape metadata into a typed action schema (`DetectImageAction`, `TrackVideoAction`, `QueryEventsAction`).
2. **Visual Perception (`BaseVisionBackend`)** produces tracked `FrameDetections` (`sv.Detections` with `tracker_id` and normalized `detections.data["class_name"]`).
3. **Spatial Geometry (`GeometryEngine`)** evaluates intersections, containment, directional crossings (`in`/`out` relative to line normal AND screen-space `left`/`right`/`up`/`down`), and dwell time deterministically.
4. **Once-Per-ID VLM Verification & Event Store (`EventStore`)** persists results to SQLite + CSV so follow-up questions run read-only SQL queries without re-running video inference.

---

## 2. Unified Backend & Pipeline Contract
Because **YOLOE** / **Grounding DINO** / **MotionFallback** are frame-level detectors (paired with `roboflow/trackers`) while **SAM 3.1 Multiplex** performs joint detection + segmentation + tracking internally, Pratima unifies all backends behind `BaseVisionBackend` orchestrated by `VisionPipeline` (`src/pratima/pipeline.py`):

```python
@dataclass
class FrameDetections:
    frame_idx: int
    timestamp_s: float
    frame_bgr: np.ndarray
    detections: sv.Detections  # guarantees tracker_id (int array) and data["class_name"] (str array)

class BaseVisionBackend(Protocol):
    name: str
    def detect_image(
        self,
        image_bgr: np.ndarray,
        classes: list[str],
        conf: float = 0.25,
        prompt_free: bool = False,
    ) -> sv.Detections: ...

    def track_video(
        self,
        video_path: Path,
        classes: list[str],
        conf: float = 0.25,
        stride: int = 1,
        tracker_type: Literal["bytetrack", "botsort"] = "bytetrack",
        prompt_free: bool = False,
    ) -> Iterator[FrameDetections]: ...

    def unload(self) -> None: ...
```

### Resource & VRAM Lifecycle (`ModelManager`)
- Only **one heavy vision model** may occupy GPU VRAM at a time on Tier 2 (`3.5–7.49 GiB`).
- Switching backends calls `backend.unload()`, deletes references, runs `gc.collect()`, and calls `torch.cuda.empty_cache()`.
- `track_video` implementations wrap `cv2.VideoCapture` in `try ... finally: cap.release()` so early termination never leaks file handles on Windows.
- Per-frame `detections.mask` tensors/arrays are used for immediate frame annotation and never accumulated across frames in RAM/VRAM.

### Attribute Filtering Order (*"Count red cars going left"*)
1. Detector + tracker tracks the base class (`"car"`) across the video and extracts **one best-frame padded crop** per unique `tracker_id`.
2. `AttributeVerifier` queries `qwen3.5:4b` vision **once per `tracker_id`** (with a configurable `max_vlm_crops` safety cap on CPU) and stores results in `object_attributes`.
3. `GeometryEngine` filters tracks by verified attribute + screen motion direction (`left`/`right`/`up`/`down`) so rejected objects (e.g., blue cars) do **not** inflate `in_count`/`out_count`.

---

## 3. Coordinate Normalization & Orientation Contract
- Both the UI first-frame preview and backend `VideoCapture` use the **same `read_oriented_frame()` helper** so EXIF/MP4 rotation matches identically.
- UI shapes are normalized against the **rendered image bounds** (applying any Konva `x, y, scaleX, scaleY, rotation` transforms first) into `[0.0, 1.0]`.
- Circles and rectangles are discretized to normalized polygon vertices `[x_norm, y_norm]` before calling `scale_shape_to_pixels(shape, frame_w, frame_h)`, clamping to `[0, frame_w - 1]` / `[0, frame_h - 1]` as `np.int32`.

---

## 4. SQLite Event Schema (Read-Only QA Safe)
```sql
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    media_path TEXT NOT NULL,
    backend_name TEXT NOT NULL,
    tier TEXT NOT NULL,
    prompt TEXT NOT NULL,
    fps REAL NOT NULL,
    frame_width INTEGER NOT NULL,
    frame_height INTEGER NOT NULL,
    stride INTEGER NOT NULL DEFAULT 1,
    tracker_type TEXT NOT NULL,
    shapes_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE tracked_objects (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    tracker_id INTEGER NOT NULL,
    base_class TEXT NOT NULL,
    best_conf REAL NOT NULL,
    crop_path TEXT,
    PRIMARY KEY (run_id, tracker_id)
);

CREATE TABLE object_attributes (
    run_id TEXT NOT NULL,
    tracker_id INTEGER NOT NULL,
    attribute_query TEXT NOT NULL,
    matched INTEGER NOT NULL, -- 0 or 1
    rationale TEXT,
    PRIMARY KEY (run_id, tracker_id, attribute_query),
    FOREIGN KEY (run_id, tracker_id) REFERENCES tracked_objects(run_id, tracker_id) ON DELETE CASCADE
);

CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    frame_idx INTEGER NOT NULL,
    timestamp_s REAL NOT NULL,
    tracker_id INTEGER NOT NULL,
    base_class TEXT NOT NULL,
    shape_id TEXT NOT NULL,
    event_type TEXT NOT NULL, -- cross_in | cross_out | enter | exit | end_of_video_inside
    screen_direction TEXT,    -- left | right | up | down | stationary
    dwell_s REAL
);
```
- Conversational follow-ups (`QueryEventsAction`) run against `sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)` with `PRAGMA query_only = ON` and a strict `SELECT`-only SQLite authorizer callback.
