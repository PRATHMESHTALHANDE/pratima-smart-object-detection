# Vision Tracking & Spatial Geometry

## 1. Tracker Selection (`roboflow/trackers >= 2.0`)
| Camera Type | `roboflow/trackers` Class | Call Pattern | Why |
|---|---|---|---|
| **Fixed / Tripod** | `ByteTrackTracker` | `tracker.update(detections)` | Fast, handles low-confidence frames without ReID overhead |
| **Handheld / Moving** | `BoTSORTTracker` | `tracker.update(detections, frame=frame_bgr)` | Camera Motion Compensation (CMC) prevents camera pan from breaking IDs |

> Note: Ensure `supervision>=0.32.0` is installed for modern `PolygonZone` / `LineZone` APIs.

---

## 2. Shape-to-Counter Mapping

| Drawn Shape | Underlying Engine | How Events & Dwell Are Computed |
|---|---|---|
| **Straight Line** | `supervision.LineZone` (`triggering_anchors=[sv.Position.BOTTOM_CENTER]`, `minimum_crossing_threshold=2`) | `crossed_in, crossed_out = zone.trigger(detections)`; also computes screen-space motion vector (`left`/`right`/`up`/`down`) |
| **Freehand Curve / Polyline** | `FreehandLineCounter` (`shapely.LineString`) | Simplifies samples (`simplify(tolerance=2.0)`), removes zero-length segments, checks trajectory `(prev_anchor → curr_anchor)` intersection, uses **local segment normal** at intersection for `in`/`out`, and applies signed-distance hysteresis + cooldown |
| **Polygon / Rectangle / Circle** | `supervision.PolygonZone` + per-ID `ZoneStateTracker` | `PolygonZone.trigger()` yields `is_inside` mask; `ZoneStateTracker` tracks consecutive inside frames, emits `enter` / `exit` / `dwell_s`, and flushes open tracks with `end_of_video_inside` at EOF |

---

## 3. Windows Video Codec Requirement
OpenCV's `mp4v` codec frequently fails to play in Chrome/Edge inside Streamlit's `st.video()`. Pratima encodes annotated output videos to **H.264 (`libx264` / `avc1`)** via `imageio-ffmpeg` / `av` (PyAV) with automatic fallback logging if H.264 encoders are unavailable.
