"""Pratima Streamlit + Konva interactive UI for drawing shapes and chatting with vision models."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from pratima.agent.ollama_client import OllamaClientWrapper, OllamaConfig
from pratima.agent.planner import plan_user_request
from pratima.agent.qa_engine import answer_event_question
from pratima.geometry.coordinates import (
    konva_objects_to_shapes,
    read_oriented_first_frame,
    read_oriented_image,
)
from pratima.hardware import HardwareProfile, detect_hardware
from pratima.pipeline import VisionPipeline
from pratima.schemas import (
    DetectImageAction,
    DrawnShape,
    NormalizedPoint,
    QueryEventsAction,
    TrackVideoAction,
)

UPLOAD_DIR = Path(os.getenv("PRATIMA_OUTPUT_DIR", "outputs")) / "uploads"

QUICK_SUGGESTIONS = {
    ":material/directions_car: Track cars crossing shapes": "Track cars in this video",
    ":material/all_inclusive: Track all objects": "Track all objects crossing that line",
    ":material/search: Detect objects in image": "Detect all objects in this image",
}


@st.cache_resource(max_entries=1)
def _get_pipeline(tier: str, num_gpu: int) -> VisionPipeline:
    hw = detect_hardware()
    ollama_cfg = OllamaConfig(num_gpu=num_gpu)
    return VisionPipeline(hardware=hw, ollama_client=OllamaClientWrapper(ollama_cfg))


def _save_upload(uploaded_file: Any) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded_file.name).suffix or ".bin"
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:10]}{suffix}"
    dest.write_bytes(uploaded_file.getbuffer())
    return dest


def _resize_for_canvas(frame_bgr: Any, max_width: int = 860) -> tuple[Image.Image, int, int]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    w, h = pil_img.size
    if w > max_width:
        scale = max_width / float(w)
        new_w = max_width
        new_h = max(1, int(round(h * scale)))
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return pil_img, pil_img.width, pil_img.height


def _render_konva_canvas(
    bg_image: Image.Image, canvas_w: int, canvas_h: int, drawing_mode: str, upload_key: str
) -> list[DrawnShape]:
    """Render streamlit-drawable-konva if available, with manual coordinate fallback."""
    try:
        from streamlit_drawable_konva import st_canvas  # type: ignore[import-untyped]

        result = st_canvas(
            fill_color="rgba(0, 180, 255, 0.20)",
            stroke_width=3,
            stroke_color="#00E676",
            background_image=bg_image,
            drawing_mode=drawing_mode,
            height=canvas_h,
            width=canvas_w,
            key=f"pratima_konva_{upload_key}",
        )
        raw_json = getattr(result, "json_data", None)
        return konva_objects_to_shapes(raw_json, canvas_w=canvas_w, canvas_h=canvas_h)
    except Exception:
        st.image(
            bg_image,
            caption="Preview frame (Konva component fallback active)",
            alt="Preview of uploaded media first frame",
            width=canvas_w,
        )
        with st.expander("Manual shape input (fallback)", expanded=False):
            shape_kind = st.selectbox("Fallback shape", ["line", "rect"], key="fb_kind")
            x1 = st.slider("x1", 0.0, 1.0, 0.1, key="fb_x1")
            y1 = st.slider("y1", 0.0, 1.0, 0.5, key="fb_y1")
            x2 = st.slider("x2", 0.0, 1.0, 0.9, key="fb_x2")
            y2 = st.slider("y2", 0.0, 1.0, 0.5, key="fb_y2")
            if shape_kind == "line":
                return [
                    DrawnShape(
                        id="line_1",
                        type="line",
                        points=[NormalizedPoint(x=x1, y=y1), NormalizedPoint(x=x2, y=y2)],
                    )
                ]
            return [
                DrawnShape(
                    id="zone_1",
                    type="rect",
                    points=[
                        NormalizedPoint(x=min(x1, x2), y=min(y1, y2)),
                        NormalizedPoint(x=max(x1, x2), y=min(y1, y2)),
                        NormalizedPoint(x=max(x1, x2), y=max(y1, y2)),
                        NormalizedPoint(x=min(x1, x2), y=max(y1, y2)),
                    ],
                )
            ]


st.set_page_config(page_title="Pratima — Agentic Object Detection", layout="wide")
st.title("Pratima — Agentic object detection & spatial tracking")

hw: HardwareProfile = detect_hardware()
pipeline = _get_pipeline(hw.recommended_tier, hw.ollama_num_gpu)

st.session_state.setdefault("messages", [])
st.session_state.setdefault("last_run_id", None)
st.session_state.setdefault("last_summary", None)

with st.sidebar:
    st.header("Hardware & model tier")
    st.metric("Active tier", hw.recommended_tier)
    st.caption(
        f"Device: `{hw.device}` | DirectML GPU: `{hw.dml_available}` | GPU: `{hw.gpu_name or 'None'}` "
        f"({hw.vram_gib:.2f} GiB)"
    )
    if hw.sam31_ready:
        st.success("SAM 3.1 Multiplex ready (Tier 3)", icon=":material/check_circle:")
    else:
        st.info(f"SAM 3.1 Multiplex gated: {hw.sam31_block_reason}", icon=":material/info:")

    backend_override = st.selectbox(
        "Vision backend",
        ["auto", "yolo_dml", "yoloe", "yoloe_pf", "grounding_dino", "motion", "sam31"],
        index=0,
    )
    drawing_mode = st.selectbox(
        "Drawing tool",
        ["line", "freedraw", "polygon", "rect", "circle", "transform"],
        index=0,
    )
    tracker_choice = st.selectbox(
        "Tracker",
        ["botsort", "bytetrack"],
        index=0,
        help="botsort enables Camera Motion Compensation + HSV Re-ID for occluded objects.",
    )
    default_stride = 1 if (hw.dml_available or hw.device == "cuda") else 2
    stride = st.slider(
        "Frame stride (1 = every frame, higher = faster)",
        min_value=1,
        max_value=6,
        value=default_stride,
    )
    max_width = st.selectbox(
        "Max processing width (speed vs 4K detail)",
        [1280, 1920, 0],
        index=0,
        format_func=lambda v: "Original resolution" if v == 0 else f"{v}px wide (faster)",
    )
    conf = st.slider("Confidence threshold", 0.10, 0.80, 0.25, 0.05)

col_canvas, col_chat = st.columns([3, 2])

media_path: Path | None = None
media_type: str | None = None
shapes: list[DrawnShape] = []

with col_canvas:
    uploaded = st.file_uploader(
        "Upload image or video",
        type=["jpg", "jpeg", "png", "webp", "mp4", "mov", "avi", "mkv"],
    )
    if uploaded is not None:
        upload_token = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("uploaded_token") != upload_token:
            st.session_state.uploaded_path = str(_save_upload(uploaded))
            st.session_state.uploaded_token = upload_token
        media_path = Path(st.session_state.uploaded_path)
        is_video = media_path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
        media_type = "video" if is_video else "image"

        if is_video:
            frame_bgr, fps, w, h = read_oriented_first_frame(media_path)
            st.caption(
                f"Video: {w}×{h} @ {fps:.1f} FPS (use stride={stride} on {hw.recommended_tier})"
            )
        else:
            frame_bgr = read_oriented_image(media_path)
            h, w = frame_bgr.shape[:2]
            st.caption(f"Image: {w}×{h}")

        bg_img, cw, ch = _resize_for_canvas(frame_bgr)
        shapes = _render_konva_canvas(
            bg_img, cw, ch, drawing_mode, upload_key=st.session_state["uploaded_token"]
        )
        if shapes:
            st.caption(
                f"Drawn shapes ({len(shapes)}): {', '.join(f'{s.id} ({s.type})' for s in shapes)}"
            )
        else:
            st.caption(
                "Draw a line, freehand curve, or zone on the frame, then run via chat or a quick action."
            )

with col_chat:
    st.subheader("Agentic chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if steps := msg.get("steps"):
                elapsed_lbl = f"Completed in {msg.get('seconds', 0):.1f}s"
                with st.status(elapsed_lbl, type="compact", state="complete"):
                    for s_item in steps:
                        with st.status(s_item["label"], type="step", state="complete"):
                            st.markdown(s_item["detail"])
            st.markdown(msg["content"])

    suggestion_slot = st.empty()
    selected_pill = None
    if not st.session_state.messages:
        selected_pill = suggestion_slot.pills(
            "Quick start",
            list(QUICK_SUGGESTIONS.keys()),
            label_visibility="collapsed",
        )

    prompt = st.chat_input(
        "e.g., 'detect cat', 'track cars crossing line_1', 'how many in first 30s?'",
        submit_mode="stop",
    )
    if selected_pill and not prompt:
        prompt = QUICK_SUGGESTIONS[selected_pill]
        suggestion_slot.empty()

    if prompt:
        if media_path is None and st.session_state.last_run_id is None:
            st.warning("Upload an image or video first before running a detection or query.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            effective_type = media_type or "video"
            t0 = time.perf_counter()
            step_records: list[dict[str, str]] = []

            with st.chat_message("assistant"):
                with st.status(":shimmer[Running Pratima pipeline...]", type="compact") as status:
                    with st.status("Planning action with Ollama", type="step") as plan_step:
                        action = plan_user_request(
                            message=prompt,
                            media_type=effective_type,  # type: ignore[arg-type]
                            shapes=shapes,
                            has_prior_run=st.session_state.last_run_id is not None,
                            client=pipeline.ollama,
                        )
                        plan_detail = f"Action: `{action.model_dump()}`"
                        st.markdown(plan_detail)
                        step_records.append({"label": "Planned action", "detail": plan_detail})

                    try:
                        if isinstance(action, QueryEventsAction) or media_path is None:
                            q_text = (
                                action.question if isinstance(action, QueryEventsAction) else prompt
                            )
                            q_run = action.run_id if isinstance(action, QueryEventsAction) else None
                            answer = answer_event_question(
                                q_text,
                                q_run or st.session_state.last_run_id,
                                pipeline.store,
                                client=pipeline.ollama,
                            )
                            reply = f"**Event query result:**\n```json\n{answer}\n```"
                        elif isinstance(action, DetectImageAction):
                            if backend_override != "auto":
                                action.backend = backend_override  # type: ignore[assignment]
                            action.conf = conf
                            with st.status("Running image detection", type="step"):
                                summary = pipeline.run_image(
                                    media_path, action, shapes, prompt_text=prompt
                                )
                            st.session_state.last_run_id = summary.run_id
                            st.session_state.last_summary = summary
                            step_records.append(
                                {
                                    "label": f"Detected with {summary.backend_used}",
                                    "detail": f"{summary.total_detections} objects",
                                }
                            )
                            reply = (
                                f"Detected **{summary.total_detections}** objects using "
                                f"`{summary.backend_used}` (tier: `{summary.tier_used}`)."
                            )
                        elif isinstance(action, TrackVideoAction):
                            if backend_override != "auto":
                                action.backend = backend_override  # type: ignore[assignment]
                            action.tracker = tracker_choice  # type: ignore[assignment]
                            action.stride = stride
                            action.conf = conf
                            prog_bar = st.progress(0.0, text="Initializing video tracker...")

                            def _on_progress(done: int, total: int, msg_txt: str) -> None:
                                frac = min(1.0, max(0.0, done / float(max(1, total))))
                                prog_bar.progress(frac, text=msg_txt)

                            with st.status("Tracking video & evaluating shapes", type="step"):
                                summary = pipeline.run_video(
                                    media_path,
                                    action,
                                    shapes,
                                    prompt_text=prompt,
                                    max_video_width=max_width,
                                    progress_callback=_on_progress,
                                )
                            st.session_state.last_run_id = summary.run_id
                            st.session_state.last_summary = summary
                            step_records.append(
                                {
                                    "label": f"Tracked {summary.frames_processed} frames ({summary.backend_used})",
                                    "detail": f"{summary.total_detections} detections, {summary.total_unique_tracks} unique tracks in {summary.elapsed_s}s",
                                }
                            )
                            reply = (
                                f"**Count: {summary.total_unique_tracks} unique tracked objects** "
                                f"({summary.total_detections} detections across {summary.frames_processed} frames "
                                f"in {summary.elapsed_s}s — run `{summary.run_id}`, `{summary.backend_used}`)."
                            )
                        else:
                            reply = "Unsupported action."

                        total_sec = round(time.perf_counter() - t0, 1)
                        status.update(label=f"Completed in {total_sec}s", state="complete")
                    except Exception as exc:
                        total_sec = round(time.perf_counter() - t0, 1)
                        status.update(label=f"Failed after {total_sec}s", state="error")
                        reply = f"**Error:** {exc}"

                st.markdown(reply)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": reply,
                    "steps": step_records,
                    "seconds": total_sec,
                }
            )
            st.rerun()

summary = st.session_state.get("last_summary")
if summary is not None:
    st.divider()
    st.subheader("Annotated output & metrics")
    total_in = sum(s.in_count for s in summary.shape_stats)
    total_out = sum(s.out_count for s in summary.shape_stats)
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Matched Count (Unique)",
        summary.total_detections if summary.media_type == "image" else summary.total_unique_tracks,
    )
    m2.metric("In / Entered", total_in)
    m3.metric("Out / Exited", total_out)
    st.success(
        f"Run `{summary.run_id}` finished in {summary.elapsed_s}s using `{summary.backend_used}` — "
        f"{summary.frames_processed or 1} frames processed, {summary.total_detections} detections, "
        f"{summary.total_unique_tracks} unique tracks.",
        icon=":material/check_circle:",
    )
    for warn in summary.warnings:
        st.warning(warn)

    out_col1, out_col2 = st.columns([2, 1])
    with out_col1:
        if summary.media_type == "image" and summary.annotated_media_path:
            img_path = Path(summary.annotated_media_path)
            if img_path.is_file():
                img_bytes = img_path.read_bytes()
                st.image(
                    img_bytes,
                    caption="Annotated image output",
                    alt="Annotated image showing detected object boxes and drawn shapes",
                    width="stretch",
                )
                st.download_button(
                    "Download annotated image (.png)",
                    data=img_bytes,
                    file_name=f"pratima_{summary.run_id}_annotated.png",
                    mime="image/png",
                    icon=":material/download:",
                    width="stretch",
                )
        elif summary.media_type == "video" and summary.annotated_media_path:
            vid_path = Path(summary.annotated_media_path)
            if vid_path.is_file() and vid_path.stat().st_size > 128:
                vid_bytes = vid_path.read_bytes()
                st.video(
                    vid_bytes,
                    format="video/mp4",
                    alt="Annotated video showing tracked objects and spatial counters",
                )
                st.download_button(
                    "Download annotated video (.mp4)",
                    data=vid_bytes,
                    file_name=f"pratima_{summary.run_id}_annotated.mp4",
                    mime="video/mp4",
                    icon=":material/download:",
                    width="stretch",
                )
            else:
                st.warning("Annotated video output is empty or missing.")
    with out_col2:
        if summary.shape_stats:
            stats_df = pd.DataFrame([s.model_dump() for s in summary.shape_stats])
            st.dataframe(stats_df, width="stretch")
        else:
            st.info("No shapes were drawn; showing raw detections/tracks.")

        events_rows = pipeline.store.get_run_events(summary.run_id, limit=50)
        if events_rows:
            st.caption("Recent crossing & zone events")
            st.dataframe(pd.DataFrame(events_rows), width="stretch")

        if summary.csv_path and Path(summary.csv_path).is_file():
            csv_bytes = Path(summary.csv_path).read_bytes()
            st.download_button(
                "Download events CSV",
                data=csv_bytes,
                file_name=f"pratima_{summary.run_id}_events.csv",
                mime="text/csv",
                width="stretch",
            )
