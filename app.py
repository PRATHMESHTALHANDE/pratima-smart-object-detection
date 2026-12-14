"""Pratima Streamlit + Konva interactive UI for drawing shapes and chatting with vision models."""

from __future__ import annotations

import os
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
from pratima.hardware import detect_hardware
from pratima.pipeline import VisionPipeline
from pratima.schemas import (
    DetectImageAction,
    DrawnShape,
    NormalizedPoint,
    QueryEventsAction,
    TrackVideoAction,
)

UPLOAD_DIR = Path(os.getenv("PRATIMA_OUTPUT_DIR", "outputs")) / "uploads"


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
            bg_image, caption="Preview Frame (Konva component fallback active)", width=canvas_w
        )
        with st.expander("Manual Shape Input (Fallback)", expanded=False):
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


def main() -> None:
    st.set_page_config(page_title="Pratima — Agentic Object Detection", layout="wide")
    st.title("Pratima — Agentic Object Detection & Spatial Tracking")

    hw = detect_hardware()
    if "pipeline" not in st.session_state:
        ollama_cfg = OllamaConfig(num_gpu=hw.ollama_num_gpu)
        st.session_state.pipeline = VisionPipeline(
            hardware=hw, ollama_client=OllamaClientWrapper(ollama_cfg)
        )
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_run_id" not in st.session_state:
        st.session_state.last_run_id = None
    if "last_summary" not in st.session_state:
        st.session_state.last_summary = None

    with st.sidebar:
        st.header("Hardware & Model Tier")
        st.metric("Active Tier", hw.recommended_tier)
        st.caption(
            f"Device: `{hw.device}` | GPU: `{hw.gpu_name or 'None'}` "
            f"({hw.vram_gib:.2f} GiB) | CUDA: `{hw.cuda_version or 'N/A'}`"
        )
        if hw.sam31_ready:
            st.success("SAM 3.1 Multiplex: READY (Tier 3)")
        else:
            st.info(f"SAM 3.1 Multiplex gated: {hw.sam31_block_reason}")

        backend_override = st.selectbox(
            "Vision Backend",
            ["auto", "yoloe", "yoloe_pf", "grounding_dino", "motion", "sam31"],
            index=0,
        )
        drawing_mode = st.selectbox(
            "Drawing Tool",
            ["line", "freedraw", "polygon", "rect", "circle", "transform"],
            index=0,
        )
        tracker_choice = st.selectbox("Tracker", ["bytetrack", "botsort"], index=0)
        stride = st.slider("Frame Stride (speed vs precision)", 1, 5, 1)
        conf = st.slider("Confidence Threshold", 0.10, 0.80, 0.25, 0.05)

    col_canvas, col_chat = st.columns([3, 2])

    media_path: Path | None = None
    media_type: str | None = None
    shapes: list[DrawnShape] = []

    with col_canvas:
        uploaded = st.file_uploader(
            "Upload Image or Video",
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
                st.caption(f"Video: {w}×{h} @ {fps:.1f} FPS")
            else:
                frame_bgr = read_oriented_image(media_path)
                h, w = frame_bgr.shape[:2]
                st.caption(f"Image: {w}×{h}")

            bg_img, cw, ch = _resize_for_canvas(frame_bgr)
            shapes = _render_konva_canvas(
                bg_img, cw, ch, drawing_mode, upload_key=st.session_state["uploaded_token"]
            )
            if shapes:
                st.caption(f"Drawn shapes: {', '.join(f'{s.id} ({s.type})' for s in shapes)}")

    with col_chat:
        st.subheader("Agentic Chat")
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        prompt = st.chat_input(
            "e.g., 'detect cat', 'track cars crossing line_1', 'how many in first 30s?'"
        )
        if prompt:
            if media_path is None and st.session_state.last_run_id is None:
                st.warning("Upload an image or video first before running a detection or query.")
            else:
                st.session_state.messages.append({"role": "user", "content": prompt})
                pipeline: VisionPipeline = st.session_state.pipeline
                effective_type = media_type or "video"
                action = plan_user_request(
                    message=prompt,
                    media_type=effective_type,  # type: ignore[arg-type]
                    shapes=shapes,
                    has_prior_run=st.session_state.last_run_id is not None,
                    client=pipeline.ollama,
                )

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
                        reply = f"**Event Query Result:**\n```json\n{answer}\n```"
                    elif isinstance(action, DetectImageAction):
                        if backend_override != "auto":
                            action.backend = backend_override  # type: ignore[assignment]
                        action.conf = conf
                        with st.spinner("Running image detection..."):
                            summary = pipeline.run_image(
                                media_path, action, shapes, prompt_text=prompt
                            )
                        st.session_state.last_run_id = summary.run_id
                        st.session_state.last_summary = summary
                        reply = (
                            f"Detected **{summary.total_detections}** objects using `{summary.backend_used}` "
                            f"(tier: `{summary.tier_used}`)."
                        )
                    elif isinstance(action, TrackVideoAction):
                        if backend_override != "auto":
                            action.backend = backend_override  # type: ignore[assignment]
                        action.tracker = tracker_choice  # type: ignore[assignment]
                        action.stride = stride
                        action.conf = conf
                        with st.spinner("Tracking video & evaluating spatial zones..."):
                            summary = pipeline.run_video(
                                media_path, action, shapes, prompt_text=prompt
                            )
                        st.session_state.last_run_id = summary.run_id
                        st.session_state.last_summary = summary
                        reply = (
                            f"Processed run `{summary.run_id}` with `{summary.backend_used}`: "
                            f"**{summary.total_unique_tracks}** unique tracks."
                        )
                    else:
                        reply = "Unsupported action."
                except Exception as exc:
                    reply = f"**Error:** {exc}"

                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.rerun()

    summary = st.session_state.get("last_summary")
    if summary is not None:
        st.divider()
        st.subheader("Annotated Output & Metrics")
        out_col1, out_col2 = st.columns([2, 1])
        with out_col1:
            if summary.media_type == "image" and summary.annotated_media_path:
                st.image(summary.annotated_media_path, caption="Annotated Image")
            elif summary.media_type == "video" and summary.annotated_media_path:
                st.video(summary.annotated_media_path)
        with out_col2:
            if summary.shape_stats:
                stats_df = pd.DataFrame([s.model_dump() for s in summary.shape_stats])
                st.dataframe(stats_df, use_container_width=True)
            if summary.csv_path and Path(summary.csv_path).is_file():
                csv_bytes = Path(summary.csv_path).read_bytes()
                st.download_button(
                    "Download Events CSV",
                    data=csv_bytes,
                    file_name=f"pratima_{summary.run_id}_events.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
