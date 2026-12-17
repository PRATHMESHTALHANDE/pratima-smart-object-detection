"""Tests for Ollama agent planner, thinking-block stripping, VLM crop verification, and SQLite QA."""

import sqlite3
from pathlib import Path

import pytest

from pratima.agent.attribute_verifier import verify_track_attributes
from pratima.agent.ollama_client import extract_json_object, strip_thinking_blocks
from pratima.agent.planner import plan_user_request
from pratima.agent.qa_engine import answer_event_question
from pratima.geometry.zones import GeometryEvent
from pratima.schemas import (
    DetectImageAction,
    DrawnShape,
    NormalizedPoint,
    QueryEventsAction,
    TrackVideoAction,
)
from pratima.storage.event_store import EventStore


class _FakeOllamaClient:
    def __init__(self, json_reply=None, vision_reply=(True, "looks red")) -> None:
        self.json_reply = json_reply or {}
        self.vision_reply = vision_reply
        self.vision_calls = 0

    def chat_json(self, system_prompt, user_prompt, schema=None):
        return self.json_reply

    def ask_vision_yes_no(self, image_path, question):
        self.vision_calls += 1
        return self.vision_reply


def test_strip_thinking_and_extract_json() -> None:
    raw = '<think>let me reason carefully</think>\n```json\n{"action": "detect_image", "classes": ["cat"]}\n```'
    assert strip_thinking_blocks(raw).startswith("```json")
    parsed = extract_json_object(raw)
    assert parsed == {"action": "detect_image", "classes": ["cat"]}


def test_planner_mock_and_offline_fallback() -> None:
    line = DrawnShape(
        id="line_1",
        type="line",
        points=[NormalizedPoint(x=0.1, y=0.5), NormalizedPoint(x=0.9, y=0.5)],
    )
    mock_client = _FakeOllamaClient(
        json_reply={
            "action": "track_video",
            "classes": ["car"],
            "attribute_filter": "red",
            "direction_filter": "left",
            "shape_ids": ["line_1"],
        }
    )
    act = plan_user_request("count red cars going left", "video", [line], client=mock_client)  # type: ignore[arg-type]
    assert isinstance(act, TrackVideoAction)
    assert act.classes == ["car"]
    assert act.attribute_filter == "red"
    assert act.direction_filter == "left"

    # Offline fallback tests
    img_act = plan_user_request("detect cat in image", "image", [], client=None)
    assert isinstance(img_act, DetectImageAction)
    assert "cat" in img_act.classes

    pf_act = plan_user_request("track all objects passing that line", "video", [line], client=None)
    assert isinstance(pf_act, TrackVideoAction)
    assert pf_act.prompt_free is True

    qa_act = plan_user_request(
        "how many trucks in the first minute?", "video", [line], has_prior_run=True, client=None
    )
    assert isinstance(qa_act, QueryEventsAction)


def test_vlm_attribute_verifier_once_per_id_and_cap(tmp_path: Path) -> None:
    crops = {}
    for tid in range(1, 6):
        p = tmp_path / f"id_{tid}.jpg"
        p.write_bytes(b"fakejpeg")
        crops[tid] = p

    fake = _FakeOllamaClient(vision_reply=(True, "red vehicle"))
    res = verify_track_attributes(crops, "red", client=fake, max_crops=3)  # type: ignore[arg-type]
    assert fake.vision_calls == 3
    assert res[1][0] is True
    assert res[4][0] is False


def test_planner_ignores_preposition_in_and_enforces_media_type() -> None:
    line = DrawnShape(
        id="line_1",
        type="line",
        points=[NormalizedPoint(x=0.1, y=0.5), NormalizedPoint(x=0.9, y=0.5)],
    )
    vid_act = plan_user_request("cars in the zone", "video", [line], client=None)
    assert isinstance(vid_act, TrackVideoAction)
    assert vid_act.direction_filter == "any"

    mismatch_llm = _FakeOllamaClient(json_reply={"action": "detect_image", "classes": ["car"]})
    enforced = plan_user_request("count cars", "video", [line], client=mismatch_llm)  # type: ignore[arg-type]
    assert isinstance(enforced, TrackVideoAction)

    # Exact regression: Ollama returning null defaults + plural 'people'
    null_llm = _FakeOllamaClient(
        json_reply={
            "action": "track_video",
            "classes": ["people"],
            "direction_filter": None,
            "stride": None,
            "shape_ids": ["line_1"],
        }
    )
    coerced = plan_user_request(
        "People crossing road should be counted crossing this line",
        "video",
        [line],
        client=null_llm,  # type: ignore[arg-type]
    )
    assert isinstance(coerced, TrackVideoAction)
    assert coerced.classes == ["person"]
    assert coerced.direction_filter == "any"

    fb_people = plan_user_request(
        "People crossing road should be counted crossing this line",
        "video",
        [line],
        client=None,
    )
    assert isinstance(fb_people, TrackVideoAction)
    assert fb_people.classes == ["person"]

    # Coerce placeholder attribute_filter="any" -> None
    any_attr_llm = _FakeOllamaClient(
        json_reply={
            "action": "track_video",
            "classes": ["car"],
            "attribute_filter": "any",
            "shape_ids": ["line_1"],
        }
    )
    cleaned = plan_user_request("Track cars in this video", "video", [line], client=any_attr_llm)  # type: ignore[arg-type]
    assert isinstance(cleaned, TrackVideoAction)
    assert cleaned.attribute_filter is None

    # Person-role queries ("police") map to COCO "person" + VLM attribute_filter
    police_fb = plan_user_request("Track police only", "video", [line], client=None)
    assert isinstance(police_fb, TrackVideoAction)
    assert police_fb.classes == ["person"]
    assert police_fb.attribute_filter == "police officer"

    police_llm = _FakeOllamaClient(
        json_reply={
            "action": "track_video",
            "classes": ["police"],
            "attribute_filter": None,
            "shape_ids": ["line_1"],
        }
    )
    police_act = plan_user_request("Track police only", "video", [line], client=police_llm)  # type: ignore[arg-type]
    assert isinstance(police_act, TrackVideoAction)
    assert police_act.classes == ["person"]
    assert police_act.attribute_filter == "police officer"

    police_car_fb = plan_user_request("Track police car", "video", [line], client=None)
    assert isinstance(police_car_fb, TrackVideoAction)
    assert police_car_fb.classes == ["car"]
    assert police_car_fb.attribute_filter == "police"


def test_readonly_sqlite_blocks_mutations(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "events.sqlite")
    store.create_run(
        run_id="r1",
        media_path="clip.mp4",
        backend_name="yoloe",
        tier="tier2_4gb",
        prompt="count cars",
        fps=30.0,
        frame_width=640,
        frame_height=480,
        stride=1,
        tracker_type="bytetrack",
        shapes=[],
    )
    store.append_events(
        "r1",
        [GeometryEvent(5, 0.2, 1, "car", "line_1", "cross_in", "right")],
    )

    with pytest.raises(sqlite3.DatabaseError):
        store.query_readonly("DELETE FROM events")

    ans = answer_event_question("how many in first 30 seconds?", "r1", store, client=None)
    assert "car" in ans
