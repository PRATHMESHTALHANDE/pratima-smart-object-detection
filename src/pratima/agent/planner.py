"""Intent planner converting chat + drawn shapes into typed AgentAction schemas."""

from __future__ import annotations

import json
import re
from typing import Literal

from pratima.agent.ollama_client import OllamaClientWrapper
from pratima.schemas import (
    CLASS_SYNONYMS,
    AgentAction,
    DetectImageAction,
    DirectionFilter,
    DrawnShape,
    QueryEventsAction,
    TrackerChoice,
    TrackVideoAction,
)

PERSON_ROLE_ATTRIBUTES: dict[str, str] = {
    "police": "police officer",
    "policeman": "police officer",
    "policewoman": "police officer",
    "police officer": "police officer",
    "cop": "police officer",
    "cops": "police officer",
    "officer": "police officer",
    "security": "security guard",
    "guard": "security guard",
    "security guard": "security guard",
    "firefighter": "firefighter",
    "fireman": "firefighter",
    "doctor": "doctor",
    "nurse": "nurse",
    "soldier": "soldier",
    "worker": "worker",
}

_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle", "van", "vehicle"}


def _normalize_person_roles(
    classes: list[str], attribute_filter: str | None
) -> tuple[list[str], str | None]:
    """Map person-role nouns (e.g. 'police') to 'person' + VLM attribute_filter."""
    has_vehicle = any(c in _VEHICLE_CLASSES for c in classes)
    out_classes: list[str] = []
    attr = attribute_filter
    for cls in classes:
        key = cls.strip().lower()
        if key in PERSON_ROLE_ATTRIBUTES:
            if has_vehicle:
                attr = attr or key
                continue
            if "person" not in out_classes:
                out_classes.append("person")
            role_attr = PERSON_ROLE_ATTRIBUTES[key]
            if not attr:
                attr = role_attr
            elif role_attr not in attr.lower():
                attr = f"{attr} {role_attr}"
        elif cls not in out_classes:
            out_classes.append(cls)
    return out_classes, attr


PLANNER_SYSTEM_PROMPT = """You are Pratima's spatial vision planner.
Convert the user's message and the currently drawn shapes into ONE JSON object matching one of:
1) {"action":"detect_image","classes":["cat"],"prompt_free":false,"attribute_filter":null,"shape_ids":[],"backend":"auto","conf":0.25}
2) {"action":"track_video","classes":["car"],"prompt_free":false,"attribute_filter":"red","direction_filter":"left","shape_ids":["line_1"],"tracker":"bytetrack","backend":"auto","stride":1,"conf":0.25}
3) {"action":"query_events","question":"how many trucks crossed in the first minute?"}

Rules:
- Use singular physical object nouns in "classes" (e.g. "person" instead of "people", "car" instead of "cars").
- Never set direction_filter, tracker, backend, stride, or conf to null; use "any" for direction_filter when unspecified.
- For "all objects" / "everything", set "prompt_free": true and "classes": [].
- For color/clothing/attribute phrases like "red car" or "person with helmet", put the base noun ("car", "person") in "classes" and put the modifier ("red", "with helmet") in "attribute_filter".
- For human roles, uniforms, or occupations (e.g. "police", "police officer", "cop", "security guard", "firefighter", "doctor", "nurse", "soldier"), set "classes": ["person"] and put the role/uniform in "attribute_filter" (e.g. "police officer").
- If the user mentions moving/handheld camera, set "tracker": "botsort"; otherwise "bytetrack".
- If media_type is "video" and the user asks about counts/history from an already completed run (e.g. "how many crossed in the first minute?"), choose "query_events".
- Output valid JSON only."""


def fallback_parse_request(
    message: str,
    media_type: Literal["image", "video"],
    shapes: list[DrawnShape],
    has_prior_run: bool = False,
) -> AgentAction:
    """Deterministic keyword parser used if Ollama is unreachable."""
    text = message.strip()
    lower = text.lower()
    shape_ids = [s.id for s in shapes]

    if (
        has_prior_run
        and any(
            kw in lower
            for kw in ("first ", "minute", "second", "average", "dwell", "how many ", "list ")
        )
        and not any(kw in lower for kw in ("track", "detect", "re-run", "rerun"))
    ):
        return QueryEventsAction(question=text)

    prompt_free = any(
        phrase in lower for phrase in ("all objects", "everything", "anything", "every object")
    )

    direction: DirectionFilter = "any"
    for cand in ("left", "right", "up", "down"):
        if re.search(rf"\b{cand}\b", lower):
            direction = cand  # type: ignore[assignment]
            break
    if direction == "any":
        if re.search(r"\b(?:going in|entering|incoming|moving in|cross in)\b", lower):
            direction = "in"
        elif re.search(r"\b(?:going out|exiting|outgoing|moving out|cross out)\b", lower):
            direction = "out"

    tracker: TrackerChoice = (
        "botsort"
        if any(w in lower for w in ("moving camera", "handheld", "panning", "drone"))
        else "bytetrack"
    )

    color_words = ("red", "blue", "green", "white", "black", "yellow", "orange", "silver")
    found_attr = next((c for c in color_words if re.search(rf"\b{c}\b", lower)), None)

    stop_words = {
        "detect",
        "find",
        "count",
        "counted",
        "counting",
        "track",
        "tracking",
        "show",
        "see",
        "all",
        "objects",
        "object",
        "everything",
        "anything",
        "passing",
        "crossing",
        "cross",
        "that",
        "this",
        "these",
        "those",
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "to",
        "from",
        "into",
        "onto",
        "across",
        "through",
        "image",
        "photo",
        "picture",
        "video",
        "clip",
        "frame",
        "scene",
        "line",
        "zone",
        "polygon",
        "box",
        "circle",
        "curve",
        "road",
        "street",
        "sidewalk",
        "pavement",
        "ground",
        "floor",
        "going",
        "moving",
        "walking",
        "left",
        "right",
        "up",
        "down",
        "out",
        "and",
        "or",
        "of",
        "with",
        "should",
        "would",
        "could",
        "can",
        "must",
        "need",
        "want",
        "be",
        "is",
        "are",
        "was",
        "were",
        "please",
        "how",
        "many",
        "here",
        "there",
        "only",
        "just",
        *color_words,
    }
    tokens = re.findall(r"[a-zA-Z]+", lower)
    classes: list[str] = []
    if not prompt_free:
        for tok in tokens:
            if tok not in stop_words and len(tok) > 1:
                mapped = CLASS_SYNONYMS.get(tok)
                if mapped is None:
                    mapped = (
                        tok[:-1]
                        if tok.endswith("s") and len(tok) > 3 and not tok.endswith("ss")
                        else tok
                    )
                if mapped not in classes:
                    classes.append(mapped)
        classes = classes[:5]
        if not classes:
            prompt_free = True

    classes, found_attr = _normalize_person_roles(classes, found_attr)

    if media_type == "image":
        return DetectImageAction(
            classes=classes,
            prompt_free=prompt_free,
            attribute_filter=found_attr,
            shape_ids=shape_ids,
        )

    return TrackVideoAction(
        classes=classes,
        prompt_free=prompt_free,
        attribute_filter=found_attr,
        direction_filter=direction,
        shape_ids=shape_ids,
        tracker=tracker,
    )


def plan_user_request(
    message: str,
    media_type: Literal["image", "video"],
    shapes: list[DrawnShape],
    has_prior_run: bool = False,
    client: OllamaClientWrapper | None = None,
) -> AgentAction:
    """Route user message through Ollama qwen3.5:4b with safe fallback."""
    if client is None:
        return fallback_parse_request(message, media_type, shapes, has_prior_run=has_prior_run)

    payload = {
        "media_type": media_type,
        "has_prior_run": has_prior_run,
        "drawn_shapes": [{"id": s.id, "type": s.type} for s in shapes],
        "user_message": message,
    }
    try:
        raw = client.chat_json(PLANNER_SYSTEM_PROMPT, json.dumps(payload))
        action_name = raw.get("action")
        if action_name == "query_events":
            return QueryEventsAction.model_validate(raw)
        if media_type == "image" and action_name in {"detect_image", "track_video"}:
            raw_copy = {**raw, "action": "detect_image"}
            act = DetectImageAction.model_validate(raw_copy)
            act.classes, act.attribute_filter = _normalize_person_roles(
                act.classes, act.attribute_filter
            )
            return act
        if media_type == "video" and action_name in {"track_video", "detect_image"}:
            raw_copy = {**raw, "action": "track_video"}
            act_v = TrackVideoAction.model_validate(raw_copy)
            act_v.classes, act_v.attribute_filter = _normalize_person_roles(
                act_v.classes, act_v.attribute_filter
            )
            return act_v
    except Exception:
        pass

    return fallback_parse_request(message, media_type, shapes, has_prior_run=has_prior_run)
