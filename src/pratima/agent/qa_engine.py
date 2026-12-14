"""Read-only conversational QA over persisted SQLite run events."""

from __future__ import annotations

import json
import re
from typing import Any

from pratima.agent.ollama_client import OllamaClientWrapper
from pratima.storage.event_store import EventStore

SQL_SYSTEM_PROMPT = """You translate a user analytics question into ONE safe SQLite SELECT query.
Available tables:
- runs(run_id, media_path, backend_name, tier, prompt, fps, frame_width, frame_height, stride, tracker_type, shapes_json, created_at)
- tracked_objects(run_id, tracker_id, base_class, best_conf, crop_path)
- object_attributes(run_id, tracker_id, attribute_query, matched, rationale)
- events(id, run_id, frame_idx, timestamp_s, tracker_id, base_class, shape_id, event_type, screen_direction, dwell_s)

Return JSON: {"sql": "SELECT ...", "explanation": "..."}.
ONLY generate a single SELECT statement filtered by run_id = :run_id when run_id is given."""

TIME_WINDOW_RE = re.compile(r"first\s+(\d+)\s*(second|seconds|s|minute|minutes|min)", re.IGNORECASE)


def _fallback_sql_answer(question: str, run_id: str, store: EventStore) -> str:
    lower = question.lower()
    time_limit_s: float | None = None
    m = TIME_WINDOW_RE.search(lower)
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        time_limit_s = val * 60.0 if unit.startswith("min") else val

    if "dwell" in lower or "time spent" in lower or "average" in lower:
        rows = store.query_readonly(
            """
            SELECT shape_id, COUNT(*) AS exits, ROUND(AVG(dwell_s), 2) AS avg_dwell_s,
                   ROUND(MAX(dwell_s), 2) AS max_dwell_s
            FROM events
            WHERE run_id = ? AND dwell_s IS NOT NULL AND event_type IN ('exit', 'end_of_video_inside')
            GROUP BY shape_id
            """,
            (run_id,),
        )
        return json.dumps(rows, indent=2) if rows else "No zone dwell events recorded for this run."

    params: list[Any] = [run_id]
    where_extra = ""
    if time_limit_s is not None:
        where_extra += " AND timestamp_s <= ?"
        params.append(time_limit_s)

    rows = store.query_readonly(
        f"""
        SELECT shape_id, base_class, event_type, COUNT(DISTINCT tracker_id) AS unique_objects, COUNT(*) AS event_count
        FROM events
        WHERE run_id = ? {where_extra}
        GROUP BY shape_id, base_class, event_type
        ORDER BY shape_id, event_count DESC
        """,
        tuple(params),
    )
    return json.dumps(rows, indent=2) if rows else "No matching events found for this run."


def answer_event_question(
    question: str,
    run_id: str | None,
    store: EventStore,
    client: OllamaClientWrapper | None = None,
) -> str:
    """Answer a follow-up question safely using read-only SQLite queries."""
    target_run = run_id
    if not target_run:
        latest = store.query_readonly("SELECT run_id FROM runs ORDER BY created_at DESC LIMIT 1")
        if not latest:
            return "No runs have been recorded yet. Process an image or video first."
        target_run = str(latest[0]["run_id"])

    if client is not None:
        try:
            prompt = json.dumps({"run_id": target_run, "question": question})
            parsed = client.chat_json(SQL_SYSTEM_PROMPT, prompt)
            sql = str(parsed.get("sql", "")).strip().rstrip(";")
            upper = sql.lstrip().upper()
            if upper.startswith(("SELECT", "WITH")):
                param_count = sql.count(":run_id")
                sql_exec = sql.replace(":run_id", "?")
                params = tuple([target_run] * param_count)
                rows = store.query_readonly(sql_exec, params)
                return json.dumps(rows[:50], indent=2) if rows else "Query returned 0 rows."
        except Exception:
            pass

    return _fallback_sql_answer(question, target_run, store)
