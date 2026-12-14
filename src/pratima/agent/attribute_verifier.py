"""Once-per-ID VLM attribute verification over best-frame object crops."""

from __future__ import annotations

from pathlib import Path

from pratima.agent.ollama_client import OllamaClientWrapper


def verify_track_attributes(
    crops_by_tid: dict[int, Path],
    attribute_query: str,
    client: OllamaClientWrapper | None,
    max_crops: int = 25,
) -> dict[int, tuple[bool, str]]:
    """Evaluate an attribute phrase (e.g. 'red', 'wearing helmet') once per unique tracker_id."""
    results: dict[int, tuple[bool, str]] = {}
    if not crops_by_tid:
        return results

    if client is None:
        for tid in crops_by_tid:
            results[tid] = (True, "Ollama client unavailable; kept base-class track.")
        return results

    question = (
        f"Does the main object in this crop match the attribute '{attribute_query}'? "
        'Reply with JSON {"matched": true/false, "rationale": "short reason"}.'
    )
    for idx, (tid, crop_path) in enumerate(sorted(crops_by_tid.items())):
        if idx >= max_crops:
            results[tid] = (False, f"Skipped VLM check beyond max_crops={max_crops} limit.")
            continue
        if not crop_path.is_file():
            results[tid] = (False, "Crop file missing.")
            continue
        try:
            matched, rationale = client.ask_vision_yes_no(crop_path, question)
            results[tid] = (matched, rationale)
        except Exception as exc:
            results[tid] = (False, f"VLM verification failed ({exc})")
    return results
