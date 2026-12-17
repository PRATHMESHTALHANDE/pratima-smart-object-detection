"""Once-per-ID VLM attribute verification over best-frame object crops."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pratima.agent.ollama_client import OllamaClientWrapper


def verify_track_attributes(
    crops_by_tid: dict[int, Path],
    attribute_query: str,
    client: OllamaClientWrapper | None,
    max_crops: int = 50,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[int, tuple[bool, str]]:
    """Evaluate an attribute phrase (e.g. 'red', 'wearing helmet') once per unique tracker_id."""
    results: dict[int, tuple[bool, str]] = {}
    if not crops_by_tid:
        return results

    if client is None:
        for tid in crops_by_tid:
            results[tid] = (True, "Ollama client unavailable; kept base-class track.")
        return results

    clothing_words = (
        "shirt",
        "top",
        "t-shirt",
        "tee",
        "jacket",
        "hoodie",
        "coat",
        "dress",
        "pants",
        "vest",
        "uniform",
        "suit",
    )
    is_clothing = any(w in attribute_query.lower() for w in clothing_words)
    hint = (
        "Treat 'shirt', 'top', 't-shirt', 'tee', and dark 'jacket'/'hoodie' flexibly unless contrasted, "
        "and treat very dark/black clothing in night scenes as matching 'black'. "
        if is_clothing
        else ""
    )
    question = (
        f"Focus ONLY on the centered object/person in this crop (ignore background items or people at edges). "
        f"Does it match '{attribute_query}'? {hint}"
        'Reply strictly with JSON {"matched": true/false, "rationale": "short reason"}.'
    )
    total = min(len(crops_by_tid), max_crops)
    for idx, (tid, crop_path) in enumerate(crops_by_tid.items()):
        if idx >= max_crops:
            results[tid] = (False, f"Skipped VLM check beyond max_crops={max_crops} limit.")
            continue
        if progress_callback:
            progress_callback(
                idx + 1,
                total,
                f"Verifying '{attribute_query}' on track #{tid} ({idx + 1}/{total})...",
            )
        if not crop_path.is_file():
            results[tid] = (False, "Crop file missing.")
            continue
        try:
            matched, rationale = client.ask_vision_yes_no(crop_path, question)
            results[tid] = (matched, rationale)
        except Exception as exc:
            results[tid] = (False, f"VLM verification failed ({exc})")
    return results
