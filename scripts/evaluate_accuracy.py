"""Ground-truth benchmark evaluator comparing Pratima counts against hand-counted JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pratima.pipeline import VisionPipeline
from pratima.schemas import DrawnShape, TrackVideoAction


def score_predictions(
    expected: dict[str, dict[str, int]], predicted_stats: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare expected per-shape in/out counts with predicted ShapeStats dicts."""
    by_id = {s["shape_id"]: s for s in predicted_stats}
    errors: list[int] = []
    details: dict[str, Any] = {}
    for shape_id, exp in expected.items():
        pred = by_id.get(shape_id, {"in_count": 0, "out_count": 0})
        err_in = abs(int(pred.get("in_count", 0)) - int(exp.get("in", 0)))
        err_out = abs(int(pred.get("out_count", 0)) - int(exp.get("out", 0)))
        errors.extend([err_in, err_out])
        details[shape_id] = {
            "expected": exp,
            "predicted": {"in": pred.get("in_count", 0), "out": pred.get("out_count", 0)},
            "abs_error_in": err_in,
            "abs_error_out": err_out,
        }
    mae = sum(errors) / len(errors) if errors else 0.0
    return {"mae": round(mae, 3), "details": details}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Pratima accuracy against ground-truth clips."
    )
    parser.add_argument("--manifest", required=True, help="Path to ground-truth benchmark JSON.")
    parser.add_argument(
        "--output", default="outputs/eval_report.json", help="Output report JSON path."
    )
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pipeline = VisionPipeline()
    clip_reports: list[dict[str, Any]] = []

    for clip in manifest.get("clips", []):
        shapes = [DrawnShape.model_validate(s) for s in clip.get("shapes", [])]
        action = TrackVideoAction(
            classes=clip.get("classes", []),
            prompt_free=not bool(clip.get("classes")),
            shape_ids=[s.id for s in shapes],
        )
        summary = pipeline.run_video(clip["video_path"], action, shapes, prompt_text="eval")
        scored = score_predictions(
            clip.get("expected", {}),
            [s.model_dump() for s in summary.shape_stats],
        )
        clip_reports.append({"name": clip["name"], "run_id": summary.run_id, **scored})

    report = {
        "clips": clip_reports,
        "overall_mae": round(sum(c["mae"] for c in clip_reports) / len(clip_reports), 3)
        if clip_reports
        else 0.0,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
