# Accuracy Evaluation Protocol

Automated counts can look convincing while silently under-counting (missed frames, occluded objects) or over-counting (ID switches, border jitter).

---

## 1. Ground-Truth Benchmark Format
Create a JSON manifest alongside 3–5 short hand-counted clips (outside git or in `tests/fixtures/`):

```json
{
  "clips": [
    {
      "name": "traffic_gate_01",
      "video_path": "data/local/traffic_gate_01.mp4",
      "classes": ["car", "truck"],
      "shapes": [
        {
          "id": "line_1",
          "type": "line",
          "points": [[0.1, 0.65], [0.9, 0.65]]
        }
      ],
      "expected": {
        "line_1": {"in": 12, "out": 8}
      }
    }
  ]
}
```

---

## 2. Running the Evaluator
```powershell
python scripts/evaluate_accuracy.py --manifest data/local/benchmark.json --output outputs/eval_report.json
```

The script computes per-clip **Absolute Error**, **MAE**, and **Percentage Accuracy**, helping you tune `conf`, `frame_stride`, `minimum_crossing_threshold`, and `ByteTrack` vs `BoT-SORT` objectively.
