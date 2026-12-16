# Pratima — Smart Agentic Object Detection & Spatial Tracking

**Pratima** is a 100% free, local-first, open-source **agentic computer-vision tool** (core code licensed under **Apache-2.0**; optional vision weights follow their respective licenses noted below). Draw lines, polygons, rectangles, circles, or freehand curves directly on an image or video first frame, then chat in natural language to detect, track, count crossings, filter by visual attributes, or query saved events.

```text
Chat + Drawn Shapes ─▶ Ollama (qwen3.5:4b) JSON Plan ─▶ Vision Backend (YOLO11m DirectML / YOLOE / Grounding DINO / SAM 3.1)
                                                                      │
SQLite + CSV Event Store ◀─ Once-per-ID VLM Check ◀─ Geometry Engine ◀─ roboflow/trackers (ByteTrack / BoT-SORT)
```

> **Core Design Principle:** The LLM never performs raw bounding-box detection. `qwen3.5:4b` translates your prompt and drawn geometry into typed actions, dedicated vision models detect/segment objects, `roboflow/trackers` maintains persistent IDs, and deterministic geometry computes crossings and dwell times.

---

## Live Demo & Verified Output

Below is a real run (`ea8c098e2672`) on an aerial crosswalk clip (`1920×1080 @ 60 FPS`, downscaled to `1280×720`) using **`yolo_dml` (`YOLO11m` on RTX 3050 via `onnxruntime-directml`)** + **`ByteTrackTracker`**:

![Pratima Crosswalk Tracking Demo](docs/assets/demo-crosswalk-tracking.jpg)

### Observed Run Summary (`ea8c098e2672`)

| Metric | Value |
|---|---|
| **Backend & Acceleration** | `yolo_dml` (`YOLO11m` ONNX via `DmlExecutionProvider` on RTX 3050) |
| **Frames Processed** | `1,020` frames in `58.14s` |
| **Total Detections** | `6,980` (`person`) |
| **Unique Tracked IDs** | `53` |
| **Crosswalk Right Boundary (`obj_y2ap9f6a`)** | `in = 9`, `out = 9` (`18` crossings) |

### Sample Exported Crossing Events (`events.csv`)

| `frame_idx` | `timestamp_s` | `tracker_id` | `base_class` | `shape_id` | `event_type` | `screen_direction` |
|---:|---:|---:|---|---|---|---|
| `62` | `1.0344` | `0` | `person` | `obj_y2ap9f6a_mxq7u2tb` | `cross_out` | `left` |
| `64` | `1.0677` | `2` | `person` | `obj_y2ap9f6a_mxq7u2tb` | `cross_out` | `left` |
| `66` | `1.1011` | `7` | `person` | `obj_au39q2pk_mxq7tufv` | `cross_in` | `right` |
| `119` | `1.9853` | `0` | `person` | `obj_au39q2pk_mxq7tufv` | `cross_out` | `left` |
| `125` | `2.0854` | `7` | `person` | `obj_y2ap9f6a_mxq7u2tb` | `cross_in` | `right` |
| `808` | `13.4801` | `42` | `person` | `obj_au39q2pk_mxq7tufv` | `cross_in` | `right` |
| `859` | `14.3310` | `42` | `person` | `obj_y2ap9f6a_mxq7u2tb` | `cross_in` | `right` |

> Notice how each pedestrian keeps the exact same `tracker_id` (`0`, `2`, `7`, `42`) from entering one edge of the crosswalk to exiting the opposite edge ~1 second later.

---

## Project Capabilities

| Capability | Example Prompt | Execution Pipeline |
|---|---|---|
| **High-Recall COCO Tracking** | *"Track people crossing this line"* | `YOLO11m` (`yolo_dml`) + `ByteTrackTracker` + `LineZone` |
| **Open-Vocabulary Detection** | *"Detect the forklift and safety vest"* | `YOLOE-26s-seg` or `Grounding DINO Tiny` returns boxes & masks |
| **Freehand & Polygon Zones** | *"Count people entering this zone and dwell time"* | `PolygonZone` + `ZoneStateTracker` / `shapely` curves (`enter`, `exit`, `dwell_s`, EOF flush) |
| **Prompt-Free "Track Everything"** | *"Track all objects passing the gate"* | `yoloe-26s-seg-pf.pt` (4,585 classes) + `MOG2` motion fallback |
| **Agentic Attribute Filtering** | *"Count yellow cars crossing this line"* | Base detector + tracker → `qwen3.5:4b` vision checks **only crossing candidates once per ID** |
| **Conversational Post-Run QA** | *"How many crossed in the first 30s?"* | Read-only SQLite query (`?mode=ro`, `SELECT`-only authorizer) with zero re-inference |

---

## Hardware Tiers & Model Routing

Pratima profiles GPU VRAM (GiB), DirectML availability, CUDA, Python, PyTorch, and local Hugging Face cache at startup.

| Tier | Hardware Target | Default Vision Models | Tracking & LLM | SAM 3.1 Status |
|---|---|---|---|---|
| **Tier 1 (`tier1_cpu` / DirectML)** | CPU-only or Windows DirectML GPU (`< 3.5 GiB` CUDA) | `YOLO11m` ONNX DirectML (`~36 FPS` on RTX 3050), `Grounding DINO Tiny` (photos), `YOLOE-26s` | `ByteTrack` / `BoT-SORT` + `qwen3.5:4b` (CPU `num_gpu=0`) | Disabled |
| **Tier 2 (`tier2_4gb`)** | `3.5–7.49 GiB` CUDA VRAM | `YOLO11m` DirectML / `YOLOE-26s-seg` (FP16), `Grounding DINO Tiny` | `ByteTrack` / `BoT-SORT` + `qwen3.5:4b` (CPU `num_gpu=0`) | Disabled (VRAM guard) |
| **Tier 3 (`tier3_sam31`)** | `>= 7.5 GiB` VRAM, Python `>= 3.12`, PyTorch `>= 2.7`, CUDA `>= 12.6`, authorized `facebook/sam3.1` | `SAM 3.1 Multiplex` (`sam3.1_multiplex.pt`) + Tier 2 models | Native SAM 3.1 Object Multiplex + `qwen3.5:4b` | **Enabled** |

---

## Tech Stack Matrix

| Layer | Package / Model | Purpose | License |
|---|---|---|---|
| **Spatial Geometry & Annotations** | [`roboflow/supervision >= 0.32.0`](https://github.com/roboflow/supervision) | `Detections`, `LineZone`, `PolygonZone`, annotators | MIT |
| **Multi-Object Tracking** | [`roboflow/trackers >= 2.0`](https://github.com/roboflow/trackers) | `ByteTrackTracker` (fixed cam), `BoTSORTTracker` (moving cam) | Apache-2.0 |
| **High-Accuracy GPU Fast Path** | `YOLO11m` (`yolo11m.onnx` + `onnxruntime-directml`) | COCO-80 detection on Windows DirectML GPU (bypasses Smart App Control CUDA DLL blocks) | AGPL-3.0 (export) / MIT (ORT) |
| **Open-Vocab & Prompt-Free** | [`ultralytics`](https://github.com/ultralytics/ultralytics) (`yoloe-26s-seg.pt`, `-pf.pt`) | Text-prompted, visual-prompted, and 4,585-class prompt-free segmentation | AGPL-3.0 |
| **Phrase-Rich Photo Detector** | [`IDEA-Research/grounding-dino-tiny`](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | Zero-shot phrase detection on images | Apache-2.0 |
| **Optional High-VRAM Tracker** | [`facebook/sam3.1`](https://huggingface.co/facebook/sam3.1) | Text-prompted video masks + Object Multiplex tracking | Meta SAM License (Gated) |
| **Geometry & Video Export** | `shapely` + `opencv-python-headless` + `ffmpeg` | Freehand `LineString` intersections & browser-playable H.264 MP4 | BSD-3 / Apache-2.0 |
| **Local Agent & VLM Verifier** | [Ollama](https://ollama.com/) (`qwen3.5:4b`) | JSON tool routing (`think=False`), candidate crop verification, SQLite QA | Apache-2.0 |
| **Interactive UI** | `streamlit` + `streamlit-drawable-konva` | First-frame canvas (line/freehand/polygon/rect/circle), live progress, chat | Apache-2.0 / MIT |
| **Data Store** | `sqlite3` + `pandas` | Read-only QA-safe event store (`runs`, `tracked_objects`, `object_attributes`, `events`) | Built-in / BSD-3 |
| **Workflows & Security** | EGM, Ruflo (`ruvnet/ruflo`), Ralph Loop, Gitleaks | Spec audit, multi-agent swarm, automated test loop, secret scanning | Open Source |

---

## Repository Scaffolding

| Path | Role |
|---|---|
| `app.py` | Streamlit + Konva interactive canvas, live progress status, chat, and H.264 video/CSV UI |
| `src/pratima/hardware.py` | GPU/DirectML/CUDA/Python/HF cache profiler & Tier 1/2/3 router |
| `src/pratima/schemas.py` | Pydantic v2 models for normalized shapes, null-safe actions, and class normalization |
| `src/pratima/detectors/` | `YOLODmlBackend`, `YOLOEBackend`, `GroundingDINOBackend`, `SAM31Backend`, `MotionFallback`, `ModelManager` |
| `src/pratima/geometry/` | Oriented frame readers, Konva coordinate normalizer, `LineZone`, `PolygonZone`, `FreehandLineCounter` |
| `src/pratima/storage/` | SQLite + CSV event store (`?mode=ro` + `SELECT`-only QA enforcement) |
| `src/pratima/agent/` | Ollama `qwen3.5:4b` planner, candidate crop attribute verifier, and SQLite QA engine |
| `src/pratima/pipeline.py` | `VisionPipeline` orchestrator with 4K auto-downscaling & `ffmpeg` H.264 export |
| `scripts/` | `ralph_loop.ps1`, `ralph_loop.py`, `secret_scan.py`, `evaluate_accuracy.py` |
| `docs/` | Markdown guides and demo assets |
| `tests/` | Unit, geometry, hardware-gating, agent, smoke, and Streamlit `AppTest` suites |
| `AGENTS.md` / `PLAN.md` | Living multi-agent governance playbook and task backlog |

---

## Quickstart (Windows)

```powershell
# 1. Create virtual environment (Python 3.12+)
python -m venv .venv

# 2. Install Pratima + DirectML GPU + dev/test dependencies
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 3. Copy environment template & optionally add HF_TOKEN for gated models
Copy-Item .env.example .env

# 4. Install pre-commit secret guardrails & run offline scanner
.venv\Scripts\python.exe -m pre_commit install
.venv\Scripts\python.exe scripts\secret_scan.py

# 5. Pull local Ollama model (runs on CPU by default via num_gpu=0)
ollama pull qwen3.5:4b

# 6. Launch Pratima UI
.venv\Scripts\python.exe -m streamlit run app.py
```

> **Note on CUDA PyTorch vs. DirectML:** On Windows 11 with Smart App Control enabled, PyTorch CUDA wheels (`cu126`) may be blocked by `WinError 4551` (`c10_cuda.dll` unsigned). Pratima automatically accelerates standard detection on your NVIDIA/AMD/Intel GPU via **`onnxruntime-directml`** (`yolo_dml`) out of the box.

### Enabling Tier-3 SAM 3.1 (Optional, `>= 7.5 GiB` VRAM Only)
```powershell
.venv\Scripts\python.exe -m pip install -e ".[sam3]"
# Request access at https://huggingface.co/facebook/sam3.1, then authenticate:
.venv\Scripts\python.exe -m huggingface_hub.commands.huggingface_cli login
```

---

## Documentation Index (`docs/`)

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | System diagram, `VisionPipeline` contract, SQLite schema, coordinate scaling |
| [docs/models-and-hardware.md](docs/models-and-hardware.md) | `YOLO11m` DirectML, `YOLOE`, `Grounding DINO Tiny`, `SAM 3.1`, `Qwen3.5:4b`, `ModelManager` |
| [docs/vision-and-geometry.md](docs/vision-and-geometry.md) | Supervision zones, `ByteTrackTracker` vs `BoTSORTTracker`, `shapely` freehand math |
| [docs/egm-workflow.md](docs/egm-workflow.md) | Google Elephant-Goldfish Model spec & fresh-context audit protocol |
| [docs/ralph-loop.md](docs/ralph-loop.md) | Autonomous task-by-task verification loop |
| [docs/ruflo-swarm.md](docs/ruflo-swarm.md) | Ruflo multi-agent swarm setup and role delegation |
| [docs/security-guardrails.md](docs/security-guardrails.md) | Gitleaks, `secret_scan.py`, `.gitignore`, pre-commit, CI secret scanning |
| [docs/evaluation.md](docs/evaluation.md) | Ground-truth video accuracy benchmarking |
