# Pratima — Smart Agentic Object Detection & Spatial Tracking Tool

**Pratima** is a 100% free, local-first, open-source **agentic vision tool** (core code licensed under **Apache-2.0**; optional vision weights follow their respective licenses noted below). Draw lines, polygons, rectangles, circles, or freehand curves directly on an image or the first frame of a video, then chat in natural language to detect, count, track, filter by attributes, or query historical events.

> Core design principle: **The LLM never performs raw bounding-box detection.** Ollama (`qwen3.5:4b`) translates your chat request + drawn geometry into structured commands, dedicated vision models detect/segment objects, `roboflow/trackers` assigns persistent IDs, and deterministic geometry counts crossings and zone dwell time.

---

## Project Capabilities

| Capability | Example User Prompt | How Pratima Executes It |
|---|---|---|
| **Open-Vocabulary Image Detection** | *"Detect the cat in this image"* | `YOLOE-26s-seg` or `Grounding DINO Tiny` returns labeled boxes & masks |
| **Line & Freehand Curve Crossing** | *"Track all objects passing that line"* | `LineZone` (straight) or `shapely` local-normal trajectory intersection (freehand/polyline) |
| **Polygon / Shape Zone Analytics** | *"Count people entering this box and time spent"* | `PolygonZone` + `ZoneStateTracker` computes `enter`, `exit`, `current_count`, and `dwell_s` (including EOF flush) |
| **Prompt-Free "Track Everything"** | *"Track everything crossing the gate"* | `yoloe-26s-seg-pf.pt` (4,585-class built-in vocabulary) + `MotionFallback` (`MOG2`) for novel moving objects |
| **Agentic Attribute & Direction Filtering** | *"Count red cars going left"* | Detector finds `"car"` → tracker assigns ID → `qwen3.5:4b` vision verifies `"red"` **once per ID** → geometry counts filtered tracks |
| **Conversational Post-Run QA** | *"How many trucks crossed in the first 30s?"* | Read-only SQLite query (`?mode=ro`, `SELECT`-only authorizer) without re-running video inference |

---

## Hardware Tiers & Model Routing

Pratima inspects GPU VRAM (in GiB), Python, PyTorch, CUDA, and local Hugging Face cache at startup and routes automatically.

| Tier | Hardware Target | Video & Image Vision Models | Tracking & LLM | SAM 3.1 Status |
|---|---|---|---|---|
| **Tier 1 (`tier1_cpu`)** | CPU-only or `< 3.5 GiB` VRAM | `Grounding DINO Tiny` (photos), `YOLOE-26s` (strided), `MOG2` fallback | `ByteTrack` / `BoT-SORT` + `qwen3.5:4b` (CPU `num_gpu=0`) | Disabled |
| **Tier 2 (`tier2_4gb`)** *(Verified on RTX 3050 4 GB)* | `3.5–7.49 GiB` VRAM | `YOLOE-26s-seg` (FP16 video), `YOLOE-26s-seg-pf` (prompt-free), `Grounding DINO Tiny` (FP16 photos) | `ByteTrack` / `BoT-SORT` + `qwen3.5:4b` (CPU `num_gpu=0`) | Disabled (VRAM guard) |
| **Tier 3 (`tier3_sam31`)** | `>= 7.5 GiB` VRAM, Python `>= 3.12`, PyTorch `>= 2.7`, CUDA `>= 12.6`, authorized `facebook/sam3.1` | `SAM 3.1 Multiplex` (`sam3.1_multiplex.pt`) + Tier 2 models | Native SAM 3.1 Object Multiplex tracking + `qwen3.5:4b` | **Enabled** |

---

## Tech Stack Matrix

| Layer | Package / Model | Purpose | License |
|---|---|---|---|
| **Spatial Geometry & Annotations** | [`roboflow/supervision >= 0.32.0`](https://github.com/roboflow/supervision) | `Detections`, `LineZone`, `PolygonZone`, annotators | MIT |
| **Multi-Object Tracking** | [`roboflow/trackers`](https://github.com/roboflow/trackers) | `ByteTrackTracker` (fixed cam), `BoTSORTTracker` (moving cam) | Apache-2.0 |
| **Fast Open-Vocab Detector** | [`ultralytics`](https://github.com/ultralytics/ultralytics) (`yoloe-26s-seg.pt`, `-pf.pt`) | Open-vocab text/visual/prompt-free detection & masks | AGPL-3.0 *(optional swap to Grounding DINO for Apache-2.0)* |
| **High-Accuracy GPU Fast Path** | `YOLO11m` (`yolo11m.onnx` + `onnxruntime-directml`) | High-recall COCO-80 detection on Windows DirectML GPU (~36 FPS on RTX 3050) | AGPL-3.0 (export) / MIT (ORT) |
| **Phrase-Rich Photo Detector** | [`IDEA-Research/grounding-dino-tiny`](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | High-accuracy zero-shot phrase detection on images | Apache-2.0 |
| **Fixed-Cam Motion Fallback** | `opencv-python-headless` (`MOG2`) | Class-agnostic moving object fallback | Apache-2.0 |
| **Optional High-VRAM Video Tracker** | [`facebook/sam3.1`](https://huggingface.co/facebook/sam3.1) | Text-prompted video masks + Object Multiplex tracking | Meta SAM License (Gated) |
| **Freehand Curve Geometry & Video** | `shapely` + `numpy` + `av` (PyAV) | Segment trajectory intersection & browser-playable H.264 MP4 | BSD-3-Clause / BSD-3-Clause |
| **Local Agent & Vision Verifier** | [Ollama](https://ollama.com/) (`qwen3.5:4b`) | JSON tool routing (`think=False`), once-per-ID crop check, QA | Apache-2.0 |
| **Interactive UI** | `streamlit` + `streamlit-drawable-konva` | First-frame canvas (line/polygon/freehand/rect/circle) + chat | Apache-2.0 / MIT |
| **Data Store** | `sqlite3` + `pandas` | Read-only QA-safe event store (`runs`, `tracked_objects`, `object_attributes`, `events`) | Built-in / BSD-3 |
| **Engineering Workflows & Security** | EGM, Ruflo (`ruvnet/ruflo`), Ralph Loop, Gitleaks | Spec audit, multi-agent swarm, test loop, secret scanning | Open Source |

---

## Repository Scaffolding

| Path | Role |
|---|---|
| `app.py` | Streamlit + Konva interactive canvas, chat, and H.264 annotated video/CSV UI |
| `src/pratima/hardware.py` | GPU/CUDA/Python/HF cache profiler & Tier 1/2/3 router |
| `src/pratima/schemas.py` | Pydantic v2 models for normalized shapes, agent actions, and events |
| `src/pratima/detectors/` | Swappable `YOLOEBackend`, `GroundingDINOBackend`, `SAM31Backend`, `MotionFallback`, `ModelManager` |
| `src/pratima/geometry/` | Oriented frame reader, normalized coordinate mapper, `LineZone`, `PolygonZone`, `FreehandLineCounter` |
| `src/pratima/storage/` | SQLite + CSV event store (with `?mode=ro` + `SELECT`-only QA enforcement) |
| `src/pratima/agent/` | Ollama `qwen3.5:4b` planner, once-per-ID attribute verifier, and SQLite QA engine |
| `src/pratima/pipeline.py` | `VisionPipeline` orchestrator |
| `scripts/` | `ralph_loop.ps1`, `ralph_loop.py`, `secret_scan.py`, `evaluate_accuracy.py` |
| `docs/` | Markdown guides for every model, library, workflow, and guardrail |
| `tests/` | Automated unit, geometry, hardware-gating, agent, and smoke tests |
| `AGENTS.md` / `PLAN.md` | Living multi-agent governance playbook and task backlog |

---

## Quickstart

```powershell
# 1. Create and activate virtual environment with uv
uv venv --python 3.12 .venv
# Option A (if PowerShell ExecutionPolicy allows): .venv\Scripts\Activate.ps1
# Option B (always works on Windows): use .venv\Scripts\python.exe directly

# 2. Install core dependencies (plus CUDA 12.6 PyTorch for NVIDIA GPUs)
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.venv\Scripts\python.exe -m pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 3. Install pre-commit secret guardrails & run offline scanner
.venv\Scripts\python.exe -m pre_commit install
.venv\Scripts\python.exe scripts\secret_scan.py

# 4. Pull local Ollama model (runs on CPU by default via num_gpu=0)
ollama pull qwen3.5:4b

# 5. Launch Pratima UI
.venv\Scripts\python.exe -m streamlit run app.py
```

### Enabling Tier-3 SAM 3.1 (Optional, ≥ 7.5 GiB VRAM Only)
```powershell
uv pip install --python .venv\Scripts\python.exe -e ".[sam3]"
# Request access at https://huggingface.co/facebook/sam3.1, then authenticate:
.venv\Scripts\python.exe -m huggingface_hub.commands.huggingface_cli login
```

---

## Documentation Index (`docs/`)

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | System diagram, `VisionPipeline` contract, SQLite schema, coordinate scaling |
| [docs/models-and-hardware.md](docs/models-and-hardware.md) | YOLOE, Grounding DINO Tiny, SAM 3.1, Qwen3.5:4b, `ModelManager` VRAM eviction |
| [docs/vision-and-geometry.md](docs/vision-and-geometry.md) | Supervision zones, `ByteTrackTracker` vs `BoTSORTTracker`, `shapely` freehand math |
| [docs/egm-workflow.md](docs/egm-workflow.md) | Google Elephant-Goldfish Model spec & fresh-context audit protocol |
| [docs/ralph-loop.md](docs/ralph-loop.md) | Autonomous task-by-task verification loop |
| [docs/ruflo-swarm.md](docs/ruflo-swarm.md) | Ruflo multi-agent swarm setup and role delegation |
| [docs/security-guardrails.md](docs/security-guardrails.md) | Gitleaks, `secret_scan.py`, `.gitignore`, pre-commit, CI secret scanning |
| [docs/evaluation.md](docs/evaluation.md) | Ground-truth video accuracy benchmarking |
