# AGENTS.md — Pratima Agentic Engineering Playbook

> **Living Document Rule:** Update this file and `PLAN.md` after every completed task. Record architectural decisions, verification evidence, and any newly discovered constraints.

## 1. Project Mission
Build **Pratima**, a 100% open-source, local-first agentic object detection, segmentation, tracking, and spatial counting tool. Users draw lines, polygons, rectangles, circles, or freehand curves on images or video first frames and chat naturally to detect, count, track, or query events.

---

## 2. Multi-Agent & Workflow Protocols

| Protocol / Tool | Purpose in Pratima | Reference Doc |
|---|---|---|
| **Google Elephant-Goldfish Model (EGM)** | Spec-driven design (`Elephant`) + fresh-context stateless adversarial review (`Goldfish` subagents with zero chat history) | [docs/egm-workflow.md](docs/egm-workflow.md) |
| **Ruflo Swarm (`ruvnet/ruflo`)** | Hierarchical multi-agent workspace orchestration & role partitioning | [docs/ruflo-swarm.md](docs/ruflo-swarm.md) |
| **Ralph Loop** | State-on-disk autonomous loop: 1 task per cycle, backpressure via `pytest` + `ruff` + secret scan, update `PLAN.md`/`AGENTS.md` | [docs/ralph-loop.md](docs/ralph-loop.md) |

### Ruflo / Swarm Agent Roles
| Role | Responsibility Scope | Owned Directories |
|---|---|---|
| **Coordinator (Elephant)** | Maintains architecture alignment, updates `AGENTS.md` & `PLAN.md`, integrates branches/edits | Root, `PLAN.md`, `AGENTS.md` |
| **Vision & Hardware Engineer** | Hardware profiling, `YOLOEBackend`, `GroundingDINOBackend`, optional `SAM31Backend`, `MotionFallback` | `src/pratima/hardware.py`, `src/pratima/detectors/` |
| **Geometry & Storage Engineer** | Normalized coordinates, `LineZone` / `PolygonZone` / `shapely` freehand counters, SQLite + CSV logging | `src/pratima/geometry/`, `src/pratima/storage/` |
| **Agent & UI Engineer** | Ollama `qwen3.5:4b` planner, once-per-ID VLM attribute verifier, SQLite QA, Streamlit Konva UI | `src/pratima/agent/`, `app.py` |
| **Goldfish Reviewer (Stateless)** | Fresh-context audit of specs, code diffs, VRAM safety, and secret leakage with zero conversational bias | `tests/`, security & architecture audits |

---

## 3. Non-Negotiable Engineering & Security Guardrails
1. **Zero Secret Leaks:** Never hardcode API keys, Hugging Face tokens, or credentials. Keep `.env` untracked, scan with `scripts/secret_scan.py` and `gitleaks` (`pre-commit`), and verify `.gitignore` before every commit/push.
2. **VRAM Discipline (4 GB GPU Target):** Never co-locate Ollama (`qwen3.5:4b`) and the vision detector in 4 GB VRAM. Default `OLLAMA_NUM_GPU=0` (CPU) or unload models sequentially on Tier 1/2.
3. **SAM 3.1 Gating:** `SAM31Backend` (`facebook/sam3.1`) must remain an optional Tier-3 plugin (`VRAM >= 7.5 GB`, `Python >= 3.12`, `PyTorch >= 2.7`, `CUDA >= 12.6`, and authorized local weights/HF cache) with clean fallback to YOLOE.
4. **Unified Detection Contract:** Every detector/tracker backend returns `sv.Detections` with `tracker_id` populated for video runs so geometry & logging stay backend-agnostic.
5. **Normalized Coordinates:** UI canvas coordinates must be normalized `[0.0, 1.0]` before scaling to true video `(width, height)`.

---

## 4. Living Task Execution Log

| Timestamp (Local) | Task ID | Summary of Changes & Verification |
|---|---|---|
| 2026-12-14 22:15 | `T01` | Initialized governance (`AGENTS.md`, `PLAN.md`), secret guardrails (`.gitignore`, `.env.example`, `.gitleaks.toml`, `.pre-commit-config.yaml`, CI workflow), `README.md`, and `docs/` documentation suite. |
| 2026-12-14 22:20 | `T02` | Completed stateless Goldfish 5-pass architecture audit (`d6095a0d`) and resolved all P0/P1/P2 findings: fixed `.gitignore` (`*secret*` masking `secret_scan.py`), tightened `.gitleaks.toml`, added Apache-2.0 `LICENSE`, standardized GiB VRAM tiers (`<3.5` / `3.5–7.49` / `>=7.5 GiB`), specified `FrameDetections`, `ModelManager` VRAM eviction, `ZoneStateTracker` EOF flush, Konva/orientation scaling, H.264 video export (`PyAV`), and read-only SQLite QA enforcement. |
| 2026-12-14 22:32 | `T03`–`T08` | Created `.venv` (Python 3.12.10), installed dependencies (`supervision 0.33.3`, `trackers 2.7.1`, `ultralytics 8.4.239`, `transformers 5.27.1`, `streamlit-drawable-konva 0.7.0`, `av 19.1.0`), initialized RuFlo v3.88.0 (`npx ruflo@latest init`), added Ralph Loop (`scripts/ralph_loop.*`) & `scripts/secret_scan.py`, and implemented `hardware.py`, `schemas.py`, `geometry/`, `storage/`, `detectors/`, `agent/`, `pipeline.py`, `app.py`, `evaluate_accuracy.py`, and 16 unit/smoke tests (all passing). |
| 2026-12-14 22:45 | `T09` | Completed stateless Goldfish code & security audit (`93851753`) and resolved all P0/P1/P2 findings: aligned `track_activation_threshold` + dropped `tracker_id < 0`, parameterized `:run_id` SQL bindings, fixed empty-frame `ZoneStateTracker` exits + `base_class` preservation + filtered `ShapeStats`, padded odd dims in `_H264VideoWriter`, persisted image runs in SQLite, fixed `YOLOEBackend` prompt-free latching, keyed Konva/uploads per file, hardened `planner.py`, and tightened `.gitignore` + `secret_scan.py`. |
| 2026-12-14 22:48 | `T10` | Created local git-ignored `.env` + zero-dependency `load_local_env()` (`src/pratima/env.py`), moved CI workflow template to `docs/ci-security-workflow.yml` (for `gh` token without `workflow` scope), verified all 20 unit/smoke tests + secret scan + Ruff gates via Ralph Loop, committed repository, and pushed to public GitHub repo `PRATHMESHTALHANDE/pratima-smart-object-detection`. |
| 2026-12-15 00:18 | `T11` | Added `YOLODmlBackend` (`yolo11m.onnx` via `onnxruntime-directml`, 36.4 FPS on RTX 3050 bypassing Smart App Control CUDA block), auto-routed COCO-80 prompts to `yolo_dml`, coerced LLM `attribute_filter="any"`/`null` placeholders to `None`, restricted VLM attribute verification to shape-crossing candidates, and enabled 1-frame activation for strided tracks. |
| 2026-12-16 20:00 | `T12` | Formatted `README.md` with structured tables, embedded verified crosswalk demo screenshot (`docs/assets/demo-crosswalk-tracking.jpg`), observed run summary (`ea8c098e2672`), and sample `events.csv` output; pushed to GitHub. |
