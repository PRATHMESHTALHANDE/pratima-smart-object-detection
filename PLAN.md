# PLAN.md — Pratima Living Implementation Tracker

> **Update Rule:** Every task must pass its verification command(s) and secret scan before marking `done`. Update both `PLAN.md` and `AGENTS.md` on completion.

## Task Backlog

| ID | Phase | Task | Status | Acceptance Criteria | Verification |
|---|---|---|---|---|---|
| `T01` | Governance & Docs | Create `.gitignore`, `.env.example`, Gitleaks/pre-commit/CI guardrails, `AGENTS.md`, `PLAN.md`, `README.md`, and `docs/` | `done` | All guardrail files & `docs/*.md` present | File inspection + `secret_scan.py` |
| `T02` | EGM Review | Run stateless Goldfish 5-pass architecture audit on `docs/architecture.md` & plan | `done` | Goldfish findings logged & all P0/P1/P2 fixes applied | Goldfish subagent report (`d6095a0d`) |
| `T03` | Tooling & Swarm | Initialize Ruflo swarm config, Ralph Loop scripts (`scripts/ralph_loop.*`), `scripts/secret_scan.py`, `pyproject.toml`, and `.venv` | `done` | `.venv` imports core deps; Ruflo v3.88.0 & Ralph scripts ready | `python -c "import supervision, trackers, shapely, pydantic, av"` |
| `T04` | Core Hardware & Schemas | Implement `hardware.py` (Tier 1/2/3 + SAM 3.1 gate) & `schemas.py` | `done` | Unit tests pass for CPU, 4 GB, and ≥ 7.5 GiB profiles | `pytest tests/test_hardware.py` |
| `T05` | Geometry & Storage | Implement normalized coordinates, `LineZone`, `PolygonZone`, `shapely` freehand/curve counter, and SQLite/CSV `EventStore` | `done` | Synthetic trajectories match exact expected counts & debounce | `pytest tests/test_geometry.py` |
| `T06` | Vision Backends | Implement `YOLOEBackend` (`yoloe-26s-seg` / `-pf`), `GroundingDINOBackend`, optional `SAM31Backend`, and `MOG2` fallback + `trackers` | `done` | Unified `sv.Detections` output verified with unit/mock tests | `pytest tests/test_detectors.py` |
| `T07` | Ollama Agent & Pipeline | Implement `qwen3.5:4b` planner, once-per-ID VLM attribute verifier, SQLite QA, and `pipeline.py` | `done` | JSON routing, crop caching, & smoke video run pass | `pytest tests/test_agent_schemas.py tests/test_pipeline_smoke.py` |
| `T08` | UI & Evaluation | Build Streamlit + `streamlit-drawable-konva` app (`app.py`) and `scripts/evaluate_accuracy.py` | `done` | App & evaluator pass lint, format, and smoke scoring | `pytest` + `ruff check` |
| `T09` | Ralph Loop & Security | Run Ralph Loop verification pass, `scripts/secret_scan.py`, `ruff`, full `pytest`, and final Goldfish audit | `done` | Zero test failures, zero lint errors, zero warnings, zero secrets | `scripts/ralph_loop.ps1` |
| `T10` | GitHub Push | Initialize git commits, verify clean status/secrets, create GitHub repo & push (with user confirmation on visibility) | `done` | Remote public repo `PRATHMESHTALHANDE/pratima-smart-object-detection` live & `.env` ignored | `git status` + `gh repo create --push` |
| `T11` | DirectML & Accuracy | Add `YOLODmlBackend` (`yolo11m.onnx` DirectML GPU), coerce `null`/`any` LLM fields, and candidate-only VLM check | `done` | 36.4 FPS on RTX 3050; 22/22 tests pass | `ralph_loop.ps1` |
| `T12` | README Showcase | Format `README.md`, embed crosswalk demo screenshot (`docs/assets/demo-crosswalk-tracking.jpg`) & output metrics, push to GitHub | `done` | Clean `README.md`, `secret_scan.py` pass, pushed to `origin/main` | `secret_scan.py` + `git push` |
