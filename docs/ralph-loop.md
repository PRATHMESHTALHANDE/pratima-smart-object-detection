# Ralph Loop — Autonomous Verification Cycle

Inspired by Geoffrey Huntley's **Ralph Wiggum Loop**, Pratima uses disk-persisted state (`PLAN.md` and `AGENTS.md`) and automated backpressure instead of fragile long-lived chat memory.

---

## How `scripts/ralph_loop.ps1` Works

```text
Read PLAN.md next pending/in-progress task
   -> Execute focused edit / check
   -> Run Backpressure Gates:
        1. scripts/secret_scan.py (Zero secret patterns)
        2. ruff check src tests scripts
        3. pytest -v
   -> If ALL pass: mark task done in PLAN.md + append AGENTS.md log
   -> If ANY fail: capture failure log, fix, and retry (up to MaxIterations)
```

---

## Running Locally
```powershell
# Run verification loop once across all gates
.\scripts\ralph_loop.ps1 -MaxIterations 3 -VerifyOnly

# Inspect current task queue status
.\scripts\ralph_loop.ps1 -StatusOnly
```

Using a deterministic script ensures every succeeding task keeps `AGENTS.md` and `PLAN.md` synchronized and prevents regressions or secret leaks from slipping in.
