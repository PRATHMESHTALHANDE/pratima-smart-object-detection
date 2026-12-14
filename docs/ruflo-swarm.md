# Ruflo Multi-Agent Swarm (`ruvnet/ruflo`)

Pratima uses **`ruvnet/ruflo`** (`v3.88.0`, initialized via `npx --yes ruflo@latest init`) alongside isolated coding subagents to parallelize independent modules without context contamination.

---

## Swarm Topology (Hierarchical)

```text
Coordinator (Elephant / Orchestrator)
 ├── Vision & Hardware Agent   -> src/pratima/hardware.py, src/pratima/detectors/
 ├── Geometry & Storage Agent  -> src/pratima/geometry/, src/pratima/storage/
 ├── Ollama Agent & UI Agent   -> src/pratima/agent/, src/pratima/pipeline.py, app.py
 └── Goldfish Reviewer Agent   -> Fresh-context audit, tests/, security verification
```

---

## Generated Workspace Files & Git Hygiene
`ruflo init` materialized:
- `.agents/skills/ruflo/SKILL.md` (cross-agent skill discovery)
- `.claude/skills/`, `.claude/agents/`, `.claude/commands/`, `.claude/settings.json`
- `.claude-flow/config.yaml` (runtime config)
- `.mcp.json` and `CLAUDE.md`

Transient runtime directories (`.claude-flow/data/`, `.claude-flow/logs/`, `.claude-flow/sessions/`, `.ruflo/cache/`, `.ruflo/logs/`, `*.bak-*`) are excluded in `.gitignore` so local swarm runtime state never gets committed or risks leaking environment context.

## Health Check & Usage
```powershell
npx ruflo@latest doctor
```
