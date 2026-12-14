# Google Elephant-Goldfish Model (EGM) Workflow

Pratima adopts Google's **Elephant-Goldfish Model (`google/elephant-goldfish-model`)** for spec-driven design and bias-free verification.

> **Key Concept:** Long-context AI sessions (**The Elephant**) retain rich memory of goals and trade-offs, but accumulate unstated assumptions and shared blind spots. Stateless sub-agents (**The Goldfish**) start with **zero conversation history** and read only the written artifacts on disk to audit them ruthlessly.

---

## Roles & Workflow Phases

| Phase | Actor | Context Window | Deliverable |
|---|---|---|---|
| **1. Brainstorm ("Grow the Elephant")** | Coordinator (Elephant) | Full conversation | `concepts_brief.md` / `PLAN.md` |
| **2. Draft ("Draft with the Elephant")** | Coordinator (Elephant) | Full conversation | `docs/architecture.md` & `implementation_plan.md` |
| **3. Goldfish 5-Pass Review** | Fresh Subagent (`research` / `self`) | **Zero prior chat history** | Adversarial audit covering: (1) Zoom-out scope, (2) Spec comprehension, (3) Technical critique, (4) Edge-case/VRAM/security gaps, (5) Implementation readiness |
| **4. Resolution & Code** | Coordinator + Workers | Verified spec | Updated `docs/`, `PLAN.md`, `AGENTS.md`, and code |

---

## How Goldfish Reviews Are Run in Pratima
1. Whenever a major spec or implementation milestone is reached (`T02` architecture audit and `T09` final pre-push audit), spawn an isolated subagent via `invoke_subagent`.
2. Pass **only file paths** (never chat rationales) and ask it to hunt for silent failure modes, VRAM OOM risks, coordinate scaling bugs, AGPL/license traps, and secret leaks.
3. Log findings and resolutions in `AGENTS.md` and `PLAN.md`.
