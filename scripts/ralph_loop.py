"""Ralph Loop runner: disk-backed task inspection & backpressure verification."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

TASK_ROW_RE = re.compile(r"^\|\s*`(T\d+)`\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*`([^`]+)`\s*\|")


def parse_plan(plan_path: Path) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    for line in plan_path.read_text(encoding="utf-8").splitlines():
        match = TASK_ROW_RE.match(line)
        if match:
            tasks.append(
                {
                    "id": match.group(1),
                    "phase": match.group(2),
                    "title": match.group(3),
                    "status": match.group(4),
                }
            )
    return tasks


def run_cmd(cmd: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, output.strip()


def resolve_python(root: Path) -> str:
    venv_py = root / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def run_backpressure(root: Path) -> bool:
    py = resolve_python(root)
    gates = [
        ("Secret Scan", [py, "scripts/secret_scan.py", "--all"]),
        ("Ruff Lint", [py, "-m", "ruff", "check", "app.py", "src", "tests", "scripts"]),
        (
            "Ruff Format",
            [py, "-m", "ruff", "format", "--check", "app.py", "src", "tests", "scripts"],
        ),
        ("Pytest", [py, "-m", "pytest", "-v"]),
    ]
    all_ok = True
    for name, cmd in gates:
        print(f"\n=== Ralph Gate: {name} ===")
        code, output = run_cmd(cmd, root)
        if output:
            print(output)
        if code != 0:
            print(f"[FAILED] {name} exited with {code}")
            all_ok = False
            break
        print(f"[PASSED] {name}")
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Pratima Ralph Loop Verification Harness")
    parser.add_argument(
        "--status-only", action="store_true", help="Print PLAN.md task summary only."
    )
    parser.add_argument("--max-iterations", type=int, default=1, help="Max verification retries.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    tasks = parse_plan(root / "PLAN.md")
    print("=== PLAN.md Task Queue ===")
    for t in tasks:
        print(f"  {t['id']} [{t['status']}] {t['phase']}: {t['title']}")

    if args.status_only:
        return 0

    for attempt in range(1, args.max_iterations + 1):
        print(f"\n--- Ralph Loop Iteration {attempt}/{args.max_iterations} ---")
        if run_backpressure(root):
            print("\nRalph Loop: ALL BACKPRESSURE GATES PASSED.")
            return 0
    print("\nRalph Loop: FAILED after max iterations.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
