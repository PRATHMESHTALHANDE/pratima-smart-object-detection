"""Offline secret scanner backpressure script for Pratima."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("HuggingFace Token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI Key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub PAT", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("GitHub Fine-Grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private Key Block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    (
        "Hardcoded Secret Assignment",
        re.compile(
            r"""(?i)\b(?:hf_token|api_key|secret_key|password|access_token)\s*=\s*["'](?!DUMMY_|EXAMPLE_|\$\{|\s*$)[^"']{12,}["']"""
        ),
    ),
]

ALLOWLIST_PATHS = (
    ".env.example",
    "scripts/secret_scan.py",
)

TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".yml",
    ".yaml",
    ".toml",
    ".json",
    ".ps1",
    ".sh",
    ".txt",
    ".env",
}


def iter_candidate_files(root: Path, scan_all: bool) -> list[Path]:
    """Return workspace files to scan, preferring git ls-files when available."""
    if not scan_all:
        try:
            res = subprocess.run(
                ["git", "ls-files"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
            files = [root / line.strip() for line in res.stdout.splitlines() if line.strip()]
            if files:
                return [p for p in files if p.is_file()]
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

    skip_dirs = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".ruff_cache",
        ".pytest_cache",
        "node_modules",
        ".ruflo",
    }
    results: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.suffix.lower() in TEXT_EXTENSIONS or path.name.startswith(".env"):
            results.append(path)
    return results


def _is_git_ignored(path: Path, root: Path) -> bool:
    """Return True if git ignores this path and it is not tracked in the index."""
    try:
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", str(path)],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if tracked.returncode == 0:
            return False
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", str(path)],
            cwd=root,
            capture_output=True,
            text=True,
        )
        return ignored.returncode == 0
    except FileNotFoundError:
        return False


def scan_file(path: Path, root: Path) -> list[str]:
    """Return list of human-readable secret findings for a single file."""
    rel = path.relative_to(root).as_posix()
    if rel in ALLOWLIST_PATHS or rel.startswith("tests/fixtures/"):
        return []
    if rel == ".env" or rel.startswith(".env."):
        if _is_git_ignored(path, root):
            return []
        return [f"{rel}: .env file is tracked or not ignored by .gitignore"]
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if "gitleaks:allow" in line:
            continue
        for label, pattern in SECRET_PATTERNS:
            match = pattern.search(line)
            if match:
                snippet = match.group(0)
                if "DUMMY_" in snippet or "EXAMPLE_" in snippet:
                    continue
                findings.append(f"{rel}:{lineno}: potential {label}")
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan repository for accidental secrets.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Scan all non-ignored text files instead of git ls-files.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    files = iter_candidate_files(root, scan_all=args.all)
    all_findings: list[str] = []
    for path in files:
        all_findings.extend(scan_file(path, root))

    if all_findings:
        print("SECRET SCAN FAILED:")
        for item in all_findings:
            print(f"  - {item}")
        return 1

    print(f"Secret scan passed ({len(files)} files checked, 0 findings).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
