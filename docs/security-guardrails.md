# Security & Secret Guardrails

Pratima enforces **defense-in-depth** so API keys, Hugging Face tokens, private keys, model weights, and local media never get committed or pushed to GitHub.

---

## 4-Layer Secret Protection

| Layer | Mechanism | What It Catches |
|---|---|---|
| **1. Git Ignore** | `.gitignore` | `.env`, `.env.*`, `*.pem`, `*.key`, `*secret*`, `*token*`, `.huggingface/`, `weights/`, `*.pt`, `*.mp4`, `*.sqlite` |
| **2. Offline Python Scanner** | `scripts/secret_scan.py` | Scans staged & tracked files for AWS/GCP/OpenAI/GitHub/HuggingFace (`hf_...`) tokens, private keys, and high-entropy assignments |
| **3. Local Pre-Commit Hook** | `.pre-commit-config.yaml` + `.gitleaks.toml` | Runs `gitleaks`, `detect-private-key`, `check-added-large-files` (> 2 MB), and `ruff` before every `git commit` |
| **4. GitHub Actions CI** | `docs/ci-security-workflow.yml` *(copy to `.github/workflows/ci-security.yml` once `workflow` OAuth scope is enabled)* | Runs `gitleaks/gitleaks-action@v2` over full git history (`fetch-depth: 0`) on every push and PR |

---

## Developer Rules
1. Put local overrides in `.env` (copied from `.env.example`), never in Python source or markdown.
2. For Tier-3 `facebook/sam3.1`, authenticate with `huggingface-cli login` (stored outside the repo) or export `HF_TOKEN` only in your shell session.
3. Always run `python scripts/secret_scan.py` before pushing.
