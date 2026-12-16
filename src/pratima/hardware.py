"""Hardware & environment profiler for Pratima tiered vision routing."""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

TIER_2_MIN_VRAM_GIB = 3.5
TIER_3_MIN_VRAM_GIB = 7.5
SAM31_MIN_PYTHON = (3, 12)
SAM31_MIN_TORCH = (2, 7)
SAM31_MIN_CUDA = (12, 6)
SAM31_REPO_ID = "facebook/sam3.1"
SAM31_LOCAL_WEIGHTS = "sam3.1_multiplex.pt"

TierName = Literal["tier1_cpu", "tier2_4gb", "tier3_sam31"]


@dataclass(frozen=True)
class HardwareProfile:
    """Snapshot of local compute, CUDA stack, and SAM 3.1 readiness."""

    device: Literal["cuda", "cpu"]
    gpu_name: str | None
    vram_gib: float
    python_version: str
    torch_version: str
    cuda_version: str | None
    sam31_ready: bool
    sam31_block_reason: str | None
    recommended_tier: TierName
    ollama_num_gpu: int
    dml_available: bool = False


def _probe_directml() -> bool:
    """Check whether onnxruntime DirectML GPU execution provider is available."""
    if importlib.util.find_spec("onnxruntime") is None:
        return False
    try:
        import onnxruntime as ort

        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def parse_version_tuple(version_str: str | None, parts: int = 2) -> tuple[int, ...]:
    """Parse leading numeric version components like '2.7.1+cu126' -> (2, 7)."""
    if not version_str:
        return (0,) * parts
    cleaned = version_str.split("+", 1)[0].split("-", 1)[0]
    nums: list[int] = []
    for token in cleaned.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        nums.append(int(digits))
        if len(nums) == parts:
            break
    while len(nums) < parts:
        nums.append(0)
    return tuple(nums)


def _check_sam31_weights_available(weights_dir: Path) -> tuple[bool, str | None]:
    """Check locally without blocking on network whether SAM 3.1 weights exist or are cached."""
    local_file = weights_dir / SAM31_LOCAL_WEIGHTS
    if local_file.is_file():
        return True, None

    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=SAM31_REPO_ID, filename="config.json")
        if cached is not None:
            return True, None
    except Exception:
        pass

    return (
        False,
        f"SAM 3.1 weights not cached locally ({local_file} or Hugging Face cache for {SAM31_REPO_ID}).",
    )


def _probe_torch() -> dict[str, Any]:
    """Safely probe torch, CUDA availability, and GPU memory without requiring torch at import time."""
    if importlib.util.find_spec("torch") is None:
        return {
            "torch_version": "0.0.0",
            "cuda_available": False,
            "cuda_version": None,
            "gpu_name": None,
            "vram_gib": 0.0,
        }

    try:
        import torch
    except OSError:
        return {
            "torch_version": "0.0.0",
            "cuda_available": False,
            "cuda_version": None,
            "gpu_name": None,
            "vram_gib": 0.0,
        }

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name: str | None = None
    vram_gib = 0.0
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        gpu_name = str(props.name)
        vram_gib = round(float(props.total_memory) / (1024**3), 2)

    return {
        "torch_version": str(getattr(torch, "__version__", "0.0.0")),
        "cuda_available": cuda_ok,
        "cuda_version": getattr(torch.version, "cuda", None) if cuda_ok else None,
        "gpu_name": gpu_name,
        "vram_gib": vram_gib,
    }


def detect_hardware(
    weights_dir: Path | str | None = None,
    torch_probe: dict[str, Any] | None = None,
    python_ver: tuple[int, int] | None = None,
    weights_checker: Any | None = None,
) -> HardwareProfile:
    """Inspect system hardware and determine the active Pratima compute tier."""
    resolved_weights = Path(weights_dir or os.getenv("PRATIMA_WEIGHTS_DIR", "weights"))
    probe = torch_probe if torch_probe is not None else _probe_torch()
    py_tuple = (
        python_ver if python_ver is not None else (sys.version_info.major, sys.version_info.minor)
    )
    py_str = (
        f"{py_tuple[0]}.{py_tuple[1]}"
        if python_ver
        else f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )

    cuda_available = bool(probe.get("cuda_available", False))
    vram_gib = float(probe.get("vram_gib", 0.0))
    torch_version = str(probe.get("torch_version", "0.0.0"))
    cuda_version = probe.get("cuda_version")
    gpu_name = probe.get("gpu_name")
    device: Literal["cuda", "cpu"] = "cuda" if cuda_available else "cpu"

    sam31_ready = False
    sam31_reason: str | None = None

    if not cuda_available:
        sam31_reason = "No CUDA GPU detected."
    elif vram_gib < TIER_3_MIN_VRAM_GIB:
        sam31_reason = (
            f"GPU has {vram_gib:.2f} GiB VRAM; SAM 3.1 requires >= {TIER_3_MIN_VRAM_GIB:.1f} GiB."
        )
    elif py_tuple < SAM31_MIN_PYTHON:
        sam31_reason = f"Python {py_str} < {SAM31_MIN_PYTHON[0]}.{SAM31_MIN_PYTHON[1]}."
    elif parse_version_tuple(torch_version, 2) < SAM31_MIN_TORCH:
        sam31_reason = f"PyTorch {torch_version} < {SAM31_MIN_TORCH[0]}.{SAM31_MIN_TORCH[1]}."
    elif parse_version_tuple(cuda_version, 2) < SAM31_MIN_CUDA:
        sam31_reason = f"CUDA {cuda_version or 'none'} < {SAM31_MIN_CUDA[0]}.{SAM31_MIN_CUDA[1]}."
    else:
        checker = weights_checker or _check_sam31_weights_available
        weights_ok, weights_msg = checker(resolved_weights)
        if weights_ok:
            sam31_ready = True
        else:
            sam31_reason = weights_msg

    if sam31_ready:
        recommended: TierName = "tier3_sam31"
    elif cuda_available and vram_gib >= TIER_2_MIN_VRAM_GIB:
        recommended = "tier2_4gb"
    else:
        recommended = "tier1_cpu"

    force_tier = os.getenv("PRATIMA_FORCE_TIER", "auto").strip().lower()
    if force_tier in {"tier1_cpu", "tier2_4gb", "tier3_sam31"}:
        recommended = force_tier  # type: ignore[assignment]
        if force_tier == "tier3_sam31" and not sam31_ready:
            sam31_reason = (sam31_reason or "") + " (Forced via PRATIMA_FORCE_TIER)"

    raw_num_gpu = (os.getenv("OLLAMA_NUM_GPU") or "0").strip()
    ollama_num_gpu = 0 if recommended in {"tier1_cpu", "tier2_4gb"} else int(raw_num_gpu or "0")
    dml_ok = _probe_directml() if torch_probe is None else bool(probe.get("dml_available", False))

    return HardwareProfile(
        device=device,
        gpu_name=gpu_name,
        vram_gib=vram_gib,
        python_version=py_str,
        torch_version=torch_version,
        cuda_version=cuda_version,
        sam31_ready=sam31_ready,
        sam31_block_reason=sam31_reason,
        recommended_tier=recommended,
        ollama_num_gpu=ollama_num_gpu,
        dml_available=dml_ok,
    )
