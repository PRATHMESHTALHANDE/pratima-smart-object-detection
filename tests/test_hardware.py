"""Tests for hardware tier detection and SAM 3.1 capability gating."""

import os
from pathlib import Path

from pratima.hardware import detect_hardware, parse_version_tuple


def test_parse_version_tuple() -> None:
    assert parse_version_tuple("2.7.1+cu126", 2) == (2, 7)
    assert parse_version_tuple("12.6", 2) == (12, 6)
    assert parse_version_tuple(None, 2) == (0, 0)


def test_tier1_cpu_when_no_cuda(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PRATIMA_FORCE_TIER", raising=False)
    hw = detect_hardware(
        weights_dir=tmp_path,
        torch_probe={
            "torch_version": "2.6.0",
            "cuda_available": False,
            "cuda_version": None,
            "gpu_name": None,
            "vram_gib": 0.0,
        },
        python_ver=(3, 12),
    )
    assert hw.device == "cpu"
    assert hw.recommended_tier == "tier1_cpu"
    assert hw.sam31_ready is False
    assert hw.ollama_num_gpu == 0


def test_tier2_4gb_rtx3050_wddm_reported_vram(monkeypatch, tmp_path: Path) -> None:
    """Windows WDDM reports ~3.8 GiB for a 4 GB card; must route to tier2_4gb, not cpu."""
    monkeypatch.delenv("PRATIMA_FORCE_TIER", raising=False)
    hw = detect_hardware(
        weights_dir=tmp_path,
        torch_probe={
            "torch_version": "2.7.0+cu126",
            "cuda_available": True,
            "cuda_version": "12.6",
            "gpu_name": "NVIDIA GeForce RTX 3050 Laptop GPU",
            "vram_gib": 3.82,
        },
        python_ver=(3, 12),
    )
    assert hw.device == "cuda"
    assert hw.recommended_tier == "tier2_4gb"
    assert hw.sam31_ready is False
    assert "3.82 GiB" in (hw.sam31_block_reason or "")
    assert hw.ollama_num_gpu == 0


def test_tier3_sam31_enabled_when_capable_and_weights_present(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PRATIMA_FORCE_TIER", raising=False)
    (tmp_path / "sam3.1_multiplex.pt").write_bytes(b"stub")
    hw = detect_hardware(
        weights_dir=tmp_path,
        torch_probe={
            "torch_version": "2.7.1+cu126",
            "cuda_available": True,
            "cuda_version": "12.6",
            "gpu_name": "NVIDIA RTX 4070",
            "vram_gib": 8.0,
        },
        python_ver=(3, 12),
    )
    assert hw.recommended_tier == "tier3_sam31"
    assert hw.sam31_ready is True
    assert hw.sam31_block_reason is None


def test_tier3_blocked_when_cuda_too_old(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PRATIMA_FORCE_TIER", raising=False)
    (tmp_path / "sam3.1_multiplex.pt").write_bytes(b"stub")
    hw = detect_hardware(
        weights_dir=tmp_path,
        torch_probe={
            "torch_version": "2.7.0+cu121",
            "cuda_available": True,
            "cuda_version": "12.1",
            "gpu_name": "NVIDIA RTX 3080",
            "vram_gib": 10.0,
        },
        python_ver=(3, 12),
    )
    assert hw.recommended_tier == "tier2_4gb"
    assert hw.sam31_ready is False
    assert "CUDA 12.1" in (hw.sam31_block_reason or "")


def test_load_local_env(monkeypatch, tmp_path: Path) -> None:
    from pratima.env import load_local_env

    monkeypatch.delenv("PRATIMA_TEST_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nPRATIMA_TEST_KEY=hello_world\n", encoding="utf-8")
    assert load_local_env(env_file) is True
    assert os.environ.get("PRATIMA_TEST_KEY") == "hello_world"
