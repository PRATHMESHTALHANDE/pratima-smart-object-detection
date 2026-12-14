# Models & Hardware Tiering

## 1. Consistent GiB Thresholds
Windows WDDM reserves a slice of GPU memory on 4 GB cards (an RTX 3050 4 GB typically reports ~3.7–4.0 GiB in PyTorch, and desktop/browser rendering uses ~400–800 MB). Pratima uses consistent **GiB (`1024**3`)** thresholds:

| Tier | Condition | Default Models | Notes |
|---|---|---|---|
| **Tier 1 (`tier1_cpu`)** | No CUDA or `VRAM < 3.5 GiB` | `Grounding DINO Tiny` (photos), `YOLOE-26n/s` (strided CPU/low-VRAM clips), `MotionFallback` (`MOG2`) | Ollama forced to CPU (`num_gpu=0`) |
| **Tier 2 (`tier2_4gb`)** *(Verified RTX 3050 4 GB)* | `3.5 GiB <= VRAM < 7.5 GiB` | `YOLOE-26s-seg` (FP16 video), `YOLOE-26s-seg-pf` (prompt-free), `Grounding DINO Tiny` (FP16 photos) | Single-model GPU residency via `ModelManager.unload()`; Ollama forced to CPU (`num_gpu=0`) |
| **Tier 3 (`tier3_sam31`)** | `VRAM >= 7.5 GiB` + Python `>= 3.12` + PyTorch `>= 2.7` + CUDA `>= 12.6` + local/cached `facebook/sam3.1` | `SAM 3.1 Multiplex` (`sam3.1_multiplex.pt`) + all Tier 2 models | Offline-safe cache probe (`try_to_load_from_cache`) before optional hub check |

---

## 2. Model Inventory & Licensing

| Model | Source | Precision & VRAM | License | Role in Pratima |
|---|---|---|---|---|
| `yoloe-26s-seg.pt` | Ultralytics | FP16 (~2–3.2 GiB) | AGPL-3.0 | Primary Tier-2 real-time text-prompted detector & mask segmenter |
| `yoloe-26s-seg-pf.pt` | Ultralytics | FP16 (~2–3.2 GiB) | AGPL-3.0 | Prompt-free mode (4,585-class built-in vocabulary) |
| `IDEA-Research/grounding-dino-tiny` | Hugging Face | FP16 (~1.8–3.0 GiB) | Apache-2.0 | Complex zero-shot phrases on images or low-FPS keyframes |
| `MotionFallback` (`cv2.createBackgroundSubtractorMOG2`) | OpenCV | CPU (< 50 MB RAM) | Apache-2.0 | Fixed-camera fallback for unrecognized/novel moving objects |
| `facebook/sam3.1` (`sam3.1_multiplex.pt`) | Hugging Face (Gated) / Ultralytics | BF16/FP16 (~4–6+ GiB, 7.5+ GiB tier cutoff) | Meta SAM License | Optional Tier-3 text-prompted video segmentation & tracking |
| `qwen3.5:4b` | Ollama | CPU RAM (~3.3–4 GB) | Apache-2.0 | Intent routing (`think=False`), once-per-ID crop verification, SQLite QA |

---

## 3. VRAM & Latency Safeguards
1. **Sequential Eviction:** Loading `GroundingDINOBackend` automatically unloads `YOLOEBackend` (and vice versa) + `torch.cuda.empty_cache()`.
2. **Ollama CPU Isolation:** Every Ollama API request passes `options={"num_gpu": 0}` on Tier 1/2 so `qwen3.5:4b` never claims GPU memory regardless of how the Windows Ollama tray app was launched.
3. **Thinking-Token Suppression:** `qwen3.5:4b` intent routing uses Ollama's `think=False` + JSON schema format, plus a regex fallback stripping `<think>...</think>` blocks.
4. **VLM Crop Cap:** Once-per-ID attribute verification enforces a configurable `max_vlm_crops` (default `25`) to prevent multi-minute CPU stalls in dense crowd scenes.
