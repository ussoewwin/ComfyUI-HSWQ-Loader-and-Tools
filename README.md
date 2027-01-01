# ComfyUI-HSWQ-ConvRot-INT8/Hybrid-ConvRot-W4A8/Hybrid-ConvRot-NVFP4-Loader-and-Tools

<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="zhmd/README.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

<p align="center">
<img src="https://raw.githubusercontent.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/main/icon.png?v=2" width="128">
</p>

## Overview

This custom node pack loads and runs **[Hybrid-Sensitivity-Weighted-Quantization (HSWQ)](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)** packs and related ComfyUI-compatible quantized SDXL / SD1.5 / Z Image / Krea2 / Flux1 / Qwen Image / Moss-Image weights.

**HSWQ** (the quantization method, scripts, and upstream docs) is an **original work by ussoewwin**, published separately under the **GNU Affero General Public License v3 (AGPL-3.0)** at [ussoewwin/Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization). This ComfyUI loader pack is a related but distinct repository (see License below).

HSWQ is a high-fidelity quantization line for diffusion UNets. Current public HSWQ work focuses on **ConvRot INT8** for **SDXL** (reverse hybrid), plus **Hybrid ConvRot NVFP4** for **Z Image / ZIT** UNets, **ConvRot INT8** for **Krea2** UNets, **ConvRot INT8** for **Moss-Image** UNets (HSWQ v1.0), and the **Hybrid ConvRot W4A8** line for **Flux1** and **Qwen Image** UNets. For SDXL ConvRot INT8 (reverse hybrid), the FP16 checkpoint is the only input; a per-layer **trajectory-impact** ranking packs the **K lowest-impact layers** as **FULL ConvRot INT8** while every other layer stays FP16 — not a keep-ratio percentage scheme.

| Path | Role in this repo |
| :--- | :--- |
| **HSWQ ConvRot INT8 (SDXL, reverse hybrid)** | ComfyUI `int8_tensorwise` packs (K lowest-impact layers → FULL ConvRot INT8, every other layer stays FP16; no embedded VAE — decode with a separate SDXL VAE); load via **HSWQ Checkpoint Loader** (`weight_dtype`: `SDXL ConvRot INT8`, or `default` with INT8 auto-detect). Validated by the deterministic 25-seed latent-trajectory gate (cosine mean ≥ 0.95, 0/25 bifurcated). **Supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization).** |
| **HSWQ Hybrid ConvRot NVFP4 (Z Image / ZIT)** | ComfyUI `nvfp4` UNet packs (often Linear NVFP4 + INT8 protect; built by the reverse method - lowest-impact layers converted first); load via **HSWQ UNet Loader** (`weight_dtype`: `Z Image ConvRot NVFP4`, or `default` with NVFP4 auto-detect). Packs with calibrated `input_scale` tensors run the **TC (W4A4)** path (primary path), falling back to **Comfy parity** (stock GEMM + online activation rotation) only when `input_scale` is absent. Validated by the deterministic 25-seed latent-trajectory gate (cosine mean >= 0.95, 0/25 bifurcated). **Supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization).** |
| **HSWQ ConvRot INT8 (Krea2)** | ComfyUI `int8_tensorwise` UNet packs (Krea2 packs carry `txtfusion.projector`); load via **HSWQ UNet Loader** (`weight_dtype`: `int8_tensorwise`, or `default` with INT8 auto-detect). HSWQ pipeline: structure blacklist protection (`first.` / `last.` / `mod.` / `norm` / `projector` / `txtfusion`) + 4-axis composite ranking; bias correction omitted (`1off`). Krea2 uses a stock-equivalent ConvRot INT8 load (no Z Image parity). **Supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization).** |
| **HSWQ ConvRot INT8 (Moss-Image, HSWQ v1.0)** | ComfyUI `int8_tensorwise` UNet packs; load via **HSWQ UNet Loader** (`weight_dtype`: `int8_tensorwise`, or `default` with INT8 auto-detect) — no Moss-specific loader code, the stock INT8 load path handles them. HSWQ pipeline: no structure blacklist — every ConvRot-eligible DiT Linear is a candidate (185 on the reference checkpoint) — and the required `--keep_sensitive M` keeps the top M layers of the DualMonitor E[x²] × HistMSE composite ranking in their original dtype (`M` is a per-checkpoint search value; no sweep recorded upstream yet); bias correction applies (16 of the 185 layers carry bias). Upstream measured all-INT8 reference: ≈50% of the FP16 base, 25-seed trajectory gate cosine mean 0.97779 / min 0.92547, 0/25 bifurcated. **Supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization).** |
| **HSWQ Hybrid ConvRot W4A8 (Flux1)** | ComfyUI packs built as `asym_w4a8_int8` layers plus `int8_tensorwise` protect layers; load via **HSWQ UNet Loader** (`weight_dtype`: `Flux1 ConvRot W4A8`, or `default` with W4A8 auto-detect). The packed 4-bit weights are never rewritten: the INT8 protect layers get a requantizing LoRA bake, and every W4A8 layer adds the LoRA delta as a factorised residual after the stock grouped-int8 GEMM. **Supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization).** |
| **HSWQ Hybrid ConvRot W4A8 (Qwen Image)** | The same pack layout and residual mechanism as Flux1; load via **HSWQ UNet Loader** (`weight_dtype`: `QwenImage ConvRot W4A8`, or `default` with W4A8 auto-detect). Qwen Image packs carry no Conv2d and keep the shape-critical embedder weights out of the pack, so the loader validates only `img_in.weight`. Also verified with **HSWQ UNet Loader (DisTorch2)** running CPU block offload and LoRA residuals together (see below). **Supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization).** |
| **Krea2 ConvRot NVFP4** | HSWQ-specific Krea2 ConvRot NVFP4 development / support **has ended**. The `Krea2 ConvRot NVFP4` load option and the Krea2 NVFP4 loading / forward runtime code have been removed from this pack; Krea2 continues with **ConvRot INT8** (see the row above) |
| **FP8 (E4M3)** | HSWQ **FP8 development has ended** (technical docs remain upstream). Loaders here may still accept existing FP8 weights where ComfyUI supports them |
| **Z Image 8-bit** | HSWQ-specific Z Image INT8 development / publication **ended**. Prefer **native ConvRot INT8** for Z Image (typically SSIM > 0.99). HSWQ INT8 continues for **SDXL** / **SD1.5** / **Krea2** / **Moss-Image**. **Z Image Hybrid ConvRot NVFP4** is supported via the UNet loader above |

Upstream HSWQ validation (reference): quality is gated by the **deterministic latent-trajectory comparison** (per-step cosine + bifurcation; legacy decoded SSIM scores were masked by VAE decoding and are no longer used) — **SDXL ConvRot INT8 (reverse hybrid): cosine mean ≥ 0.95 (25 seeds)**, **Krea2 ConvRot INT8: cosine mean ≥ 0.95 (25 seeds)**, **Z Image Hybrid ConvRot NVFP4: cosine mean ≥ 0.95 (25 seeds)**, **Flux1 Hybrid ConvRot W4A8: the INT8 base must reach cosine mean ≥ 0.96 (25 seeds) before W4A8 conversion, and the pack is validated on the same fixed 25-seed trajectory**, **Qwen Image Hybrid ConvRot W4A8: cosine mean ≥ 0.95 (25 seeds), not below the same checkpoint's INT8 base** — with packs about **30%** smaller (SDXL checkpoints) to about **60–65%** smaller (Z Image / Qwen Image UNets) than FP16 while keeping standard ComfyUI loader compatibility.

**Quantization scripts, How-to docs, and benchmarks:** [ussoewwin/Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)

**Published HSWQ SDXL models (ConvRot INT8):** [Hugging Face — Hybrid-Sensitivity-Weighted-Quantization-SDXL-ConvRot-INT8](https://huggingface.co/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization-SDXL-ConvRot-INT8)

**Published HSWQ Z Image / ZIT models (Hybrid ConvRot NVFP4):** [Hugging Face — Hybrid-Sensitivity-Weighted-Quantization-Z-Image-Hybrid-ConvRot-NVFP4](https://huggingface.co/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization-Z-Image-Hybrid-ConvRot-NVFP4)

**Published HSWQ Krea2 models (ConvRot INT8):** [Hugging Face — Hybrid-Sensitivity-Weighted-Quantization-Krea2-ConvRot-INT8](https://huggingface.co/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization-Krea2-ConvRot-INT8)

**Published HSWQ Qwen Image models (Hybrid ConvRot W4A8):** [Hugging Face — Hybrid-Sensitivity-Weighted-Quantization-Qwen-Image-Hybrid-ConvRot-W4A8](https://huggingface.co/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization-Qwen-Image-Hybrid-ConvRot-W4A8)

<p align="center">
<img src="https://raw.githubusercontent.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/main/logo.png" width="400">
</p>

## Installation

### Quick Install

Clone this repository into your ComfyUI `custom_nodes` directory:

```bash
# Windows
git clone https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools "%USERPROFILE%\ComfyUI\custom_nodes\ComfyUI-HSWQ-Loader-and-Tools"

# Linux/Mac
git clone https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools ~/ComfyUI/custom_nodes/ComfyUI-HSWQ-Loader-and-Tools
```

Restart ComfyUI to load the nodes.

## Nodes

### HSWQ Checkpoint Loader

<img src="png/fp8e4m3.png?v=3" alt="HSWQ Checkpoint Loader Node" width="400">

High-performance unified checkpoint loader for **SDXL** and **SD1.5** models, providing optional device selection, architecture-specialized **ConvRot INT8** precision pipelines, and whole-denoiser **CUDA-Graph replay** acceleration. Operates like the standard ComfyUI Load Checkpoint node; outputs **MODEL** and **CLIP** (decode latents using a separate VAE loader).

Both **SDXL ConvRot INT8** and **SD1.5 ConvRot INT8** are **supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)**. Other third-party quantization packs are out of scope.

#### Architecture-Specific Quantization Pipelines

- **SD1.5 ConvRot INT8 (`weight_dtype`: `SD1.5 ConvRot INT8`)**:
  - **Full-stack runtime embedded under `nodes/sd1.5 int8/`**: Merged byte-identical with the benchmark stack (4-copy SHA256 validated).
  - **Triton Fused ConvRot W8A8 IMMA Conv2d kernel** (`_int8_conv_rot_imma`): Combines gather-quant, 8-way Hadamard activation rotation, and IMMA GEMM into a single fused GPU kernel.
  - **Whole-Denoiser CUDA-Graph Replay Executor** (`_Sd15CudaGraphExecutor`): Pre-staticizes weights for capture (zero allocation pump during capture), fail-fast arming (raises immediately outside the static capture range), and per-capture Triton fallback under the default PyTorch caching allocator.
  - **Double-Arm Protection** (`_hswq_sd15_graph_armed`): Prevents multiple imports from wrapping the base model twice, eliminating stream capture invalidations (`cudaErrorStreamCaptureUnsupported 900`).
  - **CLIP Preservation in FP16**: The embedded CLIP model is kept strictly in FP16 to maintain full text-conditioning fidelity (cosine 0.99987 vs. FP16 baseline).
  - **Measured Speedup (512x512, RTX 5060 Ti)**: Steady-state **17.18–17.34 it/s vs. FP16 15.03–15.22 it/s (+14.5%)**, reducing per-seed duration from 1.72 s down to 1.50 s (+12.8%).

- **SDXL ConvRot INT8 (`weight_dtype`: `SDXL ConvRot INT8`)**:
  - **Reverse Hybrid Ranking**: The $K$ lowest-impact layers are packed as FULL ConvRot INT8 while all sensitive layers remain in FP16, preserving latent trajectory fidelity (cosine mean $\ge 0.95$, 0/25 bifurcated across 25 seeds).
  - **Conv2d Scope & MixedPrecisionOps**: Patches Conv2d quantized weight handling so UNet convolutional layers dequantize and compute properly without gradient or tensor errors.
  - **SDXL CLIP INT8 Quantization**: Consumes embedded `clip_l` and `clip_g` ConvRot INT8 metadata (`arm_sdxl_clip_quant_metadata`).
  - **Whole-Denoiser CUDA Graph Acceleration** (`_arm_sdxl_cudagraph`): Graph capture and replay for steady-state sampling speedup with automatic fallback to pooled-rotate eager execution.
  - **Backward Compatibility**: Workflows with legacy `weight_dtype` = `int8_tensorwise` automatically route to this path.

- **Standard / Auto-Detect (`weight_dtype`: `default`)**:
  - Uses standard `load_checkpoint_guess_config` for FP16 and FP8 checkpoints.
  - Automatically probes safetensors metadata via `checkpoint_looks_like_comfy_quant_int8`: if comfy_quant INT8 markers are detected, it routes directly to the specialized INT8 execution path.
  - Legacy comfy_quant NVFP4 checkpoints are detected and routed to the NVFP4 compatibility layer.

#### Features

- **Multi-Architecture Checkpoint Loading**: Loads both UNet (MODEL) and CLIP from standard SDXL or SD1.5 checkpoints
- **Dedicated `weight_dtype` Routing**: Explicit dropdown options for `default`, `SDXL ConvRot INT8`, and `SD1.5 ConvRot INT8`
- **Device Selection**: Optional device parameter to specify target GPU (e.g. `cuda:0`, `cuda:1`) or CPU for initial placement
- **CUDA Graph Acceleration**: Built-in denoiser CUDA Graph executors for both SD1.5 and SDXL pipelines
- **Standard ComfyUI Integration**: Fully compatible with downstream ComfyUI sampling, conditioning, and LoRA nodes

#### Usage Notes

- **Inputs**:
  - `ckpt_name`: Checkpoint filename under `models/checkpoints`
  - `weight_dtype`: Precision mode - `SDXL ConvRot INT8` or `SD1.5 ConvRot INT8`
  - `device`: Target execution device (`cuda:0`, `cuda:1`, etc.)
- **Outputs**: `MODEL` and `CLIP` only; pair with a separate VAE loader node for decoding
- **Category**: `loaders`
- **Compatibility**: Only checkpoints quantized using [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)
- **INT8 + LoRA**: For INT8 LoRA bake / Status logging details, see `md/HSWQ_INT8_AND_LORA_TECHNICAL_GUIDE.md`

### HSWQ UNet Loader

<img src="png/hswqunet.png?v=4" alt="HSWQ UNet Loader" width="400">

Standard ComfyUI UNet loader wrapper for diffusion models under `diffusion_models` (**Z Image / ZIT**, **Flux1 Hybrid ConvRot W4A8 packs**, **Qwen Image Hybrid ConvRot W4A8 packs**, and other UNet packs). Loads **MODEL** with FP8, INT8, **Z Image / ZIT Hybrid ConvRot NVFP4**, **Flux1 Hybrid ConvRot W4A8**, and **Qwen Image Hybrid ConvRot W4A8** weight dtypes.

**Z Image / ZIT Hybrid ConvRot NVFP4** is **supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)**. Other third-party Hybrid ConvRot NVFP4 UNet packs are out of scope.

- **General FP8 / INT8**: Same idea as the stock UNet loader (HSWQ FP8 E4M3, Scaled FP8, and native comfy_quant / `int8_tensorwise` when selected or auto-detected). Not limited to HSWQ-only weights for those modes.
- **Moss-Image HSWQ ConvRot INT8 & general ConvRot INT8**: Moss-Image packs (`Moody-Moss-Mix_*_hswq_*_convrot_int8`) and other general ConvRot INT8 UNet packs load through this node with no Moss-specific code added — they carry the same comfy_quant / `int8_tensorwise` markers and run on the stock INT8 load path (`int8_tensorwise`, or **`default`** auto-detect).
- **Hybrid ConvRot NVFP4 (Z Image / ZIT)**: Select `weight_dtype` = **`Z Image ConvRot NVFP4`**, or leave **`default`** when the UNet safetensors has comfy_quant `nvfp4` markers. Routes to the Z Image NVFP4 package under `nodes/zimage_convrot_nvfp4/`. Packs with calibrated `input_scale` tensors run the **TC (W4A4)** forward (primary path); packs without `input_scale` use the **Comfy parity** path (stock MixedPrecision GEMM + online activation rotation). **Supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization).**
- **Flux1 Hybrid ConvRot W4A8**: Select `weight_dtype` = **`Flux1 ConvRot W4A8`**, or leave **`default`** for Flux1 Hybrid ConvRot W4A8 packs (`asym_w4a8_int8` layers + `int8_tensorwise` protect layers, e.g. `F1D_*_hswq_*_convrot_w4a8`). The packed 4-bit weights are never rewritten: the INT8 protect layers get a requantizing LoRA bake, and every W4A8 layer adds the LoRA delta as a **factorised residual after the stock GEMM**. The residual execution is logged as `EVIDENCE` lines (`terms_set`, `residual_layers`, `residual_hits`). **Supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization).**
- **Qwen Image Hybrid ConvRot W4A8**: Select `weight_dtype` = **`QwenImage ConvRot W4A8`**, or leave **`default`** — a Qwen Image pack is recognised by its `asym_w4a8_int8` markers. Same pack layout and residual mechanism as Flux1: two quantization tiers in one file (`asym_w4a8_int8` layers plus `int8_tensorwise` protect layers), the packed 4-bit weights are never rewritten, the INT8 protect layers get a requantizing LoRA bake, and every W4A8 layer adds the LoRA delta as a **factorised residual after the stock GEMM**. Qwen Image packs carry no Conv2d and keep the shape-critical embedder weights (`img_in` / `txt_in` / the time embedder) out of the pack, so the loader validates only `img_in.weight` (the key ComfyUI's Qwen Image detector reads to size `in_channels`) and stops with a clear error if a pack ever ships it packed. **Supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization).** The Qwen package (`nodes/qwen image convrot w4a8/`) is separate from the Flux1 package: own dtype label, own module tags, no shared state.
- **INT8 / NVFP4 / W4A8 auto-detect**: When `weight_dtype` is `default`, detection runs in dispatch-wrapper order: W4A8 (`asym_w4a8_int8` markers) is checked first by the outer Qwen W4A8 wrapper, then Flux1 W4A8, then Z Image NVFP4, then INT8 (`int8_tensorwise`). Because both W4A8 families carry `asym_w4a8_int8` markers, `default` routes auto-detected W4A8 packs through the Qwen W4A8 loader (verified to produce the same image and LoRA output on tested Qwen and Flux1 W4A8 packs); pick an explicit `weight_dtype` label (`Flux1 ConvRot W4A8` vs `QwenImage ConvRot W4A8`) to route each pack to its own dedicated family package.

This loader does **not** ship an in-node Triton accelerate toggle. INT8 Linear speed is left to **ComfyUI + `comfy_kitchen`** (`int8_linear`: cuda -> triton -> eager). This extension keeps INT8 **load compatibility** patches (Conv2d / LoRA / ControlLora / handoff) and the **NVFP4** UNet patches under `nodes/zimage_convrot_nvfp4/`.

- **Z Image / ZIT Hybrid ConvRot NVFP4 compatibility**: **Only** UNet packs quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)

### HSWQ UNet Loader (DisTorch2)

<img src="png/distorch.png" alt="HSWQ UNet Loader (DisTorch2)" width="400">

DisTorch2 variant of the loader above: **UNet blocks are placed explicitly on `compute_device` and a donor device such as `cpu`** so packs larger than the GPU can still run. Backend ported from [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) (GPL-3.0) - see `distorch/distorch_2.py`.

**Why this DisTorch2 node exists**: [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) ships a generic DisTorch2 loader, but it does not handle HSWQ's family-specific load scopes and LoRA residual bakes on hybrid packs. This node runs **large HSWQ packs** with DisTorch2's block-level CPU offload **while LoRA still works**.

**Supported and verified with DisTorch2** (tested through production ComfyUI with images visually inspected):

| Family | `weight_dtype` | `hswq_bake` | Behaviour under DisTorch2 |
| :--- | :--- | :--- | :--- |
| **Plain ConvRot INT8** (DiT packs with no Conv2d layers, e.g. Krea2 / Moss-Image) | `int8_tensorwise` or `default` | `ON` or `OFF` (ignored for plain INT8) | Non-dynamic `ModelPatcher` loaded once via stock `mixed_precision_ops`. DisTorch2 CPU placement runs and **stock LoRA** works. |
| **Z Image Hybrid ConvRot NVFP4 (TC / W4A4)** - packs with calibrated `input_scale` (primary mode) | `Z Image ConvRot NVFP4` or `default` | `ON` (`true`) | Loaded once inside the family load scope as non-dynamic. DisTorch2 CPU placement runs and the HSWQ NVFP4 + INT8 residual LoRA bake works. |
| **Qwen Image Hybrid ConvRot W4A8** | `QwenImage ConvRot W4A8` or `default` | `ON` (`true`) | DisTorch2 CPU placement runs and W4A8 LoRA residuals execute on all `asym_w4a8_int8` layers alongside `int8_tensorwise` protect-layer patches. |
| **Flux1 Hybrid ConvRot W4A8** | `Flux1 ConvRot W4A8` or `default` | `ON` (`true`) | DisTorch2 CPU placement runs and W4A8 LoRA residuals execute on all `asym_w4a8_int8` layers alongside `int8_tensorwise` protect-layer patches. |

Measured CPU placements on a 15.9 GB GPU (RTX 5060 Ti): Krea2 ConvRot INT8 at `virtual_vram_gb=8.0` placed **149 layers / 8,155.21 MB (61.6%)** on CPU and 112 layers on `cuda:0`; Moss-Image ConvRot INT8 at `3.0` placed **113 layers / 3,066.52 MB (56.8%)** on CPU; Z Image NVFP4 (TC) at `3.0` placed **136 layers / 3,048.95 MB (66.2%)** on CPU; Qwen Image W4A8 at `8.0` placed **496 layers / 8,187.34 MB (60.5%)** on CPU; Flux1 W4A8 at `5.0` placed **200 layers / 5,119.84 MB (59.7%)** on CPU. For the three hybrid families, turning LoRA off afterwards on the same cached model returned pixel-identical output to the pre-LoRA baseline (`max_diff = 0`).

**Out of scope on this DisTorch2 node**:
- **SD1.5 / SDXL ConvRot INT8 packs** (Conv2d-bearing `input_blocks` / `middle_block` / `output_blocks` architectures): not supported here. They are small enough to run without DisTorch offload; load them with **HSWQ Checkpoint Loader** (`SD1.5 ConvRot INT8` / `SDXL ConvRot INT8`). On this node they fall through to a legacy `clone` path that neither runs DisTorch placement nor loads their Conv2d weights cleanly.
- **Non-quantized BF16 / FP16 UNet models**: use the standard DisTorch2 loader from ComfyUI-MultiGPU (`UNETLoaderDisTorch2MultiGPU`) instead.
- **Z Image NVFP4 parity mode** (packs without `input_scale`): **TC is the primary mode** for Z Image NVFP4 on DisTorch2; parity packs are not part of the verified scope.
- **`expert_mode_allocations`**: inherited from the MultiGPU wrapper and exposed as an input, but not tested with the HSWQ families above.

**Why it loads non-dynamic once (no `clone` on supported packs)**: DisTorch2's own `partially_load` bypasses `ModelPatcher.load` and `ON_LOAD` callbacks, and `clone(disable_dynamic=True)` rebuilds the model via `cached_patcher_init` - which drops `_distorch_v2_meta` and family load scopes. For supported packs this node instead loads **non-dynamic once through the family loader** (`disable_dynamic=True`) and registers a model-local pre-placement hook on that model only (no global wrappers are peeled or replaced). Family LoRA is baked into factorised residuals before block placement so the packed 4-bit weights are not rewritten, and hybrid model sizes for CPU/GPU quotas are computed from `state_dict()` bytes so they match real block sizes. Plain ConvRot INT8 uses stock `mixed_precision_ops` LoRA without any HSWQ bake hook.

**Speed - this node is not unconditionally faster than the plain loader.** On a 16 GB-class GPU (e.g. RTX 5060 Ti 16GB), a **simple generation is faster with the plain HSWQ UNet Loader**. It is **only when the workload gets heavy** - **high resolution, many LoRAs, ControlNet and other complex combinations**, or when the pack cannot fit in VRAM without block offload - that DisTorch block placement helps.

**`virtual_vram_gb`**: the virtual VRAM borrowed from the donor device (`cpu` by default). Larger values offload **more** of the model to the donor: roughly `min(model_size, virtual_vram_gb)` GB of blocks are assigned to `cpu` and the rest to `compute_device`. It does **not** need to exceed the UNet size - set it to the amount of model blocks you want held in system RAM, and keep enough free system RAM for that amount.

**Inputs**: the same loader inputs as above (`fp8` dtypes excluded), plus the DisTorch2 allocation inputs (`compute_device`, `virtual_vram_gb`, `donor_device`, `expert_mode_allocations`, `eject_models`) and **`hswq_bake`** (default `true`):

| Value | Behaviour |
| :--- | :--- |
| **`ON` (`true`, default)** | **Non-dynamic `ModelPatcher` so DisTorch2's block placement runs.** Hybrid packs run their family LoRA residual hooks alongside CPU offload. Plain ConvRot INT8 ignores this toggle and always uses this non-dynamic stock-LoRA path. |
| **`OFF` (`false`)** | **DynamicVRAM (`ModelPatcherDynamic`) path.** DisTorch2's per-block CPU placement (`virtual_vram_gb` quotas) does **not** run; offloaded weights sit in the DynamicVRAM host buffer (**shared VRAM**). Use `ON` on hybrid packs when you want `virtual_vram_gb` CPU placement. |

### HSWQ Load CLIP Vision

<img src="png/loadclip.png" alt="HSWQ Load CLIP Vision" width="400">

ComfyUI loader node for **CLIP Vision towers** (ViT-g/H, SigLIP, SigLIP2, ViT-L, DINOv2, DINOv3). Drop-in replacement for ComfyUI's built-in `Load CLIP Vision` (input `clip_name`, output `CLIP_VISION`).

- **Float packs** (no `comfy_quant`): byte-identical to the stock node — same key-layout auto-detection, same preprocessing, same output (`last_hidden_state` / `image_embeds` / `penultimate_hidden_states` / `image_sizes` / `mm_projected`).
- **ConvRot INT8 packs** (e.g. `CLIP-ViT-H-14_hswq_convrot_int8.safetensors`): ConvRot INT8 layers are swapped in-place for `mixed_precision_ops` `Linear` (`int8_tensorwise`, `convrot=True`) and their INT8 codes / `weight_scale` are loaded, so the tower runs a real INT8 GEMM via `comfy_kitchen` instead of dequantising to float. Only packs that declare `comfy_quant` with `format == int8_tensorwise` are accepted; other formats are rejected explicitly rather than silently running on codes-as-float.
- **Inputs**: `clip_name` (safetensors / `.bin` from `models/clip_vision`)
- **Outputs**: `CLIP_VISION` (standard, consumable by `CLIP Vision Encode`, IPAdapter, Style Model, PuLID, etc.)
- **Category**: `loaders`

### HSWQ Load IPAdapter Model

<img src="png/ipadapter.png" alt="HSWQ Load IPAdapter Model" width="400">

ComfyUI loader node for **IP-Adapter models** from any folder. Drop-in replacement for ComfyUI IPAdapter Plus's `IPAdapter Model Loader` (inputs `ipadapter_file` + `ipadapter_dir`, output `IPADAPTER`).

- **Float packs** (no `comfy_quant`): byte-identical to the stock node - same key-layout auto-detection (`image_proj` / `ip_adapter`), same `plusv2` / `unnorm` filename flags, same output.
- **ConvRot INT8 packs** (e.g. `ip-adapter_sd15_plus_hswq_convrot_int8.safetensors`): the INT8 codes stay INT8 - they are not dequantised. Each declared layer is installed as a `ConvRotInt8Linear` that holds the codes in an `int8_weight` buffer and the per-output-channel scale in a float32 `weight_scale` buffer, and its forward runs `comfy_kitchen.int8_linear(..., convrot=True)` so the Hadamard activation rotation happens inside the INT8 GEMM. Only packs that declare `comfy_quant` with `format == int8_tensorwise` and `convrot == true` are accepted; other formats are rejected explicitly rather than silently running on codes-as-float.
- **Inputs**: `ipadapter_file` (safetensors / `.bin`; dropdown of the model files) + `ipadapter_dir` (required folder path; the model is loaded from this folder only - an empty folder is rejected, there is no fallback to another folder)
- **Outputs**: `IPADAPTER` (standard, consumable by IPAdapter Plus' `IPAdapter` / `IPAdapter Advanced` / `IPAdapter Unified Loader`)
- **Category**: `loaders`
- **Runtime patch**: the IP-Adapter extension's `To_KV` and `IPAdapter` classes are replaced at runtime (no file of ComfyUI or of the extension is modified) so the graph evaluates the INT8 payload. Float packs take the stock path unchanged - the patched classes behave bit-identically to the originals when no ConvRot INT8 sidecar is present.

### HSWQ ControlNet Loader (ConvRot INT8)

<img src="png/convrot_int8_controlnet.png" alt="HSWQ ControlNet Loader (ConvRot INT8)" width="400">

ComfyUI loader node for **ConvRot / TensorWise INT8-quantized ControlNet checkpoints** (e.g. Qwen Image Fun ControlNet). Loads the ControlNet directly into VRAM in 8-bit precision (`QuantizedTensor` / `TensorWiseINT8Layout`) and executes via `comfy_kitchen`'s high-speed `int8_linear` kernel with online activation rotation (`convrot`).

Standard ComfyUI `controlnet_load_state_dict` sets architecture dtype to `weight_dtype(sd)` (which is `torch.int8` for quantized models), triggering PyTorch gradient creation errors (`Only Tensors of floating point and complex dtype can require gradients`) and ignoring `comfy_quant` metadata. This node solves both issues by forcing the module graph construction to `torch.bfloat16` and explicitly injecting `MixedPrecisionOps` configured for `int8_tensorwise`.

#### Features

- **Native INT8 VRAM Retention**: Keeps weights in 8-bit precision in VRAM with `TensorWiseINT8Layout`, significantly reducing memory consumption
- **Fast Execution**: Uses `comfy_kitchen` `int8_linear` GEMM kernel with online activation rotation for ConvRot layers
- **ComfyUI Standard Integration**: Produces a standard `CONTROL_NET` output compatible with stock `Apply ControlNet` nodes
- **Seamless FP16 / BF16 / FP8 Compatibility (Drop-in Replacement)**: Fully backwards-compatible with conventional non-quantized and FP8 ControlNet models. When loading checkpoints without INT8 `comfy_quant` layers, it automatically delegates directly to stock ComfyUI `load_controlnet_state_dict`, so you can use this single loader node for all ControlNet formats without workflow changes

#### Usage Notes

- **Inputs**: `control_net_name` (safetensors ControlNet model from the `models/controlnet` directory)
- **Outputs**: `CONTROL_NET`
- **Category**: Loaders (`loaders`)
- **Drop-in replacement**: Can replace ComfyUI's built-in "Load ControlNet Model" node entirely — automatically handles ConvRot INT8, FP8, BF16, and FP16 checkpoints without manual switching

### HSWQ SAM3 Loader (ConvRot INT8) & SAM3 Detect

<img src="png/sam3.png" alt="HSWQ SAM3 Loader & SAM3 Detect" width="500">

ComfyUI loader and detector nodes for **ConvRot / TensorWise INT8-quantized SAM3 (Segment Anything 3) checkpoints**. Loads the SAM3 model directly into VRAM in 8-bit precision (`QuantizedTensor` / `TensorWiseINT8Layout`) and executes via `comfy_kitchen`'s high-speed `int8_linear` kernel with online activation rotation (`convrot`).

Includes automatic hardware safety fallback for unaligned layers (such as `boxRPB_embed_x` with $K=2$), dynamically dequantizing non-multiple-of-4 dimensions while running all heavy backbone and transformer blocks in accelerated INT8 Tensor Core precision.

#### Features

- **Native INT8 VRAM Retention**: Keeps weights in 8-bit precision in VRAM with `TensorWiseINT8Layout`, cutting memory requirements significantly
- **Fast Execution**: Uses `comfy_kitchen` `int8_linear` GEMM kernel with online activation rotation for ConvRot layers
- **Automatic Fallback Protection**: Layers with unaligned dimensions ($K \% 4 \neq 0$) safely compute in float precision without crashing cuBLAS INT8 GEMM
- **Seamless Compatibility**: Produces standard `MODEL` output compatible with **HSWQ SAM3 Detect** and stock ComfyUI SAM3 detection/tracking nodes

#### Nodes

**HSWQ SAM3 Loader (ConvRot INT8)** — category `loaders`

<img src="png/sam3loader.png" alt="HSWQ SAM3 Loader (ConvRot INT8)" width="500">

The loader takes the model file from the `sam3_name` dropdown and the folder to load it from in `sam3_dir`; the dropdown's options follow the folder typed into `sam3_dir`. The node returns the SAM3 `model` and the checkpoint's text encoder `clip`.

- **Inputs** `sam3_name` (dropdown of the model files) + `sam3_dir` (required folder path; the model is loaded from this folder only - an empty folder is rejected, there is no fallback to another folder)
- **Outputs** `model` (`MODEL`) + `clip` (`CLIP`): standard ComfyUI model, plus the text encoder that comes with the checkpoint - feed `clip` into **CLIPTextEncode** for text-conditioned detection
- Detects `int8_tensorwise` comfy_quant metadata and auto-attaches `MixedPrecisionOps`, keeping Linear layers **true INT8 in VRAM**
- Non-INT8 checkpoints load normally (no MixedPrecisionOps attached)

**HSWQ SAM3 Detect** — category `HSWQ/Detection`

- **Inputs**
  - `model` (`MODEL`): SAM3 model (from HSWQ SAM3 Loader or CheckpointLoaderSimple)
  - `image` (`IMAGE`): input image (batches supported)
  - `conditioning` (`CONDITIONING`, optional): text prompts, e.g. CLIPTextEncode `"person"`
  - `bboxes` (`BBOXES`, optional): boxes to segment within
  - `positive_coords` / `negative_coords` (`STRING`, optional): point prompts as JSON `[{"x": int, "y": int}, ...]` (pixel coords)
  - `threshold` (default `0.50`): detection score threshold
  - `refine_iterations` (default `2`): SAM decoder refinement passes (`0` = raw detector masks)
  - `individual_masks` (default `false`): output per-object masks instead of union
- **Outputs**
  - `masks` (`MASK`): binary segmentation masks
  - `bboxes` (`BBOXES`): detected boxes with scores
  - `image` (`IMAGE`): pass-through input image

#### Example workflow

1. **HSWQ SAM3 Loader** → select `sam3.1_multiplex_convrot_int8.safetensors`
2. **CLIPTextEncode** (`"person"`) using the loader's `clip` output for text-conditioned detection
3. **HSWQ SAM3 Detect** → connect `model`, `image`, and `conditioning`
4. **MaskPreview+** → visualize the `masks` output

#### FP16 compatibility

Both nodes fully support **standard FP16 SAM3 checkpoints** (e.g. `sam3.1_multiplex_fp16.safetensors`):

- **HSWQ SAM3 Loader** detects the absence of `int8_tensorwise` comfy_quant metadata and loads the checkpoint with stock ComfyUI settings (no MixedPrecisionOps, no behavior change)
- **HSWQ SAM3 Detect** runs identically on FP16 and INT8 models — the runtime weight guard dequantizes INT8 layers to FP16 internally, so both paths produce equivalent masks
- FP16 checkpoints also work through the stock **CheckpointLoaderSimple** thanks to the HSWQ CLIP remap patch (no "clip missing" warning)

### HSWQ Model Patch Loader (ConvRot INT8 / CPU offload)

<img src="png/Model%20Patch%20Loader.png" alt="HSWQ Model Patch Loader (ConvRot INT8 / CPU offload)" width="400">

ComfyUI loader node for **model patches** (ControlNet, feature projectors, etc.) with **CPU offload** and **ConvRot INT8** support. Loads the model patch directly into VRAM in 8-bit precision (`QuantizedTensor` / `TensorWiseINT8Layout`) and executes via `comfy_kitchen`'s high-speed `int8_linear` kernel with online activation rotation (`convrot`).

Ported from [`ComfyUI-NunchakuFluxLoraStacker`](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker)'s `ModelPatchLoaderCustom` ("Model Patch Loader"). Supported model-patch architectures (same dispatch as the stock `comfy_extras.nodes_model_patch.ModelPatchLoader`):

- **Qwen Image block-wise ControlNet** (`controlnet_blocks.0.y_rms.weight`)
- **SigLIP multi-feature projector** (`feature_embedder.mid_layer_norm.bias`)
- **Z-Image Fun ControlNet** (`control_all_x_embedder.2-1.weight`)

#### Features

- **Native INT8 VRAM Retention**: Keeps weights in 8-bit precision in VRAM with `TensorWiseINT8Layout`, significantly reducing memory consumption
- **Fast Execution**: Uses `comfy_kitchen` `int8_linear` GEMM kernel with online activation rotation for ConvRot layers
- **CPU Offload**: `cpu_offload` toggle builds the model patch in CPU main memory instead of VRAM
- **Turing-safe compute dtype**: Automatically selects BF16 on Ampere+ GPUs and FP16 on Turing (sm_75) / older GPUs
- **Drop-in compatibility**: Non-quantized checkpoints load with plain `manual_cast` operations (identical to the stock loader); INT8 `comfy_quant` checkpoints route through `MixedPrecisionOps`

#### Usage Notes

- **Inputs**: `name` (model patch from `models/model_patches`), `cpu_offload` (BOOLEAN, default `True`)
- **Outputs**: `MODEL_PATCH`
- **Category**: Loaders (`loaders`)
- **Apply with stock apply nodes**: `QwenImageDiffsynthControlnet` / `ZImageFunControlnet` / `USOStyleReference`
- **`cpu_offload` scope**: fully honored end-to-end only for the Z-Image Fun ControlNet path (via `patches/model_patch_cpu_offload.py`); the Qwen block-wise and SigLIP projector apply nodes are not patched

### HSWQ Ultimate SD Upscale

<img src="png/usdu_auto_workflow.png" alt="HSWQ Ultimate SD Upscale" width="400">

**Provenance:** This node was developed based on **[ComfyUI_UltimateSDUpscale](https://github.com/ssitu/ComfyUI_UltimateSDUpscale)** (ssitu, **GPL-3.0**), itself derived from Coyote-A’s Ultimate SD Upscale for Automatic1111, with original improvements and features added for HSWQ / FP8 / torch.compile / Auto scale (`usdu_bundle`, `nodes/nunchaku_usdu.py`, `usdu_compat_patches.py`). Shipping a standalone `usdu_bundle` does **not** remove the copyright / GPL obligation to the ssitu original.

#### Features

- **Tile-based Upscaling**: Processes images in tiles to handle high-resolution upscaling efficiently
- **Color Normalization**: Always normalizes Nunchaku SDXL VAE output to full dynamic range (0.0-1.0) before upscaling, fixing pale/washed-out colors
- **Multiple Modes**: Supports Linear, Chess, and None tile modes
- **Seam Fixing**: Includes multiple seam fixing modes (None, Band Pass, Half Tile, Half Tile + Intersections)
- **Module Isolation**: Prevents module reference conflicts with other custom nodes

#### Upscale magnification (`upscale_by` / `target_height`)

- **`upscale_by`**: Dropdown with **Auto** or fixed magnification values from **0.05** to **4.00** (step 0.05).
- **`target_height`**: Target output height in pixels (default **4320**). Used **only when `upscale_by` is Auto**.
- **Auto mode**: Reads the input image height from the connected `image`, then sets  
  `scale = target_height / input_height` (clamped to 0.05–4.0).
- **Fixed magnification**: When you pick a numeric value (e.g. **2.00**), that scale is used directly and **`target_height` is ignored**.

Example: input height 1080, `upscale_by = Auto`, `target_height = 4320` → scale 4.0 → output height 4320.

#### Usage Notes

- **Standalone**: Installing the separate `ComfyUI_UltimateSDUpscale` package is **not** required at runtime. This node ships `usdu_bundle` in-tree. That is a packaging choice; provenance and GPL-3.0 obligations still apply (see Provenance above).
- **Color Range**: Automatically normalizes Nunchaku SDXL VAE's compressed color range (e.g., 0.15-0.85) to full range (0.0-1.0) to restore proper contrast and color saturation
- **Module Safety**: Uses isolated module loading to prevent conflicts with other custom nodes
- **ssitu / UltimateSDUpscale**: Base of the tiled upscale design ([ComfyUI_UltimateSDUpscale](https://github.com/ssitu/ComfyUI_UltimateSDUpscale), GPL-3.0)

#### FP8 (fp8e4m3) and torch.compile
- **Purpose:** Use this node with FP8 quantized models (e.g. HSWQ SDXL) and torch.compile together.
- **Patches:** On load, this extension applies compatibility patches (`usdu_compat_patches.py`) that fix copy_ shape mismatch, FP8 linear/addmm bias–out_features mismatch, control embedder weight layout, and Lumina modulate/apply_gate dimension issues so the node works with FP8 and torch.compile.

### HSWQ Save Image

<img src="png/saveimage.png" alt="HSWQ Save Image" width="400">

ComfyUI output node that saves images to your ComfyUI **output** folder as **PNG** or **JPG**.

#### Features

- **Format selection**: **PNG** (default) or **JPG**
- **Filename prefix**: Same behavior as the built-in Save Image node (default `ComfyUI`)
- **JPEG quality**: **quality (JPG only)** (1–100, default 95); ignored when format is PNG
- **PNG metadata**: Embeds workflow `prompt` and `extra_pnginfo` in PNG text chunks when available

#### Usage Notes

- **Inputs**: `images` (IMAGE), `format`, `filename_prefix`, `quality (JPG only)`
- **Category**: `image` (output node; no return socket)
- **Output path**: Uses ComfyUI's standard output directory via `folder_paths.get_output_directory()`

### HSWQ Batched Detailer (SEGS)

<img src="png/detailersegs.png" alt="HSWQ Batched Detailer (SEGS)" width="400">

**Provenance:** This node was developed based on **[ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)** Detailer (SEGS) / DetailerForEach (ltdrdata, **GPL-3.0**), with original improvements and features added **especially to maintain compatibility with HSWQ** quantized UNets (INT8 / NVFP4 ConvRot, Dynamic VRAM, QuantizedTensor paths) while keeping the Impact Pack SEGS interface. Shipping in-tree helpers under `nodes/batched_detailer_lib/` does **not** remove the copyright / GPL obligation to the Impact Pack original.

**Detailer (SEGS)**-style node that processes face (or other) segments in **three phases** instead of per-segment encode → sample → decode. This greatly reduces how often VAE and UNet are loaded and unloaded when using Dynamic VRAM Loading.

#### Problem with per-segment processing

Typical DetailerForEach runs, for each segment:

1. VAE encode  
2. KSampler (UNet)  
3. VAE decode  

So the pipeline does: VAE load → UNet load → VAE load → UNet load → … With many segments this causes repeated model switches and Dynamic VRAM reloads, leading to long stalls (especially with CUDAGraphs).

#### What HSWQ Batched Detailer does

- **HSWQ compatibility**: Keeps Impact Pack Detailer (SEGS) behavior while remaining usable with HSWQ quantized models (ConvRot INT8 / NVFP4, Dynamic VRAM, QuantizedTensor-related paths)
- **Phase 1 (VAE)**: Encode all segments → VAE is loaded once.  
- **Phase 2 (UNet)**: Run KSampler for all encoded latents → UNet is loaded once.  
- **Phase 3 (VAE)**: Decode all refined latents and paste back → VAE is loaded once.
- **Standalone**: Installing the separate [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) package is **not** required at runtime for this node. Helpers live in `nodes/batched_detailer_lib/`. Upstream detector / SEGS producer nodes from Impact Pack (or another SEGS source) may still be used in the workflow if you want face/object detection; that is optional workflow wiring, not an import dependency of this node. Provenance and GPL-3.0 obligations still apply (see Provenance above).

Model switches drop from **O(3n)** to **O(2)** (one VAE load, one UNet load per run). Input/output (INPUT_TYPES, RETURN_TYPES, etc.) is compatible with the original Detailer (SEGS) interface; behavior for a single segment is unchanged.

See Provenance above for GPL-3.0 base and HSWQ-compatibility improvements (`nodes/hswq_batched_detailer.py`, `nodes/batched_detailer_lib/`).

### HSWQ Sampler

<img src="png/sampler.png?v=2" alt="HSWQ Sampler" width="400">

A KSampler-equivalent node that behaves exactly like the standard ComfyUI KSampler, but **automatically adds all of RES4LYF's samplers and schedulers** when [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) is installed. It reproduces the dynamic sampler generation logic found in Forge so that the full Runge-Kutta (`rk_beta`) sampler family stays selectable and runnable in vanilla ComfyUI.

**Recommended:** **16 GB VRAM or more**.

#### Why this node exists

In Forge, RES4LYF's `beta/__init__.py` dynamically generates wrapper functions calling `sample_rk_beta` for every entry in `RK_SAMPLER_NAMES_BETA_NO_FOLDERS` (100+ RK samplers) and registers them into `extra_samplers`. The ComfyUI version of RES4LYF does not contain this logic, so many of those samplers become unselectable from the standard KSampler. This node supplements that missing difference.

#### Features

- **Standard KSampler behavior**: Same inputs (`model`, `seed`, `steps`, `cfg`, `sampler_name`, `scheduler`, `positive`, `negative`, `latent_image`, `denoise`) and output (`LATENT`); backed by `nodes.common_ksampler`
- **Automatic RES4LYF sampler discovery**: Scans `sys.modules` at `INPUT_TYPES` time, handling both `RES4LYF` and `custom_nodes.RES4LYF` module names (with a partial-match fallback), so load order does not matter
- **Forge-identical RK wrapper generation**: Builds `sample_fn` / `sample_ode_fn` closures for all RK sampler names, auto-generating ODE variants while excluding implicit samplers (gauss-legendre, radau, lobatto, etc.)
- **Reliable re-injection**: Registers every sampler into both `KSampler.SAMPLERS` (UI selectable) and `comfy.k_diffusion.sampling` via `setattr` (actual inference), guarding against RES4LYF's `importlib.reload()` wiping out function references
- **Scheduler merge**: Includes ComfyUI's `SCHEDULER_HANDLERS` in addition to the standard scheduler list
- **`clip_perfect_offload (Krea2 only)`**: Optional toggle that frees the Krea2 text encoder before sampling (see below)

#### Krea2 text-encoder offload (`clip_perfect_offload`)

The optional **`clip_perfect_offload (Krea2 only)`** toggle reproduces the Krea2 benchmark's `clip.cond_stage_model.cpu()` behaviour: once the prompt is encoded, the Krea2 text encoder (TE) is no longer needed for the sampling loop, so unloading it before sampling frees the VRAM the DiT needs. On tight-VRAM cards the resident TE and the DiT would otherwise co-reside during sampling and push the run into OOM or loader thrashing.

The feature is deliberately narrow and safe:

- **Off by default**, exposed as an explicit opt-in widget.
- **Krea2-scoped both ways**: it runs only when the **MODEL is a Krea2 diffusion model** *and* only ever unloads a **Krea2 text encoder**. Both are identified by the loader's load-time tag (`_hswq_is_krea2`) and by exact module identity (`comfy.text_encoders.krea2`) — never by class-name guessing — so Z Image / Lumina2, Flux, SDXL, Qwen and WAN are never touched.
- **Strict toggle read**: only a real boolean `True` enables it. A misaligned value from an old saved workflow is refused and logged as OFF, so it cannot fire while the UI shows the toggle off.
- **Globally isolated**: the TE is freed by dropping its patcher from `current_loaded_models` (Python refcount); every other model (DiT / VAE / ControlNet) stays resident, and **no** global allocator op (`soft_empty_cache` / `empty_cache` / `unload_all_models`) is ever called, so a concurrent non-Krea2 workflow sharing the CUDA allocator is never disturbed.
- **Never breaks a run**: if the model is not Krea2 the toggle is ignored and logged; any unload failure is caught and sampling proceeds normally.

#### Usage Notes

- **Optional dependency**: Without RES4LYF installed, it works as a plain KSampler
- **Category**: `sampling`
- **Extensibility**: Designed as a thin UI wrapper so future HSWQ / Z-Image quantized-inference arguments can be intercepted in `sample()` without patching the ComfyUI core
- **Krea2 TE offload**: Leave `clip_perfect_offload (Krea2 only)` off for every non-Krea2 model; turn it on for Krea2 to reach bench-parity VRAM. For old workflows the pre-rename key `clip_perfect_offload` still maps to the same toggle.
- **Details**: See `md/hswq_sampler_technical_reference.md` and `md/HSWQ_KREA2_TE_OFFLOAD_GUIDE.md`

### HSWQ Torch Compile

<img src="png/torchcompile.png?v=2" alt="HSWQ Torch Compile" width="400">

ComfyUI node that wraps a loaded **MODEL** with PyTorch `torch.compile` for HSWQ diffusion paths (SDXL ConvRot INT8, Z Image / ZIT Hybrid ConvRot NVFP4, plain ConvRot INT8 such as MOSS-Image and Krea2, and related USDU / Distorch workflows).

**Provenance:** This node was developed based on **[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)** `TorchCompileModelAdvanced` (kijai), with original improvements and features added for HSWQ / USDU / Distorch / Windows inductor hardening. At runtime it calls ComfyUI core `comfy_api.torch_helpers` (`set_torch_compile_wrapper` for non-MOSS paths; a scoped `MOSSImage._forward` compile for MOSS `whole_model`) and does **not** import the KJNodes package; that does **not** remove the copyright / GPL obligation to the KJNodes original.

Defaults are chosen for HSWQ + Ultimate SD Upscale: **inductor** + **`max-autotune-no-cudagraphs`**, `fullgraph=False`, `dynamic=False`, `compile_scope="per_block"`. Weight-cast and prefetch helpers are kept eager (untraced by dynamo) **only during the compiled model's `APPLY_MODEL` call** via a scoped wrapper that restores the exact original functions in `finally`, preventing first-run VBAR / safetensors file-slice loading code from being traced into the compiled graph without leaving permanent global patches or disabling DynamicVRAM.

On Windows, other extensions (for example SeedVR2) may raise inductor `compile_threads` and force ProcessPool **spawn**. Spawn children can re-import ComfyUI `main.py` after `nodes.py` has inserted `comfy/` on `sys.path`, which shadows the `utils` package and crashes with `ModuleNotFoundError: No module named 'utils.install_util'`. This node sets `TORCH_CUSTOM_PYTHONPATH` so inductor compile workers resolve `utils` from the ComfyUI root (with `comfy/` removed from their Python path); it does **not** change inductor `compile_threads` or `worker_start_method`.

#### Features

- **MODEL -> MODEL**: Clones the input model and applies `torch.compile` via ComfyUI core's `set_torch_compile_wrapper` (non-MOSS paths) or via a scoped `MOSSImage._forward` compile on this model instance (MOSS-Image `whole_model`).
- **Safe HSWQ defaults**: `backend=inductor`, `mode=max-autotune-no-cudagraphs`, `fullgraph=False`, `dynamic=False`, `compile_scope="per_block"`, `disable_dynamic_vram=False` (DynamicVRAM stays enabled by default).
- **`compile_scope` (`per_block` / `whole_model`)**: `per_block` compiles known transformer / block containers (`layers`, `double_blocks`, `single_blocks`, `transformer_blocks`, `blocks`, ...) as `diffusion_model.<name>.<i>` and falls back to the whole `diffusion_model` only when none are found. `whole_model` compiles the model as one graph (see the MOSS-Image exception below).
- **MOSS-Image `whole_model` compiles `MOSSImage._forward` only**: On `MOSSImage` models with `compile_scope="whole_model"`, only the model's bound `_forward` body is compiled and set on that instance during the call. `MOSSImage.forward` and its `DIFFUSION_MODEL` wrapper chain (EasyCache, etc.) stay eager, avoiding wrapper `Tensor.item()` Graph breaks while EasyCache itself continues to work normally.
- **Scoped eager weight-cast / prefetch helpers**: During this model's `APPLY_MODEL` execution only, `comfy.ops.cast_modules_with_vbar` and `resolve_cast_module_with_vbar`, `comfy.model_management.cast_to_gathered`, `comfy.memory_management.read_tensor_file_slice_into`, and `comfy.model_prefetch` (`make_prefetch_queue`, `prefetch_queue_pop`, `malloc_graph_begin`, `malloc_graph_end`) run via cached `torch._dynamo.disable(...)` wrappers and are restored to the exact original function objects in `finally`. This keeps file-slice reads and shared-buffer view writes out of AOTAutograd on the first DynamicVRAM pass, avoiding `recompile_limit (64)` and `aot_autograd() does not yet handle input mutations on views with different dtypes` errors. `patch_distorch_weight_cast` remains in the widget list for saved-workflow compatibility only and changes nothing.
- **aimdo allocation graph kept off during compiled calls**: Sets `args.disable_comfy_compiler = True` only for the duration of the compiled model call (`_apply_malloc_graph_off_wrapper`) and restores it afterwards, preventing native aborts when inductor allocates inside ComfyUI's allocation graph.
- **Static parameter shapes**: `force_parameter_static_shapes` (default `True`) sets `torch._dynamo.config.force_parameter_static_shapes` to reduce symbolic `torch.Size` errors under nested inductor tracing of cast paths.
- **Inductor hardening for ComfyUI**: Configures `TORCH_CUSTOM_PYTHONPATH` so compile workers resolve `utils` from the ComfyUI root instead of `comfy/utils.py`. Inductor thread count and worker start method are left untouched.
- **Optional `disable_dynamic_vram`** (optional input, default `False`): When set to `True`, clones with `disable_dynamic=True` when the ComfyUI build supports it. Leave it `False` to keep DynamicVRAM.

#### Usage Notes

- **Inputs**: `model` (MODEL), `backend`, `fullgraph`, `mode`, `dynamic`, `dynamo_cache_size_limit`, `force_parameter_static_shapes`, `patch_distorch_weight_cast` (no-op compatibility widget), `debug_compile_keys`, `compile_scope` (`per_block` or `whole_model`); optional `disable_dynamic_vram`
- **Outputs**: MODEL (compiled clone)
- **Category**: `HSWQ/torchcompile`
- **Placement**: After **HSWQ Checkpoint Loader** or **HSWQ UNet Loader** (and any LoRA; cache / attention patch nodes such as EasyCache or PatchSageAttentionDM can sit upstream of this node), before the sampler / **HSWQ Ultimate SD Upscale**
- **Avoid `cudagraphs` with multi-tile USDU**: Prefer inductor; CUDA graphs often fail on tiled / pool allocation paths
- **Verified on production ComfyUI (MOSS-Image plain ConvRot INT8 + DynamicVRAM)**: Tested via ComfyUI MCP on `Moody-Vivid-Mix-V3` ConvRot INT8 with LoRA, EasyCache and `whole_model` compilation on a freshly rebooted process's first job (the exact condition that previously failed with `AssertionError: aot_autograd() does not yet handle input mutations on views with different dtypes` and returned a fallback noise latent): 30/30 steps completed (`Prompt executed in 141.71 seconds`), zero Graph breaks, zero recompile-limit warnings, and EasyCache skipped 16/30 steps normally. Non-compiled models run immediately afterwards are unaffected, and `compile_scope="per_block"` also passed.
- **KJNodes**: Base of the torch.compile UI / wrapper design (GPL-3.0). Installing KJNodes is **not** required to run this node; attribution and GPL obligations still apply
- **Details**: See `md/HSWQ_TORCH_COMPILE_AND_ZI_INT8_PEEL_GUIDE.md` (guide file for earlier versions of this node; see this section and `nodes/hswq_torch_compile.py` for current behaviour)

### HSWQ Moss-Image Prompt Enhancer

<img src="png/prompt_enhancer.png" alt="HSWQ Moss-Image Prompt Enhancer" width="600">

#### Overview
A specialized prompt expansion and text encoding node for Moss-Image models. Functions as an advanced drop-in replacement for standard `CLIP Text Encode (Prompt)`: it expands a short prompt or reference image into a rich, self-contained English description using a Vision LLM (`vision_llm` from `models/clip`, e.g. Qwen3-VL), the connected text encoder's own LLM (Qwen3.5-9B loaded with CLIPLoader type `moss_image`), or an optional cloud model through the OpenCode Go API (`llm_backend=opencode_cloud`), then encodes that full caption into conditioning ready for Moss-Image sampling.

#### Features
- **Built-in 8,398-character Moss-Image Prompt Engineering Prompt**: Embeds the exact official Moss-Image prompt engineering instruction covering 8 visual facets (Subject, Action, Space, Setting, Framing, Light, Tone, Text verbatim preservation) and reference image rules.
- **Vision-Language Model (VLM) Integration (`vision_llm`)**: Automatically populates a dropdown of models from `ComfyUI/models/clip`. The verified choices are the Thinking and Instruct ConvRot INT8 checkpoints published in the repository above. When selected with an optional input `image`, the Vision LLM reads and understands the visual contents of the image and authors a comprehensive description.
- **Thinking and Instruct checkpoints both supported**: The closed `<think>` turn is tried first, which is what a Thinking checkpoint needs to answer immediately instead of looping in its reasoning. An Instruct checkpoint treats that turn as text and answers with nothing, so the node retries on a plain assistant turn and keeps whichever result is a real caption. Neither family has to be selected by hand — the same node handles both.
- **Verified with the published checkpoints only**: The two checkpoints this behaviour was measured on are published in [`ussoewwin/qwen3_4b_8b_abliterated_fp16_convrot_int8`](https://huggingface.co/ussoewwin/qwen3_4b_8b_abliterated_fp16_convrot_int8) — `Qwen3_VL_4B_Thinking_abliterated_hswq_convrot_int8.safetensors` and `Huihui-Qwen3-VL-4B-Instruct-abliterated_hswq_convrot_int8.safetensors`. Other checkpoints in that repository (the text-only Qwen3 4B / 8B variants and the FP16 files) are not vision-language models and are not part of this node's verified set. **Image analysis requires a vision-language checkpoint**: when an `image` is supplied, only a VLM (`vision_llm`, or a vision-capable `clip`) can read it — a text-only checkpoint has nothing to look at, so leave `vision_llm` at `none` and send no image when the connected text encoder is text-only.
- **Optional cloud LLM backend (`llm_backend`)**: set `llm_backend` to `opencode_cloud` to have a cloud model author the caption through the OpenAI-compatible OpenCode Go API instead of the local LLM. The API key is entered directly in the node (`opencode_api_key`), the model id in `opencode_model` (default `deepseek-v4.1-flash`; any model id registered in OpenCode Go), and the endpoint in `opencode_base_url` (default `https://opencode.ai/zen/go/v1`). The default `local_clip` keeps the local paths above unchanged. When an `image` is supplied it is sent to the cloud model as a data URI, so the chosen model must support image input. The final caption is still encoded by the connected `moss_image` clip, and the `moss_image` clip check is the same as the local path.
- **MTP (Multi-Token Prediction) Speculative Decoding**: Supports MTP acceleration options (`auto`, `off`, `2`, `3`, `4`, `5`) for models with MTP modules.
- **Dual Outputs**: Outputs both `conditioning` (ready for KSampler / Moss-Image DiT) and `expanded_caption` (STRING) for display and chaining with other nodes.

#### Usage Notes
- **Inputs**: `clip` (CLIP, Qwen3.5-9B loaded via CLIPLoader with `type="moss_image"`), `prompt` (STRING), `seed`, `temperature` (default 0.7), `top_k` (64), `top_p` (0.95), `min_p` (0.05), `repetition_penalty` (1.0), `max_length` (4096), `mtp` (`auto`), `vision_llm` (dropdown of `models/clip` or `none`), `llm_backend` (`local_clip` or `opencode_cloud`, default `local_clip`), `opencode_api_key` (STRING, OpenCode Go API key, required for `opencode_cloud`), `opencode_model` (STRING, default `deepseek-v4.1-flash`), `opencode_base_url` (STRING, default `https://opencode.ai/zen/go/v1`); optional `image` (IMAGE)
- **Outputs**: `conditioning` (CONDITIONING), `expanded_caption` (STRING)
- **Category**: `conditioning/moss_image`
- **Example workflow**: [`example_workflows/moss t2i.json`](example_workflows/moss%20t2i.json) wires this node into a complete Moss-Image text-to-image graph — its `expanded_caption` feeds `CLIPTextEncode`, and its `conditioning` goes straight to `HSWQ Sampler`.

## Changelog

See [changelog.md](changelog.md).

## Safety & License Notice

### Model Distribution & Usage

* **This repository does NOT distribute any model checkpoints, weights, or training data.**
* All model files (including SDXL checkpoints, quantized UNet files, CLIP, VAE, LoRA, and ControlNet models) **must be obtained separately by the user**.
* Users are solely responsible for ensuring that **all downloaded or generated model files comply with their respective licenses** (e.g., CreativeML Open RAIL, custom research licenses, etc.).
* The author does **not grant any rights** to redistribute, modify, or use third-party models beyond what is permitted by their original licenses.

### Quantized & Derived Models

* Quantized models (e.g., SVDQ / FP4 / INT4) are considered **derivative works** of the original checkpoints.
* Before sharing or redistributing quantized models, verify that the **original model license explicitly allows redistribution and derivative works**.

## License (GNU GPL v3)

This project is licensed under the **GNU General Public License, Version 3**.

### Key Points

* Copyright © 2024–2026 ussoewwin
* **Upstream HSWQ** ([Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)) is **fully developed by ussoewwin** and is licensed under **AGPL-3.0**. That repo’s AGPL terms apply to the quantization code and docs there; they are **not** the same as this loader’s license file
* **This repository** (ComfyUI loaders / tools) is licensed under **GPL-3.0** as stated above
* **HSWQ Ultimate SD Upscale** (`usdu_bundle/`, `nodes/nunchaku_usdu.py`, related USDU patches) was developed based on [ComfyUI_UltimateSDUpscale](https://github.com/ssitu/ComfyUI_UltimateSDUpscale) (ssitu, GPL-3.0), with original improvements and features added. Copyright in the ssitu original is retained; original work in this repository is © ussoewwin
* **HSWQ Torch Compile** (`nodes/hswq_torch_compile.py`) was developed based on ComfyUI-KJNodes torch.compile nodes ([ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes), GPL-3.0), with original improvements and features added. Copyright in the KJNodes original is retained; original work in this repository is © ussoewwin. That KJ provenance does **not** apply to the HSWQ quantization method itself
* **HSWQ Batched Detailer (SEGS)** (`nodes/hswq_batched_detailer.py`, `nodes/batched_detailer_lib/`) was developed based on [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) Detailer (SEGS) (ltdrdata, GPL-3.0), with original improvements and features added **especially to maintain HSWQ compatibility**. Copyright in the Impact Pack original is retained; original work in this repository is © ussoewwin. Installing Impact Pack is **not** required at runtime for this node
* **HSWQ UNet Loader (DisTorch2)** (`distorch/distorch_2.py`, `nodes/hswq_unet_distorch2.py`) was developed based on [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) (pollockjj, GPL-3.0), with original improvements and features added. Copyright in the ComfyUI-MultiGPU original is retained; original work in this repository is © ussoewwin. The ported files are modified copies of the upstream code (GPL-3.0 section 5a notice)
* You are free to **use, modify, and distribute** this software under GPL-3.0 terms.
* When you distribute this software or a modified version, you **must**:
  * Keep the copyright and license notices (including third-party / derived-work notices such as ssitu UltimateSDUpscale, KJNodes, Impact Pack, and ComfyUI-MultiGPU)
  * Provide the corresponding source code
  * License the distributed work under **GPL-3.0** (reciprocal / share-alike terms)
* This software is provided **"AS IS"**, without warranties or conditions of any kind.

See the full license text in [`LICENSE`](./LICENSE). Upstream HSWQ AGPL text lives in that project’s own `LICENSE`.
