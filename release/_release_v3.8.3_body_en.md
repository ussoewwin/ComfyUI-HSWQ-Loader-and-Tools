<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.3.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

## Overview

**v3.8.3 delivers three measured fixes: the SD1.5 ConvRot INT8 runtime is isolated from global monkey-patching, `int8_tensorwise` ControlNets load through native mixed precision ops instead of casting raw INT8 codes to float16, and the SD1.5 CUDA graph executor no longer aborts under ComfyUI 0.50's default cudaMallocAsync allocator.**

**SD1.5 isolation.** Loading an SD1.5 ConvRot INT8 pack no longer writes into shared `comfy` state. The dedicated SD1.5 loader no longer calls `apply_comfy_quant_int8_patches()` or rewrites `comfy.ops.mixed_precision_ops`: it builds the model and CLIP itself (through `comfy.model_detection`, `comfy.model_config` and `comfy.sd.CLIP`), passes a dedicated operations class via `custom_operations`, and uses `SD15ModelPatcher` plus a per-instance `_SD15LowVramPatch` so the shared `LowVramPatch` is never modified. The old global `_patch_*` functions in `nodes/sd1.5 int8/comfy_quant_int8.py` are deleted (about 2,920 → 1,650 lines), and an explicit `SD1.5 ConvRot INT8` selection is routed straight to the SD1.5 loader. The `default` entry is removed from the HSWQ Checkpoint Loader `weight_dtype` list (the options are now `SDXL ConvRot INT8` and `SD1.5 ConvRot INT8`), closing the auto-detect path into the SDXL helper.

**INT8 ControlNet loading.** Stock `ControlNetLoader` handed a quantized ControlNet straight to `load_controlnet`, which casts the raw int8 codes (±127) to float16, so a ConvRot INT8 ControlNet loaded as garbage. A safetensors-header check now identifies pure `int8_tensorwise` ldm UNet ControlNet files (`input_blocks` + `zero_convs` present, `_quantization_metadata` layers all `int8_tensorwise`; non-quantized, FLUX, Qwen, NVFP4 and fp8 files return False) and routes them to a dedicated loader that reads the file with metadata, runs `convert_old_quants`, and loads through `load_controlnet_state_dict` with `custom_operations = mixed_precision_ops(...)` so the native mixed precision ops decode the int8 weights. Every other ControlNet file is delegated to the original `load_controlnet` unchanged.

**SD1.5 CUDA graph executor.** Three defects on the capture path, all surfacing as native aborts (`Windows fatal exception` in c10's `warn_or_error_on_sync`) during sampling, are fixed for ComfyUI 0.50's default cudaMallocAsync allocator. (1) Tensors created inside a capture survived to `capture_end()`: under cudaMallocAsync every allocation made during capture becomes a graph alloc node, and a tensor still alive at `capture_end()` has no matching in-graph free node, so touching it afterwards aborted the process. Capture now writes into an output buffer allocated before capture, frees all capture-local tensors before `capture_end()`, captures with manual `capture_begin(capture_error_mode="relaxed")` on one retained capture stream (`torch.cuda.graph`'s `__enter__` calls `empty_cache()`, which under cudaMallocAsync trims pool blocks backing earlier graphs), and replays once right after capture (memory allocated inside a capture is only valid after a replay). (2) Weight moves (offload / reload) changed the data pointers a captured graph depends on: graphs are now keyed on a data-pointer fingerprint over all tracked parameters (including `QuantizedTensor` `_qdata` and scale pointers) and invalidated when it changes, with weights kept resident in place while a graph is captured, and `transformer_options` tensors are staged into capture-owned buffers copied per call. (3) The latent-size boundary (`_MAX_CAPTURE_LATENT_SIDE`) made latents larger than 1024 fail fast: capture is instead keyed on the full input signature including the latent shape, so every latent shape gets its own graph with no size limit.

**Measured:** the isolated SD1.5 loader changes 0 globals across 16 watched functions (other packs' wrappers preserved) and its 25-seed trajectory matches the pre-change loader (no LoRA: mean 1.00000000, min 0.99999976; LoRA: mean 0.99999999, min 0.99999988; bifurcated 0/25 in both). The CUDA graph executor completed 16/16 and 20/20 consecutive CUDA-graph runs with 0 errors, with the graph path verified faster than eager.

---

## Features

- **SD1.5 loader isolation**: the dedicated loader builds the model and CLIP itself via `custom_operations`; `SD15ModelPatcher` + per-instance `_SD15LowVramPatch`; about 2,920 → 1,650 lines after deleting the global `_patch_*` functions.
- **INT8 ControlNet loading**: pure `int8_tensorwise` ControlNet safetensors detected by header and decoded by native mixed precision ops; every other ControlNet file goes to the stock loader unchanged.
- **CUDA graph capture safe under cudaMallocAsync**: pre-allocated output buffer, capture-local tensors freed before `capture_end()`, retained capture stream with manual relaxed capture, one replay right after capture.
- **Graph invalidation on weight moves**: a data-pointer fingerprint (including `QuantizedTensor` pointers) invalidates captured graphs when weights move; weights stay resident in place during capture; `transformer_options` tensors staged and copied per call.
- **No latent-size limit**: capture is keyed on the full input signature including the latent shape; any latent shape gets its own graph.
- **Changelog and release notes**: English and 中文 kept in pairs.

---

## Compatibility

- **Other families untouched**: the SDXL / Z-Image / Krea2 / MOSS / Qwen / Flux1 loading paths and their wrappers are preserved (0 changed globals across 16 watched functions).
- **HSWQ Checkpoint Loader `weight_dtype`**: the options are now `SDXL ConvRot INT8` and `SD1.5 ConvRot INT8` (`default` removed).
- **INT8 ControlNet scope**: only files whose `_quantization_metadata` layers are all `int8_tensorwise` take the dedicated loader; non-quantized, FLUX, Qwen, NVFP4 and fp8 ControlNets are unaffected.
- **CUDA graphs**: capture works under ComfyUI 0.50's default cudaMallocAsync allocator; graphs are invalidated instead of producing stale output when weights move, and capture is attempted at any latent size.

---

## Links

- **Changelog**: see [`changelog.md`](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/changelog.md) (v3.8.3 entry).
- **Chinese release notes**: [`zhmd/v3.8.3.md`](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.3.md).
- **Previous release**: [v3.8.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.2).
