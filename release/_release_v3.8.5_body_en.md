<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.5.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

## Overview

**v3.8.5 has three main themes:**
1. **Plain ConvRot INT8 for DiT packs (Krea2 / MOSS-Image) runs on stock ComfyUI ops and stock LoRA, isolated from other families' global INT8 patches.** The retired custom Krea2 ConvRot INT8 package (`nodes/krea2_convrot_int8/`, 4 files, 1,434 lines) has been removed. Plain `int8_tensorwise` + `convrot` packs without Conv2d layers now load through `comfy.sd.load_diffusion_model` on stock `mixed_precision_ops`, and their text encoder and DiT inference run inside a narrow scope that uses pristine comfy_kitchen INT8 callables - **without peeling or disabling any global wrappers belonging to other model families**.
2. **`HSWQ UNet Loader (DisTorch2)` now runs DisTorch2 CPU block placement and working LoRA at the same time - on plain ConvRot INT8 packs and on HSWQ hybrid packs.** DisTorch2 (MultiGPU's virtual-VRAM placement, which assigns specific transformer blocks to `cpu` RAM) previously ran with working LoRA only on plain INT8 after intermediate attempts, and **never worked with HSWQ hybrid packs** (`Z Image ConvRot NVFP4`, `QwenImage ConvRot W4A8`, `Flux1 ConvRot W4A8`). This release fixes both. On Z Image NVFP4 (TC), Qwen Image W4A8 and Flux1 W4A8, LoRA now works under real CPU offload, and removing LoRA returns the exact pre-LoRA image (`max_diff = 0`).
3. **`HSWQ Torch Compile` first-run crashes on MOSS-Image / plain ConvRot INT8 under DynamicVRAM are fixed.** Previously, running a `Moody-Vivid-Mix` MOSS-Image ConvRot INT8 pack with `HSWQ Torch Compile` (`compile_scope="whole_model"`) on DynamicVRAM failed during its **first compilation after process start** with `AssertionError: aot_autograd() does not yet handle input mutations on views with different dtypes.` - which `HSWQSampler` silently caught and turned into a fallback noise image while reporting `status=success`. It now completes all 30 steps and produces clean images **while keeping DynamicVRAM active** and without affecting other model families (see section 5).

**Acceptance criterion for DisTorch2 here (explicitly fixed by the Owner):**
> *"`diff=0` is not the essence." "Even if it becomes a different image, what matters is that LoRA works and produces a beautiful image." "With CPU offload it is not supposed to be the same image."*

Accordingly, the DisTorch2 tests below are judged by **three measured conditions together**: (a) real layers are assigned to `cpu` by DisTorch2 (`DisTorch loading completed.` and non-zero CPU layer counts in the allocation table), (b) **LoRA actually changes the image in proportion to its strength and produces clean, visually inspected images** (every image was opened and inspected, not only diffed), and (c) switching back to no-LoRA does not leave stale LoRA residuals behind. Non-target models (SDXL ConvRot INT8, etc.) are separately checked for unchanged output (`max_diff=0`).

| Area | Summary of change | Main files |
| --- | --- | --- |
| **Removed** | Retired Krea2 ConvRot INT8 module deleted (4 files, 1,434 lines); plain ConvRot INT8 (`int8_tensorwise` + `convrot`, no Conv2d) moved to a stock `comfy.sd.load_diffusion_model` load on `mixed_precision_ops` with stock LoRA; Krea2 entries removed from purge/rearm state | `nodes/krea2_convrot_int8/` (deleted), `patches/comfy_quant_int8.py`, `patches/hswq_purge_rearm.py`, `nodes/flux1 convrot w4a8/flux1_w4a8_forward.py`, `nodes/qwen image convrot w4a8/qwen_w4a8_forward.py` |
| **Fixed** | Plain ConvRot INT8 TE and DiT isolated from global INT8 monkey-patches via scoped restoration of pristine comfy_kitchen INT8 callables and family-tagged TE / model scopes (no global peeling, no TE device change) | `patches/comfy_quant_int8.py` |
| **Fixed** | DisTorch2 CPU offload with working LoRA on plain ConvRot INT8: direct non-dynamic load (`disable_dynamic=True`), real `qdata` + `scale` byte sizing for quotas | `nodes/hswq_unet_distorch2.py`, `patches/comfy_quant_int8.py`, `distorch/distorch_2.py` |
| **Fixed** | DisTorch2 CPU offload with working family LoRA on HSWQ hybrids (Z Image NVFP4 TC, Qwen Image W4A8, Flux1 W4A8): load once inside family scope as non-dynamic, model-local pre-placement residual bake hooks, `state_dict()` byte sizing, patcher-aware residual ownership | `nodes/hswq_unet_distorch2.py`, `distorch/distorch_2.py`, `nodes/zimage_convrot_nvfp4/load_unet.py`, `nodes/qwen image convrot w4a8/qwen_w4a8_load_unet.py`, `nodes/qwen image convrot w4a8/qwen_w4a8_lora_bake.py`, `nodes/flux1 convrot w4a8/flux1_w4a8_load_unet.py`, `nodes/flux1 convrot w4a8/w4a8_lora_bake.py` |
| **Fixed** | `HSWQ Torch Compile` first-run crashes on MOSS-Image / plain ConvRot INT8 under DynamicVRAM: scoped eager execution of weight-cast / prefetch helpers (restored in `finally`) and `MOSSImage._forward`-only compilation for MOSS `whole_model` (wrappers stay eager), all while keeping DynamicVRAM active | `nodes/hswq_torch_compile.py` |
| **Docs** (release repo docs) | README updated for current DisTorch2 behaviour and Z Image NVFP4 TC path; `changelog.md` and `zhmd/CHANGELOG.md` v3.8.5 entry added | `README.md`, `changelog.md`, `zhmd/CHANGELOG.md` |

---

## 1. Removed: Retired Krea2 ConvRot INT8 Module and Stock Loading for Plain ConvRot INT8

### 1.1 What was removed

The directory `nodes/krea2_convrot_int8/` and all four of its files are deleted in full:

| Deleted file | Lines | Bytes | What it used to do |
| --- | --- | --- | --- |
| `nodes/krea2_convrot_int8/__init__.py` | 19 | 746 | Package exports for the Krea2 INT8 load / bake / forward stack |
| `nodes/krea2_convrot_int8/comfy_quant_int8_krea2.py` | 183 | 6,968 | Krea2-specific wrapper over `apply_comfy_quant_int8_patches` and pack tag setup |
| `nodes/krea2_convrot_int8/int8_forward.py` | 167 | 6,320 | Krea2-specific `Linear.forward` wrappers for residual LoRA baking |
| `nodes/krea2_convrot_int8/int8_lora_bake.py` | 1,065 | 40,269 | Global `ModelPatcherDynamic.load` / `load_models_gpu` LoRA bake wrappers for Krea2 INT8 |
| **Total** | **1,434** | **54,303** | |

### 1.2 Why the custom module was retired

Plain ConvRot INT8 packs for DiT architectures (Krea2, MOSS-Image) store their quantized Linear weights with ComfyUI's own `comfy_quant` markers (`format = int8_tensorwise`, `convrot = true`, `convrot_groupsize` e.g. 256) and keep sensitive layers in BF16/FP16. ComfyUI core (`mixed_precision_ops` + `comfy_kitchen` `int8_linear` with `Params.convrot`) already loads and computes these natively, including stock `LowVramPatch` / `weight_lowvram_function` LoRA under DynamicVRAM.

The retired Krea2 module duplicated this with its own global `mixed_precision_ops` wrapper, its own `Linear.forward` wrapper, and its own global `ModelPatcherDynamic.load` LoRA bake hook (`_hswq_krea2_stack`, `_hswq_krea2_int8_lora_bake`). Those global wrappers interfered with other model families and with stock LoRA, and required a purge/peel step when switching models.

### 1.3 The new plain ConvRot INT8 load path

In `patches/comfy_quant_int8.py`, `load_unet_hswq_weight_dtype(unet_name, weight_dtype, hswq_bake=True, disable_dynamic=False, **kwargs)` now branches explicitly by architecture and pack format:

- **Plain ConvRot INT8 branch** (`is_int8 and is_convrot and not needs_conv2d`, where `needs_conv2d = checkpoint_needs_hswq_int8_conv2d(unet_path)` checks architecture keys `input_blocks` / `middle_block` / `output_blocks`):
  - Runs **entirely inside** `_stock_int8_unet_load_scope()` and calls:
    `comfy.sd.load_diffusion_model(unet_path, model_options={}, disable_dynamic=bool(disable_dynamic))`
  - No Krea2 package imports, no Krea2 bake installation, no `_hswq_krea2_int8_pack` tagging, and no Z-Image contamination peel calls remain in this branch.
  - After loading, `_attach_stock_plain_int8_model_isolation(model)` attaches the family tag and the per-instance DiT isolation wrapper described in section 2.
- **`disable_dynamic` parameter** (new, default `False`):
  - Added to `load_unet_hswq_weight_dtype` and forwarded from the INT8 `load_unet` dispatch only for `int8_tensorwise` and `default` INT8 auto-detect loads (`disable_dynamic=bool(kwargs.get("disable_dynamic", False))`).
  - Default callers (`HSWQFP8E4M3UNetLoader`, stock `UNETLoader` wrappers) pass nothing, so they behave exactly as before. The parameter is only set to `True` by the DisTorch2 loader (section 4).

### 1.4 What `_stock_int8_unet_load_scope()` actually replaces (and restores)

It is a context manager, not a global uninstall. On entry it saves the current objects of **exactly four** attributes and binds local replacements; on `finally` it restores all four saved objects:

1. `comfy.ops.mixed_precision_ops` -> unwrapped stock `mixed_precision_ops` resolved by `_resolve_stock_callable`
2. `comfy.ops._load_quantized_module` -> unwrapped stock `_load_quantized_module`
3. `comfy.model_detection.detect_unet_config` -> unwrapped stock `detect_unet_config`
4. `comfy.model_detection.model_config_from_unet` -> `stock_like_model_config_from_unet`

`_resolve_stock_callable(fn, target_name, target_module)` walks `__wrapped__` links and function `__closure__` cells breadth-first until it finds the function whose `__name__` equals `target_name` and `__module__` equals `target_module` (e.g. `mixed_precision_ops` in `comfy.ops`). If none is found it raises a `RuntimeError` instead of silently using a wrapped function.

`stock_like_model_config_from_unet(state_dict, unet_key_prefix, use_base_if_no_match=False, metadata=None)` mirrors ComfyUI core's model configuration lookup without foreign wrappers:
- Calls the unwrapped `detect_unet_config` and `comfy.model_detection.model_config_from_unet_config`.
- Falls back to `comfy.supported_models_base.BASE(unet_config)` only if `use_base_if_no_match` is set.
- Attaches `model_config.quant_config = comfy.utils.detect_layer_quantization(state_dict, unet_key_prefix)` when quantization markers are present, which is what makes core select `mixed_precision_ops` (`Using mixed precision operations`).

Because everything is restored in `finally`, any wrappers installed globally by Z-Image NVFP4, W4A8, or INT8 packs **remain untouched outside this load**.

### 1.5 Purge/rearm and reference cleanup

- `patches/hswq_purge_rearm.py`: removed the `krea2_int8` and `krea2_bake_flag` family detection (`_hswq_krea2_stack` chain probe `krea2_ok`, module resolution by dotted name `nodes.krea2_convrot_int8.comfy_quant_int8_krea2`, `("nodes.krea2_convrot_int8.int8_lora_bake", "_hswq_krea2_int8_lora_bake", ...)` gate and `krea2` / `krea2_bake` entries in the status dictionary). The purge state dictionary keys `krea2` and `krea2_bake` are no longer emitted.
- `nodes/flux1 convrot w4a8/flux1_w4a8_forward.py` and `nodes/qwen image convrot w4a8/qwen_w4a8_forward.py`: removed the two docstring lines pointing at the deleted `nodes/krea2_convrot_int8/int8_lora_bake.py`. No runtime code changed in these two files.

---

## 2. Fixed: Plain ConvRot INT8 TE and DiT Isolated from Global INT8 Patches

### 2.1 Problem observed in production

Even after routing the UNet load itself through stock `mixed_precision_ops`, Krea2 and MOSS-Image outputs **were not reproducible**: running another quantized family (such as Qwen Image W4A8, Flux1 W4A8 or Z-Image NVFP4) before Krea2 changed the generated image, and LoRA on Krea2 did not behave the same as on a clean boot. Reproduction tests were run on production ComfyUI through ComfyUI MCP (no substitute scripts).

### 2.2 Measured root causes (three independent leaks)

1. **Global comfy_kitchen INT8 GEMM fallback alters CPU text encoders.** `_patch_comfy_kitchen_int8_gemm_fallback()` wraps `_handle_int8_linear_tensorwise` so that non-CUDA (CPU) `int8_tensorwise` activations bypass native `int8_linear` and run float `F.linear`. Krea2 and MOSS text encoders are commonly loaded on `device="cpu"` (or offloaded to CPU between calls), so their `int8_tensorwise` Linear layers ran in float instead of true INT8 GEMM whenever that global fallback was armed by another model's load. This changed text conditioning, and therefore the image (`max_diff > 0` versus a clean boot).
2. **`CastBiasWeightContext` calls `weight.dequantize()` when LoRA is active.** With LoRA attached to DiT weights, ComfyUI's non-VBAR path dequantizes the weight to float, applies patches, and casts. That `dequantize()` went through our globally wrapped `_safe_dequantize`, changing numeric values compared with pristine `TensorWiseINT8Layout.dequantize`.
3. **Global `ModelPatcherDynamic.load` LoRA-bake wrapper hijacks stock LoRA.** `_patch_model_patcher_dynamic_int8_lora_bake` wrapped `ModelPatcherDynamic.load` for all families and intercepted LoRA patches into an HSWQ `set_weight` requantization bake instead of letting stock LoRA (`weight_lowvram_function`) run.

### 2.3 Solution design: scoped substitution, zero peeling

The rule is separation without touching other families' state:

- **Never peel global wrappers.** Other families' wrappers stay installed on global module/class objects at all times, including while a plain INT8 model is running (single-process interleaving between runs is not affected because wrappers are restored in `finally` before control returns).
- **Explicit opt-in tags and scopes.** A model only enters the pristine scope if it was loaded by the plain INT8 loader and carries `_hswq_stock_plain_int8`; a text encoder only enters it if its `cond_stage_model` carries `_hswq_stock_plain_int8_te` and its `clip_type` was `KREA2` or `MOSS_IMAGE` at load time.

#### (a) Pristine comfy_kitchen snapshot

`_capture_stock_comfy_kitchen_int8()` is called before global fallbacks wrap comfy_kitchen, and stores a one-time `_STOCK_CK_SNAPSHOT` dictionary containing:
- `ck_cuda.int8_linear` (`ck_cuda_int8_linear`)
- `TensorWiseINT8Layout.dequantize` and `TensorWiseINT8Layout.dequantize_embedding` via `inspect.getattr_static` (bypassing descriptor binding)
- The current `_LAYOUT_DISPATCH_TABLE` entries for `TensorWiseINT8Layout` under `torch.ops.aten.linear.default`, `torch.ops.aten.mm.default`, and `torch.ops.aten.addmm.default` (recording presence and handler values)
- `comfy_kitchen.tensor.int8` `_handle_int8_linear_tensorwise`, `_handle_int8_mm_tensorwise`, `_handle_int8_addmm_tensorwise` function references (snapshot keys `ck_int8_linear_handle`, `ck_int8_mm_handle`, `ck_int8_addmm_handle`) and module handles `ck_int8`, `ck_cuda`.

`_stock_plain_int8_ck_scope()` swaps only those recorded comfy_kitchen entries back to the pristine snapshot on entry, yields, and restores the exact entry values in `finally`. It touches no `comfy` model-patcher class methods and no device-management code.

#### (b) Text encoder isolation (`_install_stock_plain_int8_te_isolation`, called from `install_int8_option_dispatch`)

- A wrapper on `comfy.sd.load_clip` checks `clip_type` against `{CLIPType.KREA2, CLIPType.MOSS_IMAGE}`. Only for those two families it sets `out.cond_stage_model._hswq_stock_plain_int8_te = True`.
  - Tagging `cond_stage_model` (rather than the `CLIP` wrapper object) means the tag survives `CLIP.clone()` and `LoraLoader` on the CLIP, because clones share the inner `cond_stage_model`.
- A wrapper on `CLIP.encode_from_tokens_scheduled` checks `getattr(self.cond_stage_model, _STOCK_PLAIN_INT8_TE_FLAG, False)`:
  - When `False` (every non-Krea2, non-MOSS text encoder, including Qwen2.5-VL on Qwen Image, CLIP-L on SDXL, Z-Image's TE unless loaded via Krea2/MOSS): **calls the original method directly with zero new logic**.
  - When `True`: runs the original method inside `_stock_plain_int8_ck_scope()`.
- **Device and offload behaviour is completely untouched.** The code does not move the text encoder to GPU, does not disable CPU offload, and does not change `load_device` or `offload_device`. On CPU the TE now executes genuine comfy_kitchen INT8 GEMM (the same arithmetic that production GPU runs use), which is precisely why its conditioning matches a clean boot.

#### (c) DiT isolation (`_attach_stock_plain_int8_model_isolation(model)`)

Called after `comfy.sd.load_diffusion_model` in the plain INT8 branch:
- Sets `_hswq_stock_plain_int8 = True` on both `model` (the `ModelPatcher`) and `model.model` (the `BaseModel`).
- Wraps `base_model.apply_model` as an **instance attribute** on that `BaseModel` instance only (the class method `BaseModel.apply_model` is not modified). Every forward invocation through this `BaseModel` runs inside `_stock_plain_int8_ck_scope()` and returns to the caller with globals restored.
- In `_patch_model_patcher_dynamic_int8_lora_bake`, the `ModelPatcherDynamic.load` wrapper now checks `if getattr(self.model, _STOCK_PLAIN_INT8_FLAG, False): return result` before applying any HSWQ bake logic. For plain INT8 models, stock ComfyUI LoRA (`weight_lowvram_function` on VBAR / DynamicVRAM, or `patch_weight_to_device` on non-dynamic `ModelPatcher`) handles LoRA directly.

### 2.4 Verification of the isolation (all on production ComfyUI via ComfyUI MCP)

All runs below were executed without any purge or peel pass, using `/api/free` (`unload_models=true, free_memory=true`) between cross-family switches to guarantee clean loader execution rather than cached node outputs.

| Test | Sequence / condition | Result |
| --- | --- | --- |
| Cross-family contamination, Krea2 patterns | Run Qwen W4A8 (`qwen-image-editablitrated-v1.6_..._hybrid_convrot_w4a8`), then Krea2 5 patterns with `/api/free` between runs | 5/5 match clean-boot baseline with **`max_diff = 0`** (no LoRA, `LoraLoaderModelOnly`, `LoraLoader`, MOSS no-LoRA, MOSS with LoRA) |
| Cross-family contamination (different armers) | Repeat the Krea2 5-pattern battery after Qwen W4A8, after Flux1 W4A8, and after Z-Image NVFP4 (each with full cache reset) | **All 5 patterns `max_diff = 0`** in every armer case |
| 25-seed Krea2 pixel comparison, Qwen W4A8 armed | Seed list from the repository's Krea2 25-seed comparison set; baseline clean Krea2 (no LoRA and with LoRA) vs Krea2 run after Qwen W4A8 armed | **25/25 seeds pixel-identical (`max_diff = 0`, pixel MSE = 0)** for **both no-LoRA and LoRA** |
| Non-interference on SDXL ConvRot INT8 | SDXL ConvRot INT8 run before/after plain INT8 isolation changes | Output unchanged (`max_diff = 0` against `after_nvfp4clean_sdxl_00001_.png`; IDAT SHA-256 `6448324e...` preserved in prior regression checks) |
| Non-interference on other families | Flux1 W4A8, Z-Image NVFP4, SD1.5 runs after isolation | Normal, visually clean images |

**Method note on the 25-seed check:** The repository's standalone script `krea2_int8_traj_compare.py` requires a non-quantized FP16/BF16 Krea2 `--fp16` baseline checkpoint, and no non-quantized Krea2 DiT baseline file exists in the model folders on this machine (also, that script wires `apply_comfy_quant_int8_patches` from its own benchmark path rather than the production stock loader). Therefore it was **not** run and no FP16 file was fabricated. Instead, the 25-seed gate above is an **image-domain pixel comparison through production ComfyUI MCP** (`max_diff` on decoded output PNGs) against clean-boot Krea2 on both loader settings. This limitation is stated explicitly rather than claimed as a latent-trajectory test.

---

## 3. Fixed: DisTorch2 CPU Offload with Working LoRA on Plain ConvRot INT8 Packs

### 3.1 Why plain ConvRot INT8 originally failed on DisTorch2

DisTorch2's placement mechanism (`distorch/distorch_2.py`) works by monkey-patching `comfy.model_patcher.ModelPatcher.partially_load` with `new_partially_load` and overriding `mm.load_models_gpu` with `patched_load_models_gpu`.

- On ComfyUI with DynamicVRAM enabled (the default on this machine), `load_diffusion_model` returns `CoreModelPatcher` (`ModelPatcherDynamic`). `ModelPatcherDynamic.partially_load` and `ModelPatcherDynamic.load` override the base class methods, so `new_partially_load` **never runs**.
- Early attempts to force non-dynamic execution with `patcher.clone(disable_dynamic=True)` rebuilt the inner model through `cached_patcher_init` (see section 4.1), which threw away DisTorch's `_distorch_v2_meta` and, on non-dynamic `ModelPatcher` in ComfyUI 0.50, used LoRA code paths (`patch_weight_to_device` baking with different `intermediate_dtype` handling and no VBAR requant) that diverged from DynamicVRAM's LoRA math.
- A plain ConvRot INT8 model does not need HSWQ requant bake at all - it runs on stock `mixed_precision_ops` with stock LoRA. The only things needed were to **load it once as non-dynamic from the start** and **size its blocks and total memory correctly**.

### 3.2 What changed

**Node side (`nodes/hswq_unet_distorch2.py`):**
- `override` probes the file on disk for `is_plain_int8` (only when `weight_dtype` is `int8_tensorwise` or `default`): the file must pass `checkpoint_looks_like_comfy_quant_int8`, `checkpoint_looks_like_comfy_quant_convrot`, and **not** `checkpoint_needs_hswq_int8_conv2d`.
- When `is_plain_int8` is `True`, `override` removes `hswq_bake` from kwargs, sets `kwargs["disable_dynamic"] = True`, and calls `return super().override(*args, **kwargs)` once - it **never calls `clone`**.
- `hswq_bake` therefore has **no effect on plain ConvRot INT8**: both `ON` and `OFF` load the model as non-dynamic on stock ops so DisTorch2 block placement runs.
- `patches/comfy_quant_int8.py` threads `disable_dynamic` through the plain branch's `comfy.sd.load_diffusion_model(unet_path, model_options={}, disable_dynamic=bool(disable_dynamic))` so `load_diffusion_model` constructs `ModelPatcher` (non-dynamic) directly on the first and only load.

**Quota sizing side (`distorch/distorch_2.py`):**
- In `calculate_safetensor_vvram_allocation`, `total_memory` previously summed `t.numel() * t.element_size()` on `module.weight`. For a `QuantizedTensor`, `numel()` is the logical element count (e.g. 3072 x 3072) while the stored data is packed INT8 (`_qdata`) plus scales - so the computed model size was far larger than physical memory.
- For `_hswq_stock_plain_int8` models only (`use_quant_bytes` flag), `_tensor_bytes` now computes `t._qdata.numel() * t._qdata.element_size()` plus the byte size of `t._params.scale` when present. Non-flagged models keep the old formula unchanged.
- Why this matters: the allocator computes GPU quota `new_model_size_gb = model_size_gb - virtual_vram_gb` and CPU quota `min(model_size_gb, virtual_vram_gb)`. With the inflated 23.88 GB size on a 12.92 GB Krea2 pack, the GPU quota absorbed the whole pack and CPU received 0 layers. With the corrected 12.92 GB size, `virtual_vram_gb = 8.0` leaves `4.92 GB` for the GPU quota and assigns ~8.0 GB to `cpu`.

### 3.3 How LoRA runs on non-dynamic `ModelPatcher` in DisTorch2

DisTorch2's `new_partially_load` loop performs these steps per module in `self._load_list()`:
1. `module_object.to(device_to)` (move block to compute GPU)
2. `self.patch_weight_to_device(weight_key, device_to=device_to)` when the key is in `self.patches`
3. If the block's assigned target is `cpu`, `module_object.to(block_target_device)` and `module_object.comfy_cast_weights = True`

Because plain INT8 Linear layers use stock `mixed_precision_ops`, `QuantizedTensor` `.to("cpu")` moves its packed INT8 storage and scales to CPU RAM, and on forward `cast_bias_weight` / `forward_comfy_cast_weights` moves them back to the compute GPU for `int8_linear`. Reused LoRA patchers are unpached cleanly via ComfyUI's patch UUID checks, and LoRA strength changes take effect.

---

## 4. Fixed: DisTorch2 CPU Offload and LoRA on HSWQ Hybrid Packs

This is the largest part of this release. Before it, **no HSWQ hybrid pack could run correctly on `HSWQUNetLoaderDisTorch2`** (`hswq_bake=ON` default).

### 4.1 Pre-fix state measured on production ComfyUI (evidence, not speculation)

Both Z-Image NVFP4 (`moodyProMix_collectorsEdition_..._nvfp4`, `virtual_vram_gb=3.0`, `hswq_bake=true`) and Qwen Image W4A8 (`qwen-image-editablitrated-v1.6_..._w4a8`, `virtual_vram_gb=8.0`, `hswq_bake=true`) were run before any fix via ComfyUI MCP:

- **Model loaded twice:** Logs showed `[MultiGPU DisTorch V2] Full allocation string: #cuda:0;...` followed by a **second** `model weight dtype ...` line and a second `Loading weights`. That second load came from `patcher.clone(disable_dynamic=True)`.
- **CPU offload completely skipped:** On both runs the log then showed `[LOAD_MODELS_GPU] Standard model ... for device cuda:0` and never printed `DisTorch loading completed.` or any DisTorch2 allocation table. `LoadedModel` loaded the model as a plain 4.50 GB / 13.21 GB GPU load. This happens because `clone(disable_dynamic=True)` rebuilds `BaseModel` from `cached_patcher_init` (`comfy.sd.load_diffusion_model(unet_path, model_options={})`), so the new `model.model` lacks `_distorch_v2_meta` and `new_partially_load` takes its `[DISTORCH_SKIP]` early-return branch.
- **Z-Image NVFP4 broke into pure noise without any LoRA:** Because the second load ran outside `zi_nvfp4_local_load_scope`, the rebuilt `BaseModel` did not use Z-Image's `local_mixed_precision_ops` (`make_nvfp4_linear_forward` or `_make_convrot_parity_forward`) or `local_load_quantized_module` (which clears `Params.convrot` on weights so Z-Image's own forward does the activation rotation instead of kitchen doing it). The rebuilt layers lost the TC/parity forward and rotated-weight handling, producing a **full coloured patchwork noise image** (visually inspected: `zi_dt2_t3_lora0_00001_.png`).
- **Qwen Image W4A8 produced a clean image on GPU but never offloaded:** Its global `apply_w4a8_patches` wrapper survived `clone`, so the picture itself was fine, but all 13.21 GB stayed in GPU memory (`Standard model 13.21GB for device cuda:0`).

A further code-level defect existed even beyond `clone`: DisTorch2's `new_partially_load` does **not** call `ModelPatcher.load`, `CallbacksMP.ON_LOAD` callbacks, or any `partially_load` wrapper. That meant:
- Z-Image NVFP4's instance `ON_LOAD` bake callback would never fire.
- Z-Image NVFP4's `install_load_models_gpu_bake_hook` explicitly skips non-dynamic patchers (`if not bool(patcher.is_dynamic()): continue`).
- Without running family LoRA bake first, `self.patches` would still contain LoRA entries during `new_partially_load` and `self.patch_weight_to_device` would try to bake LoRA into 4-bit packed weights (which rounds the delta away or corrupts weights).

### 4.2 Architecture of the fix (separation by family, zero global peeling)

**Step 1 - Dispatch switch (`nodes/hswq_unet_distorch2.py`):**
- `override` detects `is_hswq_hybrid`:
  - Explicit labels: `weight_dtype` in `("Z Image ConvRot NVFP4", "QwenImage ConvRot W4A8", "Flux1 ConvRot W4A8")`.
  - `default` auto-detect: probes `checkpoint_looks_like_comfy_quant_nvfp4(unet_path)` or `qwen_w4a8_conf.checkpoint_looks_like_comfy_quant_w4a8(unet_path)` (resolved via `importlib.import_module` because the Qwen folder name contains spaces).
- When `is_hswq_hybrid` is `True`:
  - `_hybrid_bake = bool(kwargs.pop("hswq_bake", True))`
  - `kwargs["disable_dynamic"] = _hybrid_bake`
  - `return super().override(*args, **kwargs)` (no `clone` anywhere on this path).
- When `is_hswq_hybrid` is `False` (and `is_plain_int8` is `False`), the pre-existing legacy block below it is left completely untouched.

**Step 2 - `disable_dynamic` threaded through each family (`load_unet*.py`):**
- Each family's `install_*_unet_dispatch` wrapper forwards `disable_dynamic=bool(kwargs.get("disable_dynamic", False))` to its family loader (both on the explicit `weight_dtype` branch and on `default` auto-detect). The wrappers above/below pass `**kwargs` through unchanged, so `disable_dynamic=True` reaches the matching family loader. Wrapper order from outermost to innermost is Qwen W4A8 -> Flux1 W4A8 -> Z Image NVFP4 -> INT8 (`__init__.py` lines 719-751).
- `load_unet_w4a8_weight_dtype(unet_name, weight_dtype, disable_dynamic=False, **kwargs)` (Qwen package and Flux1 package separately) passes `disable_dynamic=bool(disable_dynamic)` to `comfy.sd.load_diffusion_model(unet_path, model_options={}, disable_dynamic=...)`, which now returns `comfy.model_patcher.ModelPatcher` (non-dynamic) with the W4A8 `apply_w4a8_patches` arming applied, and tags `_hswq_qwen_w4a8_pack` / `_hswq_w4a8_pack` as before.
- `load_unet_nvfp4_weight_dtype(unet_name, weight_dtype, disable_dynamic=False, **kwargs)` (Z-Image package) runs `comfy.sd.load_diffusion_model(unet_path, model_options={}, disable_dynamic=bool(disable_dynamic))` **inside `zi_nvfp4_local_load_scope(use_tc=use_tc)` and `_int8_quant_conv_scope()`**. That means the constructed `BaseModel` and all of its `Linear` module classes are built by Z-Image's own `local_mixed_precision_ops` (`attach_nvfp4_linear_lora_bake` plus `make_nvfp4_linear_forward` for TC or `_make_convrot_parity_forward` for parity) and `local_load_quantized_module`. Once `zi_nvfp4_local_load_scope` exits, all global `ops` and `model_detection` attributes are restored, while the model instance keeps the correct classes and forward methods. All normal (non-DisTorch2) callers pass `disable_dynamic=False` by default and keep their exact previous behaviour including the `ON_LOAD` callback.

**Step 3 - Model-local pre-placement hooks (`distorch/distorch_2.py`):**
Inside `new_partially_load`, immediately after `self.patch_model(load_weights=False)` and before `self._load_list()` block placement:

```python
_hswq_pre_hooks = getattr(inner_model, "_hswq_distorch2_pre_load_hooks", None)
if _hswq_pre_hooks:
    for _hook in list(_hswq_pre_hooks):
        _hook(self)
```

- The attribute `_hswq_distorch2_pre_load_hooks` is created **only** on `BaseModel` instances loaded by our three hybrid loaders with `disable_dynamic=True`. Every other model (plain INT8, SDXL, non-quantized models, or hybrid models loaded via the normal non-DisTorch2 UNet loader) does **not** have this attribute: `getattr(..., None)` returns `None` and zero extra code runs.
- Because `LoraLoader` / `LoraLoaderModelOnly` create a `clone()` that **shares the same `BaseModel` (`self.model`)**, registering the hook on `BaseModel` means every LoRA-injected clone automatically runs the hook too.

**Step 4 - Hybrid quota sizing matches real block sizes (`use_state_dict_bytes`):**
- In `calculate_safetensor_vvram_allocation`, a second flag `use_state_dict_bytes = bool(getattr(model, "_hswq_distorch2_quant_size", False))` was added (checked on `model`, which is `BaseModel`). When set, `total_memory` is `sum(t.nbytes for t in model.state_dict().values())`.
- All three hybrid loaders set `model.model._hswq_distorch2_quant_size = True` only on `disable_dynamic=True` loads. Plain INT8's existing `use_quant_bytes` calculation and non-HSWQ models' formulas are untouched.
- **Measured reason this was necessary:** On the first non-dynamic Z-Image NVFP4 test, DisTorch placement did run (`DisTorch loading completed.` appeared), but `Final Device/Layer Assignments` showed `cpu` getting **0 layers** (68 layers = 1,555.62 MB on `cuda:0`, everything else on `cuda:0`). The logs showed why: `model` size was reported as `11.46GB` (because `module.weight.numel()` on `QuantizedTensor` is the logical shape) while `Layer Distribution` reported `Linear 208 layers = 4,605.56 MB` (`state_dict()` bytes). The GPU-side quota became `11.46 - 3.0 = 8.46 GB`, which was larger than the entire physical model (4.6 GB), so every block fit inside the `cuda:0` quota and none spilled over to `cpu`. Once computed with `state_dict()` bytes (`model = 4.50 GB`), the GPU quota became `1.50 GB` and the remaining blocks went to `cpu` as designed.

### 4.3 Family-specific LoRA hook behaviour

#### Z-Image NVFP4 (TC): owner-tracked residual sync

The family bake function `run_zimage_nvfp4_lora_bake_on_patcher(patcher, device_to=..., reason="distorch2 pre_load")` converts both NVFP4 ConvRot LoRA and INT8 protect LoRA into low-rank residual terms stored on the modules (`_hswq_zi_lora_res`) and removes those entries from `patcher.patches` (`del patcher.patches[key]`). The 4-bit packed weights are never rewritten.

The hook also handles residual lifetime across reused patchers correctly:
- It stores a weakref to the `patcher` that produced the current residuals in `inner_m._hswq_distorch2_lora_owner_ref`.
- If the incoming `patcher` **is the exact same instance** (`owner is patcher`): the hook returns immediately. This matters because the first bake already removed the LoRA keys from `patcher.patches` - re-baking an emptied patcher must not wipe its still-valid residuals.
- If the incoming `patcher` is a **different instance** (for example `LoraLoaderModelOnly` was removed so the original unpatched `ModelPatcher` is used, or a different LoRA produced a new clone): the hook clears all stale residuals (`_clear_zi_stale_lora_residuals(patcher, set())`), resets Z-Image's internal baked-UUID tracking (`inner_m._hswq_zi_nvfp4_baked_uuid = None` and `inner_m._hswq_zi_nvfp4_baked_keys = set()` so `run_zimage_nvfp4_lora_bake_on_patcher` cannot early-return on a matching cached `uuid`), then runs `run_zimage_nvfp4_lora_bake_on_patcher` on the new `patcher.patches` and updates `owner_ref`.
- On non-dynamic loads, the legacy `ON_LOAD` callback (`_zi_nvfp4_local_on_load`) is not registered, so this hook is the single bake trigger and cannot double-apply LoRA.

**Measured failure fixed during development (for transparency):** An initial version of this hook used a boolean `_hswq_zi_distorch2_lora_baked` attribute stored on the `patcher`. Testing `LoRA off -> LoRA 1.0 -> LoRA off` showed `revert vs LoRA1.0: (max_diff=0, mean_diff=0.0)` - stale residuals remained when returning to the original `ModelPatcher`. Inspection of `execution_cached` (`['1', '2', '3', '4', '5', '6']`) proved `node 1`'s original `ModelPatcher` was reused and still carried the `True` flag set on the first no-LoRA run, skipping the hook when it came back. Replacing the boolean flag with the `owner is patcher` weakref check fixed it: the subsequent test returned `max_diff = 0` against the original no-LoRA baseline.

#### Qwen Image W4A8 and Flux1 W4A8: coexistence with the `mm.load_models_gpu` bake hook

W4A8's LoRA mechanism (`bake_w4a8_patches_on_patcher`) moves `.weight` patches off `patcher.patches` and stores factorised `(down, up, scale, offset)` terms on each W4A8 module via `set_w4a8_residual_terms`. Each wrapped Linear's `forward` (`make_w4a8_linear_forward` -> `add_w4a8_lora_residual`) adds `sum(((x @ dn^T) @ up^T) * scale)` after the stock grouped-int8 GEMM. Residual factors are stored in float32 on CPU and moved to `inp.device` on demand in `add_w4a8_lora_residual`.

During testing, an unexpected interaction surfaced and was diagnosed from live logs:
- **Symptom:** `bake` reported `terms_set=600` and `baked 600 W4A8 layers as residuals`, yet a diagnostic count immediately afterwards found `modules_with_dict_attr=0` and forward evidence stayed at `residual_layers=0, residual_hits=0`. The image looked like a plain non-LoRA girl.
- **Root cause found via `key0` inspection:** `install_w4a8_lora_bake` installs a wrapper on **`mm.load_models_gpu`** (`_load_models_gpu_with_bake`) which calls `bake_w4a8_patches_on_patcher` on **every** patcher - including non-dynamic ones - **before** `mm.load_models_gpu` runs `partially_load`. The sequence was: (1) `mm.load_models_gpu` hook baked all 600 W4A8 layers into residuals and popped them from `patches` (leaving only 240 `int8_tensorwise` protect-layer keys, whose first key was `diffusion_model.transformer_blocks.0.img_mod.1.weight` - the exact `key0` our diagnostic printed); (2) our `new_partially_load` pre-hook then ran, called `clear_w4a8_residuals(model_inner)` and wiped all 600 freshly baked residuals; (3) `bake` found nothing left to bake in `patcher.patches` because they were already popped.
- **Fix (`qwen_w4a8_lora_bake.py` and `w4a8_lora_bake.py`, plus node hooks):**
  - In `bake_w4a8_patches_on_patcher`, only when `baked_keys` is non-empty (i.e. new residuals were actually attached in this pass), it records `model._hswq_w4a8_res_patcher_ref = weakref.ref(patcher)`. Its existing bake, `keep_keys` clearing and `patches.pop` logic is unchanged; no bake behaviour changes for any caller.
  - Our DisTorch2 pre-hook on the model checks `ref = getattr(model_inner, "_hswq_w4a8_res_patcher_ref", None)`:
    - If `ref() is patcher` (residuals already belong to this exact `ModelPatcher` - either set by the `mm.load_models_gpu` hook moments ago, or kept from the previous run of this same patcher): **return without touching residuals**.
    - Otherwise: `clear_w4a8_residuals(model_inner)` removes any previous patcher's residuals, `bake_w4a8_patches_on_patcher(patcher)` builds this patcher's residuals (and sets `ref`), and the hook also stores `model_inner._hswq_w4a8_res_patcher_ref = weakref.ref(patcher)` for the case where `patcher` had no W4A8 patches (LoRA off).
- Remaining `int8_tensorwise` protect-layer LoRA patches (240 keys on Qwen W4A8, 134 on Flux1 W4A8) are left in `patcher.patches` by design and are baked into the protect weights by `new_partially_load`'s `self.patch_weight_to_device(...)` before CPU blocks are moved off-GPU, with `module_object.comfy_cast_weights = True` handling transfer back during forward.

### 4.4 `hswq_bake` behaviour summary (actual code behaviour)

The `hswq_bake` widget default is `True` (`ON`).

| Model loaded in `HSWQUNetLoaderDisTorch2` | `hswq_bake = ON (true)` | `hswq_bake = OFF (false)` |
| --- | --- | --- |
| **Plain ConvRot INT8** (DiT, no Conv2d) | Non-dynamic `ModelPatcher` loaded once on stock ops. DisTorch2 CPU placement runs. `hswq_bake` flag itself is ignored. | **Same as ON** (`hswq_bake` is discarded by the plain INT8 branch). |
| **HSWQ Hybrid** (`Z Image ConvRot NVFP4`, `QwenImage ConvRot W4A8`, `Flux1 ConvRot W4A8`, or `default` auto-detected) | `disable_dynamic=True`: non-dynamic `ModelPatcher` loaded once inside family loader, DisTorch2 CPU placement + family LoRA residuals both work. | `disable_dynamic=False`: DynamicVRAM `ModelPatcherDynamic` path. DisTorch2 block placement does **not** run (`virtual_vram_gb` quotas unused; weights go to DynamicVRAM host buffer). |
| **Other formats** (e.g. SD1.5 / SDXL Conv2d INT8 packs - unsupported on this node) | Pre-existing legacy block: `patcher.clone(disable_dynamic=True)` (unchanged, out of scope). | Pre-existing legacy block: keeps DynamicVRAM `ModelPatcherDynamic` (unchanged, out of scope). |

---

## 5. Fixed: HSWQ Torch Compile First-run Crashes on MOSS-Image Under DynamicVRAM

`nodes/hswq_torch_compile.py` (`HSWQ Torch Compile` / `HSWQTorchCompileModel`) itself had not been touched in the DisTorch2 or plain INT8 commits earlier in this release, but its design relied on older ComfyUI weight-loading behaviour that no longer holds on ComfyUI 0.50.0 with DynamicVRAM.

### 5.1 Symptom and reproduction on production ComfyUI (MCP)

Reported failure log and a controlled fresh-boot reproduction matched 1:1:
- Model: `Moody-Vivid-Mix-V3_hswq_r128_1off_s23_convrot_int8.safetensors` (`int8_tensorwise`, loaded via `HSWQFP8E4M3UNetLoader` - the plain ConvRot INT8 branch on stock `mixed_precision_ops`).
- `HSWQ Torch Compile`: `backend="inductor"`, `mode="max-autotune-no-cudagraphs"`, `fullgraph=false`, `dynamic=false`, `dynamo_cache_size_limit=64`, `force_parameter_static_shapes=true`, `compile_scope="whole_model"`, `disable_dynamic_vram=false`.
- With EasyCache and Flash Attention 2, plus three MOSS LoRAs (`weight_slider` -3.0, `waist_slider` -3.0, `Moss-RealismEnhancer` 1.0) and `HSWQSampler` (img2img `denoise=0.75`, `steps=30`, `cfg=2.4`).
- **What actually happened in the failed runs:** `status` in `/api/history` was reported as `success`, but the log contained:
  ```
  torch._dynamo hit config.recompile_limit (64)
     function: 'torch_dynamo_resume_in_read_tensor_file_slice_into_at_56' (comfy\memory_management.py:56)
     last reason: ... tensor 'tensor' size mismatch at index 0. expected 4, actual 16
  [HSWQSampler] common_ksampler raised; returning fallback latent
  AssertionError: aot_autograd() does not yet handle input mutations on views with different dtypes.
  ```
  `HSWQSampler` catches any exception inside `common_ksampler` and returns a fallback latent; `VAEDecode` then decodes that un-denoised noise into a picture. A user watching only the workflow's final `success` status can miss that sampling failed completely.
- **When it happens:** On the **very first prompt of a freshly started ComfyUI process** (the model is still `ModelPatcherDynamic` under DynamicVRAM, `5268MB Staged`, and weights are being faulted/read from safetensors file slices into shared cast buffers during the first forward). Subsequent runs on an already warmed process in the same session did not hit this assertion in MCP tests, so reproducing it reliably requires a fresh process (tested via `Manager reboot` with queue 0/0).

### 5.2 A/B isolation of the real cause

Two fresh-boot first-job runs on unmodified code isolated the cause:

| Fresh-boot first job | Log outcome |
| --- | --- |
| EasyCache **ON**, FA-2 **ON**, LoRAs **ON**, `whole_model` compile | `[0/0] Graph break from Tensor.item()` inside EasyCache's `is_past_end_timestep` (`nodes_easycache.py:231`) **plus** `read_tensor_file_slice_into` `recompile_limit (64)` -> `AssertionError: aot_autograd() does not yet handle input mutations on views with different dtypes.` (69.90 s, `EasyCache - skipped 0/30`) |
| EasyCache **OFF**, FA-2 **OFF**, LoRAs **ON**, `whole_model` compile | **No Graph break**, but the **exact same** `read_tensor_file_slice_into` `recompile_limit (64)` -> same `AssertionError: aot_autograd() ... views with different dtypes` (66.73 s) |

**Conclusion:** EasyCache is an extra wrapper-level Graph-break contributor on MOSS, but **the direct cause of the crash is the DynamicVRAM weight-cast and prefetch machinery being traced into the compiled `diffusion_model` graph**.

Why it triggers this specific PyTorch assertion:
- `cast_bias_weight` on a VBAR-managed Linear runs `comfy.ops.cast_modules_with_vbar` (VBAR faults, pin management, `cast_to_gathered` -> `read_tensor_file_slice_into` DMA file reads) and `resolve_cast_module_with_vbar`, which creates views of different dtypes over shared `xfer_dest` / `cast_dest` buffers via `comfy.memory_management.interpret_gathered_like` and writes into them with `post_cast.copy_(pre_cast)` (plus LoRA / `requantize_from_float` weight rewrites).
- When dynamo traces all of this inside `whole_model` compilation, those shared buffer views enter AOTAutograd as graph inputs, and one of them is mutated in place. PyTorch's `merge_view_inputs` (`torch/_functorch/_aot_autograd/runtime_wrappers.py` L2336-2339) explicitly rejects mutating inputs that alias the same storage with different dtypes and raises this `AssertionError`.
- Additional code-history finding: `nodes/hswq_torch_compile.py` had dedicated helpers for exactly these hazards in December 2025 commits (`_apply_moss_inner_forward_compile` for EasyCache graph breaks, and `torch._dynamo.disable` wrappers for weight-cast / prefetch helpers), but commit `d16d6e7` removed them (-419 lines) to avoid leaving permanent global patches on shared `comfy.ops` load paths. Also, the node's remaining `comfy_kitchen.int8_linear` opaque patch wraps the top-level Python function `comfy_kitchen.int8_linear`, whereas current stock `TensorWiseINT8Layout` Linear calls `torch.ops.comfy_kitchen.int8_linear` (a `torch.library.custom_op` designed as an entry point for `torch.compile`).

### 5.3 The fix (scoped, non-permanent, DynamicVRAM-preserving)

All changes are confined to `nodes/hswq_torch_compile.py` (+108 / -1 lines). No loader, INT8 kernel, or `distorch_2.py` files were modified, and **DynamicVRAM is never disabled**.

1. **Scoped eager weight-cast / prefetch wrapper (`_apply_cast_eager_scope_wrapper`)**:
   - Registered on `WrappersMP.APPLY_MODEL` of the model being compiled by this node, with its own key (`hswq.torch_compile.cast_eager_scope`) so re-applying the node never stacks duplicate wrappers.
   - While `executor(*args, **kwargs)` (the model's inference / compiled trace) is running, **only these 8 module attributes** are temporarily swapped to `torch._dynamo.disable(...)` wrappers:
     - `comfy.ops.cast_modules_with_vbar`
     - `comfy.ops.resolve_cast_module_with_vbar`
     - `comfy.model_management.cast_to_gathered`
     - `comfy.memory_management.read_tensor_file_slice_into`
     - `comfy.model_prefetch.make_prefetch_queue`
     - `comfy.model_prefetch.prefetch_queue_pop`
     - `comfy.model_prefetch.malloc_graph_begin`
     - `comfy.model_prefetch.malloc_graph_end`
   - `finally` restores **the exact original function objects** (saved before substitution, restored in reverse order).
   - The `torch._dynamo.disable` wrappers are **created once per original function and cached** in `_DISABLED_FN_CACHE` so their object identity is stable across steps - preventing identity-based guard failures and recompilations.
   - **Why this is safe for other model families:** `torch._dynamo.disable(fn)` executes `fn` with identical arguments, return values and side effects (pure eager execution); it changes no numbers, no casting flags, and no memory cleanup. Outside this model's `APPLY_MODEL` call, the global attributes are byte-for-byte the original functions.

2. **`MOSSImage._forward`-only compilation for MOSS `whole_model` (`_apply_moss_whole_model_compile`)**:
   - Applied **only** when `compile_scope == "whole_model"` and `_is_moss_image_model(diffusion_model)` (`isinstance(diffusion_model, MOSSImage)` and a callable `_forward`).
   - Compiles `torch.compile(diffusion_model._forward, **compile_kwargs)` and, inside a `WrappersMP.APPLY_MODEL` wrapper (using ComfyUI's own `torch.compile` wrapper key), temporarily sets `diffusion_model._forward` on this instance to `compiled_forward` during `executor(...)` and restores the exact previous instance state in `finally`.
   - Result: `MOSSImage.forward` and its `DIFFUSION_MODEL` wrapper chain (EasyCache etc.) stay **eager**, so `.item()` no longer causes graph breaks inside compilation, and EasyCache's own skip logic works normally.
   - Non-MOSS `whole_model` and **all** `per_block` paths keep using stock `set_torch_compile_wrapper` unchanged (both now also benefit from the scoped weight-cast wrapper above).

### 5.4 Measured results (production ComfyUI via ComfyUI MCP)

| Test | Condition | Result |
| --- | --- | --- |
| Before fix - fresh boot job 1 (A) | EasyCache + FA-2 + 3 LoRAs + `whole_model`, `Moody-Vivid-Mix` ConvRot INT8 | Failed: `recompile_limit (64)` + `AssertionError` -> fallback latent, 69.90 s |
| Before fix - fresh boot job 1 (B) | Same but EasyCache & FA-2 off | Failed: `recompile_limit (64)` + same `AssertionError` -> fallback latent, 66.73 s |
| **After fix - fresh boot job 1** | Manager reboot after sync; **identical workflow** (same seed, 30 steps, 3.5 MP `VAEEncode` `denoise=0.75`, EasyCache, FA-2, 3 LoRAs, `whole_model`) | **`success` (genuine run), 30/30 steps completed, `Prompt executed in 141.71 seconds`** (30 steps in ~71 s). **0 Graph breaks, 0 `recompile_limit` warnings, 0 exceptions / 0 fallbacks.** EasyCache logged `skipped 16/30 steps (2.14x speedup)`. Output PNG visually inspected: **clean, detailed silver-hair school-uniform girl under cherry blossoms** (not noise). |
| Non-interference right after compiled run | Immediately run Krea2 Plain INT8 (`krea-detail-enhancer` LoRA 0.5) **without** `HSWQ Torch Compile` | `success` (35.1 s), clean photorealistic output identical in quality to pre-fix baselines. Proves `finally` restoration leaves all cast functions pristine for other families. |
| `per_block` path | MOSS-Image ConvRot INT8 + `compile_scope="per_block"` (uses stock `set_torch_compile_wrapper` + the scoped cast wrapper) | `success` (`applied keys=42`, 33.27 s for 8 steps). Clean visually verified image. |

---

## 6. Measured Results

### 5.1 Test environment

- Production ComfyUI `http://127.0.0.1:8188` (restarted via ComfyUI-Manager `/api/manager/reboot` after code sync; `boot_id` verified changed each time)
- ComfyUI `0.50.0`, PyTorch `2.16.0+cu135`, Python `3.14.11`, comfy-kitchen `0.2.45`
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.90 GB VRAM (`sm_120`), system RAM ~61.6 GB
- All generations run through **ComfyUI MCP `enqueue_workflow`** (`wait: false` to get `prompt_id`, then bounded `/api/history/<prompt_id>` polling; never re-enqueued on client timeout). `get_image` was called on outputs to inspect images visually. Pixel diffs were computed with PIL `ImageChops.difference` on saved PNGs.

### 5.2 CPU offload placement results (DisTorch2, `hswq_bake=true` unless noted)

| Model pack | `weight_dtype` | `virtual_vram_gb` | Model size (calc) | `cpu` placement (layers / MB / %) | `cuda:0` placement (layers / MB / %) | Time (`Prompt executed`) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Krea2 ConvRot INT8 (`Moody-Krea2-Mix-CollectorEdition_..._convrot_int8`, 12.92 GB pack) | `int8_tensorwise` | 8.0 | 12.92 GB | **149 layers / 8,155.21 MB / 61.6%** | 112 layers / 5,073.18 MB / 38.3% | 57.08 s (later run; 85.97 s with cold CLIP) | `success` |
| Krea2 ConvRot INT8 (same pack, LoRA 0.5, `Krea2\quality\krea-detail-enhancer-exp.safetensors`) | `default` | 8.0 | 12.92 GB | **149 layers / 8,155.21 MB / 61.6%** | 112 layers / 5,073.18 MB / 38.3% | 57.08 s | `success` |
| MOSS-Image ConvRot INT8 (`Moody-Moss-Mix-V7.1_..._convrot_int8`) | `int8_tensorwise` | 3.0 | 5.27 GB | **113 layers / 3,066.52 MB / 56.8%** | Remainder on GPU | 44.69 s (cold TE) | `success` |
| Z Image Hybrid ConvRot NVFP4 (TC) (`moodyProMix_collectorsEdition_..._nvfp4`, `input_scale` x99) | `Z Image ConvRot NVFP4` | 3.0 | 4.50 GB | **136 layers / 3,048.95 MB / 66.2%** | 68 layers / 1,555.62 MB / 33.8% (+ tiny 2.02 MB) | 30.20 s (no LoRA) | `success` |
| Z Image Hybrid ConvRot NVFP4 (TC, LoRA 1.0) | `default` | 3.0 | 4.50 GB | **136 layers / 3,048.95 MB / 66.2%** | Same placement | 88.31 s (cold TE + LoRA) | `success` |
| Qwen Image Hybrid ConvRot W4A8 (`qwen-image-editablitrated-v1.6_..._w4a8`) | `QwenImage ConvRot W4A8` | 8.0 | 13.21 GB | **496 layers / 8,187.34 MB / 60.5%** | 347 layers / 5,336.97 MB / 39.5% (+ tiny 1.23 MB) | 91.54 s | `success` |
| Qwen Image Hybrid ConvRot W4A8 (LoRA 1.0) | `default` | 8.0 | 13.21 GB | **496 layers / 8,187.34 MB / 60.5%** | Same placement | 201.12 s (cold TE) | `success` |
| Flux1 Hybrid ConvRot W4A8 (`F1D_unlockV3_..._w4a8`, 8.99 GB pack) | `Flux1 ConvRot W4A8` | 5.0 | 8.37 GB | **200 layers / 5,119.84 MB / 59.7%** | Remainder on GPU | 38.58 s (no LoRA) / 39.93 s (LoRA) | `success` |
| Flux1 Hybrid ConvRot W4A8 (LoRA 1.0) | `default` | 5.0 | 8.37 GB | **200 layers / 5,119.84 MB / 59.7%** | Same placement | 55.06 s | `success` |

Every run above logged `DisTorch loading completed.` and a non-empty CPU row in `Final Device/Layer Assignments`.

### 5.3 LoRA behaviour and residual cleanup results

| Pack | LoRA used | Measurements and visual verification |
| --- | --- | --- |
| **Krea2 Plain INT8** (DisTorch2, CPU 61.6%) | `Krea2\quality\krea-detail-enhancer-exp.safetensors` (`LoraLoaderModelOnly` and `LoraLoader`) | `mean_diff` vs LoRA 0.0: **28.3638** at strength 0.5, **46.3115** at strength 1.0 (`0.5` vs `1.0`: 41.6911); `LoraLoader` (model+clip) at 1.0 also `mean_diff` 46.3115. Visually clean, detailed girls with proper LoRA detail at 0.5 and 1.0. *(Note: `strength_model=2.0` on this LoRA produces polygon-glitch images even on the stock non-DisTorch2 `HSWQFP8E4M3UNetLoader` DynamicVRAM loader - too strong for this LoRA at cfg 1.0, not a DisTorch2 issue.)* On the same cached model instance, running LoRA 1.0 then no-LoRA at seed 1234 gave `mean_diff` **56.6997**, both visually clean. After Qwen W4A8 armed (no peel), `virtual_vram_gb=8` LoRA 1.0 still placed 149 layers on CPU and gave `mean_diff` 45.6398 vs no-LoRA. |
| **MOSS Plain INT8** (DisTorch2, CPU 56.8%, final `bc63aed` code) | `moss\quality\Moss-RealismEnhancer-V1.safetensors` at strength 1.0 | `success`, 8 steps, cfg 1.0. Image visually inspected: clean realistic silver-braid girl in uniform with cherry blossoms, natural lighting/skin rendering consistent with the realism enhancer, no corruption. |
| **Z Image NVFP4 (TC)** (DisTorch2, CPU 66.2%) | `zit\zyd232_InkStyle_Z-Image_v1.2.safetensors` at strength 1.0 | Sequence `LoRA off (seed 42)` -> `LoRA 1.0 (seed 42)` -> `LoRA 1.0 (seed 1234, reusing cached node 10 ModelPatcher)` -> `LoRA off (seed 42)` all on the same model (no cache clears between runs). Logs show `RESIDUAL FORWARD-APPLIED` and bake `nvfp4_baked=84 int8_baked=96` from `distorch2 pre_load`. `zseq_lora1_s42` and `zseq_lora1_s1234` are clean ink-line anime girls with the LoRA's illustration style; `zseq_lora1_s1234` vs `zseq_0_after` proves LoRA was still active on the second run (`owner is patcher` path). Final `zseq_0_after` vs initial `zseq_0` (LoRA off): **`max_diff = 0, mean_diff = 0.0`**. |
| **Qwen Image W4A8** (DisTorch2, CPU 60.5%) | `qi\art\DaVinciDrawing01_CE_QWEN_AIT3k.safetensors` at strength 1.0 | Logs show `[HSWQ W4A8 LoRA/Qwen] baked 600 W4A8 layers as residuals (skipped non-W4A8 keys=240)` and `EVIDENCE`: **`residual_layers=600`, `residual_hits=24000`** (= 600 layers x 20 steps x 2 CFG passes; 100% coverage of W4A8 layers). Sequence `LoRA off` -> `LoRA 1.0 (seed 42)` -> `LoRA 1.0 (seed 1234)` -> `LoRA off` produced clean, visibly LoRA-styled girls (soft sketch rendering vs baseline), with LoRA still active on the reused `ModelPatcher`. Final `q2_0_after` vs `q2_0`: **`max_diff = 0, mean_diff = 0.0`**. |
| **Qwen Image W4A8 - `default` vs explicit** | Same LoRA, `weight_dtype="default"` | CPU placement identical (496 layers / 8,187.34 MB). Image compared against `weight_dtype="QwenImage ConvRot W4A8"`: `mean_diff` **4.8351** (composition, pose, background, face layout aligned; minor shading variation from load/bake timing), visually clean. *(This is the same `mean_diff` magnitude measured between DynamicVRAM plain loader and DisTorch2 runs: 4.8350.)* |
| **Flux1 W4A8** (DisTorch2, CPU 59.7%) | `Anime\Flux1\Adachi_FLUX.safetensors` at strength 1.0 | Sequence `LoRA off (f1b_0)` -> `LoRA 1.0 (seed 42)` -> `LoRA 1.0 (seed 1234)` -> `LoRA off (f1b_0_after)`. Residual evidence on forward: `terms_set=170` and residual `residual_hits` increased by **3,400** over baseline (= 170 layers x 20 steps). LoRA images show strong, clean retro hand-drawn anime style (large eyes, pastel uniform, sketch shading) versus the detailed digital look of no-LoRA. `f1b_0_after` vs `f1b_0`: **`max_diff = 0, mean_diff = 0.0`**. Separate-process reload at `seed 42` matched the earlier session's LoRA image with **`max_diff = 0, mean_diff = 0.0`**. |
| **Flux1 W4A8 - `default` vs explicit** | Same LoRA, `weight_dtype="default"` | Although `default` auto-detection routes through the Qwen W4A8 wrapper (log `[HSWQ W4A8/Qwen] Loading UNet ... F1D_...`), CPU placement is identical (200 layers / 5,119.84 MB) and `f1_def_lora1` vs `f1b_lora1_s42` (explicit `Flux1 ConvRot W4A8`) gives **`max_diff = 0, mean_diff = 0.0`** (bit-identical). |

### 5.4 Non-interference and regression checks

| Check | Result |
| --- | --- |
| Plain `HSWQFP8E4M3UNetLoader` with Z Image NVFP4 (TC) + LoRA 1.0 (DynamicVRAM, unchanged family loader path) | Uses original `Dynamic.load bake (instance ON_LOAD)` (`nvfp4_baked=84 int8_baked=96`); `ON_LOAD` callback registration was preserved for `disable_dynamic=False`. `success`, visually clean ink-style image. |
| Plain `HSWQFP8E4M3UNetLoader` with Qwen Image W4A8 + LoRA 1.0 (DynamicVRAM) | `baked 600 W4A8 layers as residuals`, residual forward active; `success`, clean image. Comparing this DynamicVRAM result to the DisTorch2 CPU-offload result at the same seed and LoRA: `mean_diff` **4.835** with matching composition (expected non-identical due to offload, LoRA clearly working in both). |
| DisTorch2 with `hswq_bake=false` on Z Image NVFP4 | Runs as `ModelPatcherDynamic` (`Using runtime device cuda:0 (comfy.sample.sample:ModelPatcherDynamic)`), `success`, clean image; no DisTorch2 block placement, as documented. |
| DisTorch2 on Plain INT8 Krea2 after hybrid changes | Placement identical to `5bbbe6c` baseline (`cpu` 149 layers / 8,155.21 MB / 61.6%, model `12.92GB`), LoRA works, clean photorealistic girl. |
| SDXL ConvRot INT8 non-interference after global-patch isolation | `max_diff = 0` against baseline reference image (`after_nvfp4clean_sdxl_00001_.png`). |

---

## 7. Out of Scope, Limitations and Usage Notes (Explicit)

The following boundaries are explicit product decisions or untested areas - nothing below is claimed as supported:

1. **SD1.5 and SDXL ConvRot INT8 packs (Conv2d architectures) are NOT supported on `HSWQUNetLoaderDisTorch2`** - per the Owner's decision ("SD1.5 and SDXL are small enough in size that they don't need it; they can be unusable here").
   - Because their keys include `input_blocks` / `middle_block` / `output_blocks`, `checkpoint_needs_hswq_int8_conv2d` is `True`, so they fall through to the node's unchanged legacy block (`clone(disable_dynamic=True)` on `ON`, `ModelPatcherDynamic` on `OFF`).
   - Measured on a production test with an SD1.5 ConvRot INT8 pack (`0.5xxmix9realistic_v40+0.5BRA7_sd15_unet_hswq_1on_k80_convrot_int8.safetensors`): `hswq_bake=true` produced an all-black image (`RGB` extrema `(0,0)` on all channels, `mean RGB = [0.0, 0.0, 0.0]`) with no DisTorch offload; `hswq_bake=false` loaded without `clone` but through the generic INT8 UNet path rather than the dedicated SD1.5/SDXL checkpoint loader (Conv2d `quantized/layout` count 52 of 98, plus `clip missing: ['text_projection.weight']` on the test CLIP) and produced a corrupted noise-like texture (mean RGB approximately `[195, 174, 107]`).
   - Use **`HSWQ Checkpoint Loader`** (`weight_dtype` `SD1.5 ConvRot INT8` or `SDXL ConvRot INT8`) or dedicated SD1.5/SDXL loader nodes for these families. No error guard was added to stop users connecting them to this node - connecting them produces broken images rather than a raised exception.
2. **Non-quantized BF16 / FP16 models are out of scope** - use upstream ComfyUI-MultiGPU's standard DisTorch2 loader (`UNETLoaderDisTorch2MultiGPU`) for ordinary unquantized checkpoints. On this node they fall through to the legacy `clone` branch, which does not perform DisTorch placement after `clone`.
3. **Z Image NVFP4 on DisTorch2 is TC-first; parity mode is outside the verified scope.** The verified pack has calibrated `input_scale` tensors (99 keys) and runs the TC (W4A4) path. Packs without `input_scale` that fall back to `use_tc=False` (Comfy parity forward) are not part of the verified DisTorch2 support.
4. **`expert_mode_allocations` is not tested** for plain INT8 or hybrid packs on DisTorch2. All placement measurements in this release used `virtual_vram_gb` with `donor_device="cpu"` and `compute_device="cuda:0"`.
5. **`hswq_bake=OFF` on hybrid packs runs on DynamicVRAM with LoRA untested specifically in this configuration.** Measured with `hswq_bake=OFF` on Z Image NVFP4 was the no-LoRA case (which ran cleanly on `ModelPatcherDynamic`). For hybrid LoRA with DisTorch2 CPU placement, use `hswq_bake=ON`.
6. **Node tooltip text for `hswq_bake` is still the older English string in `INPUT_TYPES`.** The README has been updated to describe the exact current behaviour, and the behaviour is documented in this release note; the widget tooltip string itself was not modified in `bc63aed`.
7. **Plain ConvRot INT8 LoRA is not bit-identical to DynamicVRAM LoRA, by design.** Non-dynamic `ModelPatcher` uses `patch_weight_to_device` in ComfyUI core while DynamicVRAM uses VBAR `weight_lowvram_function`; their float intermediate math differs. Per the Owner's rule, `diff=0` is not required on DisTorch2 - correct LoRA strength response, clean unpatching and beautiful output images are the acceptance criteria, all of which are met.

### Recommended usage

- **Krea2 / MOSS-Image plain ConvRot INT8:** Add `HSWQ UNet Loader (DisTorch2)`, select `int8_tensorwise` (or `default`), set `virtual_vram_gb` to the GB of model you want offloaded to `donor_device` (`cpu` by default). `hswq_bake` can stay `true`. Use `LoraLoaderModelOnly` or `LoraLoader` normally.
- **Z Image NVFP4 (TC):** Set `weight_dtype` to `Z Image ConvRot NVFP4` (or `default`), `hswq_bake=true`, `virtual_vram_gb` as desired (e.g. `3.0` offloads ~3 GB / 66% of the 4.5 GB model).
- **Qwen Image W4A8 / Flux1 W4A8:** Set `weight_dtype` to `QwenImage ConvRot W4A8` / `Flux1 ConvRot W4A8` (or `default`, verified working on tested packs), `hswq_bake=true`, `virtual_vram_gb` to the amount you want on CPU (e.g. `8.0` for Qwen W4A8, `5.0` for Flux1 W4A8). Keep enough system RAM for the CPU-resident portion.

---

## 8. Files Changed

| File | Change summary |
| --- | --- |
| `nodes/krea2_convrot_int8/__init__.py`, `comfy_quant_int8_krea2.py`, `int8_forward.py`, `int8_lora_bake.py` | Deleted (retired Krea2 custom INT8 package, 4 files / 1,434 lines) |
| `patches/comfy_quant_int8.py` | Plain ConvRot INT8 branch on `_stock_int8_unet_load_scope()`; `disable_dynamic` threading; `_capture_stock_comfy_kitchen_int8`, `_stock_plain_int8_ck_scope`, `_install_stock_plain_int8_te_isolation`, `_attach_stock_plain_int8_model_isolation`, `_hswq_stock_plain_int8` / `_hswq_stock_plain_int8_te` flags; skip in `ModelPatcherDynamic` bake wrapper for `_hswq_stock_plain_int8` |
| `patches/hswq_purge_rearm.py` | Removed `krea2_int8` / `krea2_bake_flag` family detection and `krea2` / `krea2_bake` state keys |
| `nodes/flux1 convrot w4a8/flux1_w4a8_forward.py` | Removed retired Krea2 module reference from docstring (2 lines) |
| `nodes/qwen image convrot w4a8/qwen_w4a8_forward.py` | Removed retired Krea2 module reference from docstring (2 lines) |
| `nodes/hswq_unet_distorch2.py` | `is_plain_int8` non-dynamic direct load; `is_hswq_hybrid` branch honouring `hswq_bake` via `disable_dynamic` without `clone` |
| `distorch/distorch_2.py` | `_hswq_stock_plain_int8` `_tensor_bytes` resident-byte sizing (`use_quant_bytes`); `_hswq_distorch2_pre_load_hooks` invocation in `new_partially_load`; `state_dict()` byte sizing (`use_state_dict_bytes`) for `_hswq_distorch2_quant_size` models |
| `nodes/zimage_convrot_nvfp4/load_unet.py` | `disable_dynamic` parameter in `load_unet_nvfp4_weight_dtype` and dispatch; pre-placement residual sync hook with `owner_ref` on `disable_dynamic=True`; skip `ON_LOAD` registration on non-dynamic loads |
| `nodes/qwen image convrot w4a8/qwen_w4a8_load_unet.py` | `disable_dynamic` parameter in loader and dispatch; patcher-aware pre-placement residual hook on `disable_dynamic=True` |
| `nodes/qwen image convrot w4a8/qwen_w4a8_lora_bake.py` | Record `_hswq_w4a8_res_patcher_ref` (weakref) when `baked_keys` is non-empty |
| `nodes/flux1 convrot w4a8/flux1_w4a8_load_unet.py` | `disable_dynamic` parameter in loader and dispatch; patcher-aware pre-placement residual hook on `disable_dynamic=True` (using `flux1_w4a8_forward` and `w4a8_lora_bake` of the Flux1 package) |
| `nodes/flux1 convrot w4a8/w4a8_lora_bake.py` | Record `_hswq_w4a8_res_patcher_ref` (weakref) when `baked_keys` is non-empty |
| `nodes/hswq_torch_compile.py` | Scoped eager wrapper (`_apply_cast_eager_scope_wrapper`) for weight-cast / prefetch functions with `finally` restoration; MOSS-Image `whole_model` compiles `MOSSImage._forward` only (`_apply_moss_whole_model_compile`) |
| `README.md` | Updated DisTorch2 and Z Image NVFP4 (TC) documentation to current behaviour and verified scope |
| `changelog.md` / `zhmd/CHANGELOG.md` | Added Version 3.8.5 entries (EN / ZH) with release-notes link, including the `HSWQ Torch Compile` fix entry |

---

## 9. Compatibility and Links

- **Node names and existing workflow inputs are unchanged.** `HSWQUNetLoaderDisTorch2` keeps its exact widget list (`unet_name`, `weight_dtype` = `default` / `int8_tensorwise` / `Z Image ConvRot NVFP4` / `Flux1 ConvRot W4A8` / `QwenImage ConvRot W4A8`, `hswq_bake` default `true`, plus `compute_device`, `virtual_vram_gb`, `donor_device`, `expert_mode_allocations`, `eject_models`).
- **Normal (non-DisTorch2) loaders are behaviourally unchanged:** all `disable_dynamic` parameters default to `False`, so `HSWQFP8E4M3UNetLoader` and `HSWQCheckpointLoader` build the same `ModelPatcherDynamic` and run the same LoRA paths as in v3.8.4.
- **No global wrappers are peeled.** Isolation uses scopes that restore their entry state in `finally` and flags attached only to specific models or `cond_stage_model` instances, so multi-model workflows switching between families do not break each other.
- **Intermediate commit note:** Commit `18523f7` ("Use stock DynamicVRAM load for plain INT8 packs in DisTorch2 loader") was an intermediate iteration that temporarily routed plain INT8 through DynamicVRAM. It was superseded by `5bbbe6c` and `bc63aed` after the requirement was clarified to native DisTorch2 CPU offload plus LoRA together; the final tree at `v3.8.5` does **not** contain that intermediate DynamicVRAM-only routing.

### Links

- **Repository**: https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools
- **Changelog (EN)**: https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/changelog.md
- **Changelog (中文)**: https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/CHANGELOG.md
- **Release notes (中文)**: https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.5.md
- **README (DisTorch2 section)**: https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/README.md#hswq-unet-loader-distorch2
- **Previous release (v3.8.4 - SDXL isolation and Z-Image local load)**: https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.4
- **Commits in this release since v3.8.4** (tag `v3.8.4` pointed at `55dbb92`):
  - Code commits (in order):
    - `a0b1565` - Remove the retired Krea2 ConvRot INT8 module and rewire the DiT INT8 load path
    - `2a4adf1` - Isolate stock plain INT8 DiT and Krea2/MOSS TE runs from global INT8 patches
    - `18523f7` - Use stock DynamicVRAM load for plain INT8 packs in DisTorch2 loader *(superseded intermediate step; see Compatibility notes)*
    - `5bbbe6c` - Enable DisTorch2 CPU offload with working LoRA on plain INT8 packs
    - `bc63aed` - Enable DisTorch2 CPU offload and LoRA on HSWQ hybrid packs
    - `e191738` - Fix HSWQ Torch Compile first-run crashes under DynamicVRAM and add its changelog entry
  - Documentation commits:
    - `005e5ee` - Update README DisTorch2 and Z Image NVFP4 docs to match current loaders
    - `66f5301` - Add the v3.8.5 changelog entry
    - `17b4739` - docs(release): add v3.8.5 release notes (EN body + ZH note)
