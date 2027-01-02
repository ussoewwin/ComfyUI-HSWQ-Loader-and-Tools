# Changelog

<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="zhmd/CHANGELOG.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

## Version 3.9.0

- **Removed**: **shared LoRA and log wrappers removed from `patches/comfy_quant_int8.py` (SDXL ConvRot INT8 global-patch separation completion)** - removed `_patch_checkpoint_loader_simple_int8_scope`, `_patch_model_patcher_lora_logs`, `_patch_lora_loader_name_context`, `_patch_loras_folder_path_name`, `_patch_load_torch_file_lora_name` and `_patch_load_lora_key_counts`, together with their calls and flags in `apply_comfy_quant_int8_patches()` (432 deletions, 0 insertions). LoRA loading and checkpoint loading use the stock ComfyUI functions again. After a fresh ComfyUI restart, an identity snapshot measured stock functions for `ModelPatcher.patch_weight_to_device`, `comfy.lora.load_lora`, `comfy.sd.load_lora_for_models`, `nodes.LoraLoader.load_lora`, `folder_paths.get_full_path` / `get_full_path_or_raise` and `comfy.sd.load_checkpoint_guess_config`; smoke runs of Qwen Image W4A8, SDXL ConvRot INT8 and Z-Image hybrid ConvRot NVFP4 TC stayed at `max_diff=0` with identical IDAT against their baselines. The functional shared apply pieces (`_patch_ops_decode_and_conv`, `_patch_comfy_kitchen_int8_gemm_fallback`, `_patch_comfy_kitchen_rms_rope_fallback`, `_patch_model_patcher_dynamic_int8_lora_bake`, `_patch_load_models_gpu_int8_nunchaku_handoff`, `_patch_controllora_int8_dequant`, `_patch_lowvram_patch_float_intermediate`, `_patch_convert_old_quants`) are retained for the non-SDXL families.
- **Fixed**: **`.config`-keyed LoRA keys excluded from the INT8 LoRA bake status** - `_per_lora_bake_verdict` in `patches/comfy_quant_int8.py` now skips `*.config` keys when counting bakeable keys and returns `N/A_CONFIG_only` for config-only LoRAs instead of `WARN_not_baked_yet`; the duplicate `load_lora_counted` / `load_lora_for_models_counted` implementation kept in `nodes/qwen image convrot w4a8/comfy_quant_w4a8.py` now mirrors ComfyUI core (`.config` entry added to `patch_dict` and `loaded_keys`, `_config_patch_attached()` checks `ConfigurableModule` via `get_model_object`, `_KEY_VER` 6 → 7). Measured with a 52-`.config`-key LoRA on the counted wrapper before its removal: `lora key not loaded` 52 / `applied_keys=0` / `SKIPPED` → `lora key not loaded` 0, `applied_keys=28 (unet=28 clip=0) | skipped_keys=24 | APPLIED` (the 24 skipped keys match core), and the Gate D verification that ran with the armed wrapper (Krea2 ConvRot INT8 with `LoraLoaderModelOnly`, after a Qwen Image W4A8 load armed the shared apply) is recorded as PASS.
- See [Release Notes v3.9.0](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.9.0) for details.

## Version 3.8.9

- **Changed**: Updated the ComfyUI Registry display name in `pyproject.toml` to `ComfyUI-HSWQ-ConvRot-INT8/Hybrid-ConvRot-W4A8/Hybrid-ConvRot-NVFP4-Loader-and-Tools` (marking W4A8/NVFP4 as Hybrid) and set the original package icon (`icon.png` / `tool.comfy.Icon`).
- See [Release Notes v3.8.9](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.9) for details.

## Version 3.8.8

- **Removed**: **leftover SDXL fast-path module deleted** - removed `nodes/sdxl_convrot_int8/sdxl_convrot_fast.py` (573 lines) and its call sites in `patches/comfy_quant_int8.py` (`_SDXL_FAST_MOD`, `_load_sdxl_convrot_fast()`, `_model_is_sdxl_unet()`, and the old SDXL model-only UNet fast-path branch in `load_unet_hswq_weight_dtype`). The SDXL ConvRot INT8 path uses the dedicated UNet / checkpoint load functions directly without that retired fast-path wrapper.
- **Fixed**: **SDXL `ModelPatcher` clone factories now propagate `disable_dynamic`** - `_reload_sdxl_int8_patcher` and `_reload_sdxl_int8_clip_patcher` (registered via `cached_patcher_init`) previously dropped the `disable_dynamic` argument passed by `ModelPatcher.clone()` and always reloaded through `load_checkpoint_sdxl_hswq_weight_dtype(..., disable_dynamic=False)`. Both factories now forward `disable_dynamic` into `load_checkpoint_sdxl_hswq_weight_dtype(..., disable_dynamic=False)` (which forwards it to `comfy.sd.load_state_dict_guess_config` as `bool(disable_dynamic)`), so reloading a non-dynamic `ModelPatcher` clone (e.g. from `SetClipHooks` or other `clone(disable_dynamic=True)` callers) preserves `disable_dynamic=True` instead of silently returning a `ModelPatcherDynamic`. Default behaviour (`disable_dynamic=False`) is unchanged for ordinary loads.
- See [Release Notes v3.8.8](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.8) for details.

## Version 3.8.7

- **Fixed**: **`ModelPatcher` backup restoration guarded against stale `torch.compile` `_orig_mod` keys** - when `torch.compile` (for example per-block compile wrappers) replaces submodules with `OptimizedModule` while `ModelPatcherDynamic` (or `ModelPatcher`) registers backup entries, `named_modules()` paths such as `diffusion_model.layers.0._orig_mod.feed_forward.w1.weight` are stored in `self.backup`. Once outside `apply_model` the wrapper is gone, so stock `restore_loaded_backups()` / `unpatch_model` raise `AttributeError` when resolving those keys. New `patches/model_patcher_backup_key_guard.py` (installed from `__init__.py`) wraps `ModelPatcherDynamic.restore_loaded_backups` and `ModelPatcher.unpatch_model` (`unpatch_weights=True`): before the stock restoration runs, only backup keys containing `_orig_mod` that fail `comfy.utils.resolve_attr` are candidates, and a key is moved to its equivalent non-`_orig_mod` path only when that path resolves on the current model tree (landing on the exact same parameter or buffer). The key remap is logged (`[HSWQ BackupKeyGuard] normalized N stale _orig_mod backup keys before restore`); torch.compile wrappers, patching and LoRA logic are untouched. Observed in production logs normalizing 264 stale keys without unload errors.
- **Added**: **Nunchaku Z-Image CPU offload guard (without disabling offload)** - Nunchaku's `SVDQW4A4Linear` gets `comfy_cast_weights` attached so `ModelPatcher` offloads those layers to CPU under `lowvram` partial loading, but Nunchaku's linear forward (`quantize` / `forward_quant`) and `fused_qkv_norm_rotary` pass `qweight`, `wscales`, `proj_down`, `proj_up` and `q_norm.weight` / `k_norm.weight` directly to CUDA kernels without going through `comfy.ops.cast_bias_weight` / `RMSNorm.forward`, so CPU-resident weights were not transferred. New `patches/zimage_nunchaku_offload_support.py` (installed from `__init__.py` via `install_zimage_svdq_cpu_offload_support()`, hooking `mm.load_models_gpu` and scanning `models.zimage` modules) wraps `forward` of **only** the `ComfyNunchakuZImageAttention` and `ComfyNunchakuZImageFeedForward` classes: parameters and buffers on a device different from the input tensor's device are temporarily bound to fresh copies on the input device for the duration of `forward` and restored in `finally` to **the exact original Parameter / Buffer objects**. Preserving the original objects keeps their `data_ptr()` unchanged so ComfyUI's `PINNED_MEMORY` registrations and `unpin_memory` stay consistent; when everything is already on the input device no binding is changed, and `ModelPatcher` partial-load logic, `lowvram_model_memory`, CPU offload settings and `torch.compile` settings are not modified. Errors during install are logged via `logger.exception` without aborting startup.
- **Fixed**: **Z-Image offload guard re-applies over stale forward wrappers (`_WRAP_VERSION = 3`)** - previously `_wrap_forward` skipped any class carrying `_CLASS_FLAG`, so an older in-process `forward_with_offload_guard` left on `ComfyNunchakuZImageAttention.forward` / `ComfyNunchakuZImageFeedForward.forward` from an earlier server start was never replaced. An old in-memory variant that swapped `t.data = t.data.to(device=...)` around `forward` and copied back to freshly allocated CPU storage changed `q_norm.weight` / `k_norm.weight` `data_ptr()` on every call, causing `unpin_memory` to report `Tried to unpin tensor not pinned by ComfyUI` (measured 7-23 warnings per run on `NunchakuZImageDiTLoader` `svdq-fp4_r128-z-image-turbo.safetensors` with `cur_ptr != pin ptr` on failed keys, plus stale pin entries left registered). `_wrap_forward` now checks `_hswq_zimage_offload_wrap_version` against `_WRAP_VERSION = 3` and unwraps `_hswq_original_forward` back to the underlying original `forward` before applying the v3 guard (idempotent, no double wrapping). Measured on production ComfyUI (0.50.0, PyTorch 2.16.0+cu135, RTX 5060 Ti) via ComfyUI MCP: after applying the fix and after a full server restart on the updated files, both repeated model-only runs (`clear_vram` unload included) and the full dual-model workflow (NVFP4 + TorchCompile + CPU-offload model patch + LoRAs followed by nunchaku SVDQ Z-Image and VAE decode / Purge VRAM) completed `success` with **0** `Tried to unpin tensor not pinned by ComfyUI` warnings.
- See [Release Notes v3.8.7](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.7) for details.

## Version 3.8.6

- **Fixed**: **legacy non-zip pickle upscale models load again - PyTorch 2.16 weights_only enforcement rejected 4x-UltraSharp.pth and similar old .pth files** - `comfy.utils.load_torch_file` forces `torch.load(weights_only=True)` for every non-safetensors file, and on PyTorch 2.16 that setting rejects checkpoints saved in the pre-PyTorch-1.6 non-zip pickle format with `UnpicklingError: Cannot use weights_only=True with a checkpoint that is not in the zipfile format`, so upscale models that had been loading fine suddenly failed in the stock `UpscaleModelLoader`. A new `patches/upscale_pth_compat.py` (installed from `__init__.py`) restores the old behavior, strictly scoped: it wraps `comfy.utils.load_torch_file` but only acts on non-safetensors files located under the `upscale_models` folders - checkpoints, LoRAs, CLIPs, VAEs and every `.safetensors` load pass through untouched. The original loader is always called first with unchanged arguments; only when that exact call is rejected by a weights_only error does it retry once via `torch.load(..., weights_only=False)` with the same single-key `state_dict` unwrapping as the core loader, and every retry is logged (`[HSWQ UpscaleCompat] ...`). Measured on production ComfyUI: `4x-UltraSharp.pth`, `4x_NMKD-Siax_200k.pth`, `4x_NMKD-Superscale-SP_178000_G.pth`, `8xNMKDSuperscale_150000G.pt` (legacy non-zip) and `4x-ClearRealityV1.pth` (zip) all load and upscale through the stock `UpscaleModelLoader` + `ImageUpscaleWithModel` at their expected output sizes.
- See [Release Notes v3.8.6](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.6) for details.

## Version 3.8.5

- **Removed**: **retired Krea2 ConvRot INT8 module deleted and plain DiT ConvRot INT8 moved to the stock ComfyUI load path** - deleted the entire `nodes/krea2_convrot_int8/` directory (4 files: `__init__.py`, `comfy_quant_int8_krea2.py`, `int8_forward.py`, `int8_lora_bake.py`). In `patches/comfy_quant_int8.py`, the plain `int8_tensorwise` + `convrot` branch of `load_unet_hswq_weight_dtype` (BF16/FP16 protected Linear only, no Conv2d) no longer calls the Krea2-specific `apply_comfy_quant_int8_patches`, LoRA bake/forward hooks or `_hswq_krea2_int8_pack` tags, and no longer runs the Z-Image contamination peel; it now loads through `comfy.sd.load_diffusion_model` inside `_stock_int8_unet_load_scope()` on stock `mixed_precision_ops` with stock LoRA. Removed the `krea2_int8` / `krea2_bake_flag` family entries from `patches/hswq_purge_rearm.py` and cleaned stale docstring references to the retired module in the Flux1 and Qwen W4A8 forward modules.
- **Fixed**: **plain ConvRot INT8 (Krea2 / MOSS-Image) text encoder and DiT runs isolated from global INT8 patches** - measured root causes: the global comfy_kitchen INT8 GEMM fallback patch switched CPU `int8_tensorwise` Linears from native `int8_linear` to float `F.linear`, changing conditioning for text encoders running on `device="cpu"`; with LoRA, `CastBiasWeightContext` hit wrapped `dequantize()` and the global `ModelPatcherDynamic.load` INT8 bake wrapper diverted stock LoRA into requant baking. Fix (isolation by scope, never peeling foreign wrappers): `_capture_stock_comfy_kitchen_int8()` saves the pristine comfy_kitchen `int8_linear`, `TensorWiseINT8Layout.dequantize` / `dequantize_embedding` and `_LAYOUT_DISPATCH_TABLE` entries before wrapping, and `_stock_plain_int8_ck_scope()` substitutes them only inside the scope, restoring the exact entry objects in `finally`. Only `load_clip` results with `clip_type` `KREA2` or `MOSS_IMAGE` get tagged on `cond_stage_model` and run `CLIP.encode_from_tokens_scheduled` inside that scope (device / offload placement unchanged). Only plain INT8 models tagged `_hswq_stock_plain_int8` run `base_model.apply_model` inside that scope and are skipped by the global Dynamic LoRA-bake wrapper so stock `weight_lowvram_function` LoRA runs. Measured on live ComfyUI via MCP without any purge/peel: after running Qwen W4A8, Flux1 W4A8 or Z-Image NVFP4 (plus full cache resets), all five Krea2 load patterns (no LoRA, `LoraLoaderModelOnly`, `LoraLoader`, MOSS no-LoRA, MOSS with LoRA) match the clean-boot baseline with `max_diff=0`, and a 25-seed Krea2 comparison against Qwen W4A8 armed matched the clean baseline on 25/25 seeds for both no-LoRA and LoRA (pixel `max_diff=0`); SDXL ConvRot INT8 outputs remain `max_diff=0` unchanged.
- **Fixed**: **DisTorch2 CPU offload and working LoRA together on plain ConvRot INT8 packs** - `load_unet_hswq_weight_dtype` and the INT8 `load_unet` dispatch now accept `disable_dynamic` (passed only to the plain INT8 load), and `HSWQUNetLoaderDisTorch2` loads plain ConvRot INT8 packs once as a non-dynamic `ModelPatcher` (`disable_dynamic=True`, ignoring `hswq_bake`) so DisTorch2 block placement runs with stock `mixed_precision_ops` LoRA instead of skipping placement under DynamicVRAM. In `distorch/distorch_2.py`, `calculate_safetensor_vvram_allocation` now sizes QuantizedTensor weights on `_hswq_stock_plain_int8` models by their real resident bytes (`qdata` + `scale`) rather than logical `numel() * element_size()`, fixing the Krea2 pack size from an inflated 23.88 GB to its actual 12.92 GB so the model is no longer swallowed by the GPU quota with 0 layers left on CPU. Measured on production ComfyUI: Krea2 at `virtual_vram_gb=8.0` placed **149 layers / 8,155.21 MB (61.6%)** on CPU and 112 layers on `cuda:0`, with LoRA strengths `0.0`, `0.5` and `1.0` producing distinct, clean images (visual check); MOSS at `virtual_vram_gb=3.0` placed **113 layers / 3,066.52 MB (56.8%)** on CPU with working LoRA.
- **Fixed**: **DisTorch2 CPU offload and LoRA support for HSWQ hybrid packs (Z Image NVFP4 TC, Qwen Image and Flux1 W4A8)** - previously `hswq_bake=ON` sent hybrids through `patcher.clone(disable_dynamic=True)`, which rebuilds the model via `cached_patcher_init` outside family load scopes and without `_distorch_v2_meta`: DisTorch placement was skipped completely (`Standard model ...GB` on GPU) and Z-Image NVFP4 produced pure noise even without LoRA. When `hswq_bake` is `ON`, the node now skips `clone` and loads once as non-dynamic directly inside each family loader (`load_unet_w4a8_weight_dtype` for Qwen / Flux1 and `load_unet_nvfp4_weight_dtype` inside `zi_nvfp4_local_load_scope` for Z Image), passing `disable_dynamic` through each dispatch wrapper. Because DisTorch2's `partially_load` bypasses `ModelPatcher.load` and `ON_LOAD`, each family loader registers a pre-placement hook on that model's `BaseModel` only (no global wrappers touched) via `_hswq_distorch2_pre_load_hooks` in `distorch_2.py`: hybrid LoRA is moved to factorised residuals before block placement so 4-bit weights are never rewritten, and stale residuals are cleared on patcher change (W4A8 bake also records its residual-producing patcher via weakref so the existing `mm.load_models_gpu` bake hook and the node hook never wipe each other's residuals). Hybrid CPU/GPU quotas are computed from `state_dict()` byte sizes so they match real block sizes. `hswq_bake=OFF` keeps DynamicVRAM (`ModelPatcherDynamic`), where DisTorch2 block placement does not run. Measured on production ComfyUI with `hswq_bake=ON` (`weight_dtype` explicit or `default` auto-detect): Z Image NVFP4 (TC) at `virtual_vram_gb=3.0` placed **136 layers / 3,048.95 MB (66.2%)** on CPU, Qwen Image W4A8 at `8.0` placed **496 layers / 8,187.34 MB (60.5%)** on CPU (all 600 W4A8 residuals executing, `residual_hits=24000`), and Flux1 W4A8 at `5.0` placed **200 layers / 5,119.84 MB (59.7%)** on CPU - all producing clean, visually inspected images with LoRA active, and returning to `max_diff=0` against the pre-LoRA baseline when LoRA was removed. Scope limits: SD1.5 / SDXL Conv2d INT8 packs and non-quantized BF16 / FP16 UNets are out of scope on this node (use HSWQ Checkpoint Loader or upstream ComfyUI-MultiGPU DisTorch2 respectively); Z Image NVFP4 is verified on the TC path (parity not in scope); `expert_mode_allocations` remains untested.
- **Fixed**: **HSWQ Torch Compile first-run crashes on MOSS-Image / plain ConvRot INT8 under DynamicVRAM (with or without EasyCache)** - measured root cause: with `compile_scope="whole_model"`, `torch.compile(diffusion_model)` traces DynamicVRAM weight-cast helpers (`comfy.ops.cast_modules_with_vbar` and `resolve_cast_module_with_vbar` via VBAR, plus `cast_to_gathered` / `read_tensor_file_slice_into` file-slice reads) and prefetch/allocation-graph helpers (`prefetch_queue_pop`, `malloc_graph_begin`/`end`, `make_prefetch_queue`) into the compiled graph. On the first job after process start (when weights are still read from file slices into shared cast buffers), `read_tensor_file_slice_into` hits `recompile_limit (64)` and AOTAutograd aborts in `merge_view_inputs` with `AssertionError: aot_autograd() does not yet handle input mutations on views with different dtypes.` (shared buffer views of different dtypes written via `copy_`). `HSWQSampler` catches the exception and returns a fallback latent, so runs report `status=success` while decoding noise. With EasyCache on MOSS, `MOSSImage.forward`'s DIFFUSION_MODEL wrapper chain also caused a `Tensor.item()` Graph break at `[0/0]`. Fix (`nodes/hswq_torch_compile.py` only, DynamicVRAM kept active - no forced `disable_dynamic=True`): (a) `_apply_cast_eager_scope_wrapper` registers an `APPLY_MODEL` wrapper on this model only that temporarily substitutes those eight cast/prefetch functions with cached `torch._dynamo.disable(...)` wrappers for the duration of the model call and restores the exact original function objects in `finally` (arithmetic and side effects unchanged, never a permanent global patch); (b) `_apply_moss_whole_model_compile` (only for `compile_scope == "whole_model"` on a `MOSSImage` instance) compiles `MOSSImage._forward` only instead of `MOSSImage.forward`, so wrapper logic (EasyCache etc.) stays eager while the model's forward body is compiled; non-MOSS `whole_model` and all `per_block` paths still use stock `set_torch_compile_wrapper`. Measured on production ComfyUI via ComfyUI MCP: before the fix, fresh-boot first jobs reproduced the failure 100% of the time (with EasyCache: `recompile_limit` + `AssertionError` at 69.90 s; without EasyCache: same `AssertionError` at 66.73 s). After the fix and a fresh Manager reboot, the identical first job (Moody-Vivid-Mix ConvRot INT8, 3 LoRAs, EasyCache, Flash Attention 2, `whole_model`, 3.5 MP `VAEEncode` img2img `denoise=0.75`, 30 steps) ran **30/30 steps to completion in 141.71 s** (71 s sampling; `EasyCache - skipped 16/30 steps`, zero Graph breaks, zero recompile-limit warnings, zero exceptions) with a clean, detailed output image; an immediate non-compiled Krea2 ConvRot INT8 + LoRA run afterwards succeeded cleanly (`success`, 35.1 s) proving other families are unaffected, and `per_block` compilation (42 keys) also succeeded (33.27 s).
- See [Release Notes v3.8.5](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.5) for details.

## Version 3.8.4

- **Fixed**: **the SDXL ConvRot INT8 checkpoint loader is separated from global INT8 monkey-patching** - loading an SDXL ConvRot INT8 pack no longer calls the shared `apply_comfy_quant_int8_patches()` or rewrites `comfy.ops.mixed_precision_ops`. The SDXL branch in `patches/comfy_quant_int8.py` builds local stock `MixedPrecisionOps` passed via `custom_operations` (and CLIP operations via `te_model_options["custom_operations"]`), resolving unwrapped stock ops locally so global wrappers left by other families (e.g. Z-Image NVFP4) are not invoked. The 4D quantized Conv2d layers run through the new dedicated module `nodes/sdxl_convrot_int8/sdxl_conv2d_ops.py` (`SDXLQuantizedConv2d` using `CastBiasWeightContext` and a dedicated 4D layout `SDXLConvRot4DInt8Layout` so `dequantize()` / `quantize()` stay symmetric with original-basis ConvRot rotation, including LoRA requant write-back). Measured on the tested 590-layer pack (583 INT8 Linear + 7 INT8 Conv2d): the 25-seed trajectory gate passes (1024x1024, steps 25, cfg 7.0, dpmpp_2m/karras: mean final cosine 0.95151, bifurcated 0/25), and SDXL outputs after Z-Image NVFP4, Krea2, MOSS, SD1.5, Flux1 W4A8 or Model Patch runs match the baseline image with `max_diff=0`.
- **Changed**: **import-time INT8 patch installation removed** - importing the extension no longer registers the comfy_kitchen INT8 GEMM fallback patch or the `CheckpointLoaderSimple` / `load_checkpoint_guess_config` wrapper at import time (`install_int8_option_dispatch()` no longer calls the INT8 GEMM fallback installer). The unused `patches/clip_int8_gemm/` package (`__init__.py` and `arm.py`) is deleted. The Blackwell `rms_rope` safety fallback (prevents `std::abort` on sm_120) and the family-specific patches (SAM3, NVFP4/W4A8 dispatch, ControlNet / ControlLora, VAE None guard, USDU, etc.) are kept unchanged.
- **Removed**: **remaining retired SDXL ConvRot NVFP4 code and references deleted** - removed the leftover `install_nvfp4_option_dispatch` wrapper on `HSWQCheckpointLoader` (which routed `ConvRot NVFP4` and `default` NVFP4 packs to the retired SDXL NVFP4 loader), then deleted the entire `nodes/sdxl_convrot_nvfp4/` directory (8 files) and cleaned all references to it: prestartup string-bridge hooks to `comfy_quant_nvfp4`, Z-Image `load_unet.py` bridge functions, `hswq_purge_rearm.py` `sdxl_nvfp4_product` gate / layer entries, and the Krea2/DiT cleanup import in `patches/comfy_quant_int8.py` (now calls the Z-Image-side functions directly; verified with `max_diff=0` after a Z-Image NVFP4 run). Z-Image ConvRot NVFP4 (`weight_dtype` = `"Z Image ConvRot NVFP4"` on the UNet loader) is unaffected.
- **Fixed**: **Z-Image ConvRot NVFP4 no longer breaks or drifts after other families run (`max_diff=0` on repeat loads)** - Z-Image NVFP4 UNet loading previously turned to noise after Krea2 INT8 because Krea2's global `mixed_precision_ops` wrapper (its `forward_int8` stamped with `_hswq_nvfp4_full_forward`) remained inside `_orig_mp` and blocked installation of the NVFP4 TC (W4A4) `Linear.forward`. Later repeat loads also drifted because `apply_comfy_quant_int8_patches()` left the comfy_kitchen `int8_linear` GEMM fallback patch installed globally, which switches CPU INT8 execution (the Z-Image text encoder on `device="cpu"`) to a float `F.linear` fallback. ZI NVFP4 now loads inside a local scope (new `nodes/zimage_convrot_nvfp4/zi_local_load.py`, `zi_nvfp4_local_load_scope`) that resolves the unwrapped stock `mixed_precision_ops` / `_load_quantized_module` / `model_detection` functions, builds ZI-specific ops locally (TC forward or parity forward), arms only the Blackwell `rms_rope` safety fallback (no global INT8 GEMM patch), and restores every replaced global attribute to its exact entry object in `finally` without peeling other families' wrappers. LoRA bake now runs via a per-instance `CallbacksMP.ON_LOAD` callback (inherited by `model.clone()`) instead of wrapping global `ModelPatcherDynamic.load` / `ModelPatcher.load` / `mm.load_models_gpu`. Measured on live ComfyUI via MCP without any purge/peel pass: MOSS or SDXL -> ZI NVFP4 (first ZI run), ZI NVFP4 -> SDXL INT8 -> ZI NVFP4 (2nd ZI load), ZI NVFP4 -> MOSS -> ZI NVFP4 (3rd ZI load), and ZI NVFP4 with LoRA -> ZI NVFP4 without LoRA all match the clean-boot baseline image with `max_diff=0`, and LoRA runs execute bake and residual application normally.
- See [Release Notes v3.8.4](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.4) for details.

## Version 3.8.3

- **Fixed**: **the SD1.5 ConvRot INT8 runtime is isolated from global monkey-patching** - loading an SD1.5 ConvRot INT8 pack no longer writes into shared `comfy` state. The dedicated SD1.5 loader no longer calls `apply_comfy_quant_int8_patches()` or rewrites `comfy.ops.mixed_precision_ops`: it builds the model and CLIP itself (through `comfy.model_detection`, `comfy.model_config` and `comfy.sd.CLIP`), passes a dedicated operations class via `custom_operations`, and uses `SD15ModelPatcher` plus a per-instance `_SD15LowVramPatch` so the shared `LowVramPatch` is never modified. The old global `_patch_*` functions in `nodes/sd1.5 int8/comfy_quant_int8.py` are deleted (about 2,920 → 1,650 lines), and an explicit `SD1.5 ConvRot INT8` selection is routed straight to the SD1.5 loader. The `default` entry is removed from the HSWQ Checkpoint Loader `weight_dtype` list (the options are now `SDXL ConvRot INT8` and `SD1.5 ConvRot INT8`), closing the auto-detect path into the SDXL helper. Measured: 0 changed globals across 16 watched functions (other packs' wrappers preserved), and the 25-seed trajectory matches the pre-change loader (no LoRA: mean 1.00000000, min 0.99999976; LoRA: mean 0.99999999, min 0.99999988; bifurcated 0/25 in both).
- **Fixed**: **int8_tensorwise ControlNets now load through native mixed precision ops instead of casting raw INT8 codes to float16** - stock `ControlNetLoader` handed a quantized ControlNet straight to `load_controlnet`, which casts the raw int8 codes (±127) to float16, so a ConvRot INT8 ControlNet loaded as garbage. A safetensors-header check now identifies pure `int8_tensorwise` ldm UNet ControlNet files (`input_blocks` + `zero_convs` present, `_quantization_metadata` layers all `int8_tensorwise`; non-quantized, FLUX, Qwen, NVFP4 and fp8 files return False) and routes them to a dedicated loader that reads the file with metadata, runs `convert_old_quants`, and loads through `load_controlnet_state_dict` with `custom_operations = mixed_precision_ops(...)` so the native mixed precision ops decode the int8 weights. Every other ControlNet file is delegated to the original `load_controlnet` unchanged.
- **Fixed**: **the SD1.5 CUDA graph executor no longer aborts under ComfyUI 0.50's default cudaMallocAsync allocator, and graphs survive weight moves and any latent size** - three defects on the capture path, all surfacing as native aborts (`Windows fatal exception` in c10's `warn_or_error_on_sync`) during sampling. (1) Tensors created inside a capture survived to `capture_end()`: under cudaMallocAsync every allocation made during capture becomes a graph alloc node, and a tensor still alive at `capture_end()` has no matching in-graph free node, so touching it afterwards aborted the process. Capture now writes into an output buffer allocated before capture, frees all capture-local tensors before `capture_end()`, captures with manual `capture_begin(capture_error_mode="relaxed")` on one retained capture stream (`torch.cuda.graph`'s `__enter__` calls `empty_cache()`, which under cudaMallocAsync trims pool blocks backing earlier graphs), and replays once right after capture (memory allocated inside a capture is only valid after a replay). (2) Weight moves (offload / reload) changed the data pointers a captured graph depends on: graphs are now keyed on a data-pointer fingerprint over all tracked parameters (including `QuantizedTensor` `_qdata` and scale pointers) and invalidated when it changes, with weights kept resident in place while a graph is captured, and `transformer_options` tensors are staged into capture-owned buffers copied per call. (3) The latent-size boundary (`_MAX_CAPTURE_LATENT_SIDE`) made latents larger than 1024 fail fast: capture is instead keyed on the full input signature including the latent shape, so every latent shape gets its own graph with no size limit. Measured on the live runtime: 16/16 and 20/20 consecutive CUDA-graph runs completed with 0 errors, with the graph path verified faster than eager.
- See [Release Notes v3.8.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.3) for details.

## Version 3.8.2

- **Added**: **OpenCode Go cloud LLM backend for the Moss-Image Prompt Enhancer** - a new `llm_backend` widget selects the caption generator: `local_clip` (default, the existing local paths unchanged) or `opencode_cloud`, which calls the OpenAI-compatible OpenCode Go API (`/chat/completions`). The API key is entered in the node (`opencode_api_key`), the model id in `opencode_model` (default `deepseek-v4.1-flash`), and the endpoint in `opencode_base_url` (default `https://opencode.ai/zen/go/v1`); `x-opencode-session` is attached automatically because OpenCode Go rejects requests without it. The request sends the built-in system prompt, temperature / top_p / max_tokens, and an optional `image` as a data URI; the returned caption is still encoded by the connected `moss_image` clip. Measured on the live API: `deepseek-v4.1-flash` accepts text and image input, `beam-contributor` (free) is text-only and answers image input with HTTP 400. The node also logs which LLM produced the caption (`LLM used: source=opencode_cloud / local_vision_llm / local_clip / none`, with model, chars and elapsed time).
- See [Release Notes v3.8.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.2) for details.

## Version 3.8.1

- **Fixed**: **torch.compile on the HSWQ Torch Compile node no longer diverges or aborts the process on MOSS-Image ConvRot INT8 packs** - two defects on the compiled path. (1) dynamo traced into `comfy_kitchen.int8_linear` and `comfy.ops.linear_input_act`. The fused situ + online-rotation INT8 GEMM hands its tensors to the nanobind kernel through `__dlpack__`, which cannot run on FakeTensors, so tracing either ended in a `Cannot access data pointer` error or produced compiled output that diverged from eager (measured on the Block 0 `ffn_down` `situ` GEMM: `rel_l2=1.368`, `0.0` once both entry points are opaque). Both are now marked opaque to dynamo: the GEMM runs eagerly with real tensors and the rest of the block stays compiled. (2) the whole-model compile ran the first block inside comfy-aimdo's allocation recording region (`malloc_graph_begin` followed by per-block `prefetch_queue_pop`), so the compiler's own allocations entered the recorded graph and the process aborted natively on the first USDU tile (`Windows fatal exception: code 0x80000003` in `StorageImpl::~StorageImpl` through `c10::cuda::warn_or_error_on_sync`). The node now keeps ComfyUI's allocation graph off for the duration of the compiled model call only (`args.disable_comfy_compiler` flipped inside an APPLY_MODEL wrapper and restored in `finally`), so the recording region never sees compiler allocations and uncompiled models keep it exactly as configured. A `compile_scope` widget (`per_block` / `whole_model`, appended last to preserve the widget order of saved workflows) selects which modules torch.compile is applied to. Measured on the Moody-Moss-Mix ConvRot INT8 pack (inductor, max-autotune-no-cudagraphs, whole_model) under a full multi-tile USDU run: compile applies, every tile completes, and the native abort is gone.
- See [Release Notes v3.8.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.1) for details.

## Version 3.8.0

- **Fixed**: **the MOSS-Image prompt enhancer now expands prompts on Instruct checkpoints, and the CLIP INT8 GEMM waits until the weight is resident** - two defects on the same path. (1) The node always prepended a closed `<think>` turn. A Thinking checkpoint needs it to answer immediately, but an Instruct checkpoint treats it as text: measured on an Instruct pack the generation ended after `user` (4 tokens, immediate end token), filled the whole `max_length` budget and returned the request unchanged, so no caption was produced. The node now tries the closed turn first and falls back to a plain assistant turn when the result is not a real caption, keeping whichever attempt is usable; the Thinking path is unchanged. (2) `patches/clip_int8_gemm/arm.py` read `self.weight` directly instead of going through `CastBiasWeightContext`, so a weight still offloaded to the host reached `int8_linear`, whose `weight.to(device=...)` is a host-to-device copy. Inside CUDA graph capture that copy is rejected (`Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned`), which failed text generation outright. The INT8 GEMM is now used only when the weight is already on the compute device and the stock body runs otherwise, so the weight arrives on the loader's stream. Measured on both published checkpoints (Thinking and Instruct ConvRot INT8): the enhancer returns a full caption and the residual GEMM completes without the capture error. The README states both families, the verified checkpoints, and that image analysis needs a vision-language checkpoint.
- See [Release Notes v3.8.0](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.0) for details.

## Version 3.7.9

- **Added**: **QwenImage ConvRot W4A8 on the HSWQ UNet Loader** - a new `QwenImage ConvRot W4A8` weight dtype (also reachable through `default` auto-detect, dispatch order INT8 → NVFP4 → W4A8) for Qwen Image hybrid packs built as `asym_w4a8_int8` layers plus `int8_tensorwise` protect layers. The pack layout and residual mechanism are the same as Flux1: the packed 4-bit weights are never rewritten, the INT8 protect layers get a requantizing LoRA bake, and every W4A8 layer adds the LoRA delta as a factorised residual after the stock grouped-int8 GEMM. Qwen Image packs carry no Conv2d and keep the shape-critical embedder weights out of the pack, so the loader validates only `img_in.weight` (the key ComfyUI's Qwen Image detector reads to size `in_channels`) and stops with a clear error if a pack ever ships it packed. The Qwen package (`nodes/qwen image convrot w4a8/`) is separate from the Flux1 package (own dtype label, own module tags, no shared state), and the residual counters reset per load so the `EVIDENCE` line always reports the current run's coverage (`terms_set` / `residual_layers` / `residual_hits`). Verified with the DisTorch2 loader on a real HSWQ pack: legacy `ModelPatcher` placement, partial load, and the bake plus residual figures matching the plain loader path.
- See [Release Notes v3.7.9](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.9) for details.

## Version 3.7.8

- **Changed**: **the pack name now names all three ConvRot tiers** - the Registry display name and the package description (`pyproject.toml`), plus the README titles (EN + 中文), now read `ComfyUI-HSWQ-ConvRot-INT8/ConvRot-W4A8/ConvRot-NVFP4-Loader-and-Tools` / mention the Flux1 Hybrid ConvRot W4A8 loader. Naming only: node classes, `weight_dtype` options, file names, and loading behaviour are unchanged, and no code was touched.
- See [Release Notes v3.7.8](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.8) for details.

## Version 3.7.7

- **Fixed**: **DisTorch2 on ComfyUI v0.46.0 - the patched `load_models_gpu` no longer crashes with `ImportError: cannot import name 'lowvram_available'`** - ComfyUI v0.46.0 removed the `lowvram_available` module global from `comfy.model_management` (directml removal, `c5751c81ab`), so `distorch/distorch_2.py` line 50's `from comfy.model_management import ... lowvram_available ...` failed on every DisTorch2 load. The patch now reads the global through a small compat helper: when present (ComfyUI <= 0.45.x) it keeps the old value, otherwise (v0.46.0+) it returns `True`, which is exactly the semantics of v0.46.0's own rewritten condition `(vram_set_state == LOW_VRAM or NORMAL_VRAM) and not force_full_load`. Behaviour is unchanged on both ComfyUI lines; only `distorch/distorch_2.py` is touched (one module-level helper, the import line, and the one `if` that referenced the global).
- See [Release Notes v3.7.7](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.7) for details.

## Version 3.7.6

- **Added**: **Flux1 ConvRot W4A8 on the HSWQ UNet Loader** - a new `Flux1 ConvRot W4A8` weight dtype (also reachable through `default` auto-detect, dispatch order INT8 → NVFP4 → W4A8) for Flux1 hybrid packs built as 170 `asym_w4a8_int8` layers plus 144 `int8_tensorwise` protect layers. The packed 4-bit weights are never rewritten: the INT8 protect layers get a requantizing LoRA bake, and every W4A8 layer adds the LoRA delta as a factorised residual after the stock grouped-int8 GEMM. The loader arms the INT8 stack first and the W4A8 stack second so a protected hybrid pack is not stolen by the INT8 stack, re-arming always yields one INT8+W4A8 pair instead of nesting, and the residual execution is logged as `EVIDENCE` lines (first hit, every 500 hits, and the finished-run count with `terms_set` / `residual_layers` / `residual_hits`). Verified on the real pack `F1D_unlockV3_hswq_r170_hybid_convrot_w4a8.safetensors`: `baked 170 W4A8 layers as residuals (skipped non-W4A8 keys=144)`, `terms_set=170`, INT8 side `total=144 requant=144 int8_round=0 shape_skip=0`, and `residual_layers=170` / `residual_hits=1700` (170 layers × 10 effective steps of a 16-step run with EasyCache skipping 6).
- See [Release Notes v3.7.6](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.6) for details.

## Version 3.7.5

- **Fixed**: **HSWQ fast-disk guard - armed after ComfyUI's early-import check, so startup no longer reports "Torch already imported"** - the prestartup script used to install the fast-disk guard immediately, which imported `comfy.memory_management` (and therefore `torch`) before ComfyUI's own check at `main.py:262`, so every start logged `WARNING: Potential Error in code: Torch already imported, torch should never be imported before this point.` The guard is now armed on the first import that happens after `comfy.memory_management` is fully loaded - inside `import comfy.utils`, immediately after that check and well before `comfy_aimdo.control.init_devices` - so the warning is gone while the guard is still in place before aimdo initialises. All five sub-patches report applied (`control`, `host_buffer`, `model_vbar`, `vram_buffer`, `mem_slice`), the DiT quantized-weight lock and the INT8 ControlNet retrofit are unchanged, and fast-disk is neither disabled nor replaced.
- See [Release Notes v3.7.5](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.5) for details.

## Version 3.7.4

- **Fixed**: **HSWQ SAM3 Loader (ConvRot INT8) - a restored workflow no longer reports the model as missing** - when a saved workflow was opened, the frontend compared the restored file name against the dropdown's option list and marked the node as a missing model, because that option list still belonged to the folder that was set before the restore. The dropdown now lists the folder the workflow restored, and the frontend's missing-model scan runs again once that list is in place, so the node is no longer marked as missing. The file dropdown still follows the folder typed into `sam3_dir`, and the model is still loaded from that folder only.
- See [Release Notes v3.7.4](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.4) for details.

## Version 3.7.3

- **Added**: **HSWQ SAM3 Loader (ConvRot INT8) node** - ComfyUI loader node for ConvRot / TensorWise INT8-quantized SAM3 (Segment Anything 3) checkpoints. Loads the SAM3 model directly into VRAM in 8-bit precision (`QuantizedTensor` / `TensorWiseINT8Layout`) via `comfy_kitchen`'s `int8_linear` kernel with online activation rotation (`convrot`), and returns both `model` (MODEL) and the checkpoint's text encoder `clip` (CLIP). The model file and the folder it is loaded from are selected separately (`sam3_name` + required `sam3_dir`); the file dropdown follows the folder typed into `sam3_dir`. Automatic fallback for layers with unaligned dimensions (`K % 4 != 0`, such as `boxRPB_embed_x` with `K=2`) keeps those layers in float precision while all heavy backbone and transformer blocks stay in accelerated INT8. Non-INT8 (FP16) SAM3 checkpoints load normally with no `MixedPrecisionOps` attached. Compatible with the **HSWQ SAM3 Detect** node and stock ComfyUI SAM3 detection / tracking nodes.
- See [Release Notes v3.7.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.3) for details.

## Version 3.7.2

- **Added**: **HSWQ Load IPAdapter Model node** - ComfyUI loader node for IP-Adapter models from any folder. Drop-in replacement for ComfyUI IPAdapter Plus's `IPAdapter Model Loader` (inputs `ipadapter_file` + `ipadapter_dir`, output `IPADAPTER`). Float packs (no `comfy_quant`) load byte-identically to the stock node (same key-layout auto-detection `image_proj` / `ip_adapter`, same `plusv2` / `unnorm` filename flags, same output). ConvRot INT8 packs keep their INT8 codes: each declared layer is installed as a `ConvRotInt8Linear` holding the codes in an `int8_weight` buffer and the per-output-channel scale in a float32 `weight_scale` buffer, and its forward runs `comfy_kitchen.int8_linear(..., convrot=True)` so the Hadamard activation rotation happens inside the INT8 GEMM. The folder given in `ipadapter_dir` is the only place the model is loaded from; an empty folder is rejected and there is no fallback to another folder.
- See [Release Notes v3.7.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.2) for details.

## Version 3.7.1

- **Added**: **HSWQ Load CLIP Vision node** - a drop-in replacement for ComfyUI's built-in "Load CLIP Vision" (input `clip_name`, output `CLIP_VISION`). Float packs (no `comfy_quant`) load through `comfy.clip_vision.load` byte-identically to stock; ConvRot INT8 packs (`CLIP-ViT-H-14_hswq_convrot_int8.safetensors`) have their declared layers swapped in-place for `mixed_precision_ops` `Linear` (`int8_tensorwise`, `convrot=True`) and run a real INT8 GEMM via `comfy_kitchen`. Verified: 92 / 92 declared layers armed, INT8 vs FP16 image_embeds cosine 0.999988, rel_l2 0.496 %, all finite. Only packs whose `comfy_quant` layers are all `int8_tensorwise` are accepted; any other declared format is rejected explicitly rather than silently running on codes-as-float.
- See [Release Notes v3.7.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.1) for details.

## Version 3.7.0

- **Added / Fixed**: **Full LoRA & LoKr (Kronecker product) support on ConvRot INT8 and Hybrid ConvRot NVFP4 models (Z Image & Krea2)** - ComfyUI's architectural migration to `WeightAdapterBase` (`LoRAAdapter`, `LoKrAdapter`) caused severe shape mismatches (`11363x6144 and 1536x1536`) and delta elimination on quantized models. The HSWQ low-rank residual bake and forward execution stacks have been upgraded:
  - **ComfyUI WeightAdapter System Adaptation**: Resolved fundamental incompatibility with upstream's `WeightAdapterBase` overhaul. Rather than re-quantizing into coarse 8-bit/4-bit weights (which rounds small 0.1-0.8% LoRA deltas to zero) or corrupting Hadamard-orthogonal ConvRot weight bases, the low-rank residual pipeline preserves packed weights and adds exact floating-point deltas at runtime.
  - **Native LoKr (LyCORIS Kronecker Product) Residual Forward**: `_extract_lora_residual` and `_add_krea2_lora_residual` / `add_zi_lora_residual` now natively detect and decompose `LoKrAdapter` weights (`w1`, `w2`, `w1_a/b`, `w2_a/b`). For LoKr adapters (widely used in Krea2, e.g., `realism_engine_krea2_v3.1`), the forward executes an efficient grouped tensor product $(W_1 \otimes W_2)x$ using tensor reshapes (`inp.reshape(*inp.shape[:-1], q, s)`) and sequential matmuls, eliminating shape mismatch crashes without allocating dense Kronecker weight matrices.
  - **Full Multi-Model Parity**: Verified complete and bit-accurate LoRA/LoKr application across all major HSWQ quantized architectures: Z Image Hybrid NVFP4, Z Image ConvRot INT8, and Krea2 ConvRot INT8, maintaining full compatibility under DisTorch2 / multi-GPU cloning.
  - **Fixed UnboundLocalError**: Fixed a Python variable scope collision in `patches/comfy_quant_int8.py` where an inner import shadowed module-level `apply_comfy_quant_int8_patches`, resolving immediate load failure on INT8 checkpoints.
- See [Release Notes v3.7.0](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.0) for details.

## Version 3.6.9

- **Added**: **quantized Conv2d support for ControlNet models** - ControlNet packs so far kept every Conv2d weight in FP16, which capped the size reduction: an SD1.5 ControlNet carries ~440 MB of 3×3 conv weights (64 % of the file) that never left FP16, so a pack stayed at ~15.9 % reduction while the Linear half alone shrank 44 %. The loaders now inject the HSWQ quantized Conv2d (rotation along in_channels, per-out-channel scale `[out, 1, 1, 1]`, online activation rotation) when a checkpoint actually carries quantized Conv2d layers:
  - **Detection**: `_has_int8_comfy_quant_conv2d()` in both `nodes/hswq_load_convrot_int8_controlnet.py` and `nodes/hswq_model_patch_loader.py` returns True only when an `int8_tensorwise` `comfy_quant` layer sits on a 4D weight. Packs whose quantized layers are all Linear keep the previous load path byte for byte.
  - **Injection**: `custom_operations` is now built inside `_int8_quant_conv_scope()`, and `_patch_ops_decode_and_conv()` is applied explicitly - without it the ops class carries no Conv2d and the int8 payload is read as float. A failed patch raises and stops the load instead of passing silently.
  - **Measured (SD1.5 recolor ControlNet, Conv2d 24 of 61 quantized - the other 37 have in_channels not divisible by the group size)**: pack 607,603,903 B → 411,127,471 B (**43.1 % reduction**, −187.4 MiB); route declared 77 / INT8 77 / not applied 0; output difference vs source cosine mean 0.9996957 / min 0.9996680; 256-item gate mean 0.999861 / min 0.999834 PASS; rendered frame inspected, no artefacts. The Linear-only pack measured cosine mean 0.9997190 / min 0.9996969 - the Conv2d half costs 2.3e-05 of cosine for 187.4 MiB.
  - **Regression**: an existing Linear-only ControlNet pack loads unchanged (`applies`, 53/53) and the Qwen-Image model patch path loads unchanged (602 tensors).
- See [Release Notes v3.6.9](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.6.9) for details.

## Version 3.6.8

- **Fixed**: **SDXL ConvRot INT8 black images on the stock CheckpointLoaderSimple path (ComfyUI v0.44)** - after the ComfyUI v0.44.0 update, an SDXL ConvRot INT8 checkpoint loaded through the stock `CheckpointLoaderSimple` node produced a completely black image (success status, all-NaN latents):
  - **Root cause**: ComfyUI's stock `MixedPrecisionOps` has only `Linear` / `MoEExperts` / `Embedding` and **no `Conv2d` class** (unchanged since at least v0.42.5, verified via git history). The HSWQ quantized Conv2d is injected into that ops class **only while the INT8 conv scope is open**, and the scope is opened by the loader-specific load paths - never by `comfy.sd.load_checkpoint_guess_config`, which the stock node calls directly. On v0.44 the conv weights therefore loaded as **raw int8 values cast to fp16 (`weight_scale` never applied)**, roughly `1/scale_i` ~ 1300x per output channel larger than correct (measured: loader std 29.255 vs correct dequant std 0.02229). Forward activations overflowed fp16 (first inf measured at `input_blocks.3.0.op`), the next GroupNorm turned every element NaN, and the DiT output was all NaN - a black frame. FP16 checkpoints were unaffected because their loads never reach the quantized path.
  - **The fix** (`patches/comfy_quant_int8.py`): a new wrapper around `comfy.sd.load_checkpoint_guess_config` opens the INT8 conv scope around the load **only when the checkpoint is an SDXL/SD1.5-style INT8 pack** (detected by block keys: `input_blocks` / `middle_block` / `output_blocks` and no DiT block keys - `checkpoint_needs_hswq_int8_conv2d`). Inside the scope the loader's `mixed_precision_ops_force_conv` injects the HSWQ quantized Conv2d, whose `_load_from_state_dict` builds a genuine `QuantizedTensor`/`TensorWiseINT8Layout` weight with the scale and ConvRot metadata intact and rotates activations online. The wrapper is installed at import time (`_hswq_ensure_loader_scope_at_import()`), so it is active for any stock CheckpointLoaderSimple load. **Aligned checkpoints that lack the SDXL/SD1.5 block keys (Krea2, FLUX/DiT, MOSS) bypass the wrapper untouched. ComfyUI core is not modified.**
  - **Measured (single `apply_model` forward, probe against `perfectionRealisticILXL_80_hswq_r32_1on_convrot_int8`)**: after-load `op.weight` is `QuantizedTensor` / `TensorWiseINT8Layout` with `_hswq_convrot=True` (HSWQ Conv2d present, own `_load_from_state_dict`). DiT forward output is finite - **mean -0.0344 / std 0.7010 / nan 0 / inf 0** - versus the pre-fix all-NaN output.
  - **PromptServer AttributeError fixed** (`model_management_mgpu.py`): ComfyUI no longer defines `PromptServer.instance` at class definition time (the server creates it at startup), so direct reads crash with `type object 'PromptServer' has no attribute 'instance'` in offload paths executed outside the server. The 3 direct reads now use `getattr(server.PromptServer, "instance", None)` - the benign pre-init behaviour restored.
- See [Release Notes v3.6.8](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.6.8) for details.

## Version 3.6.7

- **Added**: **HSWQ Moss-Image Prompt Enhancer** (`HSWQMossImagePromptEnhancer`) - A specialized prompt expansion and text encoding node for MOSS-Image models, serving as an advanced drop-in replacement for standard `CLIP Text Encode (Prompt)`:
  - **Vision-Language Model (VLM) Integration**: Adds a `vision_llm` dropdown menu dynamically populated from `ComfyUI/models/clip` (e.g. `Qwen3_VL_4B_Thinking_abliterated_hswq_convrot_int8.safetensors`). When a reference image is passed via the optional `image` input, the Vision LLM analyzes visual features and authors a comprehensive description, which is then automatically encoded into MOSS-Image conditioning via the connected Qwen3.5-9B text encoder.
  - **Built-in Official Prompt Engineering Instruction**: Integrates the exact official 8,398-character MOSS-Image system prompt covering 8 visual facets (Subject, Action, Space, Setting, Framing, Light, Tone, and verbatim text preservation) plus reference image interpretation rules.
  - **Thinking Block Hardware Closure**: Employs prompt templates (`NO_THINK_VISION_TEMPLATE` / `NO_THINK_TEXT_TEMPLATE`) that inject a pre-closed empty `<think>\n\n</think>\n` assistant block, suppressing reasoning loops in thinking models (such as Qwen3-Thinking) to output final generation prompts in seconds.
  - **Robust Fallback & Dual Outputs**: Features `_partition_thinking` recovery logic to rescue generated content and outputs both `conditioning` (ready for KSampler / MOSS-Image DiT) and `expanded_caption` (STRING) with terminal output support (`OUTPUT_NODE = True`).
- See [Release Notes v3.6.7](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.6.7) for details.

## Version 3.6.6

- **Added**: **Real INT8 GEMM for the CLIP text tower** - ComfyUI's `int8_tensorwise` algorithm is declared with `quantize_input: False`, so it is a **weight-only** format: the weight stays int8 in memory but is dequantized for every matmul and the real INT8 GEMM (`comfy_kitchen`'s `int8_linear`) is never reached. Two things blocked it:
  - **Root cause 1 - the quantized matmul was disabled**: `comfy/sd1_clip.py` builds the text encoder with `mixed_precision_ops(quant_config, dtype, full_precision_mm=True)`, and `full_precision_mm=True` makes `_use_quantized` false in `MixedPrecisionOps.Linear.forward`, so the input is never quantized either.
  - **Root cause 2 - the weight-only branch dequantizes**: even with the quantized matmul enabled, the weight-only path of `forward_comfy_cast_weights` dequantizes the weight before `F.linear`, so the result is an fp16 GEMM with an int8-sized weight.
  - **The fix**: a runtime arm installed at import time (`patches/clip_int8_gemm/arm.py`) wraps `comfy.ops.mixed_precision_ops` so a quantized caller gets `full_precision_mm=False`, and wraps `MixedPrecisionOps.Linear.forward_comfy_cast_weights` so a `TensorWiseINT8Layout` weight is handed to `int8_linear` with the online ConvRot activation rotation instead of being dequantized. **ComfyUI core is not modified**; only `TensorWiseINT8Layout` layers take the new path and every other layout keeps the stock behaviour.
  - **Missing `text_projection` is completed**: a CLIP-L checkpoint may ship no `text_projection`; that is harmless under the stock path, but the INT8 GEMM reaches the projection with a `None` weight and dies with `'NoneType' object has no attribute 'device'`. The arm completes it with fp16 zeros at load time.
  - **Measured (CLIP ViT-L/14, RTX 5060 Ti, batch 1, median of 11 CUDA-event timed rounds, reproduced across two runs)**: FP16 reference 14.05 / 14.56 ms; INT8 pack on the stock path 27.77 / 26.37 ms with **0 `int8_linear` calls**; INT8 pack with the arm 19.53 / 19.74 ms with **73 `int8_linear` calls** - **-29.7 %** against the stock path, which was **1.9x slower than FP16**. The INT8 GEMM is confirmed active for every shipped CLIP pack: `clip_l` 70 calls, `ViT-L-14-BEST-smooth-GmP` 64, `Long-ViT-L-14` 73.
  - **Fidelity (256-prompt acceptance set, seed 42, vs the FP16 baseline)**: stock path mean 0.999792 / min 0.999641 / p5 0.999711; with the arm mean 0.999712 / min 0.999548 / p5 0.999616 - the small change is the expected cost of the dynamic activation quantization, and both stay far above the acceptance threshold.
  - **Size is unchanged**: the pack keeps its ConvRot INT8 weight layout (file 1631.80 MB -> 413.20 MB, resident weights 235.90 MB -> 118.48 MB).
- See [Release Notes v3.6.6](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.6.6) for details.

## Version 3.6.5

- **Added**: **SD1.5 ConvRot INT8 support** - the SD1.5 ConvRot INT8 stack reached the loader: a dedicated vendored module `nodes/sd1.5 int8/` ports the production-verified SD1.5 stack (originally developed in the benchmark stack in the HSWQ repository) into the loader, and the **HSWQ Checkpoint Loader** node gained the **`SD1.5 ConvRot INT8`** `weight_dtype` option:
  - **Full-stack port**: Triton-fused ConvRot W8A8 IMMA Conv2d (`_int8_conv_rot_imma` with quant/dequant kernels + Hadamard activation rotation), INT8 linear (cuda/triton/eager ladder via `comfy_kitchen`), Conv2d/LoRA/ControlLora/handoff load patches, INT8 probe (`checkpoint_looks_like_comfy_quant_int8`) and the SD1.5 graph-arm_disabled bench flag - byte-identical to the benchmark master at merge time (4-copy SHA256 verified, unique=1).
  - **CUDA-graph replay executor**: the whole-denoiser `_Sd15CudaGraphExecutor` is armed from the SD1.5 load path (with staticize-for-capture, fail-fast arm, per-capture triton fallback). Replays the fused triton ConvRot kernels inside the captured graph under the default caching allocator; the child process spawns with the `backend:cudaMallocAsync` flag stripped (async pool rejects triton launches inside captures - measured).
  - **Double-arm guard**: the SD1.5 stack can be imported under different module names (loader + hook copy); a base-object flag `_hswq_sd15_graph_armed` guarantees the executor is armed exactly once per model regardless of import alias - the missing guard was measured to double-wrap the base and invalidate captures (cudaErrorStreamCaptureUnsupported 900 -> 100% NaN sampling).
  - **CLIP stays FP16 for SD1.5**: SD1.5 packs keep the checkpoint-embedded CLIP in FP16 (the ConvRot INT8 CLIP stage for SD1.5 was abandoned after production debugging; conditioning comparison vs the FP16 baseline measured cos 0.99987). SDXL CLIP INT8 is untouched.
  - **Measured (production, 512x512, RTX 5060 Ti)**: INT8 steady 17.18-17.34 it/s vs FP16 15.03-15.22 it/s (**+14.5% steady-state**), average wall-clock per seed FP16 1.72s vs INT8 1.50s (**+12.8%**), triton failures 0, capture-fallback 0.
- See [Release Notes v3.6.5](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.6.5) for details.

## Version 3.6.4

- **Added**: **SDXL ConvRot INT8 CUDA-Graph Replay integration** - ported the full-denoiser CUDA Graph replay infrastructure (`_Sd15CudaGraphExecutor`) from the SD1.5 INT8 stack to the SDXL ConvRot INT8 runtime, eliminating the per-op CPU launch overhead remaining after the pooled activation rotate optimization:
  - **Executor & Architecture**: Integrated into the dedicated SDXL module `nodes/sdxl_convrot_int8/sdxl_convrot_fast.py` (lines 359-500) and loaded via a private non-`sys.modules` loader so no other model family (Z Image / Krea2 / FLUX / SAM3 / SD1.5) is touched. Performs per-`(x, t, context)` CUDA Graph capture keyed on the full input signature with input buffer copy-in and isolated output cloning. Covers latents up to `_MAX_CAPTURE_LATENT_SIDE = 128` (1024x1024); latents larger than 1024 run eager.
  - **Graph-First Load Ladder**: Both the Checkpoint Loader (`load_checkpoint_sdxl_hswq_weight_dtype`) and UNet Loader (`load_diffusion_model`) branches in `patches/comfy_quant_int8.py` prioritize graph arming (`_arm_sdxl_cudagraph`) and safely fall back to the eager pooled-rotate path on capture/arm failures. The architecture guard accommodates v2.14-comfy by accepting either `dm.adm_in_channels` or `inner.adm_channels` (2816 on SDXL).
  - **Capture Guard against Pooled-Buffer Corruption**: Solves the shared-buffer replay corruption trap (maxdiff 2.3-4.0). An execution flag (`_STATE["in_graph_capture"]` / `_capture_active()`) forces plain unpooled activation rotation during warm-up, capture, and replay copy-in so that the captured graph holds standard kernels, guaranteeing bit-equal outputs while non-capturable eager steps retain pooled speed.
  - **Call-Site Audit**: Updated the fail-closed AST rotate call-site audit to include `backends/ascend/__init__.py` introduced in v2.14-comfy, ensuring compliant callers arm cleanly.
  - **Measured**: 25-seed latent-trajectory comparison on 1024x1024 reference reverse-hybrid pack: steady speed increased from 2.60-2.76 it/s (FP16 eager) to **3.35-3.36 it/s (INT8 graph replay, +22.1%)**, average wall-clock reduced from 9.23s to **7.62s/seed (+17.5%)**, with **bit-identical output (final cosine mean 0.96223, 0/25 bifurcated)**.
- See [Release Notes v3.6.4](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.6.4) for details.

## Version 3.6.3

- **Added**: **SDXL ConvRot INT8 CLIP support** - the checkpoint-embedded SDXL text encoders (CLIP-L `conditioner.embedders.0` and CLIP-G `conditioner.embedders.1`) can now be packed as **ConvRot INT8** and load correctly in ComfyUI:
  - **Loader**: `nodes/sdxl_convrot_int8/sdxl_clip_quant.py` (SDXL-only) makes the text-encoder load path consume the CLIP quantization metadata (`te_model_options["quantization_metadata"]`), remaps the CLIP-G companion keys (`.comfy_quant` / `.weight_scale`) to the HuggingFace layout that `transformers_convert` gives the weights, and completes the checkpoint-absent `clip_l.text_projection` (all-zeros) exactly like the FP16 path. Armed only from the `SDXL ConvRot INT8` load branch; loaded by path, never imported by other families.
  - **Converter**: `hswq/sdxl/quantize_sdxl_clip_int8.py` - rule-based **FP16 protection** set (kept FP16) plus FULL ConvRot INT8 on the rest. The protected set is model-independent and measured across four SDXL checkpoints: CLIP-L `embeddings.token_embedding` / `embeddings.position_embedding` / `encoder.layers.0.mlp.fc1` / `encoder.layers.0.mlp.fc2`; CLIP-G `token_embedding` / `transformer.resblocks.*.mlp.c_proj` (all) / `transformer.resblocks.{2,29}.attn.out_proj`.
  - **Measured**: with the protection set, SDXL CLIP INT8 is statistically indistinguishable from FP16 CLIP - 25-seed latent-trajectory vs the FP16 baseline: **mean final-cos 0.96223 (CLIP INT8) vs 0.96230 (CLIP FP16), 0/25 bifurcated**, INT8 +17.2% faster (9.37s -> 7.75s per seed, 1024x1024).
  - **Why SDXL (and SD1.5) need this but Krea2 / Z Image do not**: the Llama-family text encoders used by Krea2 / Z Image detect quantization inside `llama_detect`; the SDXL / SD1.5 CLIP classes have no self-detect, so the metadata must be injected on the loader side.
- See [Release Notes v3.6.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.6.3) for details.

## Version 3.6.2

- **Removed**: **Tensor Boost (Blackwell CUDA Graph) feature and runtime completely removed** - following the cancellation of SDXL NVFP4 in v3.6.1, the Tensor Boost feature (CUDA Graph acceleration designed exclusively for SDXL NVFP4) was completely removed:
  - **Node UI**: Removed the `tensor_boost` toggle widget from both the `HSWQ Sampler` (`HSWQSampler`) and `HSWQ Ultimate SD Upscale` (`HSWQUltimateSDUpscale`) nodes.
  - **Documentation**: Stripped all Tensor Boost sections, mentions, and RTX 5090 Tensor Boost recommendation notes from `README.md` and `zhmd/README.md`.
  - **Runtime & Engine**: Completely removed 523 lines of CUDA Graph capture and replay infrastructure across `nodes/sdxl_convrot_nvfp4/` (`nvfp4_runtime.py`, `nvfp4_forward.py`, `nvfp4_conf.py`, and `comfy_quant_nvfp4.py`), including shape-shared and per-weight graph caches, static buffer copies, and `is_nvfp4_cudagraph_enabled()`. Inference execution for any legacy SDXL NVFP4 runs directly on the stable eager pooled GEMM path without VRAM graph arena overhead or CUDA graph hazards.
- See [Release Notes v3.6.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.6.2) for details.

## Version 3.6.1

- **Removed**: **SDXL ConvRot NVFP4 development cancelled / UI option and benchmark harness removed** - removed the `ConvRot NVFP4` `weight_dtype` option from the `HSWQ Checkpoint Loader (SDXL)` node (`HSWQCheckpointLoaderSDXL`), and deleted the SDXL NVFP4 benchmark script `nodes/nvfp4bench_sdxl.py` (594 lines). Upstream deterministic latent trajectory measurements showed that 4-bit precision (NVFP4) fails to maintain latent trajectory fidelity on SDXL (final trajectory cosine mean fails to reach 0.90, where legacy decoded SSIM ~0.95 was masked by VAE decoding); SDXL is now supported strictly in **ConvRot INT8 (reverse hybrid)**. To preserve backward compatibility for previously published checkpoints, `weight_dtype="default"` auto-detection via `checkpoint_looks_like_comfy_quant_nvfp4` remains functional. In addition, the shared `nodes/nvfp4/` package was renamed to the dedicated `nodes/sdxl_convrot_nvfp4/`, and Z Image NVFP4 code was consolidated into the self-contained package `nodes/zimage_convrot_nvfp4/`.
- See [Release Notes v3.6.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.6.1) for details.

## Version 3.6.0

- **Removed**: **Krea2 ConvRot NVFP4 support ended / code deleted** - removed the `Krea2 ConvRot NVFP4` `weight_dtype` option from the UNet loaders (plain + DisTorch2 variant share the option list), deleted `nodes/krea2_convrot_nvfp4/load_unet.py` (182 lines) and `nodes/krea2_convrot_nvfp4/nvfp4_comfy_parity.py` (178 lines), renamed the package `nodes/krea2_convrot_nvfp4/` -> `nodes/krea2_convrot_int8/`, deleted the 8 NVFP4-only modules of that package (`int8_load` 236 / `int8_conf` 264 / `int8_gemm` 316 / `int8_runtime` 616 / `int8_tc_gate` 129 / `int8_addmm_patch` 111 / `int8_hadamard` 194 / `kitchen_quant_ops_repair` 435 lines), and stripped the NVFP4-only code paths from the 3 retained modules (`comfy_quant_int8_krea2.py`, `int8_forward.py`, `int8_lora_bake.py`; `apply_comfy_quant_nvfp4_patches` renamed to `apply_comfy_quant_int8_patches`) - 3,896 deleted lines total across the two removal commits. The retained modules now serve **Krea2 ConvRot INT8** only (stock INT8 forward + low-rank LoRA residual; the shared peel stamps `_hswq_nvfp4_stack_ver=2` / `_hswq_nvfp4_orig_mp` / `_hswq_nvfp4_full_forward` are kept for SDXL / Z Image peel walkers). SDXL ConvRot INT8, SDXL ConvRot NVFP4, Z Image INT8 and Z Image ConvRot NVFP4: **0-byte changes** (git blob hash comparison v3.5.9 vs HEAD, 27 files under `nodes/nvfp4/`, `nodes/zimage_nvfp4/`, `nodes/sdxl_int8/` + INT8 loader nodes).
- See [Release Notes v3.6.0](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.6.0) for details.

## Version 3.5.9

- **Restored**: **SAM3 nodes restored (removed in v3.4.8)** - restored the SAM3 nodes that were removed in v3.4.8, faithfully reproduced from the v3.4.7 git history: `HSWQ SAM3 Loader (ConvRot INT8)` (`HSWQSAM3Loader` / `HSWQLoadConvRotINT8SAM3`) and `HSWQ SAM3 Detect` (`HSWQSAM3Detect`, outputs `masks` / `bboxes` / `image`), including `png/sam3.png` and the `__init__.py` node registrations. The SAM3 INT8 load patches in `patches/comfy_quant_int8.py` were already active, so only the node files and registration were restored.
- See [Release Notes v3.5.9](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.5.9) for details.

## Version 3.5.8

- **Removed**: **`attention_accel` option removed from UNet Loader** - Removed the `attention_accel` dropdown widget (`default` / `sa2`) and the embedded SageAttention2 patching logic from the `HSWQ ConvRot INT8/ConvRot NVFP4 UNet Loader` node (`HSWQFP8E4M3UNetLoader`). Attention acceleration is separated and cleaner to handle via dedicated external patch nodes (e.g. `Patch Sage Attention`). Backwards compatibility is preserved: existing workflow graphs containing legacy `attention_accel` parameters continue to execute seamlessly via keyword argument absorption (`**kwargs`).
- See [Release Notes v3.5.8](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.5.8) for details.

## Version 3.5.7

- **Fixed**: **ComfyUI v0.38 fast-disk native reads broken / aborting** - v0.38 moved comfy-aimdo storage reads onto a dedicated fast-disk path, and the native read calls crashed or silently failed when invoked from different threads. A new prestartup guard (patches/comfy_aimdo_fastdisk_guard.py) binds every native aimdo read/write to one owner thread, runs each native call on the calling thread without a queue hop, keeps graph-captured reads inline, resets stuck reader slots, and falls back to mmap when the native path fails - restoring v0.36-class stability while keeping fast-disk enabled.
- **Added**: **purge-gate reconciliation API for Distorch HSWQ purge** - patches/hswq_purge_rearm.py adds hswq_purge_rearm_state(); when the DisTorch purge (DisTorchPurgeVRAMV2 Method 2d) peels HSWQ overlays for a model handoff, each family's stale module-level apply gates are reset so the next prompt (Z Image ConvRot NVFP4 / Qwen + ControlNet ConvRot INT8 / Krea2 / SDXL) reloads cleanly in the same process instead of inheriting peeled-off state. Eliminates the alternating corrupt-output race on consecutive prompts.
- **Added**: **DiT quantized-weight lock as a node patch** - the DiT quant-lock guard migrated from a comfy/ops.py core edit (lost on every ComfyUI update) into patches/comfy_dit_quant_lock.py, installed at import time via the prestartup hook with anchor checks. Survives ComfyUI updates without re-editing core files.
- **Fixed**: **Lumina2 crash on Blackwell (sm_120)** - comfy_kitchen rms_rope has no sm_120 kernel; patches/comfy_quant_int8.py now installs a safe fallback instead of letting the C++ backend abort the process.
- See [Release Notes v3.5.7](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.5.7) for details.
## Version 3.5.6

- **Fixed**: **INT8 Linear dtype mismatch on the CPU text-encoder path** - with `comfy_kitchen` **0.2.36** (ComfyUI 2026-09-30), `TensorWiseINT8Layout.dequantize()` now restores the dequantized tensor to **`params.orig_dtype`** (bfloat16). The HSWQ INT8 **unaligned-GEMM fallback** in `patches/comfy_quant_int8.py` then passed a **bfloat16 weight** together with the **float32 activation** to `torch.nn.functional.linear()`, raising `self and mat2 must have the same dtype, but got Float and BFloat16`. Triggered whenever the CLIP/text encoder runs on **CPU** (e.g. `CLIPLoaderMultiGPU` with `device=cpu` - reproduced on a Qwen-Image ConvRot INT8 text encoder). The fallback now casts weight/bias to the resolved `out_dtype` (activation dtype) before `F.linear`. **CPU-only regression**: the CUDA aligned path uses the real `int8_linear` kernel and was never affected; INT8 weights still stay INT8 in VRAM, and only the fallback path dequantizes.
- See [Release Notes v3.5.6](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.5.6) for details.

## Version 3.5.5


- **Fixed**: **INT8 Linear crash on comfy_kitchen 0.2.36** - `comfy_kitchen` 0.2.36 (2026-09-30) extended the `backends.cuda.int8_linear` signature with `input_act_weight` / `input_act_eps` / `residual` / `residual_scale`, and ComfyUI core `comfy/ops.py` (`linear_input_act`) now passes them. The HSWQ unaligned-GEMM fallback wrapper still declared the old 8-argument signature, so every INT8 Linear call raised `TypeError: _safe_cuda_int8_linear() got an unexpected keyword argument 'input_act_weight'` (reproduced on the Z Image / Lumina2 ConvRot NVFP4 LoRA + USDU path). The wrapper in `patches/comfy_quant_int8.py` now accepts the four new arguments plus `**extra_kwargs`, and forwards only the parameters the installed `int8_linear` actually declares (introspected via `inspect.signature`), so both old and new `comfy_kitchen` work. The dequantized fallback now also applies `input_act` and `residual` like the real op. INT8 checkpoints stay INT8 in VRAM; only the unaligned path dequantizes, as before.
- See [Release Notes v3.5.5](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.5.5) for details.

## Version 3.5.4

- **Added**: **HSWQ ConvRot INT8/ConvRot NVFP4 UNet Loader (DisTorch2)** - a DisTorch2 variant of the UNet loader (backend ported from [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU), GPL-3.0) that can hold the whole UNet outside VRAM (virtual VRAM + a donor device such as `cpu`). Currently verified for **Krea2 ConvRot INT8** only; intended for the planned large HSWQ **ConvRot NVFP4** packs.
- See [Release Notes v3.5.4](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.5.4) for details.

## Version 3.5.3

- **Fixed**: **Krea2 text encoder (Qwen3-VL-4B) ConvRot INT8 crash on image-conditioned encode** - `NoCapableBackendError: No backend can handle 'dequantize_int8_embedding': eager: q: dtype torch.float16 not in {torch.int8}`. ComfyUI's `cast_bias_weight()` CPU branch (active under dynamic-VRAM loading: module has `_v` and the target device is CPU) hands the quantized `Embedding` forward an **already-dequantized plain fp16 table**, while the `int8_tensorwise` branch still routes it through the INT8 `TensorWiseINT8Layout.dequantize_embedding` gather, whose `comfy_kitchen` backend requires an int8 `q`. `patches/comfy_quant_int8.py` now installs a safe `dequantize_embedding` replacement inside `_patch_comfy_kitchen_int8_gemm_fallback()`: for genuine int8/uint8 storage it delegates to the original kitchen op (normal path and performance unchanged), and for a non-int8 (already-dequantized) table it gathers the rows directly with no scale/ConvRot re-application. The fix is a generic robustness fallback, not family-specific: it covers any `int8_tensorwise` embedding reached through that CPU branch (Krea2/Qwen3-VL `visual.pos_embed`, the language-model `embed_tokens`, ...), and models without INT8 embeddings are unaffected.
- See [Release Notes v3.5.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.5.3) for details.

## Version 3.5.2

- **Added**: **SDXL ConvRot INT8 kernel fast path** - the SDXL ConvRot INT8 Linear/Conv2d path now rotates activations with a pooled output buffer (`torch.matmul(..., out=)`, activation dtype, no fp32 promotion) and runs with the **CUDA fused ConvRot kernels OFF**. The fast path is **SDXL-only and fully separated**: it lives in the dedicated module `nodes/sdxl_int8/sdxl_convrot_fast.py`, `patches/comfy_quant_int8.py` gains only a SDXL classifier, a private (non-`sys.modules`) loader and two SDXL-guarded call sites, and `nodes/native_convert_int8.py` is unchanged. Kernels are swapped only inside an armed SDXL forward and the exact original objects are restored in a `finally`; a fail-closed call-site audit refuses to arm if the installed `comfy_kitchen` call sites do not match the audited pattern. Z Image / Krea2 / FLUX / SD1.5 / SAM3 / ControlNet / Qwen and all NVFP4 paths are untouched (the module is never imported or loaded for them).
- See [Release Notes v3.5.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.5.2) for details.

## Version 3.5.1

- **Added**: **SageAttention2 (SA2) acceleration for the UNet Loader** - new **`attention_accel`** selector (`default` / `sa2`) on **HSWQ ConvRot INT8/ConvRot NVFP4 UNet Loader**.
  - **`default`**: stock ComfyUI attention, nothing patched - identical to previous versions.
  - **`sa2`**: patches the loaded model's attention with **SageAttention2** (`sageattn`, INT8 QK `per_warp` + FP8 PV, sm120 auto path). SDPA fallback for masks and `head_dim > 256`; kernel failures fall back per call, and coverage is reported as `[HSWQ SA2] attention calls: total=... sa2=... errors=...`.
- **Supported models (4 patterns, dispatched separately)**: **Z Image ConvRot INT8**, **Z Image ConvRot NVFP4**, **Krea2 ConvRot INT8**, **Krea2 ConvRot NVFP4**. The pattern is resolved from the checkpoint itself (comfy_quant `int8_tensorwise` / `nvfp4` scan + the Krea2 `txtfusion.projector` marker), cross-checked against the selected `weight_dtype`, and the loaded model class is verified again before patching. A mismatch **refuses SA2** and logs a warning instead of mixing patterns.
  - **Per-model arming**: SA2 is active only while that MODEL's forward runs; other models in the same graph keep stock attention.
  - **Measured**: attention kernel about **2.3x** faster; end-to-end **-11.4%** on Z Image ConvRot INT8 and **-15.4%** on Z Image ConvRot NVFP4 (RTX 5060 Ti), with `0/20` bifurcated seeds.
- **Not supported**: **SDXL** (`HSWQ Checkpoint Loader (SDXL)`) has no `attention_accel` option and no SA2 code path - Z Image / Krea2 only.
- **Note**: do **not** stack with `Patch Sage Attention DM` (ComfyUI-DistorchMemoryManager) - both patch attention. Bypass that node when using `attention_accel=sa2`. Requires the `sageattention` package (imported only when `sa2` is selected).
- See [Release Notes v3.5.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.5.1) for details.

## Version 3.5.0

- **Added**: **HSWQ Model Patch Loader** (`HSWQModelPatchLoaderCustom`) - Load model patches (ControlNet, feature projectors, etc.) with **CPU offload** and **ConvRot INT8** support. INT8 weights stay in VRAM (`QuantizedTensor` / `TensorWiseINT8Layout`, comfy-kitchen `int8_linear` with online ConvRot rotation); `cpu_offload` builds the patch in CPU main memory; compute dtype auto-selects BF16 (Ampere+) / FP16 (Turing). Ported from ComfyUI-NunchakuFluxLoraStacker `ModelPatchLoaderCustom`; apply with the stock apply nodes (`QwenImageDiffsynthControlnet` / `ZImageFunControlnet` / `USOStyleReference`).
- **Fixed**: **SAM3 / SAM3.1 ConvRot INT8 support** - restored the comfy_kitchen INT8 unaligned-GEMM fallback (layers whose K/N is not a multiple of 4, e.g. SAM3 `boxRPB_embed_x` K=2, dequantize to float instead of crashing `cublas_gemm_int8`; weights stay INT8 in VRAM) and the SAM3 load patches: `process_clip_state_dict` key remap for pre-split `language_backbone` (fixes "clip missing" -> corrupt text embeddings -> empty/black masks) and SAM3-gated `load_state_dict_guess_config` handling (CLIP/Conv2d keys dequantized, all Linear layers stay true INT8). Stock ComfyUI SAM3/SAM3.1 nodes now load ConvRot INT8 checkpoints correctly (verified on both SAM3 and SAM3.1).
- See [Release Notes v3.5.0](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.5.0) for details.

## Version 3.4.9

- **Improved**: **Dynamic Compute Dtype in HSWQ ControlNet Loader (`HSWQControlNetLoader`) for Turing (sm_75) & Legacy GPU Compatibility** — Resolved potential BF16 runtime errors and implicit FP32 upcasting on NVIDIA Turing (RTX 2000 / GTX 1600 series) and older architectures that lack native BF16 hardware Tensor Cores.
  - **Dynamic Architecture Detection**: Uses `comfy.model_management.should_use_bf16()` to automatically select `torch.bfloat16` on modern GPUs (Ampere / Ada / Blackwell) while safely selecting `torch.float16` on Turing / Pascal architectures.
  - **Uncompromised INT8 VRAM Savings**: Keeps quantized weights strictly in 8-bit (`TensorWiseINT8Layout`) in VRAM, eliminating unnecessary FP32 memory overhead while providing maximum VRAM reduction across all GPU generations.
  - **Full Backwards Compatibility**: Zero changes to node inputs, outputs, or existing workflows; non-quantized and FP8 fallback paths remain completely transparent.
- See [Release Notes v3.4.9](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.4.9) for details.

## Version 3.4.8

- **Removed**: **HSWQ SAM3 Loader (ConvRot INT8) & HSWQ SAM3 Detect nodes** - the SAM3 node work (loader, detect node, patches, guides) was removed from the tree. Testing (and community confirmation on r/StableDiffusion) showed the dedicated loader is **not required**: the startup patch (`_patch_load_state_dict_guess_config_int8`, `is_sam3` gate) already makes stock loaders (`CheckpointLoaderSimple` / default Comfy SAM3.1 node) handle ConvRot INT8 SAM3 checkpoints automatically, including MixedPrecisionOps attachment and CLIP key remapping. The tree is restored to baseline `d33862a` (`191ddbc`); all technical work (patches, nodes, technical guide) remains in the git history for reference.
- See [Release Notes v3.4.8](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.4.8) for details.

## Version 3.4.6

- **Fixed**: **SDXL anytest LoRA-type ControlNet (ControlLora) on ConvRot INT8 / Hybrid ConvRot NVFP4 bases** - two-stage root fix (symptom: control first had no effect, then locked the output onto the lineart - B&W, no coloring, dead strength slider):
  - **ControlLora borrowed-weight dequant v3** (`c60bb0b`, `patches/comfy_quant_int8.py` + `__init__.py`): `ControlLora.pre_run` borrows the base UNet's state_dict into a float control model; with quantized bases those weights were garbage - comfy-kitchen's ConvRot dequant is 2D-only (4D Conv2d -> `NoCapableBackendError` -> raw +-127 qdata fallback) and HSWQ-armed Conv2d weights live in the rotated basis (`qt.dequantize()` returns W_rot). The v3 wrapper now dequantizes per-module (qdata x scale) and un-rotates 4D Conv2d weights, and is installed unconditionally at startup.
  - **`HSWQCheckpointLoaderSDXL` INT8 routing** (`152c1dc`, `__init__.py`): the node called `load_checkpoint_guess_config` directly and ignored `weight_dtype="int8_tensorwise"`. ConvRot INT8 checkpoints store Conv2d quant layers as raw int8 qdata + `weight_scale` + `comfy_quant` sidecars (groupsize 64); without the INT8 Conv2d load scope they stayed RAW (+-127) - the base UNet forward broke (NaN) and the ControlLora control output exploded `[731, 123352, 183752, NaN]` -> output locked onto the lineart. The node now delegates int8_tensorwise (or auto-detected comfy_quant INT8) to the INT8-aware `load_checkpoint_sdxl_hswq_weight_dtype`. Also fixed the Hadamard device mismatch in `_unrotate_conv2d` (CPU/CUDA crash inside `ControlLora.pre_run` during sampling).
  - **Docs**: `md/HSWQ_SDXL_ANYTEST_CONTROLLORA_CONVROT_INT8_NVFP4_FIX_GUIDE.md` rewritten (v2): root cause, code, verification (control norms sane `[720, 1229, 1415, 1553]`, end-to-end colored generation sat 73.5, structure L1 0.299).
- **Changed**: HSWQ ControlNet Loader renamed to `HSWQControlNetLoader` with aliases (`HSWQLoadConvRotINT8ControlNet`) and `loaders` category (`d208c58`).
- See [Release Notes v3.4.6](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.4.6) for details.

## Version 3.4.5

- **Fixed**: **Z Image tcon (TC/W4A4) NVFP4 2nd-generation noise after DisTorch HSWQ purge** — after a full HSWQ purge, the 2nd generation of tcon NVFP4 models baked with `nvfp4_baked=0 other_qt_baked=83` (NVFP4 layers misclassified as `other_qt`, ConvRot unrotate/re-rotate skipped) and produced noise. Two-part root fix:
  - **`_load_wrap_ok` gate** in `apply_comfy_quant_nvfp4_patches()` (`nodes/zimage_nvfp4/zi_comfy_quant_nvfp4.py`): the early-return now also verifies the purge-peelable `ops._load_quantized_module` wrap is still armed (`_hswq_nvfp4_full_load` stamp). If the purge peeled it, execution falls through to the full re-apply (re-wrap + `arm_nvfp4_module`) instead of trusting the stale `_PATCHES_APPLIED` flag, so `_hswq_nvfp4_convrot` is re-armed on reload and NVFP4 layers bake correctly again.
  - **`_install_permanent_dynamic_load_guard()`** (`nodes/zimage_nvfp4/load_unet.py`): a permanent outer `ModelPatcherDynamic.load` guard that is **not** stamped `_hswq_zi_nvfp4_lora_bake`, so the purge deep-clean walks past it; on every `Dynamic.load` it re-arms the ConvRot NVFP4 LoRA bake hook via `_ensure_dynamic_load_bake_wrap()` (no-op when already armed).
  - **Docs**: `md/HSWQ_TCON_NVFP4_SECOND_GEN_NOISE_FIX.md` — complete guide (problem, root cause, files, full code, code meaning) against baseline `1156f00`.
- See [Release Notes v3.4.5](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.4.5) for details.
## Version 3.4.4

- **Added**: **HSWQ ControlNet Loader (ConvRot INT8)** (`HSWQControlNetLoader` / `HSWQLoadConvRotINT8ControlNet`) — Loads ConvRot / TensorWise INT8-quantized ControlNet checkpoints (e.g., Qwen Image Fun ControlNet) keeping weights INT8 in VRAM with `comfy_kitchen` `int8_linear` execution. Resolves stock ComfyUI `controlnet_load_state_dict` INT8 initialization crashes by forcing BF16 module graph construction with explicit `int8_tensorwise` MixedPrecisionOps injection.
- See [Release Notes v3.4.4](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.4.4) for details.

## Version 3.4.3

- **Added**: **Z Image Hybrid ConvRot NVFP4 — Tensor Core (TC / W4A4) opt-in path**. The Z Image Linear hot path can now run as **W4A4 TC** (NVFP4 weights × 4-bit rotated activations on the raw `cublas_gemm_blockwise_fp4` GEMM) instead of the previous **Comfy parity W4A16** (NVFP4 weights × fp16 activations). Gated by **trajectory-fidelity validation** — final-cos ≈ parity (0.951 vs 0.952, 0 bifurcation) — so TC adds no systematic quality loss while unlocking the Tensor Core speedup.
  - **`input_scale` calibration**: TC requires a per-layer calibrated `input_scale` (measured `amax / 2688` in the rotated domain, standalone `calib_input_scale_nvfp4.py` step — not histogram-searched). Forcing TC on an uncalibrated checkpoint collapses quality.
  - **Loader opt-in priority**: `HSWQ_ZI_FORCE_PARITY=1` > `HSWQ_ZI_FORCE_TC=1` > auto-detect `*.input_scale`; `checkpoint_has_input_scale()` / `zi_use_tensorcore()` gate the path.
  - **GEMM-mode clarity**: addmm (`scaled_mm` hits vs dequant fallbacks) + parity/TC forward counters make the active mode unambiguous in logs.
- See [Release Notes v3.4.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.4.3) for details.

## Version 3.4.2

- **Fixed**: **HSWQ Torch Compile** crash on Japanese Windows — `BackendCompilerFailed` (`AssertionError: Mixing fake modes NYI`, backend=`inductor`) during USDU + Lumina2 NVFP4 + HSWQ Torch Compile, with two root causes fixed:
  - **`Mixing fake modes NYI`**: the NVFP4 FP4 dequant LUT (`F.embedding`) re-entered the dispatcher under inductor AOT fake tracing. `hswq::dequantize_nvfp4` is now a `torch.library.custom_op` with a `register_fake` meta kernel (numerics identical).
  - **cp932 `UnicodeDecodeError`**: torch inductor's `load_template` reads `*.py.jinja` via a bare `open()` on the Windows ANSI code page. A new idempotent `win_utf8_patch.py` (loaded from `prestartup_script.py` and `__init__.py`) forces UTF-8, so `torch.compile(backend="inductor")` now runs without `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8`.
- See [Release Notes v3.4.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.4.2) for details.

## Version 3.4.1

- **Added / Published**: **Z Image / ZIT Hybrid ConvRot NVFP4** quantization method and published models. Hybrid packs combine **Linear NVFP4 (Tensor Core `scaled_mm_nvfp4`)** with **INT8-protected (Conv2d / sensitivity-selected) layers**, loaded through the **HSWQ ConvRot INT8/ConvRot NVFP4 UNet Loader** (`weight_dtype`: `ConvRot NVFP4`) on the bench-matched **Comfy parity** path (stock GEMM + online act rotate), separate from the SDXL Tensor Core product path. Published models: `Hybrid-Sensitivity-Weighted-Quantization-Z-Image-Hybrid-ConvRot-NVFP4`. README now lists all published HSWQ packs (SDXL ConvRot INT8 / SDXL ConvRot NVFP4 / Z Image ConvRot NVFP4).
- See [Release Notes v3.4.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.4.1) for details.

## Version 3.4.0

- **Added**: **SDXL ConvRot NVFP4 Blackwell Tensor Boost** — Per-Weight CUDA Graph auto-dispatch on SM >= 100 (B200 / GB200, RTX 5090 / SM120) inside `nodes/nvfp4/` only (Z Image / INT8 / FP8 / stock paths untouched). Eliminates shape-shared weight `.copy_()` on replay; adaptive `M` cap 16384; capture / hit console logs and `nvfp4_forward_stats()` (`blackwell_graph_hits`, `blackwell_tensor_boost_active`). Independent **`tensor_boost` BOOLEAN** on **HSWQ Sampler** and **HSWQ Ultimate SD Upscale** (default OFF; Loader has no toggle) via `HSWQ_NVFP4_TENSORBOOST` / `HSWQ_NVFP4_CUDAGRAPH`, with `clear_nvfp4_cudagraphs()` on OFF so USDU tiles avoid VRAM blow-up. **ON raises VRAM by several GB** (CUDA Graph arenas) — **RTX 5090 32 GB+** recommended for upscale / Tensor Boost headroom; sampler path **16 GB+**. Docs: `md/HSWQ_SDXL_NVFP4_BLACKWELL_ACCELERATION_GUIDE.md`.
- See [Release Notes v3.4.0](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.4.0) for details.

## Version 3.3.9

- **ComfyUI 0.30.2 compatibility & Krea2 parity contamination** (commits `21792a8`..`ecd6bc0`):
  - **Perf**: Krea2 ConvRot INT8 GPU-cached Hadamard matrices (`native_convert_int8.get_hadamard_on_device`), 200-module early exit for full-model INT8/SVDQ scans, `mixed_precision_ops` re-entry guards, and `disabled` set normalization.
  - **Perf / VRAM**: ZI NVFP4 `load_models_gpu` bake hook fast-skip (no patches + no baked keys -> skip; non-dynamic model -> skip), reducing VRAM pressure from redundant full-diagnostics on every GPU load.
  - **Perf**: Krea2 ConvRot INT8 progressive slowdown across runs (1st ~4s/step, 2nd 4s->16s->22s->26s/step) **fixed**. Root cause: Z Image `comfy_parity` wrappers left on `mixed_precision_ops` / `_load_quantized_module` armed `_hswq_int8_convrot` on Krea2 INT8 ConvRot layers and installed `forward_parity` (online Hadamard act rotate) on every Linear -> unnecessary rotation every step -> CUDA fragmentation worsening each run. Fix: `_clear_zimage_parity_contamination_for_sdxl()` called before Krea2 stock load (same as SDXL path).
  - **Compat**: `Parameter.data` unwrap for ComfyUI 0.30.2 lazy weight repr, `comfy.weight_adapter.lora` import fallback, `calculate_weight` `intermediate_dtype` default = `torch.float32`, `LowVramPatch.__call__` `original_weights` kwarg, `state_dict` `extra_quant_params`.
  - **Docs**: Technical guide `md/HSWQ_COMFYUI_0_30_2_COMPATIBILITY_FIX_GUIDE.md` covering all root causes, fixes, and verification.
- See [Release Notes v3.3.9](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.3.9) for details.

## Version 3.3.8

- **Added**: **HSWQ Sampler** `clip_perfect_offload (Krea2 only)` toggle — frees the Krea2 text encoder before sampling (drops its patcher from `current_loaded_models`) to reach bench-parity VRAM on tight cards. Krea2-scoped both ways via the loader tag `_hswq_is_krea2` and exact `comfy.text_encoders.krea2` module identity (no class-name guessing); off by default, strict boolean read, no global allocator ops, and any failure is caught so a run never breaks. UI widget now shows the `(Krea2 only)` scope tag. Docs: EN/ZH README node sections and new `md/HSWQ_KREA2_TE_OFFLOAD_GUIDE.md`.
- See [Release Notes v3.3.8](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.3.8) for details.

## Version 3.3.7

- **Fixed / Changed (license & provenance)**: Dropped leftover Apache-2.0 wording so this loader repo is consistently **GPL-3.0**; clarified that upstream **HSWQ** ([Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)) remains **AGPL-3.0** and is separate from this package’s license. Reworked README / zhmd provenance for **USDU**, **Torch Compile (KJNodes)**, and **Batched Detailer (Impact Pack)** without “copy” phrasing. Batched Detailer now ships helpers in `nodes/batched_detailer_lib/` so Impact Pack is **not** required at runtime while GPL attribution remains.
- See [Release Notes v3.3.7](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.3.7) for details.

## Version 3.3.6

- **Added / Fixed**: **HSWQ Torch Compile** node (`HSWQTorchCompileModel`) — ComfyUI `set_torch_compile_wrapper` path without KJNodes; forces `compile_threads=1` and `worker_start_method=subprocess` so SeedVR2 / `utils.install_util` spawn crashes stay off; defaults inductor + `max-autotune-no-cudagraphs`. **ZI INT8 peel**: `peel_non_product_nvfp4_ops` dives under PRODUCT NVFP4 load when the under layer is foreign INT8 / ZI protect, so SDXL INT8 survives after Z Image. Docs: EN/ZH README node sections, technical guide, BETA badge removed.
- See [Release Notes v3.3.6](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.3.6) for details.

## Version 3.3.5

- **Fixed / Changed**: Large Z Image ConvRot NVFP4 hardening after v3.3.4 — peel Z Image into dedicated `nodes/zimage_nvfp4` (no shared ownership with SDXL `nodes/nvfp4` Tensor Core product); separate dropdown **`Z Image ConvRot NVFP4`** vs SDXL **`ConvRot NVFP4`** and branch Dynamic VRAM LoRA bake accordingly; clear Z Image **comfy_parity** load overlay + in-place Linear bake (**VER=8**) + INT8-protect arm residue when returning to SDXL INT8 / SDXL ConvRot NVFP4 so salt-pepper, LoRA fall-off, and full noise after SDXL → Z Image → SDXL no longer stick.
- See [Release Notes v3.3.5](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.3.5) for details.

## Version 3.3.4

- **Fixed**: Z Image / ZIT **ConvRot NVFP4** / INT8 protect — after **Distorch** purge, module-local `_hswq_nvfp4_parity_H` reused under a weaker gate than global `_tensor_storage_ok` → **2nd+ gen** quality decay. Parity now shares `_tensor_storage_ok`.
- See [Release Notes v3.3.4](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.3.4) for details.

## Version 3.3.3

- **Fixed**: Z Image hybrid packs (**ConvRot NVFP4** + **ConvRot INT8 protect**) — Dynamic VRAM LoRA bake now covers **both** Linear families. INT8 protect is armed like Conv2d (clear kitchen `Params.convrot`, keep False after requant); dual bake + pass-delta EVIDENCE (`NVFP4_LORA_BAKE_*` / `INT8_PROTECT_LORA_BAKE_*`) so leftover LowVramPatch on protect layers no longer leaves dead LoRA or noise.
- See [Release Notes v3.3.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.3.3) for details.

## Version 3.3.2

- **Fixed**: Z Image / ZIT **ConvRot NVFP4** salt-and-pepper noise on the **2nd generation after a DistOrch VRAM purge**. INT8 decode wrap was dropping NVFP4 stack markers, so a later “upgrade” re-wrapped the Tensor Core product path over the Comfy parity stack; DistOrch refresh then peeled only the TC layer and left **double online act rotate** on reload. Markers are preserved through the INT8 wrap so parity refresh no longer re-arms a second rotate.
- See [Release Notes v3.3.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.3.2) for details.

## Version 3.3.1

- **Added**: Z Image / ZIT **ConvRot NVFP4** support on **HSWQ ConvRot INT8/ConvRot NVFP4 UNet Loader** (`weight_dtype`: `ConvRot NVFP4`, or `default` with NVFP4 auto-detect). Uses the bench-matched Comfy parity path (stock MixedPrecision GEMM + online act rotate) under `nodes/zimage_nvfp4`, including mixed NVFP4 + INT8 protect packs and Dynamic VRAM LoRA bake — not the SDXL Checkpoint Loader Tensor Core product path. **Supported only for models quantized with [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization).**
- See [Release Notes v3.3.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.3.1) for details.

## Version 3.3.0

- **Changed**: Remaining ComfyUI node class IDs renamed from Nunchaku-prefixed names to HSWQ-prefixed IDs (`HSWQSaveImage`, `HSWQCheckpointLoaderSDXL`, `HSWQSDXLLoraStackV3`, `HSWQZImageDiTLoader`, and related JS hooks).
- See [Release Notes v3.3.0](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.3.0) for details.

## Version 3.2.9

- **Changed**: `pyproject.toml` `[project].name` updated to match the new repository identity so the ComfyUI registry category is **comfyui-hswq-loader-and-tools**.
- **Changed**: Re-registered the node pack with ComfyUI under the corrected project name.
- See [Release Notes v3.2.9](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.2.9) for details.

## Version 3.2.8

- **Changed**: Repository renamed to **ComfyUI-HSWQ-Loader-and-Tools**.
- **Changed**: Node renamed from **HSWQ&Nunchaku Ultimate SD Upscale** to **HSWQ Ultimate SD Upscale** (class, ID, and title).
- See [Release Notes v3.2.8](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.2.8) for details.

## Version 3.2.7

- **Removed**: In-node INT8 W8A8 Triton Linear acceleration (Plan B) — fused kernels, `install.py` Triton stage, and the **Triton accelerate** UI toggle. INT8 Linear speed now relies on ComfyUI + `comfy_kitchen` (`int8_linear` cuda → triton → eager). This extension keeps INT8 load compatibility patches only (Conv2d / LoRA / ControlLora / handoff).
- See [Release Notes v3.2.7](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.2.7) for details.

## Version 3.2.6

- **Added**: Public INT8 W8A8 Triton Linear acceleration (Plan B) for HSWQ INT8 loaders — fused row-wise activation quant → INT8 GEMM → dequant without relying on Comfy `--enable-triton-backend`; Windows/Linux Triton install in `install.py`; UI toggle **Triton accelerate**; tiled rowwise quant so wide layers (e.g. K=10240) stay on the fused path.
- See [Release Notes v3.2.6](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.2.6) for details.

## Version 3.2.5

- **Fixed**: `requirements.txt` install failure on outdated portable/embedded Python environments — a transitive, wheel-less source dependency (`filterpy`, pulled by `facexlib`) forced a source build that crashed with `AttributeError: module 'pkgutil' has no attribute 'ImpImporter'` on Python 3.12+ because the environment shipped an old `setuptools`. An `install.py` now upgrades `pip` / `setuptools` / `wheel` before installing `requirements.txt`, so ComfyUI-Manager install/update repairs the build tooling first and the legacy source build succeeds.
- See [Release Notes v3.2.5](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.2.5) for details.

## Version 3.2.4

- **Fixed**: SDXL LoRA-type ControlNet (e.g. `anytest`) producing all-black output under INT8 quantization — `ControlLora.pre_run` borrowed the INT8 base UNet weights via `diffusion_model.state_dict()`, which returned flattened raw `int8`/`uint8` tensors instead of `QuantizedTensor`, so the borrowed weights were never dequantized. The patch intercepts that `state_dict()` and dequantizes the INT8 base weights on the fly (full-weight ControlNets such as `canny` were unaffected, and the issue did not occur in FP8).
- See [Release Notes v3.2.4](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.2.4) for details.

## Version 3.2.3

- **Added**: **HSWQ Sampler** — a KSampler-equivalent node that behaves exactly like the standard ComfyUI KSampler, but automatically adds all of RES4LYF's samplers and schedulers when [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) is installed. It reproduces Forge's dynamic sampler generation so the full Runge-Kutta (`rk_beta`) sampler family stays selectable and runnable in vanilla ComfyUI.
- See [Release Notes v3.2.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.2.3) for details.

## Version 3.2.2

- **Fixed**: INT8→Nunchaku VRAM handoff false-positive on non-SVDQ loads (including SDXL INT8 normal generation) — SVDQ detection no longer uses bare `"nunchaku" in __module__` (this extension’s INT8 Conv2d path contains that substring); handoff `_VER = 10` arms only for real Nunchaku SVDQ on the BaseModel, and native comfy_quant INT8 (any architecture) never arms handoff.
- See [Release Notes v3.2.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.2.2) for details.

## Version 3.2.1

- **Fixed**: INT8 HSWQ (Dynamic VRAM) → Nunchaku SVDQ coexistence Abort — LowVramPatch and Dynamic LoRA bake restricted to `comfy.quant_ops.QuantizedTensor` only (never bare `torch.int8`); unidirectional VRAM handoff uses `detach(unpatch_all=True)` before SVDQ load.
- **Removed**: Reintroduced **HSWQ Pin Buffer Cache** again (not required for the Abort fix; Detailer-scoped pin pooling remains obsolete after AIMDO HostBuffer).
- **Docs**: Rewrote `md/HSWQ_INT8_NUNCHAKU_COEXISTENCE_GUIDE.md` for verified Abort causes vs PinCache correlation.
- See [Release Notes v3.2.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.2.1) for details.

## Version 3.2.0

- **Removed**: **HSWQ Pin Buffer Cache** (`nodes/hswq_pin_cache.py` and Detailer `hswq_pin_cache_scope`) — redundant after ComfyUI Dynamic VRAM / AIMDO `HostBuffer` updates (no thrashing `unpin` path). Batched Detailer three-phase flow kept; use native ComfyUI pin behavior.
- **Changed**: Display title forced to **HSWQ Checkpoint Loader (SDXL)** for the SDXL checkpoint loader node.
- See [Release Notes v3.2.0](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.2.0) for details.

## Version 3.1.9

- **Added**: Native **comfy_quant INT8** (`int8_tensorwise`) load path for SDXL checkpoints — **HSWQ FP8/INT8 Loader (VRAM Opt)** auto-detects INT8 vs Scaled FP8; **HSWQ FP8 E4M3 UNet Loader** gains `int8_tensorwise` / auto-detect. Extension-side Conv2d quant support and INT8-safe LoRA bake under Dynamic VRAM.
- See [Release Notes v3.1.9](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.1.9) for details.

## Version 3.1.8

- **Added**: **HSWQ Save Image** (`NunchakuSaveImage`) — save `IMAGE` output as PNG or JPG (JPEG quality when JPG is selected).
- **Added**: **Nunchaku Ultimate SD Upscale** — `upscale_by` dropdown with **Auto** mode and `target_height` (default 4320) to derive scale from input height; fixed magnifications 0.05–4.00 remain available.
- See [Release Notes v3.1.8](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.1.8) for details.

## Version 3.1.7

- **Fixed**: Critical fix for severe output noise and `RuntimeError` in `NunchakuUltimateSDUpscale` when used with Lumina/HunYuan-DiT architectures. Corrected the conditioning tensor slicing logic to accurately extract T5/LLM features from concatenated tensors.
- See [Release Notes v3.1.7](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.1.7) for details.

## Version 3.1.3

- **Fixed**: Workaround for `RuntimeError` in `NunchakuUltimateSDUpscale` caused by a recent ComfyUI core change that concatenates multi-encoder conditioning along the feature dimension (e.g., 7680 instead of 2560) for Lumina/HunYuan-based models. Added automatic detection and truncation of these embeddings before sampling.
- See [Release Notes v3.1.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.1.3) for details.

## Version 3.1.2

- **Fixed**: Pin Buffer Cache (monkey-patch for `comfy.pinned_memory.pin_memory` / `unpin_memory`) is now enabled only while running `HSWQ Batched Detailer (SEGS)`. Outside of Detailer SEGS, the extension delegates back to ComfyUI's original pin/unpin behavior to avoid side effects in other nodes/workflows.

## Version 3.1.1

- **Fixed**: Bug fixes and corrections (loader registration, zimage model handling, USDU crop model patch).
- See [Release Notes v3.1.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.1.1) for details.

## Version 3.1.0

- **Added** two new nodes:
  - **HSWQ FP8 E4M3 UNet Loader** (`HSWQFP8E4M3UNetLoader`) — Standard UNet loader for HSWQ FP8 E4M3 models; extension also installs a Pin Buffer Cache to reduce `cudaHostRegister`/`cudaHostUnregister` overhead under Dynamic VRAM Loading.
  - **HSWQ Batched Detailer (SEGS)** — Detailer (SEGS)–style node that runs VAE encode → UNet sample → VAE decode in three phases (all encodes, then all samples, then all decodes) to minimize model switching and improve performance with Dynamic VRAM Loading.
- See [Release Notes v3.1.0](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.1.0) for details.

## Version 3.0.2

- **README**: FP8 (fp8e4m3) and torch.compile subsection updated — purpose (use this node with FP8 and torch.compile together) and patches description.
- See [Release Notes v3.0.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/3.0.2) for details.

## Version 3.0.0

- **Breaking**: Aligned with SDXL SVDQ deprecation (see IMPORTANT NOTICE at top). Node registration reduced to the following three only:
  - **Nunchaku-ussoewwin SDXL Integrated Loader** (Checkpoint Loader style: single checkpoint)
  - **Nunchaku-ussoewwin SDXL DiT Loader (DualCLIP)** (UNet + CLIP from separate files)
  - **Nunchaku Ultimate SD Upscale**
- **Removed** from registration (no longer appear in ComfyUI):
  - Nunchaku-ussoewwin Z-Image-Turbo DiT Loader
  - Nunchaku-ussoewwin SDXL LoRA Stack V3
  - Nunchaku Apply First Block Cache Patch Advanced
- Future SDXL workflows are intended to use fp8e4m3 with standard ComfyUI loaders where applicable.

## Version 2.6.6

- **Fixed**: Fixed `AttributeError: 'Logger' object has no attribute 'mgpu_mm_log'` error that was causing prompt execution to crash. Replaced all instances of `logger.mgpu_mm_log()` with `logger.info()` in `model_management_mgpu.py`, `device_utils.py`, and `wrappers.py`.

## Version 2.6.3

- Added **Checkpoint Loader (SDXL)** node
  - Loads MODEL and CLIP from standard SDXL checkpoints with optional device selection and FP8 precision support
- Nunchaku SDXL SVDQ (4-bit) development discontinued; repository status updated (see IMPORTANT NOTICE at top)
- See [Release Notes v2.6.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.6.3) for details

## Version 2.6.2

- Fixed NunchakuUltimateSDUpscale node registration issue with Nunchaku 1.2.0
  - Improved error handling in INPUT_TYPES to prevent node registration failures
  - Node is standalone: uses bundled `usdu_bundle` and does not require ComfyUI_UltimateSDUpscale to be installed
  - See [Issue #2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/issues/2) for details
- See [Release Notes v2.6.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.6.2) for details

## Version 2.6.1

- Optimized LoRA processing performance for SDXL models
- See [Release Notes v2.6.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.6.1) for details

## Version 2.6

- Fixed ControlNet support for SDXL models (OpenPose, Depth, Canny, etc.)
- See [Release Notes v2.6](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.6) for details

## Version 2.5

- Added SDXL Integrated Loader node for unified checkpoint loading
  - Supports loading both UNet and CLIP from a single checkpoint file
  - Includes Flash Attention 2 support (enabled by default)
  - Automatically detects model configuration from checkpoint keys
- Reorganized node documentation order
- Updated SDXL DiT Loader with advanced user warning
- See [Release Notes v2.5](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.5) for details

## Version 2.4

- Added Flash Attention 2 support for SDXL DiT Loader
  - Optional acceleration feature enabled by default
  - Automatically applies FA2 to all attention layers (typically 140 layers in SDXL models)
  - Requires Flash Attention 2 to be installed in your environment
  - Can be disabled via the `enable_fa2` parameter if needed
- Updated SDXL DiT Loader node image
- See [Release Notes v2.4](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.4) for details

## Version 2.3

- Added Nunchaku Ultimate SD Upscale nodes with improved color normalization
- Improved First Block Cache with residual injection for better quality
- Fixed USDU color normalization for Nunchaku SDXL VAE output
- Fixed module reference separation to prevent data loss
- Optimized cache similarity calculation using fused kernels
- Added Flash Attention 2 support for SDXL DiT Loader (optional, enabled by default)
- See [Release Notes v2.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.3) for details

## Version 2.2

- Added First Block Cache feature for Nunchaku SDXL models
- See [Release Notes v2.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.2) for details

## Version 2.1

- Published LoRA Loader technical documentation
- See [Release Notes v2.1](https://github.com/ussoewwin/ComfyUI-nunchaku-unofficial-z-image-turbo-loader/releases/tag/2.1) for details

## Version 2.0

- Added SDXL DIT Loader support
- Added SDXL LoRA support
- Added ControlNet support for SDXL models
- See [Release Notes v2.0](https://github.com/ussoewwin/ComfyUI-nunchaku-unofficial-z-image-turbo-loader/releases/tag/2.0) for details

## Version 1.1

- Added Diffsynth ControlNet support for Z-Image-Turbo models
  - Note: Does not work with standard model patch loader. Requires a custom node developed by the author.
- See [Release Notes v1.1](https://github.com/ussoewwin/ComfyUI-nunchaku-unofficial-z-image-turbo-loader/releases/tag/1.1) for details

## 2025-12-25

- Fixed import error for `NunchakuZImageDiTLoader` node by improving alternative import method with better path resolution (see [Issue #1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/issues/1))

