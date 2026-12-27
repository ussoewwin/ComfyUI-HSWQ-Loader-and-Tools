# SDXL HSWQ ConvRot INT8 Global Patch Separation and Removal Plan

- Created: 2026-12-27
- Status: **Plan only (not implemented; zero code changes to the target repository)**
- Target repository: `ComfyUI-HSWQ-Loader-and-Tools` (HEAD `9b46f7a`)
- Target core: ComfyUI `0.50.0` (PyTorch `2.16.0+cu135`)
- Position: Phase 2 of the pre-work ("SDXL cleanup") that precedes `nunchaku-hswq`. The preceding SD1.5 isolation is complete (commits `c86f5c5`..`9b46f7a`, pushed and verified on live hardware). Special hybrid families (Z-Image hybrid ConvRot NVFP4 and Qwen hybrid ConvRot W4A8) are retained custom paths and are out of scope.

---

## 0. Baseline corrections (previously misstated facts)

The items below were verified by reading the actual source files and the safetensors headers on disk. They are recorded explicitly so they are not re-introduced.

1. **Test pack location and composition (measured)**
   - Location: `models/unet/waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors` (in ComfyUI's `unet` models directory, not `checkpoints`).
   - Measured contents: 723 `.comfy_quant` tensors (`uint8` JSON) and 723 layer entries in `_quantization_metadata` (`layers` values are all `dict`).
   - Breakdown: UNet 2D quantized layers = 583; UNet 4D quantized Conv2d layers = 7; CLIP quantized layers = 133 (`embedders.1` side = 63 measured). UNet 4D weights without `.comfy_quant` (FP16 protected) = 44.

2. **`convert_old_quants` and CLIP-G remapping order (critical)**
   - `comfy/utils.py` L1527-1530 (`convert_old_quants`): when `_quantization_metadata` is present in `metadata`, it writes `state_dict[f"{k}.comfy_quant"]` for every `k` in `metadata["layers"]` (`L1530`), encoding `json.dumps(v)` as a `uint8` tensor. It does **not** delete file-embedded `.comfy_quant` keys that are outside `model_prefix`.
   - Consequence: remapping `conditioner.embedders.1.*` **before** `convert_old_quants` is overwritten by the OpenAI-style keys regenerated from metadata (`conditioner.embedders.1.model.transformer.resblocks...`).
   - Mandatory order:
     1. Run `convert_old_quants` first (so `.comfy_quant` are `uint8` tensors).
     2. Run `_remap_clipg_companion_keys(sd)` **after** `convert_old_quants` (and before `SDXL.process_clip_state_dict`).
     3. Call `load_state_dict_guess_config` with `model_options["custom_operations"]` non-`None`, because `comfy/sd.py` L2452-2454 skips `convert_old_quants` only when `model_options["custom_operations"]` is non-`None`. If it were left `None`, step 2 would be undone inside `load_state_dict_guess_config`.
   - Because Phase 1 must use the step-3 skip behavior, **S-1, S-2 and S-3 are implemented and verified together in one phase** (they cannot be released as separate phases).

3. **`.comfy_quant` `uint8` normalization**
   - Core `_load_quantized_module` (`comfy/ops.py` L1409-1411) does `layer_conf = state_dict.pop(f"{prefix}comfy_quant", None)` followed by `json.loads(layer_conf.numpy().tobytes())`. It therefore requires `layer_conf` to be a tensor with `.numpy()`.
   - Core `convert_old_quants` (`comfy/utils.py` L1530) produces `torch.uint8` tensors from metadata. Running the unwrapped core `convert_old_quants` locally satisfies this without wrapping `ops._load_quantized_module` globally.
   - For older packs whose metadata `layers` values may be strings, a local pre-step converts `str` values to `{"format": v}` before calling `core_convert_old_quants` (the logic at `patches/comfy_quant_int8.py` L643-661, kept local to the SDXL loader).

4. **`_make_quantized_conv2d` global dependencies (must not be called blindly via a fake namespace)**
   - Definition: `patches/comfy_quant_int8.py` L1001-1232.
   - Reads from its `ops_module` argument: `CastWeightBiasOp` (L1005), `QuantizedTensor` (L1006), `cast_bias_weight` (L1007), `uncast_bias_weight` (L1008), `run_every_op` (L1009), `_load_quantized_module` (L1010), `_quantized_weight_state_dict` (L1011), `_quantized_apply` (L1012), plus `MixedPrecisionOps._compute_dtype` (L1050).
   - Reads **module globals of `patches/comfy_quant_int8.py` directly** (not `ops_module`):
     - `json` (L1088)
     - `_arm_hswq_conv2d_convrot` (L1073, L1146)
     - `_qt_payload` (L1147)
     - `_load_native_convert_int8_helpers` (L1117, L1171, L1197) — loads `nodes/native_convert_int8.py` and registers `sys.modules["native_convert_int8_for_hswq_conv2d"]`
     - `torch` (L1096 etc.)
     - **`_lora_convert_logs`, `_LORA_CONVERT_LOG_MAX`, `_lora_set_logs`, `_console`** (L1144, L1176, L1180, L1193, L1201, L1203) — it increments shared module-global counters.
   - Therefore passing a fake `ops_module` cannot isolate these globals. The plan gives SDXL its **own self-contained Conv2d ops file** (`nodes/sdxl_convrot_int8/sdxl_conv2d_ops.py`) with zero shared-global writes.

5. **`compute_dtype` and `disabled` for UNet ops**
   - Core `pick_operations` (`comfy/ops.py` L2026-2030) calls `mixed_precision_ops(model_config.quant_config, compute_dtype, disabled=disabled)`, where `compute_dtype` is `self.manual_cast_dtype` on `BaseModel` (`comfy/model_base.py` L195, L188).
   - `manual_cast_dtype` is computed in `load_state_dict_guess_config` (`comfy/sd.py` L2474-2480) and stored by `model_config.set_inference_dtype(unet_dtype, manual_cast_dtype, device=load_device)` at L2480.
   - `disabled` is `get_disabled_quant_formats(load_device)` (`comfy/ops.py` L2028).
   - `model_config_from_unet` sets `model_config.quant_config = {"mixed_ops": True}` via `detect_layer_quantization` (`comfy/model_detection.py` L1427-1429, `comfy/utils.py` L1467-1472) whenever any `f"{prefix}comfy_quant"` key exists under `model.diffusion_model.`.
   - `MixedPrecisionOps._quant_config` is not read anywhere in `comfy/` (grep verified), so passing `model_config.quant_config` matches core behavior.

---

## 1. Goal and Scope

### Goal
Keep every SDXL ConvRot INT8 capability working while removing every global overwrite triggered by loading SDXL:
- Keep (SDXL-specific custom paths that ComfyUI core lacks; the 2 only such paths): SDXL embedded CLIP INT8 execution (133 layers) and SDXL UNet INT8 Conv2d layers (4D, 7 layers).
- Keep (SDXL runtime / LoRA features, NOT custom INT8 decoding paths; keep them per-instance, never as global patches): SDXL CUDA Graph executor (`nodes/sdxl_convrot_int8/sdxl_convrot_fast.py`), pooled-rotate fast path, and low-rank LoRA residuals on quantized weights.
- Leave to ComfyUI core: plain ConvRot INT8 Linear computation (Linear only, 4D Conv2d = 0) via stock `mixed_precision_ops` and `comfy_kitchen`.
- Do not change: SD1.5 (`nodes/sd1.5 int8/` — 1 byte unchanged), the hybrid special formats (Z-Image hybrid ConvRot NVFP4, Qwen hybrid ConvRot W4A8, Flux1 W4A8 — out of scope and untouched), reverse-hybrid protection sets.

### Why SDXL is special (baseline facts)
- Core `comfy/sd.py` L2500-2528 does not turn `.comfy_quant` into CLIP `quantization_metadata` (it converts only `scaled_fp8`). Even with `quantization_metadata`, `comfy/sd1_clip.py` L112-115 calls `mixed_precision_ops(quant_config, dtype, full_precision_mm=True)`, which disables INT8 GEMM (measured earlier in `patches/clip_int8_gemm/arm.py` docstring: stock path `int8_linear` calls = 0; enabled path = 2409 calls on ViT-L/14 batch 1, 17.6 ms vs 11.9 ms FP16 and 23.3 ms stock).
- Core `MixedPrecisionOps` in `comfy/ops.py` has `Linear` (L1585), `MoEExperts` (L1737) and `Embedding` (L1893), but **no `Conv2d`** (`class Conv2d` exists on `manual_cast` at L689 and `disable_weight_init` at L942). Thus UNet Conv2d INT8 injection must remain as an SDXL-scoped custom operation.

### Measured boundary of the four special families (safetensors headers + live MCP)

Header measurement (2026-12-27) per family: 2D Linear / 4D Conv2d / embedded-CLIP quantized layers:
- SD1.5 ConvRot INT8 (`0.5xxmix9realistic_v40 0.5BRA7_sd15_unet_hswq_convrot_int8`): 177 / **85** / 0.
- SDXL ConvRot INT8 (`waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8`): 583 / **7** / **133**.
- Krea2 INT8 (`moodyKrea2MixUncensoredV8SEGoes_v8se_hswq_128_covrot_int8`): 224 / 0 / 0.
- MOSS INT8 (`Moody-Moss-Mix-V7.1_hswq_r128_1off_s32_convrot_int8`): 153 / 0 / 0.
- Z-Image hybrid NVFP4 (`moodyProMix_collectorsEdition_hswq_r128_nv99_tcon_hybrid_convrot_nvfp4`): 208 (int8_tensorwise 109 + nvfp4 99) / 0 / 0.
- Qwen hybrid W4A8 (`qwen-image-editablitrated-v1.6_hswq_1off_r600_hybrid_convrot_w4a8`): 846 (int8_tensorwise 246 + asym_w4a8_int8 600) / 0 / 0.
- Flux1 W4A8 (`F1D_unlockV3_hswq_r170_1on_hybid_convrot_w4a8`): 314 (int8_tensorwise 144 + asym_w4a8_int8 170) / 0 / 0.

Facts:
- 4D Conv2d INT8 layers exist only in SD1.5 and SDXL (all other families: 0).
- Scope of the header scan: 27 SDXL-family files in `models/unet` whose filename contains `convrot_int8` (plus comparison samples of SD1.5 / Krea2 / MOSS / hybrid / Flux). Among those 27 SDXL files, only `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8` has embedded-CLIP `.comfy_quant` (133 layers); the other 26 have 0 (JANKUTrained 550: 4D 5/CLIP 0; epicrealismXL 570: 4D 4/CLIP 0; bluePencilXL 570: 4D 4/CLIP 0; realvisxlV50 550: 4D 17/CLIP 0).
- Core `comfy.ops.mixed_precision_ops(...)` returns a class whose `Conv2d` is `comfy.ops.manual_cast.Conv2d` (no quantized Conv2d class).

Live MCP runs (2026-12-27, 512x512, euler/simple, 8 steps, cfg 5, seed 42):
- stock `UNETLoader` (weight_dtype=default) on the SDXL INT8 pack -> black image; log shows `Detected mixed precision quantization` / `Using mixed precision operations` followed by `unet unexpected:` listing many `.comfy_quant` keys (keys not consumed by `load_state_dict`; exact code path that dropped them is not yet determined).
- Same settings with FP16 `waiIllustriousSDXL_v170` -> normal image.
- stock `CheckpointLoaderSimple` on the SDXL INT8 checkpoint -> black image.
- stock `CheckpointLoaderSimple` on the SD1.5 INT8 checkpoint -> black image (status success, 3.26 s, cached nodes 5).

Boundary conclusion (measured): SDXL HSWQ special = embedded CLIP INT8 (133 layers) + Conv2d INT8 (4D, 7 layers). SD1.5 special = Conv2d INT8 (4D, 85 layers). Plain ConvRot INT8 Linear packs (only `int8_tensorwise`, 4D 0 layers, e.g. the Krea2 and MOSS INT8 packs above) are plain Linear quantization that ComfyUI core handles. Note that Z-Image hybrid NVFP4 and Qwen/Flux W4A8 also have 0 4D layers, but they are hybrid special formats, not plain ConvRot INT8, and their custom paths are kept.

### Global side effects currently triggered (verified line numbers)
1. `_enable_int8_gemm_for_clip_text` (`patches/clip_int8_gemm/arm.py` L105-225, called at import time from `__init__.py` L170-181):
   - Wraps `ops.mixed_precision_ops` twice (L134, L199), patches every generated `Linear.forward_comfy_cast_weights` (L182), wraps `ck.int8_linear` (L146), and wraps `comfy.sd.load_clip` (L220).
2. `arm_sdxl_clip_quant_metadata` (`nodes/sdxl_convrot_int8/sdxl_clip_quant.py` L263-333, called from `patches/comfy_quant_int8.py` L3723):
   - Wraps `comfy.sd.load_state_dict_guess_config` globally (L332). Called only from the SDXL INT8 branch (verified by grep).
3. `_patch_ops_decode_and_conv` (`patches/comfy_quant_int8.py` L1235-1369, called from `apply_comfy_quant_int8_patches` L3389 and at module import via `_hswq_ensure_loader_scope_at_import` -> L3929 `_patch_checkpoint_loader_simple_int8_scope`):
   - Wraps `ops.mixed_precision_ops` (`mixed_precision_ops_force_conv` L1323-1368, global assignment L1368), wrapping `result.Conv2d` only when TLS `_int8_quant_conv_tls.active` is True (L1345, L709-716).
   - Wraps `ops._load_quantized_module` (L1249-1282) for `.comfy_quant` normalization.
4. `apply_comfy_quant_int8_patches` (`patches/comfy_quant_int8.py` L3375-3422, called from SDXL branch L3716) also installs:
   - L3378 `_patch_comfy_kitchen_rms_rope_fallback` (L2591)
   - L3379 `_patch_comfy_kitchen_int8_gemm_fallback` (L2226-2588; also installed unconditionally at import time by `__init__.py` L147-154 and L739)
   - L3380-3383 and L3401 the five log-only wrappers:
     - `_patch_model_patcher_lora_logs` (L1794, `ModelPatcher.patch_weight_to_device`)
     - `_patch_load_lora_key_counts` (L2055, `comfy.lora.load_lora` and `comfy.sd.load_lora_for_models`)
     - `_patch_lora_loader_name_context` (L1952, `nodes.LoraLoader.load_lora`)
     - `_patch_loras_folder_path_name` (L1994, `folder_paths.get_full_path` / `get_full_path_or_raise`)
     - `_patch_load_torch_file_lora_name` (L2028, `comfy.utils.load_torch_file`)
   - L3384 `_patch_lowvram_patch_float_intermediate` (L1372, `LowVramPatch`)
   - L3385 `_patch_model_patcher_dynamic_int8_lora_bake` (L1578, `ModelPatcherDynamic.load`)
   - L3386 `_patch_load_models_gpu_int8_nunchaku_handoff` (L1722, `mm.load_models_gpu`, acts only on Nunchaku SVDQ loads per its guard at L1732-1734)
   - L3387 `_patch_controllora_int8_dequant` (L2803; also already installed at `__init__.py` L140-145)
   - L3395 `_patch_checkpoint_loader_simple_int8_scope` (L719, `sd.load_checkpoint_guess_config`)
   - L3400 `_patch_convert_old_quants` (L628, `utils.convert_old_quants`)
5. `_clear_zimage_parity_contamination_for_sdxl()` (called from `load_checkpoint_sdxl_hswq_weight_dtype` at `patches/comfy_quant_int8.py` L3711):
   - Defined in `nodes/sdxl_convrot_nvfp4/comfy_quant_nvfp4.py` L61-96+. Calls `restore_nvfp4_tc_product_stack()`, `peel_non_product_nvfp4_ops(ops)`, `uninstall_zimage_nvfp4_lora_bake()` and operates on `ops.mixed_precision_ops().Linear` (its own docstring notes that Z-Image mutates `mp0.Linear` in place).
   - This is a workaround for **Z-Image's** global op/Linear pollution, not an SDXL-specific INT8 feature. Remove its call from the SDXL branch (cleaning Z-Image's own global writes is a Z-Image-side task; note that loading Z-Image then SDXL must be tested without this peel).

---

## 2. Target Design

### S-1: CLIP-only `custom_operations` (new file)

New file `nodes/sdxl_convrot_int8/sdxl_clip_ops.py` (SDXL-only; loaded via spec-from-path without `sys.modules` registration, same pattern as `_load_sdxl_clip_quant`).

Exports:
- `build_sdxl_clip_operations(core_mp, compute_dtype, ck_int8_linear) -> class`
  - Calls `ops_cls = core_mp(quant_config={}, compute_dtype=compute_dtype, full_precision_mm=False, disabled=set())`. `core_mp` is the unwrapped core `comfy.ops.mixed_precision_ops` passed in by the caller. Because `mixed_precision_ops` returns a fresh class per call (`comfy/ops.py` L1578-1585), mutating `ops_cls.Linear` touches nothing shared.
  - Patches only `ops_cls.Linear.forward_comfy_cast_weights` (same logic as `arm.py` L156-180):
    - If `isinstance(w, QuantizedTensor)` and `getattr(w, "_layout_cls", None) == "TensorWiseINT8Layout"`:
      - If `w.device != input.device`, defer to the original `_orig_fccw(self, input, compute_dtype, want_requant, weight_only_quant)` (keeps offload/cast stream handling intact).
      - Otherwise `qdata, scale = TensorWiseINT8Layout.get_plain_tensors(w)`, move `bias` to `input.device`/`input.dtype`, call `ck_int8_linear(input, qdata, scale, bias, input.dtype, convrot=getattr(w._params, "convrot", False), convrot_groupsize=getattr(w._params, "convrot_groupsize", 256))`, and increment a module-local counter `_STATS["int8_linear_calls"]`.
    - Else: delegate to `_orig_fccw`.
  - `ck_int8_linear` is passed in as an argument (the unwrapped `int8_linear`) — **never** monkey-patching `ck.int8_linear` for statistics.
  - `int8_gemm_stats()` / `reset_int8_gemm_stats()` return/reset only this module-local counter.
  - `complete_clip_text_projection(clip)` = the existing `_complete_sdxl_clip_optional_params` logic (`nodes/sdxl_convrot_int8/sdxl_clip_quant.py` L187-220), applied directly to the returned `clip` object by the SDXL loader (no `load_clip` global wrapper).

Removals:
- Delete `__init__.py` L170-181 (`_enable_int8_gemm_for_clip_text` import-time call).
- Delete `patches/clip_int8_gemm/` (`arm.py` and `__init__.py` — verified by grep that nothing outside imports `clip_int8_gemm` except `__init__.py` L177).
- Remove `arm_sdxl_clip_quant_metadata` and `disarm_sdxl_clip_quant_metadata` from `nodes/sdxl_convrot_int8/sdxl_clip_quant.py` (global wrappers). Keep the pure helpers (`_remap_clipg_companion_keys`, `_collect_sdxl_clip_layers`, `_decode_comfy_quant_conf`, `_remap_sdxl_clip_layer`, `_clip_g_internal_name`).

### S-2: SDXL loader local load sequence (replaces `load_state_dict_guess_config` wrapping)

Inside `load_checkpoint_sdxl_hswq_weight_dtype` (`patches/comfy_quant_int8.py` L3678-3759), for the `is_int8` branch, drop calls to `_clear_zimage_parity_contamination_for_sdxl()` (L3711), `apply_comfy_quant_int8_patches()` (L3716), and `arm_sdxl_clip_quant_metadata()` (L3723). Do not open `_int8_quant_conv_scope()` (L3733). Follow this exact order:

1. `sd, metadata = load_torch_file_unwrapped(ckpt_path, return_metadata=True)`; `sd = comfy.checkpoint_convert.convert_checkpoint(sd)` (`comfy/sd.py` L2373-2374).
2. Local pre-normalization of `metadata['_quantization_metadata']['layers']`: convert `str` values to `{'format': v}` (same rule as `_patch_convert_old_quants` L643-661, done locally).
3. **Run `convert_old_quants` first**: `model_prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)` (e.g. `'model.diffusion_model.'`); `sd, metadata = core_convert_old_quants(sd, model_prefix, metadata=metadata)` (unwrapped core function). All `.comfy_quant` values become `uint8` tensors; file-embedded `.comfy_quant` keys are also kept (`comfy/utils.py` L1529-1530).
4. **Run `_remap_clipg_companion_keys(sd)` after `convert_old_quants` and before `process_clip_state_dict`** (`sdxl_clip_quant.py` L228-261). Later `SDXL.process_clip_state_dict` (`supported_models.py` L248-258) replaces `'conditioner.embedders.1.model.'` with `'clip_g.'` and runs `clip_text_transformers_convert` on `.weight`/`.bias`; the already-remapped `.comfy_quant` / `.weight_scale` keys therefore land on the right internal module names.
5. Compute `model_config` and dtypes using the exact Core formulas (`comfy/sd.py` L2448-2480):
   - `model_config = comfy.model_detection.model_config_from_unet(sd, model_prefix, metadata=metadata)`
   - `parameters = comfy.utils.calculate_parameters(sd, model_prefix)`; `weight_dtype = comfy.utils.weight_dtype(sd, model_prefix)`; if `model_config.quant_config is not None`, set `weight_dtype = None`.
   - `load_device = comfy.model_management.get_torch_device()`; `unet_weight_dtype = list(model_config.supported_inference_dtypes)`.
   - `unet_dtype = comfy.model_management.unet_dtype(model_params=parameters, supported_dtypes=unet_weight_dtype, weight_dtype=weight_dtype)`.
   - `manual_cast_dtype = comfy.model_management.unet_manual_cast(None, load_device, model_config.supported_inference_dtypes)` (L2476-2477, `quant_config` non-`None` branch).
   - `model_config.set_inference_dtype(unet_dtype, manual_cast_dtype, device=load_device)` (L2480).
6. Build `unet_ops` (S-3, `compute_dtype=manual_cast_dtype`, `disabled=set(comfy.ops.get_disabled_quant_formats(load_device))`) and set `model_options['custom_operations'] = unet_ops`. Because `custom_operations` is non-`None`, `load_state_dict_guess_config` skips its internal `convert_old_quants` (`sd.py` L2452-2454), so step 4's remapping is preserved.
7. Build `te_model_options`: if `_collect_sdxl_clip_layers(sd, metadata)` is non-empty, compute `te_load_device = comfy.model_management.text_encoder_device()` and `te_dtype = comfy.model_management.text_encoder_dtype(te_load_device)` (matches `CLIP.__init__` `sd.py` L260-264) and set `te_model_options = {'custom_operations': build_sdxl_clip_operations(core_mp, te_dtype)}`. Pass **no** `quantization_metadata` (`SDClipModel` `sd1_clip.py` L109-115 ignores `quant_config` when `custom_operations` is supplied; layers load from state-dict `.comfy_quant` keys per `ops.py` L1409-1416).
8. `out = comfy.sd.load_state_dict_guess_config(sd, output_vae=False, output_clip=True, output_clipvision=False, embedding_directory=folder_paths.get_folder_paths('embeddings'), output_model=True, model_options=model_options, te_model_options=te_model_options, metadata=metadata, disable_dynamic=False)`.
9. Register `cached_patcher_init` matching the exact Core call sites (`comfy/model_patcher.py` L433-444 and L509-525):
   - `clone(disable_dynamic=True)` calls `self.cached_patcher_init[0](*self.cached_patcher_init[1], disable_dynamic=True)` and indexes `[self.cached_patcher_init[2]]` when `len > 2`.
   - `deepclone_multigpu` calls `self.cached_patcher_init[0](*self.cached_patcher_init[1])` (no `disable_dynamic`).
   - Therefore define `_sdxl_reload_from_ckpt(ckpt_name, disable_dynamic=False)` that runs steps 1-10 and returns `(model_patcher, clip, None, None)`, and register:
     `out[0].cached_patcher_init = (_sdxl_reload_from_ckpt, (ckpt_name,), 0)`
     `out[1].patcher.cached_patcher_init = (_sdxl_reload_from_ckpt, (ckpt_name,), 1)`
   - Do **not** register core `load_checkpoint_guess_config` or `load_checkpoint_clip_patcher` here: they would rebuild without `custom_operations` and lose INT8 CLIP and Conv2d on delegate/multigpu clones.
10. Call `complete_clip_text_projection(out[1])` directly on the returned `clip`, then keep `summarize_int8_lora_capability(model)` (L3742) and the SDXL CUDA Graph arm (L3743-3758) unchanged.
### S-3: UNet Conv2d via `custom_operations` (self-contained ops module)

New file `nodes/sdxl_convrot_int8/sdxl_conv2d_ops.py` (SDXL-only, self-contained, **no writes to shared module globals**):
- Export `build_sdxl_unet_operations(core_mp, quant_config, compute_dtype, disabled, native_int8_helpers) -> class`:
  - `unet_ops = core_mp(quant_config=quant_config, compute_dtype=compute_dtype, disabled=disabled)`.
  - `Conv2d` class defined locally in this module with the same interface and behavior as `_make_quantized_conv2d` (L1001-1232), except:
    - Uses `core_load_quantized_module` (unwrapped `comfy.ops._load_quantized_module`) directly — no `.comfy_quant` normalization needed at load time because our S-2 pre-step already produced `uint8` tensors.
    - `_arm_conv2d_convrot` logic (same as `_arm_hswq_conv2d_convrot` L953-999): for 4D weights with `params.convrot`, set `self._hswq_convrot = True`, `self._hswq_convrot_groupsize = gs`, replace `params` with `dataclasses.replace(params, convrot=False)` so kitchen 2D-only ConvRot dequantize is never called on 4D weights.
    - `forward_comfy_cast_weights` keeps the ConvRot online activation rotation (`native_int8_helpers.rotate_activation_nchw` + `get_hadamard_on_device`) and `cast_bias_weight` with `want_requant=True` (same L1111-1132).
    - `convert_weight` / `set_weight` keep the unrotate/re-rotate math (`unrotate_weight_conv2d` / `rotate_weight_conv2d`), **without** touching `_lora_convert_logs` / `_lora_set_logs` shared globals (use module-local counters if logging is desired, or none).
    - `state_dict` re-stamps `convrot: True` into `.comfy_quant` on export (same as L1078-1091, self-contained `json` import in this module).
  - Return `unet_ops`.

SDXL loader's `unet_ops` construction (`compute_dtype`/`disabled` matching core `pick_operations`):
- `model_config = comfy.model_detection.model_config_from_unet(sd, model_prefix, metadata=metadata)`
- `load_device = comfy.model_management.get_torch_device()`
- Compute `unet_dtype` and `manual_cast_dtype` using the exact formulas of `comfy/sd.py` L2464-2480:
  - `unet_weight_dtype = list(model_config.supported_inference_dtypes)`; if `model_config.quant_config is not None`, pass `weight_dtype = None` to `comfy.model_management.unet_dtype(...)`.
  - `unet_dtype = comfy.model_management.unet_dtype(model_params=parameters, supported_dtypes=unet_weight_dtype, weight_dtype=weight_dtype)` (with `parameters = comfy.utils.calculate_parameters(sd, model_prefix)`).
  - `manual_cast_dtype = comfy.model_management.unet_manual_cast(None if model_config.quant_config is not None else unet_dtype, load_device, model_config.supported_inference_dtypes)`.
  - `model_config.set_inference_dtype(unet_dtype, manual_cast_dtype, device=load_device)`.
- `disabled = set(comfy.ops.get_disabled_quant_formats(load_device))`.
- `unet_ops = build_sdxl_unet_operations(core_mp, model_config.quant_config, manual_cast_dtype, disabled, native_helpers)`.
- Put `unet_ops` in `model_options["custom_operations"]`. No TLS scope (`_int8_quant_conv_scope`) and no `ops.mixed_precision_ops` global wrapper involved.

### S-4: Restore stock `comfy_kitchen` INT8 handlers (scoped removal)

- Remove import-time calls to `_patch_comfy_kitchen_int8_gemm_fallback()` from `__init__.py` L147-154 and L739.
- Do not call it from the SDXL loader (since SDXL no longer calls `apply_comfy_quant_int8_patches()`).
- Leave `_patch_comfy_kitchen_int8_gemm_fallback` itself available for the other loaders that explicitly call it (`hswq_load_convrot_int8_controlnet.py` L264-267, `hswq_load_convrot_int8_sam3.py` L45, L137, `hswq_model_patch_loader.py` L329-332) so non-SDXL families are not broken.
- Verify at runtime that the stock `comfy_kitchen` `aten.linear` / `mm` / `addmm` handlers and `TensorWiseINT8Layout.dequantize` work for SDXL INT8 Linear, UNet Conv2d (`convert_weight` LoRA path — **unmeasured** whether stock `dequantize` handles 4D `convrot=False` tensors), and LoRA.

### S-5: Log-only wrappers (SDXL scope first; shared apply removal only after per-family check)

- **SDXL loader never calls `apply_comfy_quant_int8_patches()`** after S-1/S-3, so none of the 5 log wrappers are installed by loading SDXL.
- Do **not** delete the log wrappers from the shared `apply_comfy_quant_int8_patches()` in this SDXL-only step, because other families (Flux W4A8, Qwen W4A8, Z-Image NVFP4, SAM3, NVFP4) still call that function and their bake logging/stats code reads `_lora_attach_history`, `_lora_bake_by_key`, `_lora_patcher_stats` (verified at L1623-1625, L1887, L1909 etc.).
- Removal from shared `apply` is deferred to Phase 4, after verifying per-family LoRA behavior without those wrappers.

### Phase 0 items to measure before editing (currently unmeasured — not asserted)
- Does stock `comfy_kitchen` `TensorWiseINT8Layout.dequantize` work on 4D weights (used by Conv2d `convert_weight` during LoRA baking)?
- Does SDXL LoRA need `_patch_lowvram_patch_float_intermediate` or `_patch_model_patcher_dynamic_int8_lora_bake`? If yes, implement them per-instance via an SDXL-only `ModelPatcher` subclass (same pattern as SD1.5's `SD15ModelPatcher`, attached only to the instance's `__class__`) rather than a global patch.
- Does `_patch_comfy_kitchen_rms_rope_fallback` affect SDXL? (Check what SDXL modules call.)
- Does `_clear_zimage_parity_contamination_for_sdxl()` (L3711) alter globals belonging to Z-Image? Read and record its behavior; if it strips other families' wrappers, do not call it unconditionally in the SDXL load path.
- Baseline measurements before Phase 1:
  - SDXL pack load (LoRA off and LoRA on), CLIP `int8_linear` call count, UNet Conv2d classes, and SHA-256 of `__init__.py`, `patches/comfy_quant_int8.py`, `patches/clip_int8_gemm/arm.py`, `nodes/sdxl_convrot_int8/sdxl_clip_quant.py`.
  - SDXL 25-seed trajectory gate baseline (`hswq/benchmark/sdxl_int8_traj_compare.py`, default 25 seeds, 1024x1024, 25 steps, cfg 7.0, `dpmpp_2m`/`karras`).

---

## 3. Verification Plan (Gates)

All measurements run in the live environment. Process restarts of ComfyUI are performed by the Owner (the agent does not restart processes).

### Gate A: Separation (globals unchanged across SDXL load)
In a freshly restarted ComfyUI process, before loading any HSWQ SDXL model (note: import-time patches already run at startup, so "unchanged across SDXL load" must be measured **before vs after SDXL load**, not before vs after import), capture `id()` / `is` identity of:
- `comfy.ops.mixed_precision_ops`
- `comfy.sd.load_state_dict_guess_config`
- `comfy.sd.load_checkpoint_guess_config`
- `comfy.sd.load_clip`
- `comfy.utils.load_torch_file` and `comfy.utils.convert_old_quants`
- `comfy.model_patcher.ModelPatcher.patch_weight_to_device` and `ModelPatcherDynamic.load` and `LowVramPatch.__call__`
- `comfy_kitchen.backends.cuda.int8_linear` and `TensorWiseINT8Layout.dequantize` / `dequantize_embedding` and `_LAYOUT_DISPATCH_TABLE` entries for `aten.linear.default` / `aten.mm.default` / `aten.addmm.default`

Pass criteria after Phase 1 + Phase 2:
- All listed objects are `is`-identical before and after loading an SDXL ConvRot INT8 pack (both without LoRA and with a LoRA applied), provided LoRA per-instance handling is done via `SDXLModelPatcher` rather than globals. (If Phase 3 shows global LoRA patches are still active, that is explicitly reported as not yet cleared.)

Also verify that SDXL's CLIP `cond_stage_model.clip_l.operations` and `.clip_g.operations` are the SDXL CLIP `ops` class (`getattr(cls, "_hswq_sdxl_clip_ops", True)` or `Linear` method marker), and UNet modules use `unet_ops.Conv2d` for quantized 4D layers and stock `manual_cast`/ops classes for FP16 protected layers.

### Gate B: SDXL embedded CLIP INT8 GEMM actually runs
- Reset `sdxl_clip_ops` counter (`reset_int8_gemm_stats()`), run `CLIPTextEncode` for positive and negative prompts.
- Pass criteria: `int8_linear_calls > 0` (compare against the measured baseline from the same prompts). Conditioned outputs are finite (`torch.isfinite(...).all()`).

### Gate C: Quality — 25-seed trajectory gate (Owner's criterion)
- Instrument: `hswq/benchmark/sdxl_int8_traj_compare.py` (default protocol: 25 seeds, 1024x1024, steps 25, cfg 7.0, sampler `dpmpp_2m`, scheduler `karras`, `BIFURC_DROP = 0.05`, `SAME_IMG_COS = 0.98`).
- Gate criterion: mean final cosine >= 0.95 AND 0/25 bifurcated. Compare pre-change vs post-change runs of the same pack (or against the pre-change baseline trajectory).
- Quality metrics: **never** use PSNR / image MSE / dB to claim quality. Trajectory gate plus direct visual inspection of the VAE-decoded image.

### Gate D: Other families unaffected
- `nodes/sd1.5 int8/` SHA-256 unchanged (all files byte-identical to HEAD).
- Run `sd1.5 controlnet 配布用.json` via MCP in live ComfyUI (Owner's workflow, via MCP only) and confirm clean completion.

### Gate E: Hygiene
- Zero machine-specific absolute filesystem paths in code and docs (use repository-relative paths only).
- Zero Japanese characters in repository code and `.md` files.
- LF line endings preserved (no CRLF injection), AST parse OK on edited Python files, `git status --short` shows only intended files, zero untracked files after commit.

---

## 4. Implementation Order

1. **Phase 0**: Read-only measurements of the §2 "unmeasured" items and baseline SHA-256 / gate baseline. Report findings before editing.
2. **Phase 1 (S-1 + S-2 + S-3 together, plus S-5's SDXL-only effect)**:
   - Add `nodes/sdxl_convrot_int8/sdxl_clip_ops.py` and `nodes/sdxl_convrot_int8/sdxl_conv2d_ops.py`.
   - Modify `nodes/sdxl_convrot_int8/sdxl_clip_quant.py` (remove global wrappers `arm_sdxl_clip_quant_metadata` / `disarm_sdxl_clip_quant_metadata`, keep helpers).
   - Modify `patches/comfy_quant_int8.py` only inside `load_checkpoint_sdxl_hswq_weight_dtype`'s `is_int8` branch (switch to S-2 local sequence; drop `apply_comfy_quant_int8_patches()` call, `_int8_quant_conv_scope()` usage, and `arm_sdxl_clip_quant_metadata()` call; add `cached_patcher_init` factories).
   - Modify `__init__.py`: remove L170-181 CLIP global arm block.
   - Delete `patches/clip_int8_gemm/` (`arm.py`, `__init__.py`).
   - Verify Gates A, B, D, E.
3. **Phase 2 (S-4)**:
   - Remove `__init__.py` L147-154 and L739 `_patch_comfy_kitchen_int8_gemm_fallback()` calls (leaving the function available for the other explicit callers).
   - Verify Gate A (kitchen handlers identical across SDXL load), Gate C (25-seed gate after full removal), Gate D, Gate E.
4. **Phase 3 (LoRA per-instance handling if Phase 0 showed it is needed)**:
   - If SDXL LoRA requires LowVram float intermediate or dynamic bake behavior, add an SDXL-only `SDXLModelPatcher` subclass (attached only via `model_patcher.__class__ = SDXLModelPatcher` on the instance, per `attach_sd15_model_patcher` pattern in `nodes/sd1.5 int8/comfy_quant_int8.py` L1781-1789), never global.
   - Verify Gate A, Gate C, Gate D.
5. **Phase 4 (separate task, only on explicit instruction)**:
   - Shared `apply_comfy_quant_int8_patches` log-wrapper removal for other families. Outside SDXL scope; not done under this plan without Owner's explicit order.

---

## 5. Rollback and Commit Policy
- Back up the pre-edit files outside the repository (`temp` directory) before Phase 1; verify SHA-256 before restoring if rollback is ordered. No `git checkout` restoration without instruction.
- Do not move `live` git refs. Live sync is file-copy only, verified by SHA-256.
- Commit and push only on explicit Owner instruction. Do not write release notes or changelog entries unless instructed.

---

## 6. Open Items (Explicitly Unmeasured)
- Stock `comfy_kitchen` `TensorWiseINT8Layout.dequantize` behavior on 4D weights during Conv2d LoRA `convert_weight`.
- Whether SDXL LoRA needs `_patch_lowvram_patch_float_intermediate` or `_patch_model_patcher_dynamic_int8_lora_bake` (if needed, Phase 3 handles them per-instance).
- Whether `_patch_comfy_kitchen_rms_rope_fallback` is needed by SDXL.
- Whether `_clear_zimage_parity_contamination_for_sdxl()` mutates globals used by non-SDXL paths (read in Phase 0).
- Current pre-change SDXL 25-seed gate value for this pack (baseline to be measured in Phase 0).
