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
- Primary rule (Owner's direction): ConvRot INT8 itself runs on ComfyUI core. Keep only what core genuinely cannot do, and remove the remaining custom/global code.
- Scope out new custom compute kernels and custom `Linear` forwards: this revision **withdraws** the previously proposed `sdxl_clip_ops.py` custom `Linear.forward_comfy_cast_weights` override and does **not** preserve INT8 GEMM patches by wrapping global `ops.Linear` methods.
- Leave to ComfyUI core:
  - SDXL UNet Linear INT8 layers (583 layers, `int8_tensorwise` + `convrot:true`): loaded and executed by stock `mixed_precision_ops`.
  - SDXL embedded CLIP INT8 layers: loaded and executed by **stock** `mixed_precision_ops` selected via `sd1_clip.py` (`quantization_metadata`), once the loader supplies it and fixes CLIP-G key names locally (S-1).
- Keep (only what stock ComfyUI cannot do for SDXL):
  - UNet 4D Conv2d INT8 layers (7 layers in `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors`): stock `MixedPrecisionOps` has no quantized `Conv2d` (`ops.py` L689 / L942), so a **local** `Conv2d` is injected only into the `custom_operations` class passed for this load (S-3). Never touch global `comfy.ops.mixed_precision_ops`.
  - The minimal loader plumbing for embedded CLIP: non-`None` `te_model_options["quantization_metadata"]` plus a **local dict key rename** for CLIP-G's 63 `.comfy_quant` / `.weight_scale` entries (S-1). No `te_model_options["custom_operations"]` and no custom `Linear` class are needed.
- Side features (SDXL CUDA Graph executor, pooled-rotate, low-rank LoRA residuals): **not** INT8 decoding paths.
  - Global monkey-patches used to achieve them (`LowVramPatch` patch, `ModelPatcherDynamic.load` patch, `mm.load_models_gpu` patch, `comfy_kitchen` handler wrappers, log wrappers) are removed from the SDXL path and must not be installed by SDXL loading.
  - Instance-scoped features may only remain if they write zero global symbols and are verified not to change non-SDXL models (see S-4 / Gate A); pooled-rotate, which depends on overriding `Linear` execution, is dropped in favor of stock ops.

### Why SDXL needs only minimal local handling (verified facts)
- UNet Linear (583 quantized layers): handled by stock `mixed_precision_ops.Linear` (dequant+unrotate + FP `F.linear` per §0.1 item 1).
- Embedded CLIP (CLIP-L 70 + CLIP-G 63 = 133 layers, **not** 133 in CLIP-G alone): stock `mixed_precision_ops` works once `te_model_options["quantization_metadata"]` is supplied and CLIP-G's 63 key names are aligned locally (§0.1 item 2).
- UNet 4D Conv2d INT8 (7 layers): genuinely unsupported by stock `MixedPrecisionOps` (`ops.py` L689/L942); keep locally via `custom_operations` only (S-3).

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

### S-1: Embedded CLIP — stock `mixed_precision_ops` via `te_model_options["quantization_metadata"]` (no new ops file, no custom Linear)

**Withdrawn from the previous revision**: do **not** create `nodes/sdxl_convrot_int8/sdxl_clip_ops.py`, do **not** write a custom `Linear.forward_comfy_cast_weights`, do **not** keep `patches/clip_int8_gemm/arm.py`. Stock `mixed_precision_ops` (chosen via `quantization_metadata`) already loads `.comfy_quant` and un-rotates weights on dequantize (`int8.py` L194-197).

In the SDXL INT8 branch of `load_checkpoint_sdxl_hswq_weight_dtype` (`patches/comfy_quant_int8.py` L3678+):
1. Pass `te_model_options = {"quantization_metadata": {"mixed_ops": True}}` to `comfy.sd.load_state_dict_guess_config` (`sd.py` L2528 passes `te_model_options` into `CLIP`).
   - Do **not** pass `te_model_options["custom_operations"]`. Because `custom_operations` is None and `quantization_metadata` is non-None, `SDClipModel` (`sd1_clip.py` L113-115) calls **stock** `comfy.ops.mixed_precision_ops(quant_config, dtype, full_precision_mm=True)` and logs `Using MixedPrecisionOps for text encoder`.
   - Each quantized `Linear` layer then runs `_load_quantized_module` (`ops.py` L1608-1609, L1409-1454): it reads that layer's `.comfy_quant` JSON, applies `format` (`int8_tensorwise`) and `convrot` / `convrot_groupsize`, and on forward runs `weight.dequantize()` (un-rotating via `dequantize_int8_convrot_weight_dtype`) followed by FP `F.linear`.
2. Local CLIP-G key normalization on `sd` **before** `load_state_dict_guess_config` (pure dict rename, no wrapping of any function):
   - Call a pure helper `remap_sdxl_clipg_companion_keys(sd)` that renames only `conditioner.embedders.1.*.comfy_quant` and `conditioner.embedders.1.*.weight_scale` keys from `conditioner.embedders.1.model.transformer.resblocks.<...>` to `conditioner.embedders.1.model.transformer.text_model.encoder.layers.<...>` (same key naming that `SDXL.process_clip_state_dict` L253 + `clip_text_transformers_convert` produces for weights). Confirm exact mapping against `_remap_clipg_companion_keys` (`sdxl_clip_quant.py` L228-261).
   - Leave CLIP-L (`conditioner.embedders.0.transformer.text_model.*`) untouched (70 layers; stock prefix replacement handles them).
3. `complete_clip_text_projection(clip)` (`sdxl_clip_quant.py` L187-220) is still needed for the missing `clip_l.transformer.text_projection.weight` parameter. It touches **only** the passed `clip` instance's parameters (verify it does no global patching before calling it — Phase 0 read check).
4. Removals for embedded CLIP (global side effects eliminated completely):
   - Remove `__init__.py` L170-181 import-time `_enable_int8_gemm_for_clip_text` call and `patches/clip_int8_gemm/` (`arm.py` / `__init__.py`), which monkey-patch global `Linear` methods.
   - Remove `arm_sdxl_clip_quant_metadata` / `disarm_sdxl_clip_quant_metadata` (`sdxl_clip_quant.py` L263-333) and their call at `patches/comfy_quant_int8.py` L3723 (these wrapped global `comfy.sd.load_state_dict_guess_config`).
   - Keep `nodes/sdxl_convrot_int8/sdxl_clip_quant.py` only as a pure helper module (pure key remap + `complete_clip_text_projection` + pure collectors).


### S-2: SDXL loader local load sequence (no global patches, no global wrappers)

Inside `load_checkpoint_sdxl_hswq_weight_dtype` (`patches/comfy_quant_int8.py` L3678-3759), in the `is_int8` branch:

**Remove calls to**:
- `_clear_zimage_parity_contamination_for_sdxl()` (L3711 — Z-Image global-op peel, not SDXL's business; see item 5 in baseline).
- `apply_comfy_quant_int8_patches()` (L3716 — installs global wrappers listed below).
- `arm_sdxl_clip_quant_metadata()` (L3723 — global `load_state_dict_guess_config` wrapper).
- `_int8_quant_conv_scope()` context (L3733 — global TLS flag feeding `mixed_precision_ops_force_conv`).
- Module-global patches installed at import by `__init__.py` that affect SDXL or others are removed in S-4 / §4 order (never relied on).

**Steps** (all state is local to this call):
1. Read checkpoint locally with the **unwrapped** core `comfy.utils.load_torch_file(ckpt_path, return_metadata=True)` and `comfy.checkpoint_convert.convert_checkpoint(sd)` (`sd.py` L2373-2374 parity).
2. Do **not** pre-run `convert_old_quants` on the whole checkpoint: the file already embeds all 723 `.comfy_quant` tensors as `U8` JSON bytes (header-verified, identical key set to metadata `layers`). When `model_options["custom_operations"]` is non-None (set in step 4), `load_state_dict_guess_config` skips its internal `convert_old_quants` call (`sd.py` L2452-2454).
3. Apply local CLIP-G `.comfy_quant` / `.weight_scale` rename (S-1 step 2) on `sd`. Also verify UNet `.comfy_quant` keys (`model.diffusion_model.*.comfy_quant`, 590 = 723 − 133) are all `uint8` with JSON containing `"format": "int8_tensorwise"` (read-only sanity check in Python before passing to core; raise on mismatch rather than producing black images).
4. Build `unet_ops` = a **freshly created** `core_mp(quant_config={}, compute_dtype=compute_dtype, full_precision_mm=False, disabled=...)` class object with only `unet_ops.Conv2d` replaced (S-3). Never pass an unwrapped shared class instance across models if any class attribute would be mutated.
   - Set `model_options = {"custom_operations": unet_ops}`.
   - Compute `compute_dtype` (`manual_cast_dtype`) with the exact core formula (`sd.py` L2464-2480): `model_config = comfy.model_detection.model_config_from_unet(sd, diffusion_model_prefix, metadata=metadata)`; if `model_config.quant_config is not None` set `weight_dtype = None`; `unet_dtype = comfy.model_management.unet_dtype(model_params=parameters, supported_dtypes=list(model_config.supported_inference_dtypes), weight_dtype=weight_dtype)`; `manual_cast_dtype = comfy.model_management.unet_manual_cast(None, load_device, model_config.supported_inference_dtypes)`; pass `unet_dtype`/`manual_cast_dtype` consistently (note `load_state_dict_guess_config` re-applies `model_config.set_inference_dtype` at L2480 using `model_options["dtype"]` if set — check that `model_options["dtype"]` or default matches `unet_dtype`, otherwise set `model_options["dtype"] = unet_dtype` explicitly so `compute_dtype` inside `unet_ops` is not `None` or mismatched). **Important detail to verify**: if `manual_cast_dtype` computed before `load_state_dict_guess_config` differs from what L2477 computes (L2477 runs `unet_manual_cast(None, ...)` again and should return the same value), verify in Phase 0.
   - For UNet `Linear` layers inside `unet_ops`, keep them as the **unmodified** `core_mp(...).Linear` class (stock `forward_comfy_cast_weights`, stock LoRA handling via `weight_function`). Do not override `Linear` methods.
5. `te_model_options = {"quantization_metadata": {"mixed_ops": True}}` (S-1).
6. Call `out = comfy.sd.load_state_dict_guess_config(sd, output_vae=False, output_clip=True, output_clipvision=False, embedding_directory=folder_paths.get_folder_paths("embeddings"), output_model=True, model_options=model_options, te_model_options=te_model_options, metadata=metadata, disable_dynamic=False)`. VAE is loaded separately by the user's `VAELoader` (or `SDXL Checkpoint` VAE path only when VAE keys exist) — the SDXL HSWQ loader returns `(MODEL, CLIP)` per its node signature (`HSWQCheckpointLoader` outputs `["MODEL", "CLIP"]`).
7. Register `cached_patcher_init` so `clone(disable_dynamic=True)` / `deepclone_multigpu` keep `custom_operations` (core call sites `model_patcher.py` L441 and L523):
   - Define `_sdxl_reload_from_ckpt(ckpt_name, disable_dynamic=False)` running steps 1-9 and returning `(model_patcher, clip, None, None)`.
   - `out[0].cached_patcher_init = (_sdxl_reload_from_ckpt, (ckpt_name,), 0)`
   - `out[1].patcher.cached_patcher_init = (_sdxl_reload_from_ckpt, (ckpt_name,), 1)`
8. Call `complete_clip_text_projection(out[1])` directly on the returned `clip`.
9. Keep `summarize_int8_lora_capability(model)` and SDXL CUDA Graph arm (L3743-3758) **only if** they touch no global symbols (read-check `_load_sdxl_convrot_fast()._arm_sdxl_cudagraph` / `arm_sdxl_convrot_fast` before keeping — Phase 0). If SDXL CUDA Graph executor monkey-patches shared sampler/model functions, it must be scoped or removed.
10. Never route SDXL INT8 into `UNETLoader` (stock `UNETLoader` `weight_dtype` dropdown only has `default`/`fp8_e4m3fn`/`fp8_e4m3fn_fast`/`fp8_e5m2` per MCP `/object_info`; `int8_tensorwise` is only on HSWQ `HSWQFP8E4M3UNetLoader`).


### S-3: UNet Conv2d via local `custom_operations` only (zero global `mixed_precision_ops` patching)

New self-contained file `nodes/sdxl_convrot_int8/sdxl_conv2d_ops.py` (loaded via spec-from-path without `sys.modules` mutation, same pattern as `_load_sdxl_clip_quant`):

- Builds `unet_ops` by calling the **unwrapped** stock `comfy.ops.mixed_precision_ops` (never `ops.mixed_precision_ops` after global patches, since global patches are removed) and attaching a quantized `Conv2d` class **only to that returned class object** (`unet_ops.Conv2d = ...`).
- `Linear` on `unet_ops` is left **100% untouched** (`unet_ops.Linear` is the stock `MixedPrecisionOps.Linear`).
- The attached `Conv2d` implementation:
  - Subclasses `unet_ops.Conv2d` (which is `manual_cast.Conv2d` / `disable_weight_init.Conv2d`) and overrides `_load_from_state_dict` to call the **stock** `comfy.ops._load_quantized_module` (`ops.py` L1378) when `f"{prefix}comfy_quant"` is in `state_dict`, falling back to `super()._load_from_state_dict` when no `.comfy_quant` key is present (so the 44 FP16 protected 4D convs in `waiIllustriousSDXL_v170` load normally as FP16 conv layers).
  - Forward: when the layer was loaded with a `QuantizedTensor` (`TensorWiseINT8Layout`) weight and has no LoRA `weight_function`, dequantize via `weight.dequantize()` (which un-rotates ConvRot per `int8.py` L194-197) and run `torch.nn.functional.conv2d` with cast bias, using `CastBiasWeightContext` with `offloadable=True` so CPU offload / lowvram still works; when `weight` is not a `QuantizedTensor` or LoRA functions are attached, delegate to `super().forward_comfy_cast_weights` so stock cast/LoRA paths work.
  - Note on ConvRot 4D dequant: verify in Phase 0 that `dequantize_int8_convrot_weight_dtype` handles 4D (Conv2d `[out, in, kh, kw]`) weights or flattens `[out, in*kh*kw]` rows (`int8.py` L139-143 notes ConvRot requires `is_weight` and `per_channel`; check shape handling of 4D `qdata` in `comfy_kitchen` before relying on it). If stock `dequantize` only accepts 2D, reshape `[out, -1]` for rotation inverse and reshape back, matching how Conv2d was quantized (verify how the pack quantized 4D weights, in Phase 0 — do not assume).
  - LoRA on quantized Conv2d weights: if `len(self.weight_function) > 0`, dequantize (un-rotated) weight is fed through `weight_function` so LoRA patches apply on FP weights (verify `CastBiasWeightContext` behavior with `QuantizedTensor` + LoRA in Phase 0).

**Removed entirely from the Conv2d path**:
- `_patch_ops_decode_and_conv` (`patches/comfy_quant_int8.py` L1235-1369): no global `ops.mixed_precision_ops` replacement (`mixed_precision_ops_force_conv` L1323-1368 deleted), no global `ops._load_quantized_module` replacement, no global `ops._decode_comfy_quant_conf` override (unless `_normalize_comfy_quant_tensor` is proven needed — pack `.comfy_quant` tensors are already `U8` with clean JSON, so stock `_load_quantized_module` consumes them without normalization; prove in Gate A/B).
- `_int8_quant_conv_tls` / `_int8_quant_conv_scope` / `_should_inject_int8_conv` (L693-716): delete for SDXL (SD1.5 in `nodes/sd1.5 int8/` has its own file and is untouched).
- `_patch_checkpoint_loader_simple_int8_scope` (L719-764): delete (it wraps global `sd.load_checkpoint_guess_config` and scans checkpoint keys with `safe_open` on every stock checkpoint load). Stock `CheckpointLoaderSimple` on an SDXL ConvRot INT8 file is **not** expected to run INT8 Conv2d without core support — document this explicitly instead of monkey-patching stock loaders.

### S-4: Remove SDXL dependence on global wrappers and kitchen / LowVram / LoRA-bake patches

- Remove from `load_checkpoint_sdxl_hswq_weight_dtype` every path that leads into `apply_comfy_quant_int8_patches()` (`patches/comfy_quant_int8.py` L3375-3422).
- For SDXL loads, the following global wrappers must never be armed: the five log wrappers (L1794, L1952, L1994, L2028, L2055), `_patch_lowvram_patch_float_intermediate` (L1372), `_patch_model_patcher_dynamic_int8_lora_bake` (L1578), `_patch_load_models_gpu_int8_nunchaku_handoff` (L1722 — Nunchaku SVDQ-specific anyway), `_patch_controllora_int8_dequant` (L2803 — verify ControlLora use; if needed by other families keep only their scoped path), `_patch_convert_old_quants` (L628 — embedded `.comfy_quant` is already `U8` dict JSON, so stock `convert_old_quants` is not needed for these files).
- `_patch_comfy_kitchen_int8_gemm_fallback` (L2226-2588, currently also armed unconditionally in `__init__.py` L147-154 and L739) and `_patch_comfy_kitchen_rms_rope_fallback` (L2591): verify in Phase 0 which non-SDXL families call them (Z-Image/Krea2/Qwen DiT models may call `rms_rope` or kitchen int8 paths on unaligned dims). Never silently keep them for SDXL; remove SDXL's reliance on them and keep shared handlers only behind measured per-family gates (Gate D).
- `__init__.py` L170-181 (`_enable_int8_gemm_for_clip_text` at import): delete, along with `patches/clip_int8_gemm/`.

### S-5: Log-only wrappers (not part of SDXL)

- None of the 5 log wrappers are permitted in the SDXL load path or armed by it. Their global removal for all families is done only after confirming Gate D on non-SDXL families (so this plan does not silently change non-SDXL log behavior without an explicit check).
- Verification runs must not hide warnings/errors: log filters / suppressions are forbidden; real error strings and codes are reported verbatim.


## 3. Verification Plan (Gates)

Gates run only after implementation (currently 0 gates run for this plan). Every gate runs on the real live ComfyUI runtime; no synthetic test harness substitutes. Because live `vae_decode_none_guard` currently masks VAE failures into black images, **any `[HSWQ None-guard]` line in logs is an automatic FAIL** even if the run reports `success`.

### Gate A: Separation (globals unchanged across SDXL load)
Capture object identities and constants before and after loading and running SDXL ConvRot INT8 via HSWQ Checkpoint Loader:
- `comfy.ops.mixed_precision_ops` (function `is` identity — never replaced with `mixed_precision_ops_force_conv`).
- `comfy.ops._load_quantized_module` and `comfy.ops._decode_comfy_quant_conf` (`is` identity unchanged).
- `comfy.sd.load_state_dict_guess_config` and `comfy.sd.load_checkpoint_guess_config` (`is` identity unchanged — proves `arm_sdxl_clip_quant_metadata` and `_patch_checkpoint_loader_simple_int8_scope` are not installed).
- `comfy.utils.convert_old_quants` (`is` identity unchanged — `_patch_convert_old_quants` not installed for SDXL scope; if removed globally verify other families pass their own gates).
- `comfy.utils.load_torch_file`, `folder_paths.get_full_path`, `folder_paths.get_full_path_or_raise`, `nodes.LoraLoader.load_lora` (identity unchanged — 5 log wrappers gone).
- `comfy.model_patcher.LowVramPatch`, `ModelPatcherDynamic.load`, `model_management.load_models_gpu` (identity unchanged).
- `comfy_kitchen` linear handler override (`_patch_comfy_kitchen_int8_gemm_fallback`) not armed by SDXL load.
- Non-SDXL identity check: after an SDXL load, run a non-ConvRot model (Krea2 or SDXL FP16 `waiIllustriousSDXL_v170.safetensors` via stock `CheckpointLoaderSimple`) and verify normal output and zero HSWQ ConvRot scope flags active.

### Gate B: SDXL embedded CLIP + UNet weights actually loaded and consumed by stock ops
Log and history checks (not image-guessing):
1. Log contains `Using MixedPrecisionOps for text encoder` (`sd1_clip.py` L115) and `Using mixed precision operations` (`ops.py` L2027).
2. Zero `unet unexpected:` entries ending in `.comfy_quant` and zero `clip` unexpected `.comfy_quant` / `weight_scale` keys. Also check `unet missing:` does not list 583 quantized Linear `.weight` keys (stock `Linear._load_from_state_dict` sets quantized weight via `QuantizedTensor`; verify `weight` is `QuantizedTensor` with `_params.convrot == True` on sampled Linear modules and on all 7 quantized Conv2d modules in SDXL model inspection via MCP node or load path — verified by inspection method permitted by Owner at that time).
3. Embedded CLIP encode runs without `RuntimeError`, `NaN`/`Inf` tensors, or `quant_config` errors. Prompt text produces non-empty conditioning tensors (checked via ComfyUI node execution, not hand-made scripts).
4. Un-rotation sanity: compare SDXL INT8 output against FP16 `waiIllustriousSDXL_v170.safetensors` only using the 25-seed trajectory gate below (no PSNR/MSE/dB quality claims).

### Gate C: Quality — 25-seed trajectory gate + visual check + runtime cost report
- Protocol: 25-seed trajectory comparison (`per-step latent cosine`), following `hswq/benchmark/` SDXL trajectory comparator default protocol at the standard resolution/step count of that comparator (do **not** reduce resolution or steps to save VRAM/time).
- Pass condition: **mean final cosine ≥ 0.95 AND 0/25 bifurcated**.
- Direct visual confirmation of the **VAE-decoded final images** (actually view the images; never trust `status=success` or `vae_decode_none_guard` output).
- Also record wall time (`Prompt executed in ...`) for FP16 baseline and for the revised core-ops INT8 SDXL so the cost of losing HSWQ's custom Linear INT8 GEMM is reported as **measured numbers**, not assumed.

### Gate D: Other families unaffected
- SD1.5 (`nodes/sd1.5 int8/`): 1 byte unchanged (`git diff` empty for that directory) and existing SD1.5 runtime check passes.
- Special hybrids: Z-Image hybrid ConvRot NVFP4 (`weight_dtype="Z Image ConvRot NVFP4"` on `HSWQFP8E4M3UNetLoader`), Qwen hybrid ConvRot W4A8 (`weight_dtype="QwenImage ConvRot W4A8"`), and Flux1 ConvRot W4A8 (`weight_dtype="Flux1 ConvRot W4A8"`) load via their designated loader options (MCP `/object_info` verified these exact dropdown values exist) and run without touching SDXL code paths. Z-Image hybrid ConvRot NVFP4 is TC-only by design: the `use_tc=False` parity path is not assumed and no parity test is required. Note explicitly: since SDXL no longer calls `_clear_zimage_parity_contamination_for_sdxl`, run both orders: SDXL → Z-Image hybrid → SDXL, and Z-Image hybrid → SDXL. If Z-Image's own global pollution breaks the second order, record it as a **Z-Image-side defect** (separate issue, not hidden with an SDXL peel).
- Krea2 and MOSS ConvRot INT8: load and run unchanged to confirm removal of `_patch_checkpoint_loader_simple_int8_scope` / `_patch_ops_decode_and_conv` / `_patch_comfy_kitchen_int8_gemm_fallback` did not regress families that previously piggy-backed on global wrappers. **This regression check is mandatory before removing shared apply functions.**

### Gate E: Hygiene
- Repo diff touches only the intended files; `nodes/sd1.5 int8/` untouched.
- Repo `.md` and code in English only (0 kana), 0 machine absolute paths (drive-letter or home-directory paths), LF-only (CRLF 0), `git diff --check` clean, 0 untracked leftovers / `.bak` / `__pycache__` in repo, no temp scripts left on disk.


## 4. Implementation Order (nothing applied until Owner orders code changes)

Plan-only document; no code is modified by this plan.

- Phase 0 (read-only checks before any edit; do not guess):
  1. Read `complete_clip_text_projection` / `_complete_sdxl_clip_optional_params` and confirm it mutates only the passed `clip` object.
  2. Read `_arm_sdxl_cudagraph` / `arm_sdxl_convrot_fast` (`nodes/sdxl_convrot_int8/sdxl_convrot_fast.py`) and confirm whether it monkey-patches global sampler/model functions or only attaches to the passed model instance.
  3. Read `comfy_kitchen` `dequantize_int8_convrot_weight_dtype` and `comfy/utils.py` `_load_quantized_module` scale parameter names (`weight_scale` key consumption) for 4D Conv2d ConvRot weights, confirming 4D un-rotation handling and `_disabled_formats` values (`comfy.ops.get_disabled_quant_formats(load_device)` on this machine's `Native ops` list from MCP logs showed `int8_tensorwise` in native ops — `Native ops: w5a8_int8, float8_e4m3fn, float8_e5m2, convrot_w4a4, nvfp4, int8_tensorwise, w3a8_int8, asym_w4a8_int8, mxfp8, w6a8_int8` — so `int8_tensorwise` is not disabled on this GPU).
  4. Trace the `unet unexpected` `model.diffusion_model...comfy_quant` keys from the 20:09:04 run (code trace only, or under Owner's explicit permission to run via MCP with `vae_decode_none_guard` not masking errors) and find which line produced keys with `model.diffusion_model.` prefix in `unexpected`. **Must be root-caused before Gate B is declared passed.**
- Phase 1: Land S-1 + S-2 + S-3 behind `load_checkpoint_sdxl_hswq_weight_dtype` without calling `apply_comfy_quant_int8_patches()` or `arm_sdxl_clip_quant_metadata()` and remove `_clear_zimage_parity_contamination_for_sdxl()` from SDXL branch. Remove `__init__.py` import-time `_enable_int8_gemm_for_clip_text` (`patches/clip_int8_gemm/`).
- Phase 2: Stop importing/installing SDXL-triggered global wrappers from the SDXL path (`_patch_ops_decode_and_conv` for SDXL, `_patch_checkpoint_loader_simple_int8_scope` for SDXL, 5 log wrappers, `LowVramPatch` / `ModelPatcherDynamic.load` / `mm.load_models_gpu` patches from SDXL branch). Remove `_patch_comfy_kitchen_int8_gemm_fallback` global registration at import (`__init__.py` L147-154 and L739) only after checking non-SDXL families that relied on it (G2 risk — keep scoped to non-Linear families if they still need it and verify by test).
- Phase 3: Live sync by file copy only (no `git pull`, no moving git refs on live).
- Phase 4: Run Gates A–E on the restarted live instance under Owner's direction. Do not push without Owner's explicit `push` instruction.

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

---

## 7. Addendum (2026-12-28): Source-verified corrections, omitted global wrappers, and mandatory MCP-only test protocol

This addendum supersedes conflicting statements in the sections above (earlier text is left unmodified for history). Nothing here is implemented. Items marked "source read" were verified by reading the named source lines in this repository, ComfyUI 0.50.0, or comfy_kitchen 0.2.45; items marked "header measured" were read from the safetensors header of `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors`. Runtime behavior is not claimed as measured unless stated.

### 7.0 Mandatory test protocol (Owner rule, 2026-12-28) - ComfyUI MCP on the production environment only

1. **All runtime tests, verification gates (Gates A-E and Phase 0 runtime measurements), and reproductions must run on the production ComfyUI instance through ComfyUI MCP (`source_comfyui_*` tools).**
2. **Self-made test scripts, simplified replacement scripts, standalone `python_embeded` tensor probes, and synthetic test harnesses must NOT be used as a substitute for production verification.**
3. Static source reading and reading safetensors headers are allowed only for static analysis. Results from them must be labeled "source read" or "header measured", never "tested on runtime"; any runtime consequence derived from them remains **unmeasured** until confirmed on the production instance through ComfyUI MCP.
4. Test prompts are injected only through ComfyUI MCP. Live `custom_nodes` sync, when ordered, is file copy only (never moving live git refs).

### 7.1 Correction to S-3 (4D Conv2d forward formula - the previous formula is invalid)

- **Header measured**: the 7 quantized 4D Conv2d weights are stored as **4D `int8` tensors** (e.g. `[1280, 1280, 3, 3]`) with `weight_scale` of shape `[out, 1, 1, 1]` and `.comfy_quant` containing `convrot: true`, `convrot_groupsize: 256`.
- **Why `weight.dequantize()` as written in S-3 fails (source read)**: when `params.convrot` is True, `TensorWiseINT8Layout.dequantize` calls `torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype` (`comfy_kitchen/tensor/int8.py` L194-197), and the CUDA backend raises `ValueError("ConvRot INT8 weight dequantization expects a 2D q tensor")` for `q.dim() != 2` (`comfy_kitchen/backends/cuda/__init__.py` L1870-1871). Note also that `_patch_comfy_kitchen_int8_gemm_fallback` currently overwrites `TensorWiseINT8Layout.dequantize` with HSWQ's `_safe_dequantize` (`patches/comfy_quant_int8.py` L2540), which is itself a global patch that S-3/S-4 removes or scopes out.
- **Why `[out, -1]` reshape is also wrong (source read)**: Conv2d ConvRot rotation is along `in_channels`, not along `in_channels * kh * kw`. In `nodes/native_convert_int8.py` L144-153 (`rotate_weight_conv2d`), weight `(O, I, kH, kW)` is permuted to `(O, kH, kW, I)` so Hadamard groups run over `in_channels`. Flattening spatial kernel positions into the row dimension rotates a different basis.
- **How legacy Conv2d actually ran (source read)**: `_arm_hswq_conv2d_convrot` (`patches/comfy_quant_int8.py` L960-998) rewrites `params.convrot` to `False` so dequant is `q * scale` only (weight remains in the rotated basis). Forward then rotates the **activation** along NCHW channels with `rotate_activation_nchw` (`patches/comfy_quant_int8.py` L1118-1122 -> `nodes/native_convert_int8.py` L183-192) and runs `conv2d` (`_conv_forward` handling non-zero `padding_mode`).
- **Replacement design for S-3 (choose and state explicitly before coding)**:
  - **Option A (preserve legacy arithmetic)**: dequantize with `convrot=False` (`q * scale` on the float side, no 2D ConvRot kernel), apply channel-wise NCHW activation rotation (self-contained, no shared-global writes), then `conv2d`. Because external LoRA deltas live in the original basis, a `weight_function` cannot be applied directly to a rotated-basis weight; when `weight_function` is non-empty on that layer, use Option B for that layer.
  - **Option B (un-rotate weights into the original basis, no activation rotation)**: un-rotate dequantized weights along `in_channels` (`unrotate_weight_conv2d` equivalent: permute to `(O, kH, kW, I)`, multiply by `H` per group, permute back) and apply `weight_function` (LoRA) on those original-basis FP weights, then `conv2d` on the un-rotated input. **Note (unmeasured)**: running on un-rotated activations removes the activation rotation legacy Option A had, so rounding correlation can differ; verify through ComfyUI MCP on production ComfyUI (Gate C 25-seed trajectory gate and LoRA A/B runs).
  - Neither option may call `_make_quantized_conv2d` via a fake ops namespace or touch `_lora_convert_logs` / `_lora_set_logs` / `_console` in `patches/comfy_quant_int8.py`.

### 7.2 Omitted global wrapper that re-arms `apply_comfy_quant_int8_patches()` on every `load_state_dict_guess_config` (SAM3 wrapper)

- **Source read**: `__init__.py` L161-168 calls `_patch_load_state_dict_guess_config_int8()` at import time, which replaces `comfy.sd.load_state_dict_guess_config` with `_safe_load_state_dict_guess_config` (`patches/comfy_quant_int8.py` L3234-3282).
- **`_safe_load_state_dict_guess_config` calls `apply_comfy_quant_int8_patches()` unconditionally at L3266, before checking `is_sam3` at L3269.** Non-SAM3 checkpoints only skip the SAM3 body at L3271 and delegate to the original function.
- Consequence: even after S-2 removes the direct `apply_comfy_quant_int8_patches()` call from the SDXL branch, step 6's call to `comfy.sd.load_state_dict_guess_config` triggers it again through this SAM3 wrapper. `ops.mixed_precision_ops` or `_load_quantized_module` read after that point are no longer guaranteed to be unwrapped stock functions.
- **Required addition to S-2 / S-4 / Phase 1**: change `_safe_load_state_dict_guess_config` so `apply_comfy_quant_int8_patches()` runs **only inside the `is_sam3` branch** (move the call below the SAM3 gate into the SAM3-only section). Include `patches/comfy_quant_int8.py` L3253-3282 in the intended diff scope and verify Gate A global identities before/after an SDXL load via ComfyUI MCP.

### 7.3 Correction to S-3 L192 and Gate D: `_int8_quant_conv_scope` is shared (do NOT delete the shared definitions)

- **Source read (grep)**: `_int8_quant_conv_tls` / `_int8_quant_conv_scope` / `_should_inject_int8_conv` (`patches/comfy_quant_int8.py` L696-716) are also used by non-SD1.5 code:
  - `nodes/hswq_load_convrot_int8_controlnet.py` L287/L289 and L321/L328
  - `nodes/hswq_model_patch_loader.py` L343/L357
  - `nodes/sdxl_convrot_nvfp4/comfy_quant_nvfp4.py` L401/L424
  - `nodes/zimage_convrot_nvfp4/load_unet.py` L259/L317
  - `patches/comfy_quant_int8.py` itself at L3641 (`load_unet_hswq_weight_dtype` INT8 path) and L759 (`_patch_checkpoint_loader_simple_int8_scope`).
- Deleting L696-716 breaks those call sites with ImportError / NameError.
- **Correction**: remove `with _int8_quant_conv_scope():` **from the SDXL loader path only** (L3733), and keep the shared definitions intact so non-SDXL loads see `_int8_quant_conv_tls.active` unchanged.
- **Gate D addition (mandatory)**: run regression checks through ComfyUI MCP on production ComfyUI for **ConvRot INT8 ControlNet (`hswq_load_convrot_int8_controlnet.py`), Model Patch loader (`hswq_model_patch_loader.py`), and SDXL ConvRot NVFP4 (`nodes/sdxl_convrot_nvfp4/`)** in addition to the families already listed, confirming they load and run with unchanged behavior.

### 7.4 Correction to S-2 step 7 (`cached_patcher_init` return type)

- **Source read**: `comfy/model_patcher.py` `clone` (L441-444) runs `temp_model_patcher = self.cached_patcher_init[0](*self.cached_patcher_init[1], disable_dynamic=True)` and then `temp_model_patcher[self.cached_patcher_init[2]]`, calling `.get_clone_model_override()` on it. `deepclone_multigpu` (L523-531) likewise indexes `self.cached_patcher_init[2]` and reads `.model`.
- The previously written `(model_patcher, clip, None, None)` with index `1` yields a `CLIP` wrapper, which has neither `.model` nor `.get_clone_model_override()`, causing `AttributeError`.
- **Correction**:
  - Model patcher: register a factory that returns the **`ModelPatcher`** (and handle the `disable_dynamic=True` keyword that core passes at `model_patcher.py` L441).
  - CLIP patcher: mirror stock `load_checkpoint_clip_patcher` (`comfy/sd.py` L2391-2405) and register `(func, args)` **without an index** whose return value is **`clip.patcher`** (a `ModelPatcher`). Never return a `CLIP` wrapper object where a `ModelPatcher` is expected.

### 7.5 Correction to S-1 item 3 / S-2 step 8 (`complete_clip_text_projection` does not exist)

- **Source read**: `complete_clip_text_projection` does not exist anywhere in the repository. The existing helper is `_complete_sdxl_clip_optional_params(out)` in `nodes/sdxl_convrot_int8/sdxl_clip_quant.py` L170-203.
- It takes the **loader output tuple `out`**, checks `isinstance(out, (tuple, list))` first, extracts `out[1]` (the `CLIP`), and swallows exceptions with `logger.warning`. Passing a `CLIP` object as written in S-1/S-2 makes `isinstance(out, (tuple, list))` False, so the function returns immediately and **does nothing**.
- **Correction**: either pass the 4-tuple `out` returned by `load_state_dict_guess_config`, or write a pure SDXL-local helper that takes `clip` and fills a missing `clip_l.transformer.text_projection.weight` with zeros of shape `(hidden, hidden)` (L187-199 logic) **without a silent `except Exception: pass`**. Keep its scope strictly to the passed `clip` instance (Phase 0 read check).

### 7.6 Correction to S-4 / S-5: the "5 log-only wrappers" are not log-only

- **Source read**: `_patch_load_lora_key_counts` (`patches/comfy_quant_int8.py` L2055-2153) replaces `comfy.lora.load_lora` with `load_lora_counted`, which **re-implements the entire `patch_dict` construction instead of delegating to the original function**.
- Compared with core `comfy/lora.py` L41-104, `load_lora_counted` **omits the `.config` key loop** present at `comfy/lora.py` L94-97 (`if key.endswith(".config"): patch_dict[key] = ("config", (lora[key],))`) and hardcodes `"{}.bias".format(to_load[x][:-len(".weight")])` instead of core `bias_key(...)`.
- `_patch_model_patcher_lora_logs` (`patches/comfy_quant_int8.py` L1805+) also calls `mp.get_key_weight(self.model, key)` and mutates `_lora_patcher_stats` / `_lora_bake_by_key` on every call.
- Consequence: these wrappers can change LoRA loading behavior for any family while armed globally, not just log lines. In Gate D, verify LoRA loading behavior (including `.config`-keyed LoRA files if applicable) through ComfyUI MCP on production ComfyUI.

### 7.7 Corrections to Gate A identity list and global-patch enumeration

1. **`LowVramPatch` comparison target**: `_patch_lowvram_patch_float_intermediate` assigns `LowVramPatch.__call__ = __call__` (`patches/comfy_quant_int8.py` L1426). Checking `LowVramPatch` class identity never detects this. Check `comfy.model_patcher.LowVramPatch.__call__` (`is` identity).
2. **Missing wrapper targets to add to Gate A**:
   - `comfy.model_patcher.ModelPatcher.patch_weight_to_device` (`_patch_model_patcher_lora_logs`)
   - `comfy.lora.load_lora` and `comfy.sd.load_lora_for_models` (`_patch_load_lora_key_counts`); Gate A previously listed only `nodes.LoraLoader.load_lora`
   - `TensorWiseINT8Layout.dequantize` and `TensorWiseINT8Layout.dequantize_embedding` (`__func__` identity), and `_LAYOUT_DISPATCH_TABLE` entries for `torch.ops.aten.linear.default`, `torch.ops.aten.mm.default`, `torch.ops.aten.addmm.default` for `TensorWiseINT8Layout` (`patches/comfy_quant_int8.py` L2540, L2566, L2571-2573), all installed by `_patch_comfy_kitchen_int8_gemm_fallback`.
3. **Additional `comfy_kitchen` fallback call site omitted in S-4**: `install_int8_option_dispatch()` itself calls `_patch_comfy_kitchen_rms_rope_fallback()` and `_patch_comfy_kitchen_int8_gemm_fallback()` unconditionally at `patches/comfy_quant_int8.py` L3850-3851 (in addition to `__init__.py` L738-739, which also calls `install_int8_option_dispatch` at L740). Account for all these entry points in Phase 1 / Phase 2.
4. **Additional import-time global patches in `__init__.py` (Gate A baseline context)**: `__init__.py` around L248-300 loads `zimage_fp8_torchcompile.py` from a sibling `ComfyUI-NunchakuFluxLoraStacker/patches` directory via file path and applies global patches to `lumina.modulate`, `lumina.apply_gate`, and `LoraDiff.calculate_weight`. These exist before SDXL loads; Gate A records their identity at baseline and verifies SDXL does not change them (it must not assert they are stock ComfyUI).
5. **`mm.load_models_gpu` is wrapped by multiple sources**: besides `_patch_load_models_gpu_int8_nunchaku_handoff`, it is wrapped by DisTorch2 (`distorch/distorch_2.py` L227, no restore path) and by Qwen W4A8, Flux1 W4A8, Krea2 and Z-Image bake modules. Gate A compares before/after the SDXL load and records which wrappers were already present at baseline.
6. **Deletion vs call sites (avoid NameError)**: `_patch_ops_decode_and_conv` and `_patch_checkpoint_loader_simple_int8_scope` are also called from `apply_comfy_quant_int8_patches` (L3389, L3395) and `_hswq_ensure_loader_scope_at_import` (L3918-3934, executed at module import at L3934). Do not delete only the function bodies; either keep the definitions (unused by SDXL) or remove/disable all their call sites together, after Gate D verifies other families via ComfyUI MCP.

### 7.8 Corrections to Gate B procedure and CLIP dtype risk (unmeasured)

- **CLIP unexpected keys are logged at DEBUG**: `comfy/sd.py` L309-310 logs `"clip unexpected"` with `logging.debug`, so an INFO-level ComfyUI run never prints them. To verify zero `clip` unexpected `.comfy_quant` / `.weight_scale` keys, enable DEBUG logging for that MCP run or verify via an Owner-approved ComfyUI MCP inspection path (never a hand-written tensor script).
- **CLIP `full_precision_mm=True` dtype consistency (unmeasured)**: `SDClipModel` builds `mixed_precision_ops(quant_config, dtype, full_precision_mm=True)` (`sd1_clip.py` L114), and a Linear with `_full_precision_mm=True` runs `weight.dequantize()` then `F.linear` (`ops.py` L1633-1635). `weight.dequantize()` returns dtype `params.orig_dtype` (set from `dtype` passed to `mixed_precision_ops`), while the CLIP patcher sets model compute dtype to float32 (`comfy/sd.py` L287 `set_model_compute_dtype(torch.float32)`). Whether `input.dtype` equals the dequantized weight dtype on every TE forward without a dtype-mismatch `RuntimeError` is **unmeasured by source reading**. Gate B must measure it through ComfyUI MCP on production ComfyUI (setting `te_model_options["dtype"]` explicitly and confirming the match).
- **`convrot_groupsize` is not uniform (header measured)**: 659 of the 723 `.comfy_quant` entries have `convrot_groupsize: 256` and **64 entries (all in UNet, e.g. `input_blocks.4.1.*`, none in CLIP) have `convrot_groupsize: 64`**. Implementation must read `convrot_groupsize` from each layer's `.comfy_quant` JSON (core `_load_quantized_module` already does, `ops.py` L1453-1455) and never hardcode 256 in local helpers.

### 7.9 `unet unexpected` keys with `model.diffusion_model.` prefix - source-traced explanation (runtime confirmation required via MCP)

- **Source read**: stock `UNETLoader` calls `comfy.sd.load_diffusion_model` -> `load_diffusion_model_state_dict` (`comfy/sd.py` L2544-2639).
  1. L2570: `convert_old_quants(sd, "", metadata=metadata)` writes `state_dict[f"{k}.comfy_quant"]` for every metadata layer key (`comfy/utils.py` L1526-1530). Metadata keys in this pack are `model.diffusion_model.*` (590 keys, header measured).
  2. L2574: strips `diffusion_model_prefix` (`model.diffusion_model.`) from `sd`.
  3. L2577-2578: because `custom_operations` is None, a **second `convert_old_quants(sd, "", metadata)`** runs and **re-inserts `model.diffusion_model.*.comfy_quant`** (metadata keys already contain `model.diffusion_model.`).
  4. L2635: `model.load_model_weights(new_sd, "", ...)` passes `unet_prefix=""`, so no prefix is stripped; `load_model_weights` (`comfy/model_base.py` L387-400) passes those keys to `load_state_dict` and logs them under `unet unexpected`.
- This explains the `model.diffusion_model.`-prefixed `unexpected` keys on the stock `UNETLoader` path by code trace (no production run was performed for this trace). Runtime confirmation is still required through ComfyUI MCP logs on the production instance before Gate B is declared passed. S-2's `load_state_dict_guess_config` path with non-None `custom_operations` skips L2454 `convert_old_quants`, so this duplicate insertion does not occur on the S-2 path.

### 7.10 Gate C comparator location

- `hswq/benchmark/` and a trajectory comparator script do **not** exist inside this repository (`ComfyUI-HSWQ-Loader-and-Tools/hswq/` contains only five helper modules). The trajectory comparator lives in the separate `hswq` repository (a different repository / scope). Before running Gate C, obtain the Owner's explicit permission and the exact script path and protocol parameters, and execute the production ComfyUI runs through ComfyUI MCP (no hand-written sampling scripts). Never reduce resolution or steps to save VRAM or time.

### 7.11 Updated Phase 0 read-only checklist additions (no code edits until Owner orders)

- Read `patches/comfy_quant_int8.py` L3253-3282 (SAM3 `load_state_dict_guess_config` wrapper) and include the `apply_comfy_quant_int8_patches()` scoping fix in Phase 1.
- Read `patches/comfy_quant_int8.py` L2085-2153 against `comfy/lora.py` L41-104 and record the LoRA loading difference (`.config` omission) in Gate D scope.
- Read `nodes/native_convert_int8.py` L144-192 for the exact Conv2d rotation basis and commit to Option A or Option B from 7.1 above before writing code.

---

## 8. Progress Addendum (2026-12-31): Current implementation and gate status

Following the same rule as Section 7, this addendum does **not** rewrite earlier text. Earlier status statements (`Status: Plan only` in the header, `currently 0 gates run for this plan` in Section 3, `Plan-only document; no code is modified` in Section 4, Section 6 Open Items, and the `unmeasured` notes in Section 7) are kept as historical records; **the status in this Section 8 supersedes them** where they differ.

Sources used for this status check: repository `git log` / `git diff` at HEAD `6a11570` (`main` = `origin/main`, working tree clean at the time of the check), the released v3.8.4 and v3.8.5 notes (`release/_release_v3.8.4_body_en.md`, `release/_release_v3.8.5_body_en.md`, `changelog.md`), and source reads of `patches/comfy_quant_int8.py`, `nodes/sdxl_convrot_int8/`, and ComfyUI core (`comfy/model_patcher.py`, `comfy/sd.py`, `comfy/sd1_clip.py`). Source reads and `git` checks below were done on 2026-12-31; **no new Gate runs were executed on 2026-12-31 for this addendum**. Line numbers cited below are for HEAD `6a11570`.

### 8.1 Summary status

- Current status of this plan: **Partially completed - Phase 2 core (SDXL ConvRot INT8 checkpoint-loader isolation) is implemented, released in v3.8.4, and present in live, but not every Gate item or shared-patch cleanup item in this plan is complete.**
- Implementation commits (all included in tag `v3.8.4`, an annotated tag pointing to commit `55dbb92`):
  - `a2ae562` (2026-12-28) Separate SDXL ConvRot INT8 loader from global patches with local 4D Conv2d ops.
  - `b2af3a2` (2026-12-28) Remove import-time INT8 patch installation and keep SDXL ops independent.
  - `ebdcad4` and `b5e16dc` (2026-12-28) Removed the retired SDXL ConvRot NVFP4 dispatch and the `nodes/sdxl_convrot_nvfp4/` directory.
  - `06d09cd` and `32f295d` (2026-12-28) Isolated Z-Image ConvRot NVFP4 loading into `zi_nvfp4_local_load_scope` and moved Z-Image LoRA bake to a per-instance `ON_LOAD` callback.
- `load_checkpoint_sdxl_hswq_weight_dtype` body is **unchanged since `b2af3a2`**: `git diff` of this function between `b2af3a2` and `6a11570` is 0 lines. Other parts of `patches/comfy_quant_int8.py` changed later (`b5e16dc`, `a0b1565`, `2a4adf1`, `5bbbe6c` for plain INT8 / Krea2 / UNet paths), so this plan's checkpoint path and the UNet loader path diverge.
- Live status (verified by file read on 2026-12-31):
  - `patches/comfy_quant_int8.py`, `__init__.py`, `nodes/sdxl_convrot_int8/sdxl_clip_quant.py` and `nodes/sdxl_convrot_int8/sdxl_conv2d_ops.py` in `custom_nodes/ComfyUI-HSWQ-Loader-and-Tools` match the repository in content after normalizing CRLF/LF (live files are CRLF, repository files are LF; raw byte SHA-256 differs only by line endings). (`sdxl_convrot_fast.py` was removed from both on 2026-12-31; see 8.4 item 1.)
  - `patches/clip_int8_gemm/` and `nodes/sdxl_convrot_nvfp4/` do not exist in live.
  - `nodes/sd1.5 int8/` has an empty `git diff` between plan base `a3fb825` and `6a11570` (0 bytes changed).
  - Current repository state (updated 2026-12-31 after Owner's push order): commit `25b2e9d0b8c630bcfcfcafcf9c8fb45c37ef08dc` (`Remove the leftover SDXL fast-path code from the UNet loader and update the plan status`) pushed to `origin/main` (`6a11570..25b2e9d main -> main`, regular non-force push, normal commit `gpg=N` without signature, tag `v3.8.7` unchanged). `git ls-remote origin refs/heads/main` = local HEAD = `25b2e9d0...`, working tree clean, GitHub blob SHAs match local `git hash-object`. Live files carry this content (live git HEAD left at `6a11570`, not moved).
  - Current running ComfyUI process: **PID 16948** (started in this session after Owner's earlier 15:05:58 process PID 43756 - which had pre-dated the code edit - was replaced with identical launch arguments and working directory once Owner confirmed tasks had finished and ordered MCP testing). This process has loaded the post-removal code. Post-removal runtime checks on PID 16948 are recorded in Gate B / Gate D below and in 8.4 item 1. Full Gates A-E (including Gate A `is` and Gate C 25-seed) were **not** re-run on PID 16948.

### 8.2 Phase status (numbering of Section 4)

- **Phase 0 (read-only checks): Partially completed.**
  1. `complete_clip_text_projection` (item 1): **Done (new pure helper).** `nodes/sdxl_convrot_int8/sdxl_clip_quant.py` now defines `complete_clip_text_projection(clip)`, which mutates only the passed `clip` instance and raises (`ValueError` / `RuntimeError`) instead of swallowing errors if `clip` or `clip_l` modules are missing. Note for 7.5: its inner `try ... except Exception: pass` remains only as a fallback for reading `emb.shape` / `emb.dtype` (defaulting to 768 / float16); the parameter fill itself is not wrapped in a silent except.
  2. `_arm_sdxl_cudagraph` / `arm_sdxl_convrot_fast` global side-effect audit (item 2): **Moot on all loader paths (code removed).** The implemented S-2 avoids the question on the checkpoint path by not calling either function (comment in `load_checkpoint_sdxl_hswq_weight_dtype`: `no pooled-rotate/CUDA graph arm`). The UNet loader SDXL arm block and its private module were removed on 2026-12-31 (see 8.4 item 1), so neither loader path calls them.
  3. 4D Conv2d dequantization / scale keys / `_disabled_formats` (item 3): **Resolved by design change (7.1 Option B implemented via a dedicated layout).** `nodes/sdxl_convrot_int8/sdxl_conv2d_ops.py` adds `_SDXLConvRot4DInt8Layout` (`SDXLConvRot4DInt8Layout`) subclassing `TensorWiseINT8Layout` without modifying `TensorWiseINT8Layout` itself, registered via `register_layout_class` under a new key. Its `dequantize` computes `q * scale` and un-rotates along `in_channels` in 4D (Hadamard `H`), returning original-basis FP weights, and `quantize` re-rotates with `H^T` and writes `scale` shaped `[O, 1, 1, 1]` so VBAR LoRA write-back is symmetric. `TensorWiseINT8Layout.dequantize` is never called on 4D weights. `SDXLQuantizedConv2d` uses stock `_load_quantized_module` and stock `CastBiasWeightContext` (`offloadable=True`) and applies `weight_function` on original-basis weights.
  4. `unet unexpected` `model.diffusion_model.` root cause (item 4): **Done (7.9 code trace + Gate B log measurement).** The duplicate `convert_old_quants` insertion on the stock `UNETLoader` path is explained in 7.9, and on the S-2 `load_state_dict_guess_config` path (non-None `custom_operations`) UNet `unet unexpected` `.comfy_quant` count measured **0** on production logs (Gate B record in v3.8.4 release notes).
- **Phase 1 (S-1 + S-2 + S-3 in `load_checkpoint_sdxl_hswq_weight_dtype`, remove `clip_int8_gemm`): Completed and released in v3.8.4 (`a2ae562`, `b2af3a2`).**
  - Implemented on `load_checkpoint_sdxl_hswq_weight_dtype` (`patches/comfy_quant_int8.py` L3844): local `load_torch_file` + `checkpoint_convert`, legacy-only local `convert_old_quants` (when no embedded `.comfy_quant` exists), local pure CLIP-G rename via `remap_sdxl_clipg_companion_keys` (126 keys moved on the tested pack = 63 CLIP-G `.comfy_quant` + 63 `.weight_scale`), uint8/JSON `int8_tensorwise` sanity check raising `RuntimeError` on bad tensors, local `unet_ops` from unwrapped stock `mixed_precision_ops` with only `Conv2d` replaced, `complete_clip_text_projection(clip)` on the returned instance, and local reload factories.
  - Intentional deviation from S-1 item 1 (documented in the v3.8.4 release notes): the loader passes `te_model_options = {"quantization_metadata": {"mixed_ops": True}, "dtype": te_dtype, "custom_operations": build_sdxl_clip_operations(te_dtype)}`. `build_sdxl_clip_operations` calls the unwrapped stock `mixed_precision_ops` directly (`quant_config={"mixed_ops": True}`, `full_precision_mm=True`) so foreign global wrappers on `comfy.ops.mixed_precision_ops` are not invoked. Consequence: `custom_operations` is non-None, so `sd1_clip.py` takes its `operations is None` else-branch and **`Using MixedPrecisionOps for text encoder` is not logged** on this path even though the ops object is stock `MixedPrecisionOps`. S-2's `custom_operations` being non-None for UNet also skips core `convert_old_quants` (7.9).
  - `arm_sdxl_clip_quant_metadata` / `disarm_sdxl_clip_quant_metadata` no longer exist; `sdxl_clip_quant.py` is a pure-helper module. `patches/clip_int8_gemm/` is deleted from both repository and live. `_clear_zimage_parity_contamination_for_sdxl` has **0 references** in repository `.py` files (removed).
- **Phase 2 (stop SDXL-triggered global wrappers; remove import-time INT8 GEMM fallback): Completed for the SDXL checkpoint path; shared definitions and non-SDXL arming remain.**
  - Done: SDXL checkpoint load does not call `apply_comfy_quant_int8_patches()`, `_int8_quant_conv_scope()`, `arm_sdxl_clip_quant_metadata()`, Z-Image peel, or the CUDA-graph / pooled-rotate arm. Import-time `_patch_comfy_kitchen_int8_gemm_fallback` and `_hswq_ensure_loader_scope_at_import` are removed; `install_int8_option_dispatch()` arms only `_patch_comfy_kitchen_rms_rope_fallback` (Blackwell `rms_rope` safety) and not the INT8 GEMM fallback. `_safe_load_state_dict_guess_config` runs `apply_comfy_quant_int8_patches()` only inside `is_sam3` (7.2 requirement satisfied; non-SAM3 returns `orig_fn(...)` first, `patches/comfy_quant_int8.py` L3447-L3460).
  - Remaining (shared scope, not part of the isolated checkpoint branch): see 8.4.
- **Phase 3 (live sync by file copy only): Completed** (files synced without moving live git refs).
- **Phase 4 (run Gates A-E on restarted live instance): Partially completed.** Gates C (LoRA-free case) and most of B / D were run on production ComfyUI via MCP for v3.8.4 and recorded in `release/_release_v3.8.4_body_en.md`. Gate A `is` checks and the remaining items listed in 8.3 are **not** complete. Phase 4 requires finishing those remaining items (or explicit Owner acceptance of the deviations above).

### 8.3 Gate status (Sections 3 and 7)

- **Gate A - Separation (globals unchanged across SDXL load): NOT COMPLETE (strict `is` identity unmeasured).**
  - Recorded in v3.8.4 release notes (`Explicitly not changed or unmeasured`): strict `is` function-identity comparison was **not directly measured**, because there was no MCP-only instrument reading in-process function object identities. Measured substitutes: 0 import-time INT8 arming logs, and bit-identical (`max_diff=0` / IDAT) outputs across cross-family sequences.
  - Remaining measurement scope: all identities listed in Section 3 Gate A and 7.7 (`comfy.ops.mixed_precision_ops`, `_load_quantized_module`, `_decode_comfy_quant_conf`, `load_state_dict_guess_config`, `load_checkpoint_guess_config`, `convert_old_quants`, `load_torch_file`, `folder_paths.get_full_path` / `get_full_path_or_raise`, `nodes.LoraLoader.load_lora`, `comfy.lora.load_lora`, `comfy.sd.load_lora_for_models`, `ModelPatcher.patch_weight_to_device`, `LowVramPatch.__call__` (not the class object), `ModelPatcherDynamic.load`, `mm.load_models_gpu` (record baseline wrappers first per 7.7 item 5), `TensorWiseINT8Layout.dequantize` / `dequantize_embedding` `__func__`, `_LAYOUT_DISPATCH_TABLE` entries for `aten.linear` / `aten.mm` / `aten.addmm`, and baseline records of the `lumina` / `LoraDiff` patches from 7.7 item 4). Baseline must be taken right after import on a freshly started server.
  - Structural note: `comfy.sd.load_state_dict_guess_config` is still replaced at import by `_safe_load_state_dict_guess_config` (`__init__.py` calls `_patch_load_state_dict_guess_config_int8()`). It delegates non-SAM3 unchanged, so before/after SDXL load it can be identical while being non-stock relative to core at baseline.

- **Gate B - Embedded CLIP + UNet weights loaded and consumed: MOSTLY MEASURED; CLIP unexpected and per-module `convrot` inspection not recorded.**
  - Measured (v3.8.4 release notes, production logs): `Linear` 743 `set_weight` / 743 `convert_weight` (583 quantized/layout), `Conv2d` 51 `set_weight` / 51 `convert_weight` (7 quantized, 44 FP16 protected), `clip_l.transformer.text_projection` completed at 768x768, `unet unexpected` count **0**, `[HSWQ None-guard]` count **0**, and successful `CLIPTextEncode` / full generation with directly inspected normal images. Sampling / TE forward with `full_precision_mm=True` ran without `RuntimeError` (7.8 dtype concern, with explicit `te_model_options["dtype"] = te_dtype` where `te_dtype = _mm.text_encoder_dtype(load_device)`).
  - Post-removal re-verification on `25b2e9d` (2026-12-31, new process PID 16948, MCP `enqueue_workflow`): `HSWQCheckpointLoader` with `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors` (`weight_dtype="SDXL ConvRot INT8"`, `device="cuda:0"`), VAE `sdxl_vae.safetensors`, 1024x1024, steps 20, cfg 5.0, `euler`/`simple`, seed 42 -> `status_str: success` in **17.74 s**. Logs confirmed `[SDXL INT8] Loading checkpoint on stock MixedPrecisionOps (unet comfy_quant=590, clip_g remapped=126)`, `Linear: 743 set_weight=743 convert_weight=743 quantized/layout=583`, `Conv2d: 51 set_weight=51 convert_weight=51 quantized/layout=7`, and `completed clip_l.transformer.text_projection.weight (768x768, dtype=torch.float16)`. Across the entire restarted process log since `Starting server`: `unet unexpected` **0**, `clip unexpected` **0**, `[HSWQ None-guard]` **0**, `Tried to unpin` **0**, `Traceback` **0**, `Exception` **0**, `SDXL graph` **0**, `sdxl_convrot_fast` **0** (no missing-module references to the deleted file). Output PNG `hswq_test_ckpt_sdxl_int8_00001_.png` directly viewed via MCP `get_image` and confirmed normal. Remaining Gate B gaps (below) are unchanged.
  - Difference from Section 3 item 1: `Using MixedPrecisionOps for text encoder` is **not** emitted on the current implementation (by design of `te_model_options["custom_operations"]`, see 8.2 Phase 1). This item is not met verbatim and is superseded by the recorded ops-type evidence instead of being silently claimed as met.
  - Not recorded / still open:
    - Item 2: CLIP-side `unexpected` `.comfy_quant` / `.weight_scale` count = 0 (`clip unexpected` is DEBUG-level in `comfy/sd.py`, so DEBUG logs or an Owner-permitted MCP inspection are required; no such record in the v3.8.4 notes). Also no per-module inspection record that sampled Linear and all 7 quantized Conv2d weights are `QuantizedTensor` with `_params.convrot == True` (log counts `quantized/layout` are recorded, per-module `convrot` assertion is not).
    - Known unsuppressed log line (kept visible by rule): `Missing weight for layer clip_l.transformer.text_projection` prints on every SDXL INT8 load before local completion fills it.

- **Gate C - 25-seed trajectory + visual + runtime cost: PASS on the LoRA-free pack (measured in v3.8.4). LoRA-enabled trajectory: UNMEASURED.**
  - Environment (from v3.8.4 release notes): production ComfyUI via ComfyUI MCP, ComfyUI 0.50.0, PyTorch `2.16.0+cu135`, Python 3.14.11, comfy-kitchen 0.2.45, comfy-aimdo 0.6.2, RTX 5060 Ti 16 GB (`sm_120`), Dynamic VRAM (`ModelPatcherDynamic`).
  - Comparator: `benchmark/sdxl_int8_traj_compare.py` from the separate `hswq` repository (7.10), unmodified `main()` per release notes. Protocol: 25 seeds, 1024x1024, steps 25, cfg 7.0, `dpmpp_2m` / `karras`, SDPA attention; INT8 via Phase 2 loader, FP16 via stock `load_checkpoint_guess_config`; benchmark CUDA-graph replay disabled to avoid replay/NaN interaction in VBAR. (The release notes record `main()` and the MCP environment as above; they do not give a separate command-line transcript here.)
  - Result: `final-cosine: min=0.78893, mean=0.95151, max=0.99775`, `bifurcated seeds: 0/25`, `same-image seeds: 10/25`, 0 NaN -> **PASS** (>= 0.95 and 0/25 bifurcated). Supplementary 5-decimal `--show-steps` summary (625 points): `x-cos` mean 0.98604, `x0-cos` mean 0.96248.
  - Wall time: FP16 **10.11 s** vs INT8 **8.42 s** per seed (**+16.8%** faster), with stock ops on Linear (no custom Linear INT8 GEMM). The release notes record this as per-seed wall time, not as a separate `Prompt executed in ...` log field.
  - Visual: VAE-decoded images directly inspected via `get_image` (no PSNR/MSE/dB used).
  - Caveats: this is a LoRA-free comparison (no LoRA parameter in the recorded protocol); pre-change custom-Linear INT8 25-seed baseline was not recorded in the v3.8.4 notes (comparison is INT8 vs FP16); the 25-seed trajectory gate itself was **not** re-run after `25b2e9d` (only the functional single-seed MCP regression runs in Gate B / Gate D were verified on new PID 16948).

- **Gate D - Other families unaffected (and 7.3 additions): MOSTLY MEASURED `max_diff=0`; listed gaps remain.**
  - Measured in v3.8.4 (production MCP `enqueue_workflow`, images directly inspected via `get_image`):
    - SDXL ConvRot INT8 baseline (seed 42, steps 20, cfg 5, euler/simple, 1024x1024; IDAT SHA-256 `6448324e35fc6d81fc7ceebfd13a775fcc3bdd3b8df6c7c3e22f817e18d67e05`) matched bit-for-bit (`max_diff=0`) after runs of Z-Image NVFP4, Krea2 INT8, MOSS INT8, SD1.5 INT8, Flux1 W4A8, Model Patch and stock FP16. Stock FP16 `waiIllustriousSDXL_v170` IDAT (`16f1174cba86a742e10af284801b9ed4629fe944794dddfb8e4f10ec7167a68d`) also reproduced `max_diff=0` after SDXL INT8.
    - Non-SDXL regressions: Krea2 ConvRot INT8 `max_diff=0` (including after Z-Image NVFP4 and family switches), MOSS ConvRot INT8 `max_diff=0`, SD1.5 ConvRot INT8 `max_diff=0` (`nodes/sd1.5 int8/` unchanged), Flux1 ConvRot W4A8 `max_diff=0`, Model Patch (`HSWQModelPatchLoaderCustom` + `ZImageFunControlnet`) `success` and `max_diff=0`, ConvRot INT8 ControlNet via `HSWQControlNetLoader` `max_diff=0` and via stock `ControlNetLoader` `success` with normal images (prestartup CN INT8 retrofit).
    - Z-Image ConvRot NVFP4 TC (`moodyProMix` pack) without purge/peel: MOSS -> ZI (1st ZI load), SDXL INT8 between runs -> ZI (2nd ZI load, SDXL also `max_diff=0` vs its own baseline), MOSS -> ZI (3rd ZI load), and ZI + LoRA (`LoraLoaderModelOnly`, `zit\retro_scifi-90s_anime_style_Z_image_turbo.safetensors` 1.0) -> ZI without LoRA all `max_diff=0` against baselines; LoRA run confirmed instance `ON_LOAD` bake (`Dynamic.load bake #1 (instance ON_LOAD): nvfp4_baked=84 int8_baked=96`, `RESIDUAL FORWARD-APPLIED`).
    - `hswq_purge_rearm_state()` via `DisTorchPurgeVRAMV2` (`HSWQ=True`) returned `success` with removed `sdxl_*` keys absent.
    - Later release records (v3.8.5 `changelog.md`): after plain INT8 / Krea2 patch isolation, SDXL ConvRot INT8 outputs remain `max_diff=0` unchanged (recorded there). v3.8.6 / v3.8.7 changed upscale pickle compat, torch.compile backup-key guard and Z-Image Nunchaku offload guard; no SDXL separation re-gate run is recorded in them.
  - Additional regression after UNet-path removal on `25b2e9d` (2026-12-31, new process PID 16948, MCP `enqueue_workflow` + `clear_vram` + `get_image`): `HSWQ UNet Loader` (`HSWQFP8E4M3UNetLoader`) loading a **non-SDXL plain ConvRot INT8** pack (`Moody-Moss-Mix-V7.1_hswq_r128_1off_s32_convrot_int8.safetensors`, `weight_dtype="int8_tensorwise"`, standard `CLIPLoader` `type="moss_image"`, VAE `flux2-vae.safetensors`, 1024x1024, steps 25, cfg 2.5, `er_sde`/`simple`, seed 42) -> `status_str: success` in **45.65 s**. Logs confirmed it entered the untouched plain-DiT stock branch (`Plain ConvRot INT8 UNet load via stock ComfyUI ops` and `Loading INT8 UNet on stock ComfyUI ops`, `Using mixed precision operations`), and the output PNG `hswq_test_unet_plain_int8_00001_.png` was directly viewed as a normal detailed image (this checks the UNet-loader branch that was edited, not SDXL's own separated branch). Also, SDXL INT8 (Test B above) was run right after this plain-INT8 UNet load with MCP `clear_vram` between them (no peel/purge nodes) and completed `success` normally.
  - Remaining / open Gate D items:
    - **Qwen hybrid ConvRot W4A8 (`weight_dtype="QwenImage ConvRot W4A8"`)**: not listed in the v3.8.4 Gate D run set; an SDXL -> Qwen W4A8 -> SDXL / Qwen W4A8 -> SDXL pair is not recorded. (Qwen W4A8 itself was measured later for DisTorch2 placement in v3.8.5, not as an SDXL ordering pair.)
    - **Explicit two-order pair wording of Section 3**: the v3.8.4 record gives SDXL `max_diff=0` inside the ZI -> ... -> ZI chain (2nd ZI load) and cross-family sequences, but does not give separate standalone pair reports for `SDXL -> Z-Image hybrid -> SDXL` and `Z-Image hybrid -> SDXL` as two named pair experiments.
    - **`.config`-keyed LoRA check (7.6 / 7.11)**: not recorded as measured. `load_lora_counted` (installed by `_patch_load_lora_key_counts` inside `apply_comfy_quant_int8_patches`) still builds `patch_dict` without core's `.config` key branch, so this remains a code difference whenever shared apply is armed by non-SDXL families.
    - **SDXL ConvRot NVFP4 (7.3 Gate D addition)**: **obsolete / target removed** - `nodes/sdxl_convrot_nvfp4/` was deleted in `b5e16dc` and its dispatch in `ebdcad4`. Do not test or restore this directory.
    - **Z-Image NVFP4 parity path (`use_tc=False`)**: **not applicable / not a test target** - Z-Image hybrid ConvRot NVFP4 is TC-only by design (Owner ruling 2027-01-02); parity is not assumed and no parity test is required. The earlier unmeasured entry is withdrawn from Gate D remaining items.

- **Gate E - Hygiene: static checks apply to this document; full-repo state at HEAD checked.**
  - At check time: `git status --short` clean, working tree had no untracked leftovers; `nodes/sd1.5 int8/` diff 0 bytes.
  - Addendum text itself: English ASCII only, LF only, no machine absolute paths (verified by static check when this addendum was written).
  - Remaining hygiene rule for any future code edits: keep log/error output verbatim (no suppression filters), no untracked `.bak` / `__pycache__` / temp files left in the repo.

### 8.4 Code items status (open items and the 2026-12-31 UNet-path removal)

1. **UNet loader path SDXL-specific code - REMOVED on 2026-12-31 (Owner instructed: remove cleanly with zero impact on anything else):**
   - Removed from `load_unet_hswq_weight_dtype` (`patches/comfy_quant_int8.py`, now L3773): the SDXL fast-path arm block (`if is_convrot and needs_conv2d and _model_is_sdxl_unet(model):` with `_arm_sdxl_cudagraph` / `arm_sdxl_convrot_fast` and its `[HSWQ INT8][SDXL graph]` warnings), and the `SDXL/ZI` wording in its adjacent comment and two log strings (log calls and branch structure kept, only the text changed).
   - Removed top-level items referenced only by that block: `_model_is_sdxl_unet`, `_load_sdxl_convrot_fast` and module global `_SDXL_FAST_MOD`. Also removed `nodes/sdxl_convrot_int8/sdxl_convrot_fast.py` and its matching `__pycache__` `.pyc` files from both repository and live (pre-edit files and moved module stashed outside the repo under `temp/sdxl_unet_fast_removal_20261231/`; `temp/...` here denotes the host's external temp directory, not a repo path).
   - Left strictly untouched (AST-verified identical): `load_unet_hswq_weight_dtype` args and top-level statement list; the plain-DiT stock branch (`if is_int8 and is_convrot and not needs_conv2d:` with `_stock_int8_unet_load_scope()`) AST; the `elif is_int8:` condition and its load statements (`apply_comfy_quant_int8_patches()` now L3806, `_int8_quant_conv_scope()` now L3824, `load_diffusion_model`) and `summarize_int8_lora_capability` call; the FP8 `else:` branch AST; post-if `tag_krea2_model` / `return` statements; `load_checkpoint_sdxl_hswq_weight_dtype` and all other top-level functions' ASTs; `nodes/sd1.5 int8/`; `checkpoint_needs_hswq_int8_conv2d` and its callers (including `nodes/hswq_unet_distorch2.py`).
   - Static verification results (2026-12-31): AST comparison of pre/post `patches/comfy_quant_int8.py` found removed top-level names exactly `['_SDXL_FAST_MOD', '_load_sdxl_convrot_fast', '_model_is_sdxl_unet']`, 0 added names, and 1 changed top-level function (`load_unet_hswq_weight_dtype`) with only the single arm `if` statement removed and string-literal-only changes in the log `if`. `git diff --numstat` on `patches/comfy_quant_int8.py` = `3 57` (only added lines: 1 comment line and 2 log string lines). `grep` over `.py` files: 0 remaining references to `sdxl_convrot_fast` / `_model_is_sdxl_unet` / `arm_sdxl_cudagraph` / `_SDXL_FAST_MOD`. CRLF preserved (CR count == LF count), `compile()` syntax check OK, `git diff --check` clean, `nodes/sd1.5 int8/` diff 0 bytes, `patches/comfy_quant_int8.py` identical between repo and live after CRLF/LF normalization, live git ref not moved.
   - **Runtime verification PASSED on production ComfyUI via ComfyUI MCP** (2026-12-31, after Owner confirmed his tasks finished and ordered MCP testing): ComfyUI restarted with identical arguments and working directory (old PID 43756 stopped after verifying queue running=0/pending=0; new PID 16948, HTTP ready in 34 s, all custom nodes imported with 0 `Traceback` / `ImportError`). Two jobs enqueued via MCP `enqueue_workflow`:
     - Test A (`HSWQ UNet Loader` non-SDXL plain ConvRot INT8): `Moody-Moss-Mix-V7.1_hswq_r128_1off_s32_convrot_int8.safetensors` with `weight_dtype="int8_tensorwise"`, standard `CLIPLoader` (`type="moss_image"`), VAE `flux2-vae.safetensors`, 1024x1024, steps 25, cfg 2.5, `er_sde`/`simple`, seed 42 -> `status_str: success` in 45.65 s. Logs showed `[HSWQ INT8] Plain ConvRot INT8 UNet load via stock ComfyUI ops (no family patches)` (stock branch taken, not `elif is_int8`). Output `hswq_test_unet_plain_int8_00001_.png` (1024x1024) directly viewed via MCP `get_image`: normal detailed landscape, no noise/black image.
     - Test B (`HSWQCheckpointLoader` SDXL): `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors` with `weight_dtype="SDXL ConvRot INT8"` (`device="cuda:0"`), VAE `sdxl_vae.safetensors`, 1024x1024, steps 20, cfg 5.0, `euler`/`simple`, seed 42 (after MCP `clear_vram`) -> `status_str: success` in 17.74 s. Logs confirmed the local loader path `[SDXL INT8] Loading checkpoint on stock MixedPrecisionOps (unet comfy_quant=590, clip_g remapped=126)`, `Linear: 743 set_weight=743 convert_weight=743 quantized/layout=583`, `Conv2d: 51 set_weight=51 convert_weight=51 quantized/layout=7`, and `completed clip_l.transformer.text_projection.weight (768x768)`. Output `hswq_test_ckpt_sdxl_int8_00001_.png` (1024x1024) directly viewed via MCP `get_image`: normal clean anime illustration, no corruption/noise/black image.
     - Log counts since `Starting server` across the whole restarted process: `[HSWQ None-guard]` = 0 (`None-guard` appears only once in the install log `[HSWQ] LATENT None-guard armed on 286 entry point(s)`), `unet unexpected` = 0, `clip unexpected` = 0, `Tried to unpin` = 0, `Traceback` = 0, `Exception` = 0, `SDXL graph` = 0, `SDXL/ZI` = 0, `sdxl_convrot_fast` = 0. Only `DEPRECATION WARNING` lines about missing `/api` URL prefix were emitted.
   - Line references in this Section 8 are updated to post-removal line positions (`load_checkpoint_sdxl_hswq_weight_dtype` L3844, `_reload_sdxl_int8_patcher` L3647, `_reload_sdxl_int8_clip_patcher` L3653, `disable_dynamic=False` in `load_state_dict_guess_config` at L3993, `model.cached_patcher_init` registration at L4007).
2. **Shared `apply_comfy_quant_int8_patches()` and its call sites** (`patches/comfy_quant_int8.py` L3553):
   - Installs `_patch_comfy_kitchen_int8_gemm_fallback` (L3557), `_patch_ops_decode_and_conv` (L3567), `_patch_checkpoint_loader_simple_int8_scope` (L3573), the LoRA/log wrappers (`_patch_load_lora_key_counts`, `_patch_lora_loader_name_context`, `_patch_loras_folder_path_name`, `_patch_load_torch_file_lora_name`, `_patch_model_patcher_lora_logs`, `_patch_convert_old_quants`), `_patch_lowvram_patch_float_intermediate`, `_patch_model_patcher_dynamic_int8_lora_bake`, `_patch_load_models_gpu_int8_nunchaku_handoff`, `_patch_controllora_int8_dequant`, `_patch_comfy_kitchen_rms_rope_fallback`.
   - Current callers of `apply_comfy_quant_int8_patches()` outside the isolated SDXL checkpoint branch (grep at working tree with item 1 applied): `patches/comfy_quant_int8.py:3460` (SAM3 gate), `patches/comfy_quant_int8.py:3806` (UNet `elif is_int8`), `nodes/flux1 convrot w4a8/flux1_w4a8_load_unet.py:64`, `nodes/qwen image convrot w4a8/qwen_w4a8_load_unet.py:70`, `nodes/zimage_convrot_nvfp4/load_unet.py:162`, `nodes/hswq_load_convrot_int8_sam3.py:138`, `nodes/hswq_sam3_detect.py:172`.
   - Other direct users of shared helpers (so shared definitions must not simply be deleted):
     - `_int8_quant_conv_scope()` in `nodes/hswq_load_convrot_int8_controlnet.py` (L289, L328), `nodes/hswq_model_patch_loader.py` (L357), `nodes/zimage_convrot_nvfp4/load_unet.py` (L304), and inside `_patch_checkpoint_loader_simple_int8_scope` (L759).
     - `_patch_ops_decode_and_conv` (from `patches/comfy_quant_int8.py`) in `nodes/hswq_load_convrot_int8_controlnet.py` (L277) and `nodes/hswq_model_patch_loader.py` (L347), plus `apply` (L3567). (`nodes/qwen image convrot w4a8/comfy_quant_w4a8.py` defines its own separate same-named function; do not conflate them.)
     - `_patch_comfy_kitchen_int8_gemm_fallback()` directly in `nodes/hswq_load_convrot_int8_controlnet.py:267`, `nodes/hswq_load_convrot_int8_sam3.py:137`, `nodes/hswq_model_patch_loader.py:332` (plus inside `apply` L3557).
   - Consequence: SDXL checkpoint loads themselves no longer arm these globals, but non-SDXL loads still arm them process-wide (including wrapping stock `load_checkpoint_guess_config` via `_patch_checkpoint_loader_simple_int8_scope` and replacing `comfy.lora.load_lora` via `_patch_load_lora_key_counts`). Removing them globally requires Gate D on those non-SDXL families (S-4 / S-5 global cleanup). Per plan, `_int8_quant_conv_scope` shared definition is not deleted (7.3).
3. **`cached_patcher_init` `disable_dynamic` propagation - FIXED and VERIFIED on production MCP (2026-12-31):**
   - Registered at L4007-L4014 area: `model.cached_patcher_init = (_reload_sdxl_int8_patcher, (ckpt_name, weight_dtype, device))` (2-element tuple, no index) and `clip.patcher.cached_patcher_init = (_reload_sdxl_int8_clip_patcher, (ckpt_name, weight_dtype, device))` (unchanged registration).
   - Change (4 lines only in `patches/comfy_quant_int8.py`, AST-verified no other function changed): `_reload_sdxl_int8_patcher` (L3647) and `_reload_sdxl_int8_clip_patcher` (L3653) now pass `disable_dynamic=disable_dynamic` to `load_checkpoint_sdxl_hswq_weight_dtype`, whose signature gained `disable_dynamic=False` (L3844) and passes `disable_dynamic=bool(disable_dynamic)` to `load_state_dict_guess_config` (L3993). Default stays `False`, so normal loads keep previous behavior.
   - Measured verification after a clean server restart (Manager reboot confirmed by new `boot_id` and HTTP 200, then MCP `node_info (refresh: true)` and logs check):
     - Factory reload path: workflow with `CreateHookLora` (`strength_model=0`, `strength_clip=0` returning a non-None empty `HookGroup`) -> `SetClipHooks` (`clip.clone(disable_dynamic=True)`) -> `CLIPTextEncode` plus normal `HSWQCheckpointLoader` UNet / `KSampler` -> `success`, Completed true, 13.17 s (`Prompt executed in 13.32 seconds`). Logs show the first load (`16:55:24.236 [SDXL INT8] Loading checkpoint on stock MixedPrecisionOps`) AND the second factory reload (`16:55:24.524 [SDXL INT8] Loading checkpoint`), and the reloaded CLIP runs via non-dynamic `ModelPatcher.load` (`loaded completely; 9318.28 MB usable, 1178.39 MB loaded, full load: True`, with no `ModelPatcherDynamic` staging line for CLIP). Output `restart_verify_1_clip_factory_00001_.png` directly viewed via `get_image`: normal image identical in appearance to baseline.
     - Normal load regression: plain `HSWQCheckpointLoader` -> `KSampler` workflow -> `status: success`, Completed true, 10.35 s, with CLIP and UNet both on `prepared for dynamic VRAM loading` (DynamicVRAM unchanged and clean of the previous non-dynamic instance), `Recent errors: none in /internal/logs`, output `restart_verify_2_normal_00001_.png` directly viewed and normal.

### 8.5 Section 6 Open Items - updated status

- Stock `TensorWiseINT8Layout.dequantize` on 4D weights during Conv2d LoRA `convert_weight`: **Resolved by isolation** - SDXL Conv2d uses `SDXLConvRot4DInt8Layout` instead of calling stock 2D ConvRot dequant on 4D; stock `TensorWiseINT8Layout` is untouched. Measured on production via MCP (LoRA runs, VBAR requant write-back fixed, `max_diff=0` baselines in Gate D; see v3.8.4 notes).
- Whether SDXL LoRA needs `_patch_lowvram_patch_float_intermediate` or `_patch_model_patcher_dynamic_int8_lora_bake`: **Still unmeasured** (no LoRA-enabled 25-seed gate or leftover-patch count measured for SDXL INT8). `SDXLModelPatcher` / per-instance SDXL LowVramPatch is **not implemented** (0 occurrences in repo); needed only if the Owner-ordered measurement shows SDXL LoRA requires it.
- Whether `_patch_comfy_kitchen_rms_rope_fallback` is needed by SDXL: **Unmeasured individually; deliberately retained globally** as the Blackwell `sm_120` `std::abort` safety fallback (explicit keep decision in v3.8.4 notes; installed at import and in `install_int8_option_dispatch`). Treated as a shared safety patch, not an SDXL-specific patch.
- Whether `_clear_zimage_parity_contamination_for_sdxl()` mutates globals used by non-SDXL paths: **Closed for this plan** - function removed from `.py` code (0 references) and SDXL does not call any Z-Image peel.
- Pre-change SDXL 25-seed gate value for this pack: **Not recorded** in v3.8.4 notes (Gate C compares INT8 vs FP16; no pre-change custom-Linear INT8 mean cosine is recorded).

### 8.6 Updated checklist (current as of 2026-12-31; supersedes completion readings of Sections 3-4)

- [x] Checkpoint loader isolation implemented and released: S-1/S-2/S-3 local ops on `load_checkpoint_sdxl_hswq_weight_dtype`, local 4D Conv2d layout and `CastBiasWeightContext` forward, pure CLIP-G remap and local `text_projection` completion (`a2ae562`, `b2af3a2`, v3.8.4).
- [x] Import-time INT8 GEMM fallback removed; `patches/clip_int8_gemm/` deleted; `_hswq_ensure_loader_scope_at_import` removed; `install_int8_option_dispatch` no longer arms INT8 GEMM fallback (`b2af3a2`); SAM3 wrapper `apply_comfy_quant_int8_patches()` moved inside `is_sam3` (`7.2` fix).
- [x] Retired SDXL ConvRot NVFP4 module and dispatch removed (`ebdcad4`, `b5e16dc`); Z-Image NVFP4 TC loading and LoRA bake isolated from global wrappers (`06d09cd`, `32f295d`).
- [x] Live sync by file copy (no live git ref move) and subsequent server restart with current files loaded.
- [x] Gate C measured PASS (25 seeds, 1024x1024, steps 25, cfg 7.0, dpmpp_2m/karras: mean final cosine 0.95151, bifurcated 0/25, wall 10.11 s FP16 vs 8.42 s INT8) + direct image visual check + Gate B core checks (`unet unexpected` 0, `[HSWQ None-guard]` 0, Linear/Conv2d load counts, TE forward without RuntimeError).
- [x] Gate A strict `is` identity measurement across SDXL load on a freshly started process (full Section 3 + 7.7 list, baseline right after import, MCP-only method). Completed 2027-01-02 (Sections 9 and 12.1).
- [x] Gate B remaining checks: CLIP-side `unexpected` `.comfy_quant` / `.weight_scale` = 0 (DEBUG log or Owner-permitted MCP inspection) and per-module `QuantizedTensor` / `_params.convrot == True` confirmation on sampled Linear + all 7 quantized Conv2d; formal acceptance of the missing `Using MixedPrecisionOps for text encoder` log line deviation. (completed 2027-01-02, Section 16)
- [x] Gate D remaining runs: Qwen Image W4A8 with explicit SDXL ordering pairs and `.config`-keyed LoRA load verification (completed 2027-01-02, Section 14). SDXL ConvRot NVFP4 is retired and excluded; Z-Image hybrid ConvRot NVFP4 is TC-only by design, so the parity (`use_tc=False`) test is not required (Owner ruling 2027-01-02).
- [x] Remove SDXL-specific code from the UNet loader path (2026-12-31, Owner instructed): arm block, `_model_is_sdxl_unet`, `_load_sdxl_convrot_fast`, `_SDXL_FAST_MOD` and `nodes/sdxl_convrot_int8/sdxl_convrot_fast.py` removed; shared `elif is_int8` load logic and non-SDXL branches AST-identical. Static AST/diff checks and post-restart MCP runtime verification on PID 16948 (MOSS plain INT8 on UNet loader + SDXL INT8 on Checkpoint loader, both `success` with directly viewed normal images and 0 error/unexpected/unpin counts) PASSED.
- [x] `cached_patcher_init` `disable_dynamic` propagation fixed (4-line pass-through in factories and loader) and verified via MCP on a cleanly restarted server (factory reload produces non-dynamic `ModelPatcher.load` `loaded completely` and `success`; normal loads keep DynamicVRAM `prepared for dynamic VRAM loading` and `success`).
- [x] Measure whether SDXL LoRA requires `LowVramPatch` / Dynamic bake wrappers (LoRA-enabled 25-seed gate); implement per-instance SDXL patcher only if measured necessary (Owner instruction required). Completed 2027-01-02: SDXL ConvRot INT8 LoRA effectiveness verified in a fresh process without global wrappers; no per-instance SDXL patcher is required for this measured path (Section 19).
- [x] Global removal of the 5 log/LoRA wrappers (`load_lora_counted` `.config` fix or removal), `_patch_checkpoint_loader_simple_int8_scope` and other shared apply pieces: only after non-SDXL families that call `apply_comfy_quant_int8_patches()` pass Gate D (S-4/S-5 global part; `_int8_quant_conv_scope` definition stays per 7.3). Completed 2027-01-02: log/LoRA wrappers and `_patch_checkpoint_loader_simple_int8_scope` removed in commit `3e8c649`; functional shared apply pieces retained per Owner clarification (Section 17).
- [x] Final report on the restarted live instance covering all measured values and all still-unmeasured items above (push only on Owner's explicit instruction). Completed 2027-01-02 (Section 18).

## 9. Progress Addendum (2027-01-02): Gate A strict `is` identity measurement completed via ComfyUI MCP

This addendum records the Gate A measurement results. It does not rewrite any earlier text; the Gate A "NOT COMPLETE / strict `is` identity unmeasured" statements in Sections 8.3 and 8.6 are kept as historical records and are superseded by this section.

### 9.1 Instrument (comfyui-mcp fork)

- Fork repository `ussoewwin/comfyui-mcp`: commits `7bd4b458` (runtime identity probe) and `e5c98c4f` (worker_state mode) add `get_system_stats action:"identity"` to the ComfyUI MCP server:
  - modes: `snapshot`, `baseline`, `compare`, `list`, `clear`, `install`, `worker_state`.
  - `baseline` stores live object references inside the ComfyUI Python process under a name; `compare` re-resolves the targets and reports strict `is` identity against those references. Each entry reports `id`, type, module, qualname and code file/line (bound methods are unwrapped via `__func__`).
  - the built-in Gate A preset contains 26 targets covering Sections 3 and 7.7: the Section 3 list plus `LowVramPatch.__call__`, `ModelPatcher.patch_weight_to_device`, `comfy.lora.load_lora`, `comfy.sd.load_lora_for_models`, `lumina.model.modulate`, `lumina.model.apply_gate`, `comfy.weight_adapter.lora.LoraDiff.calculate_weight`, `TensorWiseINT8Layout.dequantize` / `dequantize_embedding`, `comfy_kitchen.backends.cuda.int8_linear` and the three `_LAYOUT_DISPATCH_TABLE` entries (`aten.linear.default` / `aten.mm.default` / `aten.addmm.default`).
- Companion custom node `comfyui_mcp_probe` (probe_version 2, route `POST /comfyui_mcp_probe/identity`, loopback callers only) is installed in ComfyUI `custom_nodes` (file synced from the comfyui-mcp fork). It also registers node `MCPProbeRuntimeState`, executed in ComfyUI's prompt worker thread, which reads the HSWQ ConvRot scope flags on that thread and returns JSON text.
- `mode:"worker_state"` posts a one-node workflow containing `MCPProbeRuntimeState`, waits for its history entry and returns that JSON text: `pid`, `thread_ident`, `thread_name`, `loader_module`, `tls_found`, `scope_active_attr_present` / `scope_active` (presence and value of `_int8_quant_conv_tls.active` on the prompt worker thread) and `should_inject_int8_conv` (return of `_should_inject_int8_conv({})` on the same thread). This mode exists because `_int8_quant_conv_tls` is a `threading.local`; the probe HTTP handler runs on the aiohttp thread and cannot read the prompt worker thread's value.

### 9.2 Gate A run on a freshly started process (MCP only)

All measurements below were made through ComfyUI MCP on the production ComfyUI instance.

- Restart: fresh ComfyUI process PID 44632 started 2027-01-02 13:36:24 JST.
- Baseline: `action:"identity" mode:"baseline" name:"gate_a"` captured immediately after start (probe_version 2). 26 targets: 24 present, 2 `unchanged_absent` (9.3).
- Pre-existing baseline wrappers recorded by the baseline (all `same` after the SDXL load): `comfy.ops.mixed_precision_ops` and `comfy.ops._load_quantized_module` (`<hswq-dit-lock ...>` wrappers), `comfy.sd.load_state_dict_guess_config` (`_patch_load_state_dict_guess_config_int8.<locals>._safe_load_state_dict_guess_config`), `comfy.utils.load_torch_file` (`install_upscale_pth_compat.<locals>.load_torch_file`), `comfy.model_management.load_models_gpu` (`install_zimage_svdq_cpu_offload_support.<locals>.load_models_gpu_with_guard`), `comfy.ldm.lumina.model.modulate` / `apply_gate` (`nunchaku_lora_stacker_patches.zimage_fp8_torchcompile` wrappers).
- SDXL ConvRot INT8 load and run: `HSWQCheckpointLoader` with `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors`, `weight_dtype:"SDXL ConvRot INT8"`, `device:"cuda:0"`; `sdxl_vae.safetensors`; 1024x1024; steps 20; cfg 5; euler/simple; seed 42. Prompt `e0d26ff3-155d-4df4-8fff-e99197cab153`: status success, 12.18 s history duration. Log line: `[SDXL INT8] Loading checkpoint on stock MixedPrecisionOps (unet comfy_quant=590, clip_g remapped=126)`. Output `hswq_gate_a_sdxl_int8_00003_.png` directly viewed as a normal image.
  - `mode:"compare" name:"gate_a"` after the run: `target_count: 26`, `same_count: 26`, `all_unchanged: true`, `changed: []`.
- Non-SDXL identity check: after the SDXL INT8 load, stock `CheckpointLoaderSimple` with `waiIllustriousSDXL_v170.safetensors` (FP16), `sdxl_vae.safetensors`, same 1024x1024 / steps 20 / cfg 5 / euler / simple / seed 42. Prompt `6ba94f23-fa25-4668-921a-66a405e7d089`: status success, 14.71 s history duration. Output `hswq_gate_a_sdxl_fp16_00003_.png` directly viewed as a normal image.
  - `mode:"compare" name:"gate_a"` after the run: `target_count: 26`, `same_count: 26`, `all_unchanged: true`, `changed: []`.
- Logs since the restart: 0 `Traceback`, `Exception`, `unexpected`, `ERROR`.
- An earlier Gate A strict `is` run on fresh process PID 36480 (2027-01-02 13:16-13:19 JST, before `mode:"worker_state"` existed) also returned `same_count: 26` / `target_count: 26` / `all_unchanged: true` after SDXL ConvRot INT8 (`1a873999-6c59-45c1-b74e-69d8f02d92e6`, 16.38 s) and after SDXL FP16 (`0b98e65e-024c-4063-8eac-099a0ad78cca`, 15.12 s).

### 9.3 `unchanged_absent` targets

- `comfy.ops._decode_comfy_quant_conf`: absent in stock ComfyUI 0.50.0 (the name is only set on `comfy.ops` by HSWQ patch paths); absent before and after.
- `comfy.weight_adapter.lora.LoraDiff.calculate_weight`: in ComfyUI 0.50.0 `calculate_weight` is defined on `LoRAAdapter`, not `LoraDiff`; absent before and after.

### 9.4 Worker-thread HSWQ ConvRot scope flags (direct measurement)

`mode:"worker_state"` results (all `probe_version: 2`, `pid: 44632`, `thread_ident: 9392`, `thread_name: "Thread-32 (prompt_worker)"`, `loader_module: "...patches.comfy_quant_int8"`, `tls_found: true`):

| Point | prompt_id | scope_active_attr_present | scope_active | should_inject_int8_conv |
| --- | --- | --- | --- | --- |
| fresh start (before any model load) | `cc621cfd-c7f2-42b0-9028-b8454dbcc559` | false | null | false |
| after SDXL ConvRot INT8 load/run | `515dfc3f-561c-4517-a101-fc8b5aff5875` | false | null | false |
| after SDXL FP16 (stock) run | `1948c049-c09c-4e5a-9068-56989b1f29e1` | false | null | false |

`scope_active: null` means the `active` attribute was never set on the prompt worker thread's `threading.local` (scope not used); `should_inject_int8_conv: false` is the return of `_should_inject_int8_conv({})` read on the same thread.

### 9.5 Updated Gate A status (supersedes the Gate A entries of 8.3 and 8.6)

- [x] Gate A strict `is` identity measurement across SDXL load on a freshly started process (26-target list, baseline right after import, MCP-only method): measured; 26/26 unchanged (`same` 24 + `unchanged_absent` 2) after SDXL ConvRot INT8 load/run and after the non-SDXL SDXL FP16 stock run.
- [x] `comfy_kitchen` linear handler override not armed by SDXL load: covered by the identity comparison of `comfy_kitchen.backends.cuda.int8_linear`, `TensorWiseINT8Layout.dequantize` / `dequantize_embedding` and the three `_LAYOUT_DISPATCH_TABLE` entries (all `same`).
- [x] Non-SDXL identity check: SDXL FP16 via stock `CheckpointLoaderSimple` run after the SDXL INT8 load -> normal image, identities unchanged, prompt-worker-thread scope flags not active (`scope_active: null`, `should_inject_int8_conv: false`).
- Gate B, Gate C (LoRA-enabled), Gate D remaining pairs, SDXL LoRA per-instance measurement, shared wrapper cleanup and the final report remain as stated in Section 3, 8.3 and 8.6; this addendum changes only Gate A.

## 10. Progress Addendum (2027-01-02): Gate B measured via ComfyUI MCP (log capture + model inspection)

This addendum records the Gate B measurement results. It does not rewrite any earlier text; the Gate B open items in Sections 8.3 and 8.6 are kept as historical records and are superseded by this section where they differ.

### 10.1 Instrument additions (comfyui-mcp probe companion, probe_version 3)

- `get_system_stats action:"identity"` (comfyui-mcp fork) gains modes `log_capture_start` / `log_capture_stop`: the probe companion temporarily lowers the root logger to DEBUG, captures records for the key categories, restores the previous root level and returns counts plus captured lines (`clip unexpected`, `unet unexpected`, `unet missing`, `clip missing`). This exposes the DEBUG-level `clip unexpected` lines (`comfy/sd.py` L299/L310) without changing the ComfyUI launch arguments (no `--verbose DEBUG`).
- New ComfyUI node `MCPProbeModelInspect` (probe companion): takes `model` (MODEL) and optional `conditioning` (CONDITIONING), runs in the prompt worker thread, walks the diffusion model module tree and returns JSON text: Linear/Conv2d totals, quantized counts, `_params.convrot` distribution (`convrot_true` / `convrot_false` / `convrot_missing`), layout counts, all quantized Conv2d module entries and a deterministic 8-entry sample of quantized Linear modules. The optional conditioning input returns shape / dtype / numel / non_empty / is_finite / min / max / abs_mean.

### 10.2 Gate B run (fresh process, MCP only)

- ComfyUI restarted 2027-01-02 15:45:34 JST (PID 40452, probe_version 3).
- `log_capture_start` (root level 20 -> 10), then one workflow: `HSWQCheckpointLoader` (`waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors`, `weight_dtype:"SDXL ConvRot INT8"`, `device:"cuda:0"`) + `CLIPTextEncode` x2 + `KSampler` (1024x1024, steps 20, cfg 5, euler/simple, seed 42) + `VAEDecode` (`sdxl_vae.safetensors`) + `SaveImage` + `MCPProbeModelInspect` (model + positive conditioning). Prompt `e0aa2375-deb1-4fa6-b1a3-64704bb84c31`: status success, 16.35 s. Output `hswq_gate_b_sdxl_int8_00001_.png` directly viewed (normal image). Then `log_capture_stop`: restored root level 20, captured_total 11975.
- Item 1 log lines: `Using MixedPrecisionOps for text encoder` 0 occurrences; `Using mixed precision operations` 0 occurrences (10.4). Present instead: `[SDXL INT8] Loading checkpoint on stock MixedPrecisionOps (unet comfy_quant=590, clip_g remapped=126)`, `Detected mixed precision quantization` (x2), `[HSWQ INT8 LoRA] Linear: 743 set_weight=743 convert_weight=743 quantized/layout=583`, `[HSWQ INT8 LoRA] Conv2d: 51 set_weight=51 convert_weight=51 quantized/layout=7`, `completed clip_l.transformer.text_projection.weight (768x768, dtype=torch.float16)`, `Model SDXLClipModel prepared for dynamic VRAM loading ... 0 patches attached`.
- Item 2 unexpected/missing keys and per-module inspection:
  - log capture counts: `clip_unexpected: 1`, `unet_unexpected: 0`, `unet_missing: 0`, `clip_missing: 1`.
  - `clip unexpected` measured line: `clip unexpected ['clip_l.transformer.text_model.embeddings.position_ids']:` -> zero `.comfy_quant` / `.weight_scale` keys (the only unexpected key is the non-quantized `position_ids`). `clip missing`: `clip missing: ['clip_l.logit_scale']` (1 key). `unet missing` is empty (no 583 quantized Linear `.weight` keys listed). The known unsuppressed warning `Missing weight for layer clip_l.transformer.text_projection` prints and is followed by the completion line above.
  - `MCPProbeModelInspect` (thread `Thread-32 (prompt_worker)`, `ModelPatcherDynamic` -> `UNetModel`): Linear total 743 / quantized 583 / convrot_true 583 / convrot_false 0 / convrot_missing 0 / layouts `{TensorWiseINT8Layout: 583}`; Conv2d total 51 / quantized 7 / convrot_true 7 / convrot_false 0 / convrot_missing 0 / layouts `{SDXLConvRot4DInt8Layout: 7}`.
  - All 7 quantized Conv2d modules are `SDXLQuantizedConv2d` / `QuantizedTensor` / `SDXLConvRot4DInt8Layout` / `convrot: true`: `input_blocks.8.0.in_layers.2`, `output_blocks.0.0.in_layers.2`, `output_blocks.1.0.out_layers.3`, `output_blocks.1.0.skip_connection`, `output_blocks.2.0.out_layers.3`, `output_blocks.4.0.out_layers.3`, `output_blocks.5.0.out_layers.3`.
  - The 8 sampled quantized Linear modules are all `Linear` / `QuantizedTensor` / `TensorWiseINT8Layout` / `convrot: true`: `input_blocks.4.1.proj_in`, `input_blocks.7.1.transformer_blocks.4.attn1.to_out.0`, `input_blocks.8.1.transformer_blocks.3.attn1.to_out.0`, `middle_block.1.transformer_blocks.2.attn1.to_v`, `output_blocks.0.1.transformer_blocks.0.attn1.to_out.0`, `output_blocks.1.1.transformer_blocks.0.attn1.to_out.0`, `output_blocks.1.1.transformer_blocks.9.attn2.to_q`, `output_blocks.2.1.transformer_blocks.8.attn1.to_v`.
- Item 3 CLIP encode / conditioning: conditioning entry shape [1, 77, 2048], dtype torch.float32, numel 157696, non_empty true, is_finite true, min -120.7790756225586, max 126.59933471679688, abs_mean 0.159702330827713. Full generation succeeded; logs since restart contain 0 `Traceback` / `Exception` / `RuntimeError`.
- Item 4 (un-rotation sanity): refers to the 25-seed trajectory gate (Gate C). The LoRA-free Gate C PASS recorded in 8.3 is unchanged and was not re-run in this Gate B run; the post-25b2e9d 25-seed re-run remains a Gate C open item as stated in 8.3.

### 10.3 Updated Gate B checklist (supersedes the Gate B entries of 8.3 and 8.6)

- [x] CLIP-side `unexpected` `.comfy_quant` / `.weight_scale` count = 0: measured via log_capture (one `position_ids` unexpected key, zero quantized keys); `unet unexpected` 0; `unet missing` 0.
- [x] Per-module inspection: sampled Linear and all 7 quantized Conv2d weights are `QuantizedTensor` with `_params.convrot == True` (measured).
- [x] CLIP encode health: conditioning non-empty and finite, no RuntimeError or quant_config error, full generation success with directly viewed normal image.
- [x] Formal acceptance of the missing log-line deviation: `Using MixedPrecisionOps for text encoder` and `Using mixed precision operations` are not emitted on this path (10.4); substitute evidence is recorded; Owner acceptance pending. Accepted by Owner 2027-01-02 (Section 16).
- Gate C (LoRA-enabled), Gate D remaining pairs, SDXL LoRA per-instance measurement, shared wrapper cleanup and the final report remain as stated in 8.3 / 8.6.

### 10.4 Why the two Section 3 Gate B log lines are not emitted

- `Using mixed precision operations` (`comfy/ops.py` L2027) is logged only inside `pick_operations()` when `model_config.quant_config` is set. The separated SDXL loader does not call `pick_operations`; it builds `unet_ops` locally from the resolved stock `mixed_precision_ops` (`build_sdxl_unet_operations`) and passes it via `model_options["custom_operations"]`. Hence the core log line is not executed; the loader logs `[SDXL INT8] Loading checkpoint on stock MixedPrecisionOps (...)` instead.
- `Using MixedPrecisionOps for text encoder` (`comfy/sd1_clip.py` L115) is logged only in the `operations is None` branch. The loader passes `te_model_options["custom_operations"] = build_sdxl_clip_operations(te_dtype)`, built directly from stock `mixed_precision_ops(quant_config={"mixed_ops": True}, full_precision_mm=True)`, so `sd1_clip.py` takes the supplied-operations branch and emits no log line although the ops object is stock MixedPrecisionOps.
- Both omissions are consequences of the intentional local / custom_operations separation design (avoiding global `comfy.ops.mixed_precision_ops` wrappers from other families); the substitute measurements in 10.2 show quantized weights, layouts and conditioning produced through the stock ops path.

## 11. Gate C Addendum (2027-01-02): protocol-conformant LoRA-free re-run and LoRA-enabled protocol definition

This addendum does not rewrite any earlier text. It records the Gate C LoRA-free re-run on the current code and defines the Gate C LoRA-enabled 25-seed trajectory protocol before its measurement.

### 11.1 Gate C LoRA-free re-run (SDPA attention, 2027-01-02)

- Instrument: comfyui-mcp fork probe_version 4 (`MCPProbeTrajectorySampler` node + `get_system_stats action:"identity" mode:"trajectory_compare"`), production ComfyUI PID 24952, MCP only.
- Attention: the live ComfyUI launch arguments include `--use-sage-attention`, so the first run at the live default attention was SageAttention and was excluded as non-conformant (mean final cosine 0.93632). Both models were then patched with core `ModelAttentionBackend` (`attention:"pytorch attention"`, ComfyUI `attention_pytorch` = SDPA) for the protocol-conformant run.
- Protocol: 25 canonical seeds `42,137,849,2024,7391,18429,53082,149206,382715,826401,1938502,4710928,8391642,15820493,36192847,71058294,128491703,285039184,491730285,762019483,938174026,1409285713,2683910547,3851729406,4195820371`; 1024x1024; steps 25; cfg 7.0; dpmpp_2m / karras; denoise 1.0; prompt `masterpiece, best quality, 1girl, solo, standing, simple background`; negative empty; FP16 `waiIllustriousSDXL_v170.safetensors` via `CheckpointLoaderSimple`; INT8 `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors` via `HSWQCheckpointLoader` (`weight_dtype:"SDXL ConvRot INT8"`, `device:"cuda:0"`).
- FP16: prompt `2782601f-8f8e-48bc-a9f4-5d6e79cd5cc0` -> success, Duration 298.57 s (node `seconds_total` 296.857 s, average 11.87 s/seed), output `hswq_gate_c_sdpa_fp16_00001_.png`.
- INT8: prompt `d6357182-d078-4c16-adb1-fb9f6a6691c9` -> success, Duration 289.36 s (node `seconds_total` 287.626 s, average 11.51 s/seed), output `hswq_gate_c_sdpa_int8_00001_.png`.
- `trajectory_compare` (seed_count 25): final_cosine min 0.8200173 / mean 0.9504542 / max 0.9962623; same_image_seeds 7; bifurcated_seeds 0; mean_x_cos 0.9856562; mean_x0_cos 0.9604431; pass_condition true (mean >= 0.95 and 0/25 bifurcated).
- Visual: seed 42 images of both branches directly viewed (`get_image`): both normal illustrations, no black/noise (seed 42 final_cos 0.96044, verdict `drifted (different image)` matches the visible composition difference).
- Note: the previous v3.8.4 record reported per-seed wall times 10.11 s (FP16) vs 8.42 s (INT8); this live production re-run measures 298.57 s vs 289.36 s total (INT8 about 3.1% faster). Both are recorded as measured values, not assumed.

### 11.2 Gate C LoRA-enabled 25-seed trajectory gate: protocol definition (fixed before measurement)

- Purpose: Gate C LoRA-enabled trajectory gate; also the Section 8.6 measurement "measure whether SDXL LoRA requires `LowVramPatch` / dynamic bake wrappers".
- Models: reference FP16 `waiIllustriousSDXL_v170.safetensors` via `CheckpointLoaderSimple`; candidate INT8 `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors` via `HSWQCheckpointLoader` (`weight_dtype:"SDXL ConvRot INT8"`, `device:"cuda:0"`).
- LoRA: `Quality\add-detail-xl.safetensors` (size 228,452,344 bytes, SHA-256 `0d9bd1b873a7863e128b4672e3e245838858f71469a3cec58123c16c06f83bd7`), applied identically to BOTH branches with the core `LoraLoader` node: `strength_model = 1.0`, `strength_clip = 1.0`.
- Graph order (same for both branches): checkpoint loader (MODEL, CLIP) -> `LoraLoader` -> its MODEL -> `ModelAttentionBackend` (`attention:"pytorch attention"`, SDPA) -> `MCPProbeTrajectorySampler`; its CLIP -> both `CLIPTextEncode` nodes (positive and negative prompt). Rendered image: sampler `image_seed=42` LATENT -> `VAEDecode` (`sdxl_vae.safetensors`) -> `SaveImage`.
- Sampling protocol identical to 11.1: the same 25 canonical seeds, 1024x1024, steps 25, cfg 7.0, dpmpp_2m / karras, denoise 1.0, prompt `masterpiece, best quality, 1girl, solo, standing, simple background`, negative empty.
- Capture slots: `gate_c_lora_fp16` (reference), `gate_c_lora_int8` (candidate); compare via `trajectory_compare` over all 25 common seeds.
- Pass condition: mean final cosine >= 0.95 AND 0/25 bifurcated (same thresholds: same_image_cos 0.98, bifurc_drop 0.05).
- Visual check: directly view both saved images (`hswq_gate_c_lora_fp16_00001_.png`, `hswq_gate_c_lora_int8_00001_.png`) via `get_image`.
- Wall time: record history Duration and node `seconds_total` for both branches.

### 11.3 Gate C LoRA-enabled result (measured 2027-01-02)

- Run: production ComfyUI PID 24952, probe_version 4, MCP only; same 25 canonical seeds, 1024x1024, steps 25, cfg 7.0, dpmpp_2m / karras, denoise 1.0, SDPA attention (`ModelAttentionBackend` `"pytorch attention"`), prompt / negative as in 11.1.
- FP16+LoRA: prompt `fbccd526-f9f0-48d5-9807-f5799679d408` -> success, Duration 300.07 s (node seconds_total 297.978 s, average 11.92 s/seed), output `hswq_gate_c_lora_fp16_00001_.png`.
- INT8+LoRA: prompt `f52732b2-b0b7-45ce-97b1-686e5c33ff4f` -> success, Duration 291.81 s (node seconds_total 289.813 s, average 11.59 s/seed), output `hswq_gate_c_lora_int8_00001_.png`.
- `trajectory_compare` (`gate_c_lora_fp16` vs `gate_c_lora_int8`, seed_count 25): final_cosine min 0.6666648 / mean 0.9490918 / max 0.9935581; same_image_seeds 10; bifurcated_seeds 0; mean_x_cos 0.9850076; mean_x0_cos 0.9574481; pass_condition false (mean 0.9490918 < 0.95 by 0.000908; bifurcated 0/25 satisfies the second condition).
- Worst seed: seed 4710928 final_cos 0.6666648 (max_step_drop 0.04416 at step 16, not bifurcated). Seed 42 final_cos 0.9909801 (same-image).
- Visual: seed 42 images of both branches directly viewed via `get_image`: both normal illustrations, visually near-identical (matches the same-image verdict for seed 42).
- Result: the Gate C LoRA-enabled 25-seed trajectory gate is **FAIL** (mean final cosine below the 0.95 threshold); 0/25 bifurcated. The SDXL LoRA path itself ran successfully in both branches (success, normal images).
- This records the 8.6 measurement request "measure whether SDXL LoRA requires LowVramPatch / Dynamic bake wrappers (LoRA-enabled 25-seed gate)": the gate measured FAIL as above; whether wrapper or per-instance patcher changes are required is not asserted here, and no implementation was made.

## 12. Consolidated progress up to Gate C (2027-01-02)

This addendum is a status summary as of 2027-01-02 through Gate C. It does not rewrite earlier text; where statuses differ, this section supersedes the matching earlier checklist entries.

### 12.1 Gate status summary

- Gate A: COMPLETE (measured 2027-01-02, Section 9). Strict `is` identity 26/26 unchanged (24 same + 2 unchanged_absent) after SDXL ConvRot INT8 and after non-SDXL SDXL FP16 (fresh process PID 36480). The prompt-worker-thread HSWQ ConvRot scope flags were measured directly with probe_version 2 `worker_state` on fresh PID 44632: `scope_active_attr_present: false`, `scope_active: null`, `should_inject_int8_conv: false` at fresh start, after SDXL ConvRot INT8, and after SDXL FP16 (same worker thread `thread_ident: 9392`, `Thread-32 (prompt_worker)`).
- Gate B: MEASUREMENT COMPLETE; one Owner acceptance item remains (Section 10). Measured with probe_version 3 `log_capture` + `MCPProbeModelInspect` on PID 40452: `clip_unexpected: 1` (only non-quantized `clip_l.transformer.text_model.embeddings.position_ids`; zero `.comfy_quant` / `.weight_scale` keys), `unet_unexpected: 0`, `unet_missing: 0`, `clip_missing: 1` (`clip_l.logit_scale`); Linear total 743 / quantized 583 / convrot_true 583 / TensorWiseINT8Layout 583; Conv2d total 51 / quantized 7 / convrot_true 7 / SDXLConvRot4DInt8Layout 7; conditioning [1,77,2048] non_empty true is_finite true; full generation success with directly viewed normal images. The two Section 3 Gate B log lines (`Using MixedPrecisionOps for text encoder`, `Using mixed precision operations`) are not emitted by design (10.4); Owner acceptance is pending.
- Gate C: LoRA-free 25-seed trajectory gate re-run PASS (SDPA attention); LoRA-enabled 25-seed trajectory gate FAIL (mean final cosine below 0.95). Recorded in Section 11.

### 12.2 Gate C numbers (2027-01-02)

| Test | mean final cosine | bifurcated | same-image | verdict |
| --- | --- | --- | --- | --- |
| Gate C LoRA-free (SDPA) | 0.9504542 (min 0.8200173, max 0.9962623; mean_x_cos 0.9856562, mean_x0_cos 0.9604431) | 0/25 | 7/25 | PASS |
| Gate C LoRA-enabled (SDPA) | 0.9490918 (min 0.6666648, max 0.9935581; mean_x_cos 0.9850076, mean_x0_cos 0.9574481) | 0/25 | 10/25 | FAIL (0.95 - 0.0009082) |

- Protocol: 25 canonical seeds, 1024x1024, steps 25, cfg 7.0, dpmpp_2m / karras, denoise 1.0, prompt `masterpiece, best quality, 1girl, solo, standing, simple background`, negative empty; FP16 `waiIllustriousSDXL_v170.safetensors` (`CheckpointLoaderSimple`) vs INT8 `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors` (`HSWQCheckpointLoader`, `weight_dtype:"SDXL ConvRot INT8"`, `device:"cuda:0"`). LoRA-enabled run adds `LoraLoader` with `Quality\add-detail-xl.safetensors`, `strength_model: 1.0`, `strength_clip: 1.0` on both branches (11.2).
- Wall time (live production ComfyUI, history Duration / node seconds_total): LoRA-free FP16 298.57 s / 296.857 s vs INT8 289.36 s / 287.626 s; LoRA-enabled FP16 300.07 s / 297.978 s vs INT8 291.81 s / 289.813 s.
- Visual: LoRA-free seed 42 images (`hswq_gate_c_sdpa_fp16_00001_.png`, `hswq_gate_c_sdpa_int8_00001_.png`) and LoRA-enabled seed 42 images (`hswq_gate_c_lora_fp16_00001_.png`, `hswq_gate_c_lora_int8_00001_.png`) were directly viewed via `get_image`; both branches are normal illustrations, no black/noise; LoRA-enabled seed 42 is same-image (final_cos 0.9909801).
- Attention note: live ComfyUI is launched with `--use-sage-attention`; the Gate C runs above use core `ModelAttentionBackend` (`attention:"pytorch attention"` = SDPA) to satisfy the protocol. An initial LoRA-free run at the live default SageAttention was excluded as non-conformant (mean final cosine 0.93632).
- LoRA-enabled FAIL: the pre-defined criterion (mean final cosine >= 0.95 AND 0/25 bifurcated) is not met because 0.9490918 < 0.95 by 0.0009082 (bifurcated 0/25 is satisfied). Both branches ran successfully and the viewed images are normal. No wrapper or per-instance patcher implementation was made.

### 12.3 Updated checklist through Gate C (supersedes earlier checklist entries where they differ)

- [x] Gate A strict `is` identity measurement and prompt-worker-thread HSWQ ConvRot scope flag measurement (Section 9).
- [x] Gate B measurements: CLIP DEBUG unexpected quant keys = 0, unet unexpected/missing = 0, per-module QuantizedTensor/convrot = True (583/583 Linear, 7/7 Conv2d), conditioning finite/non-empty, normal images (Section 10).
- [x] Gate B formal Owner acceptance of the two missing log lines (`Using MixedPrecisionOps for text encoder`, `Using mixed precision operations`) (10.4). Accepted by Owner 2027-01-02 (Section 16).
- [x] Gate C LoRA-free 25-seed trajectory gate re-run on the current code with SDPA: PASS (mean final cosine 0.9504542, bifurcated 0/25); visual check and wall time recorded (11.1).
- [x] Gate C LoRA-enabled 25-seed trajectory gate: FAIL (mean final cosine 0.9490918 < 0.95; bifurcated 0/25). Definition in 11.2, result in 11.3; closed as accepted by Owner ruling 2027-01-02 (HSWQ quantized model accuracy, not a loader defect; Section 15).
- Gate D remaining pairs, SDXL LoRA dependency decision / possible per-instance patcher, shared wrapper cleanup, and the final cross-check report remain open (Sections 3, 8.3, 8.6).

## 13. Gate D scope correction (2027-01-02, Owner ruling)

Z-Image hybrid ConvRot NVFP4 is TC-only by design. The `use_tc=False` parity path is not assumed, so the Gate D parity test is withdrawn and is not a test target. Gate D remaining runs are Qwen hybrid ConvRot W4A8 with explicit SDXL ordering pairs and `.config`-keyed LoRA load verification only. This section supersedes the Z-Image NVFP4 parity entries in Sections 3 and 8.3 / 8.6.
## 14. Gate D completion (2027-01-02)

This addendum records the remaining Gate D items as measured in production ComfyUI through MCP. It supersedes the remaining Gate D entries in Sections 8.3 and 8.6.

### 14.1 `.config`-keyed LoRA loader fix and verification

- Fix: `patches/comfy_quant_int8.py` `load_lora_counted` now includes the core `.config` loop (`comfy/lora.py` L94-97: `patch_dict[key] = ("config", (lora[key],))`, `loaded_keys.add(key)`); `_KEY_VER` raised 6 -> 7. `load_lora_for_models_counted` adds `_config_patch_attached()` (checks `ConfigurableModule` through `get_model_object`) so applied `.config` keys count in `applied_unet` / `applied_clip` instead of `mapped_but_not_attached`. `_per_lora_bake_verdict` excludes `.config` keys from bakeable keys and returns `N/A_CONFIG_only` for config-only LoRAs. The same fix is applied to the duplicate implementation in `nodes/qwen image convrot w4a8/comfy_quant_w4a8.py`.
- Live sync: both files copied to live `custom_nodes/ComfyUI-HSWQ-Loader-and-Tools`; content matches the repository (CRLF preserved); ComfyUI restarted (PID 9852).
- Test LoRA: HF `comfyanonymous/minimax_h3_experiments` `loras/minimax_h3_fast_sol_kitchen_attention_test_lora.safetensors`, 8,541 bytes, SHA-256 `35b8b5551f8123514597a9b8e4ae8f518e5dcc5d7a472457f7d0d274cd51210b`, 52 `.config` keys (blocks 0-49 and token_refiner blocks 0-1).
- Armed wrapper identity: after loading Qwen W4A8, `get_system_stats action:"identity"` snapshot showed `comfy.lora.load_lora` = `load_lora_counted` (`comfy_quant_int8.py` L2088) and `comfy.sd.load_lora_for_models` = `load_lora_for_models_counted` (L2163).
- Runtime test: new PID 9852, after Qwen W4A8 load armed the shared apply; `HSWQFP8E4M3UNetLoader` `Moody-Krea2-Mix-CollectorEdition_hswq_r128_1on_b5s5_convrot_int8.safetensors` (`weight_dtype:"int8_tensorwise"`) -> `LoraLoaderModelOnly` (strength_model 1.0) -> `MCPProbeModelInspect`; prompt `85ef7f69-2e74-443a-8dfe-2b613bad3520` success. Measured: `lora key not loaded` 0; `NOT LOADED` 24 (blocks 28-49 and token_refiner 0-1, same as core); Status `applied_keys=28 (unet=28 clip=0) | skipped_keys=24 | strength_model=1.0 | strength_clip=0 | APPLIED`; `file_keys=52 mapped=52 not_mapped=0 mapped_not_attached=24`. Before the fix the armed wrapper reported `lora key not loaded` 52, `applied_keys=0`, `skipped_keys=52`, `SKIPPED`.
- Result: PASS (core behavior restored for `.config` keys; Status counting corrected).

### 14.2 Qwen W4A8 explicit SDXL ordering pairs

- Protocol: SDXL ConvRot INT8 baseline: `HSWQCheckpointLoader` `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors`, `weight_dtype:"SDXL ConvRot INT8"`, `device:"cuda:0"`, VAE `sdxl_vae.safetensors`, 1024x1024, steps 20, cfg 5.0, euler/simple, seed 42, prompt `masterpiece, best quality, 1girl, solo, standing, simple background`, negative empty. Qwen W4A8 run: `HSWQFP8E4M3UNetLoader` `qwen-image-editablitrated-v1.6_hswq_1off_r600_hybrid_convrot_w4a8.safetensors` `weight_dtype:"QwenImage ConvRot W4A8"`, `CLIPLoader` `Qwen2.5-VL-7B-Instruct-abliterated_converted_hswq_convrot_int8.safetensors` type `qwen_image`, `VAELoader` `qwen_image_vae.safetensors`, `EmptySD3LatentImage` 1024x1024, `ModelSamplingAuraFlow` shift 3.1, `KSampler` 10 steps, cfg 2.5, euler/simple, seed 42, same prompt/negative.
- Sequence A (fresh process; SDXL -> Qwen W4A8 -> SDXL): SDXL before prompt `baa7c542-2d91-4e6f-8e24-8e7d52c32fcd` success, `gate_d_seqA_sdxl_before_00001_.png`, IDAT SHA-256 `b9206b96006127fcbf8d66f0e94c6e78efb040d1da65bdccae4112e134e21ade`; Qwen W4A8 prompt `41cc2c9d-b2ec-4055-adf8-0b35a96a5865` success, `gate_d_seqA_qwen_00001_.png`, IDAT SHA-256 `c7f2e5ef892ead47315c751a76c06cf24535a4534757ad171a0959b656931390`; SDXL after prompt `58e4efcb-5271-4b4a-ac5c-53b0ab821cd8` success, `gate_d_seqA_sdxl_after_00001_.png`. Result: `max_diff=0`, `mean_diff=0`, IDAT same as baseline.
- Sequence B (fresh process; Qwen W4A8 -> SDXL): Qwen W4A8 prompt `124c9000-d558-4c16-b504-fa0285c54710` success, `gate_d_seqB_qwen_00001_.png` (IDAT same as sequence A Qwen); SDXL prompt `8c4980d7-2f31-4453-a9f3-620234eb4f5a` success, `gate_d_seqB_sdxl_00001_.png`. Result: `max_diff=0`, `mean_diff=0`, IDAT same as baseline.
- Images were retrieved directly with `get_image`; SDXL outputs are pixel-identical to the baseline.
- Result: PASS.

### 14.3 Z-Image hybrid ConvRot NVFP4 TC two-order pairs

- Protocol: Z-Image hybrid: `HSWQFP8E4M3UNetLoader` `moodyProMix_collectorsEdition_hswq_r128_nv99_tcon_hybrid_convrot_nvfp4.safetensors`, `weight_dtype:"Z Image ConvRot NVFP4"`, `CLIPLoader` `qwen3_4b_abliterated_hswq_convrot_int8.safetensors` type `lumina2`, `VAELoader` `Ultra-flux1.vae.safetensors`, 1024x1024 `EmptySD3LatentImage`, `ModelSamplingAuraFlow` shift 3.1, `KSampler` 12 steps, cfg 2.4, euler/simple, seed 42, same prompt/negative. SDXL baseline as in 14.2.
- Sequence C (fresh process; SDXL -> Z-Image hybrid -> SDXL): SDXL before prompt `2c2bf571-815b-4164-a2ed-0b4754b8467a` success, `gate_d_seqC_sdxl_before_00001_.png`, IDAT `b9206b96006127fcbf8d66f0e94c6e78efb040d1da65bdccae4112e134e21ade`; Z-Image prompt `5a068560-bc42-4ce8-a489-97387815b2fb` success, `gate_d_seqC_zi_00001_.png`, IDAT SHA-256 `c999c51355a4ca273cd94f00eb96b69717f88ca12db35c7e071fe4cf16ae09e9`; SDXL after prompt `09d27de4-8bde-4cbc-a0a6-9f47c44f96ad` success, `gate_d_seqC_sdxl_after_00001_.png`. Result: `max_diff=0`, `mean_diff=0`, IDAT same as baseline.
- Sequence D (fresh process; Z-Image hybrid -> SDXL): Z-Image prompt `c712aa2f-71d1-45ab-924f-6394dcf8e1a6` success, `gate_d_seqD_zi_00001_.png` (IDAT same as sequence C Z-Image); SDXL prompt `ff1adc52-a96f-4226-b1b7-02046946fb0b` success, `gate_d_seqD_sdxl_00001_.png`. Result: `max_diff=0`, `mean_diff=0`, IDAT same as baseline.
- Images were retrieved directly with `get_image`; SDXL outputs are pixel-identical to the baseline.
- Result: PASS.

### 14.4 Gate D checklist status

- [x] `.config`-keyed LoRA load verification and loader fix (14.1).
- [x] Qwen Image W4A8 explicit SDXL ordering pairs (14.2).
- [x] Z-Image hybrid ConvRot NVFP4 TC standalone two-order pairs (14.3).
- SDXL ConvRot NVFP4: obsolete, excluded. Z-Image NVFP4 parity (`use_tc=False`): TC-only design, excluded.
- Gate D: COMPLETE (all Gate D test items). Items outside Gate D remain as recorded in Sections 8.3, 8.6, 12.3, and 13.
## 15. Gate C LoRA-enabled closure (2027-01-02, Owner ruling)

Owner ruling: the Gate C LoRA-enabled 25-seed result (mean final cosine 0.9490918 < 0.95; bifurcated 0/25) is a quantization-model accuracy matter of the HSWQ quantized pack, not a loader-code defect. It is accepted and closed as clear for this plan. No loader-side change is requested for this Gate C result. The measured FAIL record remains in Section 11.3 without rewriting; only the checklist status in Section 12.3 is updated to closed. Other open items outside Gate C remain as recorded.
## 16. Gate B formal acceptance (2027-01-02, Owner acceptance)

Owner acceptance (2027-01-02): the Gate B deviation where `Using MixedPrecisionOps for text encoder` and `Using mixed precision operations` are not emitted is accepted as legitimate by design. The separated SDXL loader builds stock `mixed_precision_ops` locally and passes it through `custom_operations` (avoiding global `comfy.ops.mixed_precision_ops` wrappers), so the branches containing those log statements are intentionally not entered. The substitute measurements recorded in Sections 10.2 and 10.3 are accepted as fulfilling Gate B. Gate B is closed as accepted; the measurement records in Section 10 remain unchanged, and the checklist entries in Sections 8.6, 10.3, and 12.3 are updated to closed.
## 17. Shared wrapper removal completion (2027-01-02)

- Removed from `patches/comfy_quant_int8.py` (commit `3e8c649`): `_patch_checkpoint_loader_simple_int8_scope`, `_patch_model_patcher_lora_logs`, `_patch_lora_loader_name_context`, `_patch_loras_folder_path_name`, `_patch_load_torch_file_lora_name`, `_patch_load_lora_key_counts`; their calls and flags were removed from `apply_comfy_quant_int8_patches()`. Diff: 432 deletions, 0 insertions. Live `custom_nodes/ComfyUI-HSWQ-Loader-and-Tools` synced; pre-change backups are outside the repository (`shared_wrapper_removal_20270102/`).
- Runtime verification after ComfyUI restart (fresh PID 37796), identity snapshot before and after Qwen W4A8 load: `comfy.model_patcher.ModelPatcher.patch_weight_to_device` = stock (`model_patcher.py` L924), `comfy.lora.load_lora` = core (`lora.py` L41), `comfy.sd.load_lora_for_models` = core (`sd.py` L118), `nodes.LoraLoader.load_lora` = stock (`nodes.py` L740), `folder_paths.get_full_path` / `get_full_path_or_raise` = stock, `comfy.sd.load_checkpoint_guess_config` = stock (`sd.py` L2372). `comfy.utils.load_torch_file` remains wrapped by the separate existing `upscale_pth_compat` patch (not part of this removal).
- Smoke runs after removal: Qwen W4A8 prompt `a079684b-8923-4c3f-be98-bce09615dcf2` success, `gate_d_after_wrapper_removal_qwen_00001_.png` `max_diff=0` / IDAT same as baseline (`c7f2e5ef892ead47315c751a76c06cf24535a4534757ad171a0959b656931390`); SDXL ConvRot INT8 prompt `4823b5b6-a253-495f-a68f-2a9914b7889a` success, `max_diff=0` / IDAT same (`b9206b96006127fcbf8d66f0e94c6e78efb040d1da65bdccae4112e134e21ade`); Z-Image hybrid TC prompt `cc5f2528-cff4-4a0d-b1bf-ba6e10697eae` success, `max_diff=0` / IDAT same (`c999c51355a4ca273cd94f00eb96b69717f88ca12db35c7e071fe4cf16ae09e9`).
- Functional shared apply pieces retained intentionally (Owner clarification 2027-01-02): `_patch_ops_decode_and_conv`, `_patch_comfy_kitchen_int8_gemm_fallback`, `_patch_comfy_kitchen_rms_rope_fallback`, `_patch_model_patcher_dynamic_int8_lora_bake`, `_patch_load_models_gpu_int8_nunchaku_handoff`, `_patch_controllora_int8_dequant`, `_patch_lowvram_patch_float_intermediate`, `_patch_convert_old_quants`. They are needed by non-SDXL families and are not removal targets; `apply_comfy_quant_int8_patches()` remains for non-SDXL callers.
## 18. Final report (2027-01-02)

This final report covers the SDXL ConvRot INT8 global-patch separation plan as of 2027-01-02. Earlier measurement records and accepted deviations remain in Sections 8-17; this section only consolidates status, measured values, and still-unmeasured items.

### 18.1 Gate status

- Gate A: COMPLETE. Strict `is` identity measured 26/26 unchanged (24 same + 2 `unchanged_absent`: `comfy.ops._decode_comfy_quant_conf`, `comfy.weight_adapter.lora.LoraDiff.calculate_weight`) after SDXL ConvRot INT8 and after non-SDXL FP16 SDXL load. Prompt-worker-thread flags (probe_version 2, PID 44632, thread 9392 `Thread-32 (prompt_worker)`): `scope_active_attr_present: false`, `scope_active: null`, `should_inject_int8_conv: false` at fresh start, after SDXL INT8, and after SDXL FP16.
- Gate B: COMPLETE and formally accepted by Owner (Section 16). Measured on PID 40452, probe_version 3: `clip_unexpected: 1` only `clip_l.transformer.text_model.embeddings.position_ids` (zero `.comfy_quant` / `.weight_scale`), `unet_unexpected: 0`, `unet_missing: 0`, `clip_missing: 1` (`clip_l.logit_scale`); Linear total 743 / quantized 583 / convrot_true 583 / `TensorWiseINT8Layout` 583; Conv2d total 51 / quantized 7 / convrot_true 7 / `SDXLConvRot4DInt8Layout` 7; conditioning shape [1,77,2048], dtype float32, numel 157696, non_empty true, is_finite true, min -120.7790756225586, max 126.59933471679688, abs_mean 0.159702330827713; generation success with normal viewed image. The two original Gate B log lines are not emitted by design (stock ops supplied through `custom_operations`); substitute evidence is accepted (Section 16).
- Gate C: LoRA-free PASS; LoRA-enabled FAIL accepted and closed by Owner ruling as HSWQ quantized-model accuracy, not a loader defect (Section 15). Protocol: 25 canonical seeds, 1024x1024, steps 25, cfg 7.0, dpmpp_2m / karras, denoise 1.0, SDPA attention, prompt `masterpiece, best quality, 1girl, solo, standing, simple background`, negative empty. LoRA-free: mean final cosine 0.9504542 (min 0.8200173, max 0.9962623; mean_x_cos 0.9856562, mean_x0_cos 0.9604431), bifurcated 0/25, same-image 7/25, PASS; wall FP16 298.57 s / node 296.857 s vs INT8 289.36 s / node 287.626 s. LoRA-enabled (`Quality\add-detail-xl.safetensors`, strengths 1.0): mean final cosine 0.9490918 (min 0.6666648, max 0.9935581; mean_x_cos 0.9850076, mean_x0_cos 0.9574481), bifurcated 0/25, same-image 10/25, FAIL (0.95 - 0.0009082); wall FP16 300.07 s / 297.978 s vs INT8 291.81 s / 289.813 s. Images fetched and viewed via `get_image`.
- Gate D: COMPLETE (Section 14). v3.8.4 recorded regressions (SD1.5, Krea2, MOSS, Flux1 W4A8, Model Patch, ControlNet, Z-Image NVFP4 TC) stood at `max_diff=0`. New 2027-01-02 runs: SDXL ConvRot INT8 baseline (this addendum protocol: prompt `masterpiece, best quality, 1girl, solo, standing, simple background`, 1024x1024, steps 20, cfg 5.0, euler/simple, seed 42) IDAT SHA-256 `b9206b96006127fcbf8d66f0e94c6e78efb040d1da65bdccae4112e134e21ade`. Qwen W4A8 ordering pairs (SDXL -> Qwen W4A8 -> SDXL and Qwen W4A8 -> SDXL) both `max_diff=0` and IDAT identical to baseline; Qwen output IDAT `c7f2e5ef892ead47315c751a76c06cf24535a4534757ad171a0959b656931390`. Z-Image hybrid TC ordering pairs (SDXL -> Z-Image hybrid -> SDXL and Z-Image hybrid -> SDXL) both `max_diff=0` and IDAT identical to baseline; Z-Image output IDAT `c999c51355a4ca273cd94f00eb96b69717f88ca12db35c7e071fe4cf16ae09e9`. `.config`-keyed LoRA check: after fix `lora key not loaded` 0, `NOT LOADED` 24, `applied_keys=28 (unet=28 clip=0)`, `skipped_keys=24`, `APPLIED` (Section 14.1); the later shared-wrapper removal restores core `comfy.lora.load_lora` (Section 17), which handles `.config` natively.
- Gate E: hygiene checks applied: added document text ASCII-only, LF-only, `git diff --check` clean, `nodes/sd1.5 int8/` unchanged, working tree clean at each completed commit.
- Shared wrapper removal: COMPLETE for the 5 log/LoRA wrappers and `_patch_checkpoint_loader_simple_int8_scope` (commit `3e8c649`, 432 deletions), live synced and smoke-verified with `max_diff=0` for Qwen W4A8, SDXL ConvRot INT8, and Z-Image hybrid TC after fresh restart (PID 37796); identity snapshot shows stock functions for `ModelPatcher.patch_weight_to_device`, `comfy.lora.load_lora`, `comfy.sd.load_lora_for_models`, `nodes.LoraLoader.load_lora`, `folder_paths.get_full_path` / `get_full_path_or_raise`, and `comfy.sd.load_checkpoint_guess_config`. Functional shared apply pieces retained per Owner clarification (Section 17).

### 18.2 Still unmeasured / remaining items

- SDXL LoRA dependency on `LowVramPatch` / Dynamic bake wrappers: not separately measured/decided; `SDXLModelPatcher` / per-instance SDXL patcher is not implemented. Gate C LoRA-enabled FAIL is closed as quantized-model accuracy and requests no loader change (Section 15).
- Individual necessity of `_patch_comfy_kitchen_rms_rope_fallback` for SDXL: unmeasured; retained globally as the Blackwell `sm_120` safety fallback.
- Pre-change SDXL 25-seed value for the former custom Linear INT8 path and `int8_linear_calls` comparison: not recorded; the current design uses stock MixedPrecisionOps (dequant + FP linear).
- Excluded targets: SDXL ConvRot NVFP4 (retired), Z-Image NVFP4 parity (`use_tc=False`, TC-only design).
## 19. SDXL LoRA effectiveness verification without global wrappers (2027-01-02)

This addendum records the remaining SDXL LoRA verification item using ComfyUI MCP in a fresh process. It does not change the Gate C quantization-accuracy record.

- Environment: fresh ComfyUI process PID 40828, probe_version 4, MCP only. Before the SDXL load, identity snapshot showed `LowVramPatch.__call__` = stock `model_patcher.py` L202, `ModelPatcherDynamic.load` = stock `model_patcher.py` L1938, `ModelPatcher.load` = stock `model_patcher.py` L1011, `comfy.lora.load_lora` = core `lora.py` L41, `comfy.sd.load_lora_for_models` = core `sd.py` L118. `comfy.ops.mixed_precision_ops` was the pre-existing import-time `hswq-dit-lock` wrapper only. No `comfy_quant patches applied` log was emitted in this fresh process, and no non-SDXL family was loaded before or during this test.
- Workflow: `HSWQCheckpointLoader` with `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors`, `weight_dtype:"SDXL ConvRot INT8"`, `device:"cuda:0"`; 1024x1024, steps 20, cfg 5.0, euler/simple, seed 42, prompt `masterpiece, best quality, 1girl, solo, standing, simple background`, negative empty.
- Baseline without LoRA: prompt `15153d10-2980-498b-a551-92234525eb4f` success, output `hswq_mcp_lora_check_base_00001_.png`, IDAT SHA-256 `b9206b96006127fcbf8d66f0e94c6e78efb040d1da65bdccae4112e134e21ade`; logs `SDXLClipModel ... 0 patches attached`, `Model SDXL ... 0 patches attached`.
- With LoRA: `LoraLoader` `Quality\add-detail-xl.safetensors` (strength_model 1.0, strength_clip 1.0), prompt `5a87d5d4-d40a-44eb-ad26-da47fea3d340` success, output `hswq_mcp_lora_check_lora_00001_.png`, IDAT SHA-256 `6443c7ca2451232b65b87e8741ea061f5ce448b0f5f8ca67578e4b12c1b69b8f`; logs `SDXLClipModel ... 264 patches attached`, `Model SDXL ... 722 patches attached`.
- Image difference: `max_diff=183`, `mean_abs_diff=5.1605173746744795`, differing pixels 1,040,284 / 1,048,576 (99.2%); the LoRA changes the output in this path.
- Identity snapshot after the LoRA run was unchanged: `LowVramPatch.__call__` stock (`model_patcher.py` L202) and `ModelPatcherDynamic.load` stock (`model_patcher.py` L1938). The SDXL load and LoRA run did not arm those global wrappers.
- Conclusion: SDXL ConvRot INT8 LoRA is effective through the stock core path without `_patch_lowvram_patch_float_intermediate` or `_patch_model_patcher_dynamic_int8_lora_bake`. A per-instance SDXL patcher (`SDXLModelPatcher`) is not required for this measured path. This is a LoRA-effectiveness result and is separate from the Gate C 0.95 quantization-accuracy result closed in Section 15.
- This resolves the remaining items in Sections 8.5, 8.6, and 18.2.
