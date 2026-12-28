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
- Special hybrids: Z-Image hybrid ConvRot NVFP4 (`weight_dtype="Z Image ConvRot NVFP4"` on `HSWQFP8E4M3UNetLoader`), Qwen hybrid ConvRot W4A8 (`weight_dtype="QwenImage ConvRot W4A8"`), and Flux1 ConvRot W4A8 (`weight_dtype="Flux1 ConvRot W4A8"`) load via their designated loader options (MCP `/object_info` verified these exact dropdown values exist) and run without touching SDXL code paths. Note explicitly: since SDXL no longer calls `_clear_zimage_parity_contamination_for_sdxl`, run both orders: SDXL → Z-Image hybrid → SDXL, and Z-Image hybrid → SDXL. If Z-Image's own global pollution breaks the second order, record it as a **Z-Image-side defect** (separate issue, not hidden with an SDXL peel).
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
- Phase 3: Live sync by file copy only (no `git pull`, no moving git refs on live), then Owner restarts ComfyUI manually (agent never restarts ComfyUI).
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
4. The agent never restarts ComfyUI and never injects test prompts through anything other than ComfyUI MCP. Live ComfyUI restarts are performed manually by the Owner. Live `custom_nodes` sync, when ordered, is file copy only (never moving live git refs).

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
