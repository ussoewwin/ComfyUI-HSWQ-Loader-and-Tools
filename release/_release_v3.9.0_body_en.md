<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.9.0.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

## Overview

**v3.9.0 completes the SDXL ConvRot INT8 separation from global INT8 monkey-patching and removes the shared LoRA/log wrappers from the INT8 patch module.** It contains the two functional commits initially shipped for this version (`e53e47a` and `3e8c649`), plus the post-audit loader fix (`0a01c7b`), the SDXL ConvRot INT8 global-patch separation plan addenda recording Gate A-E completion, and the version, changelog and release-note updates:

1. **`.config`-keyed LoRA key handling and Status counting fixed** (commit `e53e47a7876d8883b5432353eb64a85b4d555ff1`, `Fix HSWQ load_lora_counted .config key handling and Status counting`). `load_lora_counted` now mirrors the core `.config` loop (`patch_dict[key] = ("config", (lora[key],))`, `loaded_keys.add(key)`; `_KEY_VER` 6 -> 7), `load_lora_for_models_counted` adds `_config_patch_attached()` (checks `ConfigurableModule` through `get_model_object`) so applied `.config` keys count in `applied_unet` / `applied_clip`, and `_per_lora_bake_verdict` excludes `.config` keys from bakeable keys and returns `N/A_CONFIG_only` for config-only LoRAs. The same fix is applied to the duplicate implementation in `nodes/qwen image convrot w4a8/comfy_quant_w4a8.py`.
2. **Shared LoRA/log wrappers removed from `patches/comfy_quant_int8.py`** (commit `3e8c649eccd0acf751094a70b710b3c500c4d350`, `Remove shared LoRA/log wrappers and stock checkpoint INT8 scope`). Removes `_patch_checkpoint_loader_simple_int8_scope`, `_patch_model_patcher_lora_logs`, `_patch_lora_loader_name_context`, `_patch_loras_folder_path_name`, `_patch_load_torch_file_lora_name` and `_patch_load_lora_key_counts` together with their calls and flags in `apply_comfy_quant_int8_patches()` (432 deletions, 0 insertions). After this removal the stock ComfyUI functions for LoRA loading and checkpoint loading are measured again on a fresh process.
3. **SDXL ConvRot INT8 global-patch separation plan completed** (`md/2026-12-27_sdxl_convrot_int8_global_patch_separation_plan.md` Sections 9-19): Gate A strict `is` identity 26/26 unchanged, Gate B model inspection and formal Owner acceptance, Gate C 25-seed results (LoRA-free PASS; LoRA-enabled FAIL closed by Owner as quantized-model accuracy, not a loader defect), Gate D ordering pairs and `.config` LoRA verification, Gate E hygiene, final report, and the SDXL LoRA effectiveness run without global wrappers.
4. **SDXL ConvRot INT8 loader audit fixes after the initial v3.9.0 upload** (commit `0a01c7b59ffa15df9014d4d1171fe50aadc58226`, `Fix SDXL ConvRot INT8 loader device routing, partial reload factories and wrapper unwrap`). Fixes `device` being ignored on UNet/CLIP `load_device`, makes the MODEL and CLIP `cached_patcher_init` factories reload only their own half, and resolves base `mixed_precision_ops` / `_load_quantized_module` beneath closure-only or multi-family wrappers via BFS and a restored local scope. DiT-lock compute path is kept unchanged per Owner ruling; normal-load outputs and Qwen W4A8 regression output are `max_diff=0` with identical IDAT SHA-256.

| Area | Summary of change | Main files |
| --- | --- | --- |
| **Fixed** | `.config`-keyed LoRA keys handled and counted: `load_lora_counted` / `load_lora_for_models_counted` mirror core (`.config` in `patch_dict` / `loaded_keys`, `_config_patch_attached()`, `_KEY_VER` 6 -> 7); `_per_lora_bake_verdict` excludes `.config` keys and returns `N/A_CONFIG_only` | `patches/comfy_quant_int8.py`, `nodes/qwen image convrot w4a8/comfy_quant_w4a8.py` |
| **Removed** | Six shared LoRA/log wrappers and their calls/flags removed from `apply_comfy_quant_int8_patches()` (432 deletions, 0 insertions); stock `ModelPatcher.patch_weight_to_device`, `comfy.lora.load_lora`, `comfy.sd.load_lora_for_models`, `nodes.LoraLoader.load_lora`, `folder_paths.get_full_path` / `get_full_path_or_raise` and `comfy.sd.load_checkpoint_guess_config` measured again after a fresh restart | `patches/comfy_quant_int8.py` |
| **Fixed** | `device` option forwarded explicitly via `model_options["load_device"]` and `te_model_options["load_device"]` (previously ignored because `mm.get_torch_device` / `text_encoder_device` were wrapped by another custom node); `__init__.py` inner branch `device=None` fixed to `device=device` | `patches/comfy_quant_int8.py`, `__init__.py` |
| **Fixed** | `cached_patcher_init` factories reload only their target side (`output_model` / `output_clip` passed to `load_state_dict_guess_config`): MODEL factory skips CLIP, CLIP factory skips UNet load and GPU force-full-load | `patches/comfy_quant_int8.py` |
| **Fixed** | Base `mixed_precision_ops` / `_load_quantized_module` resolved via BFS over unwrap attributes and closure freevars; local restored scope around `load_state_dict_guess_config` so other families' wrappers cannot crash or alter SDXL loads | `nodes/sdxl_convrot_int8/sdxl_conv2d_ops.py`, `patches/comfy_quant_int8.py` |
| **Docs** | SDXL ConvRot INT8 global-patch separation plan addenda Sections 9-19 (Gate A-E, final report, SDXL LoRA effectiveness without global wrappers) | `md/2026-12-27_sdxl_convrot_int8_global_patch_separation_plan.md` |
| **Version / Changelog** | `__version__` and `pyproject.toml` bumped to `3.9.0`; `changelog.md` and `zhmd/CHANGELOG.md` v3.9.0 entries; English and Chinese release notes | `pyproject.toml`, `__init__.py`, `changelog.md`, `zhmd/CHANGELOG.md`, `release/_release_v3.9.0_body_en.md`, `zhmd/v3.9.0.md` |

---

## 1. `.config`-keyed LoRA key handling and Status counting (`e53e47a`)

### 1.1 Root cause

The HSWQ counted LoRA wrapper (`load_lora_counted` / `load_lora_for_models_counted`, installed by `_patch_load_lora_key_counts` in `patches/comfy_quant_int8.py`) built its own `patch_dict` from the LoRA file keys and tried to map them through the loader's `to_load`. ComfyUI core (`comfy/lora.py` L94-97) additionally copies every `*.config` key into `patch_dict` as a `("config", (lora[key],))` entry and adds it to `loaded_keys`; the wrapper did neither, so a LoRA whose keys are `.config` entries produced `lora key not loaded` for all of them, `applied_keys=0` and a `SKIPPED` status. `_per_lora_bake_verdict` also counted `.config` keys among the bakeable keys and reported config-only LoRAs as `WARN_not_baked_yet`.

### 1.2 The fix

- `load_lora_counted`: adds the core `.config` loop (`patch_dict[key] = ("config", (lora[key],))`, `loaded_keys.add(key)`); `_KEY_VER` raised 6 -> 7.
- `load_lora_for_models_counted`: adds `_config_patch_attached(patcher, key)` (resolves the module through `patcher.get_model_object(module_name)` and checks `isinstance(module, comfy.configurable.ConfigurableModule)`) so applied `.config` keys count in `applied_unet` / `applied_clip` instead of `mapped_but_not_attached`.
- `_per_lora_bake_verdict`: excludes `*.config` keys from the bakeable keys and returns `N/A_CONFIG_only` when only `.config` keys exist.
- The duplicate implementation in `nodes/qwen image convrot w4a8/comfy_quant_w4a8.py` received the same changes.

The counted wrapper itself was removed later the same day by `3e8c649` (Section 2); in the final v3.9.0 state ComfyUI core `comfy.lora.load_lora` handles `.config` keys natively, and the `.config` handling remains in `_per_lora_bake_verdict` and in the vendored `comfy_quant_w4a8.py` copy.

### 1.3 Measured verification

- Test LoRA: `minimax_h3_fast_sol_kitchen_attention_test_lora.safetensors` (8,541 bytes, SHA-256 `35b8b5551f8123514597a9b8e4ae8f518e5dcc5d7a472457f7d0d274cd51210b`), 52 `.config` keys (blocks 0-49 and token_refiner blocks 0-1).
- Before the fix, on the armed wrapper: `lora key not loaded` 52, `applied_keys=0`, `skipped_keys=52`, `SKIPPED`.
- After the fix (ComfyUI PID 9852, `Moody-Krea2-Mix-CollectorEdition_hswq_r128_1on_b5s5_convrot_int8.safetensors`, `LoraLoaderModelOnly` strength_model 1.0): `lora key not loaded` 0; Status `applied_keys=28 (unet=28 clip=0) | skipped_keys=24 | strength_model=1.0 | strength_clip=0 | APPLIED`; `file_keys=52 mapped=52 not_mapped=0 mapped_not_attached=24` (the 24 skipped keys match core: blocks 28-49 and token_refiner 0-1).
- The Gate D verification that ran with the armed wrapper (Krea2 ConvRot INT8 with `LoraLoaderModelOnly`, after a Qwen Image W4A8 load armed the shared apply; prompt `85ef7f69-2e74-443a-8dfe-2b613bad3520`, success) is recorded as PASS: core behavior restored for `.config` keys and Status counting corrected (plan Section 14.1).

---

## 2. Shared LoRA/log wrapper removal (`3e8c649`)

### 2.1 What was removed

Removed from `patches/comfy_quant_int8.py` (432 deletions, 0 insertions):

- `_patch_checkpoint_loader_simple_int8_scope`
- `_patch_model_patcher_lora_logs`
- `_patch_lora_loader_name_context`
- `_patch_loras_folder_path_name`
- `_patch_load_torch_file_lora_name`
- `_patch_load_lora_key_counts`

Their calls and flags in `apply_comfy_quant_int8_patches()` and the corresponding log fragments were removed as well. With these removals the SDXL ConvRot INT8 separation plan's shared-wrapper cleanup is complete.

### 2.2 What was retained

The functional shared apply pieces are kept for the non-SDXL families (Owner clarification 2027-01-02): `_patch_ops_decode_and_conv`, `_patch_comfy_kitchen_int8_gemm_fallback`, `_patch_comfy_kitchen_rms_rope_fallback`, `_patch_model_patcher_dynamic_int8_lora_bake`, `_patch_load_models_gpu_int8_nunchaku_handoff`, `_patch_controllora_int8_dequant`, `_patch_lowvram_patch_float_intermediate`, `_patch_convert_old_quants`. `apply_comfy_quant_int8_patches()` remains for non-SDXL callers. `comfy.utils.load_torch_file` remains wrapped by the separate existing `upscale_pth_compat` patch, which is not part of this removal.

### 2.3 Measured verification after removal

Fresh ComfyUI restart (PID 37796), identity snapshot before and after the Qwen Image W4A8 load:

- `comfy.model_patcher.ModelPatcher.patch_weight_to_device` = stock (`model_patcher.py` L924)
- `comfy.lora.load_lora` = core (`lora.py` L41)
- `comfy.sd.load_lora_for_models` = core (`sd.py` L118)
- `nodes.LoraLoader.load_lora` = stock (`nodes.py` L740)
- `folder_paths.get_full_path` / `get_full_path_or_raise` = stock
- `comfy.sd.load_checkpoint_guess_config` = stock (`sd.py` L2372)

Smoke runs after the removal:

| Model | Result | IDAT SHA-256 |
| --- | --- | --- |
| Qwen Image W4A8 | `max_diff=0` vs baseline | `c7f2e5ef892ead47315c751a76c06cf24535a4534757ad171a0959b656931390` |
| SDXL ConvRot INT8 | `max_diff=0` vs baseline | `b9206b96006127fcbf8d66f0e94c6e78efb040d1da65bdccae4112e134e21ade` |
| Z-Image hybrid ConvRot NVFP4 (TC) | `max_diff=0` vs baseline | `c999c51355a4ca273cd94f00eb96b69717f88ca12db35c7e071fe4cf16ae09e9` |

---

## 3. SDXL ConvRot INT8 global-patch separation plan completion

The plan document `md/2026-12-27_sdxl_convrot_int8_global_patch_separation_plan.md` records Sections 9-19 for the 2027-01-02 work. Earlier sections remain unchanged.

### 3.1 Gate A - strict `is` identity (COMPLETE)

- Fresh process (PID 44632 / PID 36480), MCP only: `target_count: 26`, `same_count: 26`, `all_unchanged: true` after SDXL ConvRot INT8 load/run and after the non-SDXL SDXL FP16 stock run.
- 24 targets `same`; 2 `unchanged_absent` (`comfy.ops._decode_comfy_quant_conf`, `comfy.weight_adapter.lora.LoraDiff.calculate_weight`, both absent in stock ComfyUI 0.50.0 before and after).
- Prompt-worker-thread flags (`Thread-32 (prompt_worker)`, `thread_ident: 9392`): `scope_active_attr_present: false`, `scope_active: null`, `should_inject_int8_conv: false` at fresh start, after SDXL ConvRot INT8, and after SDXL FP16.

### 3.2 Gate B - model inspection and log capture (COMPLETE, formally accepted)

- PID 40452, probe_version 3. `clip_unexpected: 1` (only the non-quantized `clip_l.transformer.text_model.embeddings.position_ids`; zero `.comfy_quant` / `.weight_scale` keys), `unet_unexpected: 0`, `unet_missing: 0`, `clip_missing: 1` (`clip_l.logit_scale`).
- `MCPProbeModelInspect`: Linear total 743 / quantized 583 / `convrot_true` 583 / `TensorWiseINT8Layout` 583; Conv2d total 51 / quantized 7 / `convrot_true` 7 / `SDXLConvRot4DInt8Layout` 7. All 7 quantized Conv2d modules are `SDXLQuantizedConv2d` / `QuantizedTensor` / `SDXLConvRot4DInt8Layout`.
- Conditioning: shape `[1,77,2048]`, dtype `torch.float32`, numel 157696, `non_empty: true`, `is_finite: true`, min -120.7790756225586, max 126.59933471679688, abs_mean 0.159702330827713. Full generation succeeded with a normal viewed image.
- The two log lines `Using MixedPrecisionOps for text encoder` and `Using mixed precision operations` are not emitted because the separated loader supplies stock ops through `custom_operations` (no `pick_operations` call); Owner accepted this deviation as legitimate by design (Section 16 of the plan).

### 3.3 Gate C - 25-seed trajectory gate (LoRA-free PASS; LoRA-enabled FAIL, accepted and closed)

Protocol: 25 canonical seeds, 1024x1024, steps 25, cfg 7.0, dpmpp_2m / karras, denoise 1.0, SDPA attention (`ModelAttentionBackend` `"pytorch attention"`), prompt `masterpiece, best quality, 1girl, solo, standing, simple background`, negative empty. FP16 `waiIllustriousSDXL_v170.safetensors` vs INT8 `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors`.

| Test | mean final cosine | bifurcated | same-image | verdict |
| --- | --- | --- | --- | --- |
| Gate C LoRA-free (SDPA) | 0.9504542 (min 0.8200173, max 0.9962623; mean_x_cos 0.9856562, mean_x0_cos 0.9604431) | 0/25 | 7/25 | PASS |
| Gate C LoRA-enabled (SDPA) | 0.9490918 (min 0.6666648, max 0.9935581; mean_x_cos 0.9850076, mean_x0_cos 0.9574481) | 0/25 | 10/25 | FAIL (0.95 - 0.0009082) |

- LoRA: `Quality\add-detail-xl.safetensors`, `strength_model: 1.0`, `strength_clip: 1.0` on both branches.
- Wall time (live production ComfyUI, history Duration / node seconds_total): LoRA-free FP16 298.57 s / 296.857 s vs INT8 289.36 s / 287.626 s; LoRA-enabled FP16 300.07 s / 297.978 s vs INT8 291.81 s / 289.813 s.
- The LoRA-enabled FAIL (0.9490918 < 0.95 by 0.0009082) is closed by Owner ruling as HSWQ quantized-model accuracy, not a loader-code defect; the measured FAIL record remains in the plan (Sections 11.3 and 15).

### 3.4 Gate D - ordering pairs and `.config`-keyed LoRA verification (COMPLETE)

- `.config`-keyed LoRA verification and the fix in Section 1: PASS.
- Qwen Image W4A8 explicit SDXL ordering pairs (SDXL -> Qwen W4A8 -> SDXL, and Qwen W4A8 -> SDXL): both `max_diff=0` / `mean_diff=0`, SDXL IDAT identical to baseline; Qwen output IDAT `c7f2e5ef892ead47315c751a76c06cf24535a4534757ad171a0959b656931390`.
- Z-Image hybrid ConvRot NVFP4 TC two-order pairs (SDXL -> Z-Image hybrid -> SDXL, and Z-Image hybrid -> SDXL): both `max_diff=0` / `mean_diff=0`, SDXL IDAT identical to baseline; Z-Image output IDAT `c999c51355a4ca273cd94f00eb96b69717f88ca12db35c7e071fe4cf16ae09e9`.
- SDXL ConvRot NVFP4 is retired and excluded. Z-Image NVFP4 parity (`use_tc=False`) is excluded because Z-Image hybrid ConvRot NVFP4 is TC-only by design (Owner ruling, Section 13).

### 3.5 Gate E and SDXL LoRA effectiveness without global wrappers (Section 19)

- Gate E hygiene: plan text ASCII-only and LF-only, `git diff --check` clean, `nodes/sd1.5 int8/` unchanged, working tree clean at each completed commit.
- SDXL LoRA effectiveness, fresh process PID 40828, probe_version 4, MCP only: before the SDXL load, `LowVramPatch.__call__` (stock `model_patcher.py` L202), `ModelPatcherDynamic.load` (stock L1938), `ModelPatcher.load` (stock L1011), `comfy.lora.load_lora` (core `lora.py` L41) and `comfy.sd.load_lora_for_models` (core `sd.py` L118) were stock.
- Baseline without LoRA: `hswq_mcp_lora_check_base_00001_.png`, IDAT SHA-256 `b9206b96006127fcbf8d66f0e94c6e78efb040d1da65bdccae4112e134e21ade`.
- With `LoraLoader` `Quality\add-detail-xl.safetensors` (1.0 / 1.0): `SDXLClipModel ... 264 patches attached`, `Model SDXL ... 722 patches attached`, output `hswq_mcp_lora_check_lora_00001_.png`, IDAT SHA-256 `6443c7ca2451232b65b87e8741ea061f5ce448b0f5f8ca67578e4b12c1b69b8f`. Image difference `max_diff=183`, `mean_abs_diff=5.1605173746744795`, differing pixels 1,040,284 / 1,048,576 (99.2%). Identity snapshot after the run was unchanged.
- Conclusion: SDXL ConvRot INT8 LoRA is effective through the stock core path without the global `LowVramPatch` / dynamic bake wrappers; a per-instance SDXL patcher is not required for this measured path. This is a LoRA-effectiveness result and is separate from the Gate C 0.95 quantization-accuracy result.

---

## 4. Post-audit SDXL ConvRot INT8 loader fixes (`0a01c7b`)

Commit `0a01c7b59ffa15df9014d4d1171fe50aadc58226` (`Fix SDXL ConvRot INT8 loader device routing, partial reload factories and wrapper unwrap`, 3 files changed, 123 insertions / 60 deletions) was added after the first public upload of v3.9.0 and is included in the updated `v3.9.0` tag. It fixes three defects found by a code audit of the separated SDXL ConvRot INT8 loader without changing the normal load compute path (the section numbers of the `Scope, limitations` section below shift from Section 4 to Section 5).

### 4.1 `device` option was ignored on UNet and CLIP load devices

- Root cause (measured on production ComfyUI): `model_management.get_torch_device` and `model_management.text_encoder_device` were wrapped by `ComfyUI-NunchakuFluxLoraStacker` (`nodes/multigpu/__init__.py` L283 `get_torch_device_patched` and L294 `text_encoder_device_patched`, measured via in-process function inspection). That wrapper does not read this package's `current_device`, so calling `set_current_device(device)` alone never affected the loader. `load_checkpoint_sdxl_hswq_weight_dtype` only computed a local `load_device` for disabled-format checks and never set `model_options["load_device"]` or `te_model_options["load_device"]`.
- Before-fix measurement (fresh process, prompt `baca8a4b-122a-45c5-9f41-425f65ede61d`, node 3): `device="cpu"` produced `model.load_device = cuda:0` and `clip.patcher.load_device = cuda:0`.
- Fix: when `device` is not `None`, `load_checkpoint_sdxl_hswq_weight_dtype` sets `model_options["load_device"] = torch.device(device)` and `te_model_options["load_device"] = torch.device(device)`. The inner `HSWQCheckpointLoader.load_checkpoint` branch in `__init__.py` that hardcoded `device=None` now forwards `device=device`. `disable_dynamic` is also forwarded on the dispatch and non-INT8 fallback paths.
- After-fix measurement: `device="cpu"` gives `model_load_device="cpu"` and `clip_load_device="cpu"`; `device="cuda:0"` gives `"cuda:0"` for both. Scope limit: `load_device` values are measured; sampling execution on `device="cpu"` is **unmeasured**.

### 4.2 `cached_patcher_init` reload factories loaded both UNet and CLIP

- Root cause: `_reload_sdxl_int8_clip_patcher` called `load_checkpoint_sdxl_hswq_weight_dtype` with `output_model=True` hardcoded, so reloading the CLIP patcher (`ModelPatcher.clone(disable_dynamic=True)` / `deepclone_multigpu`, `model_patcher.py` L441 / L523) built the full SDXL UNet and ran `load_models_gpu(..., force_full_load=True)` just to return `out[1].patcher`. Symmetrically, `_reload_sdxl_int8_patcher` also built and discarded the full CLIP. Stock `load_checkpoint_guess_config` (`sd.py` L2382) uses `output_vae=False, output_clip=False` for MODEL reload, and `load_checkpoint_clip_patcher` (`sd.py` L2391) uses `output_model=False` for CLIP reload.
- Fix: `load_checkpoint_sdxl_hswq_weight_dtype` accepts `output_model=True, output_clip=True` and passes both to `comfy.sd.load_state_dict_guess_config`. `_reload_sdxl_int8_patcher` calls it with `output_model=True, output_clip=False`; `_reload_sdxl_int8_clip_patcher` calls it with `output_model=False, output_clip=True`. Registrations remain 2-element tuples whose factories return a `ModelPatcher` (`out[0]` / `out[1].patcher`) and forward `disable_dynamic`.
- After-fix measurement (in-process spy on `comfy.sd.load_state_dict_guess_config`, restored by `is` identity afterwards: `restored_lsgc: true`):
  - `_reload_sdxl_int8_patcher(..., disable_dynamic=False)` called with `{"output_model": true, "output_clip": false, "disable_dynamic": false}` and returned `ModelPatcherDynamic` (`is_model_patcher: true`, `dynamic: true`).
  - `_reload_sdxl_int8_clip_patcher(..., disable_dynamic=True)` called with `{"output_model": false, "output_clip": true, "disable_dynamic": true}` and returned a non-dynamic `ModelPatcher` (`is_model_patcher: true`, `dynamic: false`).
  - Real-node workflow `CreateHookLora` (strength 0 / 0) -> `SetClipHooks` (`clip.clone(disable_dynamic=True)`) -> `CLIPTextEncode` -> `KSampler` -> `VAEDecode` -> `SaveImage`: `status: success` (prompt `b2ba5027-348f-4e3d-8180-a68929b71282`).

### 4.3 Wrapper unwrap robustness against other families' global wrappers

- Root cause: `_stock_mixed_precision_ops()` in `sdxl_conv2d_ops.py` followed only three unwrap attributes (`_hswq_orig_mixed_precision_ops`, `_hswq_nvfp4_orig_mp`, `__wrapped__`) and never inspected closures. `patches/zimage_fp8_torchcompile.py` installs `patched_mixed_precision_ops` on `comfy.ops.mixed_precision_ops` with no unwrap attribute and keeps the wrapped function only in closure freevar `original_mixed_precision_ops`.
  - Before-fix measurement: with `patched_mixed_precision_ops` set on `comfy.ops.mixed_precision_ops`, calling `_stock_mixed_precision_ops()` raised `RuntimeError: SDXL ConvRot INT8: could not resolve unwrapped stock comfy.ops.mixed_precision_ops (got patched_mixed_precision_ops module=zz_audit_zt)`.
  - `_stock_load_quantized_module()` also returned the global `comfy.ops._load_quantized_module` unchanged (measured `load_q_wrapper_leak: true`), so family wrappers on `_load_quantized_module` (some of which clear `params.convrot`) were invoked during SDXL loads. Moreover, `Linear._load_from_state_dict` resolves `comfy.ops._load_quantized_module` from module globals at call time, so a local `custom_operations` object alone could not bypass them.
- Fix:
  - Added `_resolve_base_comfy_ops_callable(fn, target_name)` performing a breadth-first walk over `_PREV_ATTRS` (`_hswq_nvfp4_orig_mp`, `_hswq_orig_mixed_precision_ops`, `_hswq_w4a8_orig_mp`, `_hswq_qwen_w4a8_orig_mp`, `__wrapped__`) and closure freevars, stopping at a `comfy.ops`-module function named `target_name` (the module baseline, including prestartup DiT-lock functions). Both `_stock_mixed_precision_ops()` and `_stock_load_quantized_module()` now use it.
  - Inside `load_checkpoint_sdxl_hswq_weight_dtype`, `comfy.ops._load_quantized_module` is set to that base callable only during the `load_state_dict_guess_config` call inside a `try ... finally` block, restoring the exact saved global object afterwards (protects Linear, CLIP and `SDXLQuantizedConv2d` loads alike without stripping other families' wrappers).
- After-fix measurements (temporary in-process checks on production ComfyUI, all temporary hooks restored):
  - With `zimage_fp8_torchcompile` `patched_mixed_precision_ops` installed globally: SDXL loaded with `loaded_ok: true` (Linear 583 quantized, Conv2d 7 quantized with `SDXLConvRot4DInt8Layout` and `convrot: True` 7/7, `Linear.forward_comfy_cast_weights` from the base `<hswq-dit-lock mixed_precision_ops>` rather than the wrapper); `restored_mp: true` afterwards.
  - With a simulated external `_load_quantized_module` wrapper that rewrites `params.convrot=False` on `int8_tensorwise` modules: `external_wrapper_calls_during_sdxl_load = 0`, `global_lq_untouched_after_load: true`, 583 quantized Linear layers keep their ConvRot layout and all 7 quantized Conv2d layers keep `convrot: True` (`convrot_t: 7`, `convrot_f: 0`); `restored_lq: true` afterwards.

### 4.4 Non-regression and non-SDXL measurements (production ComfyUI via MCP)

Protocol: `HSWQCheckpointLoader` `waiIllustriousSDXL_v170_hswq_1on_re590_convrot_int8.safetensors`, `weight_dtype:"SDXL ConvRot INT8"`, `device:"cuda:0"`, VAE `sdxl_vae.safetensors`, 1024x1024, steps 20, cfg 5.0, euler/simple, seed 42, prompt `masterpiece, best quality, 1girl, solo, standing, simple background`, negative empty. Instruments: `get_image`/file PNG IDAT SHA-256 and PIL/NumPy RGB int32 absolute pixel diff.

| Test | IDAT SHA-256 | Pixel comparison vs pre-fix baseline |
| --- | --- | --- |
| SDXL LoRA-free | `b9206b96006127fcbf8d66f0e94c6e78efb040d1da65bdccae4112e134e21ade` | `max_diff=0`, `mean_diff=0.0` |
| SDXL + `LoraLoader` `Quality\add-detail-xl.safetensors` (1.0 / 1.0) | `6443c7ca2451232b65b87e8741ea061f5ce448b0f5f8ca67578e4b12c1b69b8f` | `max_diff=0`, `mean_diff=0.0` |
| Qwen Image W4A8 non-SDXL regression (same protocol as Section 3.4) | `c7f2e5ef892ead47315c751a76c06cf24535a4534757ad171a0959b656931390` | IDAT identical to Qwen baseline; `status: success` |

- Gate A identity (`get_system_stats action:"identity"`, baseline `sdxl_fix_gate_a` on PID 49616, compared after the LoRA run): `target_count: 26`, `same_count: 26`, `all_unchanged: true`, `changed: []` (24 `same` + 2 `unchanged_absent`).

### 4.5 Compute path note — DiT-lock kept unchanged by Owner ruling

Audit measurements also established which compute path the separated SDXL loader actually executes:

- Prestartup `patches/comfy_dit_quant_lock.py` compiles replacement functions into `comfy.ops` globals (`mixed_precision_ops`, `_load_quantized_module`, `cast_bias_weight`, `resolve_cast_module_with_vbar` and `MixedPrecisionOp.can_use_quantized_matmul` measured on live PID 40828 with `co_filename = "<hswq-dit-lock ...>"`). These are part of the process's base `comfy.ops` module functions.
- **UNet Linear layers (583 quantized):** measured with scoped `torch.ops.comfy_kitchen.int8_linear` and `QuantizedTensor.dequantize` counters over 2 KSampler steps (`baca8a4b` node 1 vs node 2). `int8_linear` calls = **1,166** (= 583 x 2) both with DiT-lock active and with DiT-lock disabled (stock logic); `QuantizedTensor.dequantize` on UNet Linear calls = 0. UNet therefore runs INT8 `int8_linear` kernels on the current `MixedPrecisionOps` path whether DiT-lock is enabled or not.
- **CLIP Linear layers (text encoders):** `build_sdxl_clip_operations` builds ops with `full_precision_mm=True`, but DiT-lock's `_load_quantized_module` forces `_full_precision_mm=False` on the 132 quantized Linear instances. Measured per text encode: with DiT-lock active, `int8_linear` = **132** calls and `QuantizedTensor.dequantize` = **0**; with DiT-lock disabled (`_dit_quant_lock` temporarily returning False inside the measurement scope, restored afterwards), all 266 CLIP Linear modules measured `full_precision_mm=True` and `int8_linear` = **0** calls while `QuantizedTensor.dequantize` = **132**.
- Disabling DiT-lock changes the output (2-step `latent_sum` **-65217.5859375 -> -65785.09375**, `latent_norm` 955.203 -> 958.662). Per Owner ruling ("DiT-lock is to be kept as it currently is" / 現状維持), DiT-lock is **left unchanged** in v3.9.0, and this post-audit fix keeps the existing compute path intact (hence the `max_diff=0` results in Section 4.4).

---

## 5. Scope, limitations, and explicitly unmeasured items

- The SDXL LoRA dependency on `LowVramPatch` / dynamic bake wrappers was not separately measured or decided, and `SDXLModelPatcher` / a per-instance SDXL patcher is not implemented; the Section 19 run measured LoRA effectiveness without global wrappers on the stated workflow only.
- The individual necessity of `_patch_comfy_kitchen_rms_rope_fallback` for SDXL is **unmeasured**; it is retained globally as the Blackwell `sm_120` safety fallback.
- The pre-change SDXL 25-seed value for the former custom Linear INT8 path and an `int8_linear_calls` comparison are **not recorded**; the current design uses stock `MixedPrecisionOps` (dequant + FP linear).
  - **Correction (2027-01-02 audit, Section 4.5)**: the previous sentence's parenthetical description "dequant + FP linear" is inaccurate for the actual runtime path. Measured `int8_linear` calls are 1,166 over 2 UNet steps on 583 INT8 Linear layers, and the CLIP Linear layers also run `int8_linear` (132 calls per encode) under the process baseline DiT-lock ops. DiT-lock is intentionally kept unchanged per Owner ruling, and `int8_linear_calls` with DiT-lock disabled was measured only for this audit's 2-step A/B check (UNet 1,166; CLIP 0), not for a 25-seed trajectory comparison.
- Excluded targets: SDXL ConvRot NVFP4 (retired), Z-Image NVFP4 parity (`use_tc=False`, TC-only design).
- Verified on the local production ComfyUI via ComfyUI MCP only; no other environment was measured.

---

## Links

- Changelog (EN): [changelog.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/changelog.md) / 中文: [zhmd/CHANGELOG.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/CHANGELOG.md)
- 中文 Release Notes: [zhmd/v3.9.0.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.9.0.md)
- Plan document (in repository): [SDXL ConvRot INT8 global-patch separation plan (Sections 9-19)](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/md/2026-12-27_sdxl_convrot_int8_global_patch_separation_plan.md)
