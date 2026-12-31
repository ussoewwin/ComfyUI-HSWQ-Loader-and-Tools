<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.8.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

## Overview

**v3.8.8 is a maintenance release focused on completing the SDXL ConvRot INT8 loader cleanup and fixing `disable_dynamic` propagation through ComfyUI's `cached_patcher_init` model reload factories.** It contains the two post-v3.8.7 functional commits already on `main` (`25b2e9d` and `9853e37`), plus the version and changelog updates:

1. **Leftover SDXL fast-path code removed from the UNet loader** (commit `25b2e9d0b8c630bcfcfcafcf9c8fb45c37ef08dc`, `Remove the leftover SDXL fast-path code from the UNet loader and update the plan status`). Deletes `nodes/sdxl_convrot_int8/sdxl_convrot_fast.py` and all of its loader hooks in `patches/comfy_quant_int8.py` so SDXL no longer carries an unused private fast-path branch on the UNet loader. The shared `elif is_int8` load logic and all non-SDXL branches are AST-identical to before.
2. **`disable_dynamic` propagated through SDXL `cached_patcher_init` reload factories** (commit `9853e371871e7ad1cf69cde883f3085c00366dec`, `Propagate disable_dynamic in SDXL reload factories and update plan progress`). When ComfyUI core calls `ModelPatcher.clone(disable_dynamic=True)` on a DynamicVRAM `ModelPatcher`, it reloads a temporary non-dynamic model through `cached_patcher_init` passing `disable_dynamic=True`. Previously the SDXL factories ignored that keyword and always loaded with `disable_dynamic=False`. They now pass it through to `comfy.sd.load_state_dict_guess_config`, and ordinary loads (`disable_dynamic=False` default) keep DynamicVRAM unchanged.

| Area | Summary of change | Main files |
| --- | --- | --- |
| **Removed** | Leftover SDXL UNet fast-path module (`sdxl_convrot_fast.py`, 573 lines) and its hooks in `comfy_quant_int8.py` (`_SDXL_FAST_MOD`, `_load_sdxl_convrot_fast()`, `_model_is_sdxl_unet()`, and the SDXL-only fast-path arm block in `load_unet_hswq_weight_dtype`); shared `elif is_int8` branch and non-SDXL branches unchanged (AST-verified) | `nodes/sdxl_convrot_int8/sdxl_convrot_fast.py` (deleted), `patches/comfy_quant_int8.py` |
| **Fixed** | SDXL `ModelPatcher` reload factories `_reload_sdxl_int8_patcher` (MODEL) and `_reload_sdxl_int8_clip_patcher` (CLIP) forward `disable_dynamic` into `load_checkpoint_sdxl_hswq_weight_dtype(..., disable_dynamic=False)`, which passes `bool(disable_dynamic)` to `comfy.sd.load_state_dict_guess_config` instead of a hardcoded `disable_dynamic=False` | `patches/comfy_quant_int8.py` (4 lines changed; AST-verified no other function changed) |
| **Docs** | Progress addenda for the SDXL global-patch separation plan (§8) and the post-SDXL integrated fix plan (§9) | `md/2026-12-27_sdxl_convrot_int8_global_patch_separation_plan.md`, `md/2026-12-28_post_sdxl_integrated_fix_plan.md` |
| **Version / Changelog** | `__version__` and `pyproject.toml` bumped to `3.8.8`; `changelog.md` and `zhmd/CHANGELOG.md` v3.8.8 entries; English and Chinese release notes | `pyproject.toml`, `__init__.py`, `changelog.md`, `zhmd/CHANGELOG.md`, `release/_release_v3.8.8_body_en.md`, `zhmd/v3.8.8.md` |

---

## 1. Removal of the leftover SDXL UNet fast-path module (`25b2e9d`)

### 1.1 Background

Earlier SDXL ConvRot INT8 work left a private fast-path helper (`nodes/sdxl_convrot_int8/sdxl_convrot_fast.py`) wired into `load_unet_hswq_weight_dtype` through a UNet-only arm block in `patches/comfy_quant_int8.py`. After SDXL moved to the isolated `HSWQCheckpointLoader` checkpoint path (local `MixedPrecisionOps` + `SDXLQuantizedConv2d` + local `SDXLConvRot4DInt8Layout`, separated from global `apply_comfy_quant_int8_patches()` in v3.8.4), this UNet-loader fast path was leftover code.

### 1.2 What was removed and what was deliberately kept

Removed in commit `25b2e9d`:

- `nodes/sdxl_convrot_int8/sdxl_convrot_fast.py` (573 lines, deleted).
- `_SDXL_FAST_MOD` and `_load_sdxl_convrot_fast()` in `patches/comfy_quant_int8.py` (the path-based `importlib.util.spec_from_file_location` private module loader that avoided registering in `sys.modules` and called `set_helpers_loader`).
- `_model_is_sdxl_unet()` (the UNet class-name / `adm_in_channels` gate helper) and the SDXL fast-path arm block inside `load_unet_hswq_weight_dtype`.

Kept unchanged (AST-verified):

- The shared `elif is_int8` load logic in `load_unet_hswq_weight_dtype` (including the plain INT8 / ConvRot branch and its `disable_dynamic` forwarding on `comfy.sd.load_diffusion_model`).
- Non-SDXL branches (Krea2 / MOSS plain INT8, Z-Image, W4A8, NVFP4, etc.) and the SDXL checkpoint loader branch (`load_checkpoint_sdxl_hswq_weight_dtype`).

---

## 2. `disable_dynamic` propagation in SDXL reload factories (`9853e37`)

### 2.1 How ComfyUI core uses `cached_patcher_init`

In ComfyUI core (`comfy/model_patcher.py`, lines 433–444), `ModelPatcher.clone(disable_dynamic=False)` behaves as follows when called with `disable_dynamic=True` on a dynamic (`ModelPatcherDynamic`) patcher:

1. `self.is_dynamic() and disable_dynamic` becomes true, so `class_` is switched from `ModelPatcherDynamic` to `ModelPatcher`.
2. If `model_override` was not supplied, core requires `self.cached_patcher_init` and calls:
   ```python
   temp_model_patcher = self.cached_patcher_init[0](*self.cached_patcher_init[1], disable_dynamic=True)
   ```
   (keyword argument `disable_dynamic=True`).
3. If the registration tuple has more than 2 elements (`len(self.cached_patcher_init) > 2`), core indexes the returned object with `self.cached_patcher_init[2]`. When the tuple has 2 elements, core expects the factory itself to return a `ModelPatcher` and calls `temp_model_patcher.get_clone_model_override()` to build the clone's base model override.
4. `clone()` then constructs `n = ModelPatcher(...)` around that model override and copies `n.cached_patcher_init = self.cached_patcher_init` (line 501) onto the clone.

`ModelPatcher.deepclone_multigpu()` (lines 509–523) also uses `cached_patcher_init`, but calls `self.cached_patcher_init[0](*self.cached_patcher_init[1])` **without** a `disable_dynamic` keyword argument.

### 2.2 HSWQ SDXL registration and root cause

The SDXL checkpoint loader registers two 2-element `cached_patcher_init` tuples in `patches/comfy_quant_int8.py` (L4007–L4014), with the factories themselves returning `ModelPatcher` instances (no index element):

- `model.cached_patcher_init = (_reload_sdxl_int8_patcher, (ckpt_name, weight_dtype, device))`
- `clip.patcher.cached_patcher_init = (_reload_sdxl_int8_clip_patcher, (ckpt_name, weight_dtype, device))`

Before `9853e37`, both factories accepted `disable_dynamic=False` in their signatures but never passed it on. `load_checkpoint_sdxl_hswq_weight_dtype()` had no `disable_dynamic` parameter at all and called `comfy.sd.load_state_dict_guess_config(...)` with `disable_dynamic=False` hardcoded. As a result, whenever core's `clone(disable_dynamic=True)` asked the SDXL loader to reload a non-dynamic model (`disable_dynamic=True`), the underlying SDXL checkpoint loader still ran with `disable_dynamic=False`.

### 2.3 The 4-line fix

Only `patches/comfy_quant_int8.py` changed (4 lines replaced; AST diff verified no other function body changed):

- `_reload_sdxl_int8_patcher` (L3647, MODEL factory, returns `out[0]`):
  `load_checkpoint_sdxl_hswq_weight_dtype(ckpt_name, weight_dtype, device=device, disable_dynamic=disable_dynamic)`
- `_reload_sdxl_int8_clip_patcher` (L3653, CLIP factory, returns `out[1].patcher`):
  `load_checkpoint_sdxl_hswq_weight_dtype(ckpt_name, weight_dtype, device=device, disable_dynamic=disable_dynamic)`
- `load_checkpoint_sdxl_hswq_weight_dtype` signature (L3844):
  `def load_checkpoint_sdxl_hswq_weight_dtype(ckpt_name, weight_dtype, device=None, disable_dynamic=False):`
- `comfy.sd.load_state_dict_guess_config(...)` call (L3993):
  `disable_dynamic=bool(disable_dynamic)` (replacing the hardcoded `disable_dynamic=False`).

Because `disable_dynamic` defaults to `False`, normal `HSWQCheckpointLoader` loads and `deepclone_multigpu` calls still load with `disable_dynamic=False` (DynamicVRAM) exactly as before. The `cached_patcher_init` registration tuples themselves were not modified.

---

## 3. Measured verification on production ComfyUI (via ComfyUI MCP)

All runtime checks below were executed on the production ComfyUI instance through ComfyUI MCP (`enqueue_workflow`, `get_history`, `get_image`, `get_system_stats`, `node_info`), never by starting ad-hoc Python processes or injecting probes.

### 3.1 After `25b2e9d` (SDXL fast-path removal) — clean server restart

Measured on the restarted server (PID 16948) after loading the updated files:

| Test | Workflow path | Result | Timing | Log checks |
| --- | --- | --- | --- | --- |
| Non-SDXL UNet loader regression | MOSS plain ConvRot INT8 via `HSWQ UNet Loader` (stock plain-DiT branch) | `status_str: success`; output image retrieved with `get_image` and visually normal | **45.65 s** | `unet unexpected` = 0, `clip unexpected` = 0, `[HSWQ None-guard]` = 0, `Tried to unpin` = 0, `Traceback` = 0, `Exception` = 0, `SDXL graph` = 0, `SDXL/ZI` = 0, `sdxl_convrot_fast` = 0 |
| SDXL ConvRot INT8 checkpoint loader | SDXL INT8 via `HSWQCheckpointLoader` (`weight_dtype="SDXL ConvRot INT8"`, local `MixedPrecisionOps`, 583 INT8 Linear + 7 quantized Conv2d) | `status_str: success`; output image retrieved with `get_image` and visually normal | **17.74 s** | Same zero counts for all error / unexpected / unpin / `sdxl_convrot_fast` patterns above |

Only ComfyUI's own `DEPRECATION WARNING` messages about missing `/api` URL prefixes were emitted.

### 3.2 After `9853e37` (`disable_dynamic` propagation fix) — clean Manager reboot

The server was restarted cleanly (ComfyUI-Manager reboot confirmed by a new `boot_id` and HTTP 200, followed by MCP `node_info (refresh: true)` and log inspection).

| Test | Condition | Result and timing | Measured evidence |
| --- | --- | --- | --- |
| **CLIP factory reload path** (`clip.clone(disable_dynamic=True)`) | `CreateHookLora` (`strength_model=0`, `strength_clip=0` returning a non-`None` empty `HookGroup`) → `SetClipHooks` (triggers `clip.clone(disable_dynamic=True)` in `comfy_extras/nodes_hooks.py`) → `CLIPTextEncode` plus normal `HSWQCheckpointLoader` UNet / `KSampler` | `status: success`, `completed: true`, **13.17 s** (server log `Prompt executed in 13.32 seconds`) | Logs show both the initial load (`16:55:24.236 [SDXL INT8] Loading checkpoint on stock MixedPrecisionOps`) and the factory reload (`16:55:24.524 [SDXL INT8] Loading checkpoint`). The reloaded CLIP runs through non-dynamic `ModelPatcher.load` (`loaded completely; 9318.28 MB usable, 1178.39 MB loaded, full load: True`, no `ModelPatcherDynamic` staging line for CLIP). Output `restart_verify_1_clip_factory_00001_.png` viewed directly with `get_image`: normal image matching baseline appearance. |
| **Normal load non-regression** (`disable_dynamic` default `False`) | Plain `HSWQCheckpointLoader` → `KSampler` (no hooks) | `status: success`, `completed: true`, **10.35 s** | Both CLIP and UNet use `prepared for dynamic VRAM loading` (DynamicVRAM unchanged, no leftover non-dynamic instance from the previous test); `Recent errors: none in /internal/logs`. Output `restart_verify_2_normal_00001_.png` viewed directly and visually normal. |

---

## 4. Scope, limitations, and explicitly unmeasured items

1. **MODEL-side factory direct reload evidence is not yet measured.** The MCP verification in 3.2 triggered `clip.clone(disable_dynamic=True)` (the CLIP factory `_reload_sdxl_int8_clip_patcher`). A runtime run in which only the MODEL factory (`_reload_sdxl_int8_patcher`) reloads under `disable_dynamic=True` and its log output is captured directly has **not** been executed. Both factories call the exact same `load_checkpoint_sdxl_hswq_weight_dtype(..., disable_dynamic=disable_dynamic)` line and differ only in the returned index (`out[0]` vs `out[1].patcher`), but the MODEL-side log evidence is explicitly **unmeasured**. Known core callers of `model.clone(disable_dynamic=True)` are torch.compile-related model patch paths and `SelectModelDevice(device="cpu")` (`comfy_extras/nodes_multigpu.py`); torch.compile and `SelectModelDevice(device="cpu")` on SDXL were not used to force this test.
2. **Non-dynamic clones do not re-invoke the factory on further non-dynamic clones.** In core `ModelPatcher.clone()` the factory branch is gated on `self.is_dynamic() and disable_dynamic` (or `force_deepcopy`). Once a non-dynamic `ModelPatcher` clone exists, subsequent `clone(disable_dynamic=True)` calls on that non-dynamic clone do not call `cached_patcher_init` again.
3. **Deferred Phase 2 / Gate items are not part of this release** (tracked in the plan documents listed under Links):
   - Gate A strict `is` global-identity measurement on a fresh process (unmeasured).
   - Gate B remaining checks (CLIP-side DEBUG `unexpected` `.comfy_quant` / `.weight_scale` count, per-module `QuantizedTensor` / `_params.convrot` confirmation, formal acceptance of the missing `Using MixedPrecisionOps for text encoder` log-line deviation).
   - The 25-seed trajectory gate has **not** been re-run after `25b2e9d`.
   - Gate D remaining pairs (Qwen Image W4A8 explicit ordering pairs, `.config`-keyed LoRA load, Z-Image NVFP4 parity reference) have **not** been run.
   - Global cleanup of shared `apply_comfy_quant_int8_patches()` (still armed by non-SDXL callers such as Qwen W4A8, Flux1 W4A8, Z-Image NVFP4 UNet loader, and SAM3 paths) is unchanged.
   - Whether SDXL LoRA needs `_patch_lowvram_patch_float_intermediate` or `_patch_model_patcher_dynamic_int8_lora_bake` remains **unmeasured** (`SDXLModelPatcher` / per-instance SDXL LowVramPatch is not implemented).

---

## Links

- Changelog (EN): [changelog.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/changelog.md) / 中文: [zhmd/CHANGELOG.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/CHANGELOG.md)
- 中文 Release Notes: [zhmd/v3.8.8.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.8.md)
- Plan documents (in repository):
  - [SDXL ConvRot INT8 global-patch separation plan (§8 progress addendum)](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/md/2026-12-27_sdxl_convrot_int8_global_patch_separation_plan.md)
  - [Post-SDXL integrated fix plan (§9 progress addendum)](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/md/2026-12-28_post_sdxl_integrated_fix_plan.md)
