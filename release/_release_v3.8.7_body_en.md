<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.7.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

## Overview

**v3.8.7 is a maintenance release focused on model unload safety and Nunchaku Z-Image CPU offload compatibility under ComfyUI's current memory management.** It bundles three post-v3.8.6 changes already merged on `main` (commits `75901be`, `919334f` and `f611513`):

1. **Stale `torch.compile` `_orig_mod` keys in `ModelPatcher` backups are normalized before restoration** (`patches/model_patcher_backup_key_guard.py`, new). Prevents `AttributeError` during model unload / `partially_load` when a `torch.compile` wrapper was active while backup entries were recorded.
2. **Nunchaku Z-Image CPU offload guard without disabling offload** (`patches/zimage_nunchaku_offload_support.py`, new). Lets Nunchaku Z-Image's attention and feed-forward layers run under ComfyUI `ModelPatcher` partial loading (`lowvram` / CPU offload) even though Nunchaku passes its quantized weights and norms straight into CUDA kernels instead of ComfyUI's `comfy_cast_weights` path, while preserving ComfyUI's pinned-memory bookkeeping.
3. **Versioned guard re-application (`_WRAP_VERSION = 3`)** (same file, follow-up fix). Replaces older in-process forward wrappers instead of skipping on a boolean patch flag, eliminating `Tried to unpin tensor not pinned by ComfyUI` warnings caused by an older wrapper variant that swapped `Parameter.data` storage.

| Area | Summary of change | Main files |
| --- | --- | --- |
| **Fixed** | `ModelPatcher` backup restoration normalizes stale `torch.compile` `_orig_mod` keys before stock `restore_loaded_backups` / `unpatch_model` runs; only keys that fail to resolve and have an unambiguous, resolving non-`_orig_mod` equivalent are remapped, and every normalization batch is logged | `patches/model_patcher_backup_key_guard.py` (new), `__init__.py` |
| **Added** | Z-Image Nunchaku CPU offload guard: wraps `forward` of only `ComfyNunchakuZImageAttention` and `ComfyNunchakuZImageFeedForward`, temporarily binds offloaded parameters/buffers onto the input device and restores the **exact original objects** in `finally` so `data_ptr()` and `PINNED_MEMORY` stay consistent; CPU offload itself stays enabled | `patches/zimage_nunchaku_offload_support.py` (new), `__init__.py` |
| **Fixed** | Guard installation is now versioned (`_WRAP_VERSION = 3`): `_wrap_forward` unwraps `_hswq_original_forward` chains back to the underlying original `forward` and replaces older wrapper versions instead of skipping when `_CLASS_FLAG` is already set | `patches/zimage_nunchaku_offload_support.py` |
| **Version / Docs** | `__version__` and `pyproject.toml` bumped to `3.8.7`; `changelog.md` and `zhmd/CHANGELOG.md` v3.8.7 entries; English and Chinese release notes | `pyproject.toml`, `__init__.py`, `changelog.md`, `zhmd/CHANGELOG.md`, `release/_release_v3.8.7_body_en.md`, `zhmd/v3.8.7.md` |

---

## 1. Backup key normalization for `torch.compile` `_orig_mod` paths

### 1.1 Problem

When `torch.compile` is applied per block, a submodule (for example a Z-Image transformer block such as `diffusion_model.layers.0`) can temporarily be an `OptimizedModule` wrapper, whose wrapped model lives under the `_orig_mod` attribute. `Module.named_modules()` walks through that attribute.

If `ModelPatcherDynamic.load()` (or `ModelPatcher` weight patching) records `self.backup` keys while that wrapper is active, keys with paths like:

```
diffusion_model.layers.0._orig_mod.feed_forward.w1.weight
```

are saved into `self.backup`. Later, when the model is unloaded, reloaded with a different patch set, or freed to make VRAM room (for example before loading the VAE), the wrapper has been removed and the plain block is in place again. Stock restoration code resolves each key with `comfy.utils.set_attr_param(self.model, key, bk.weight)` (or `get_key_weight`); the `_orig_mod` attribute no longer exists, so resolution fails with `AttributeError` and interrupts model unload or load.

### 1.2 What the patch does

New module `patches/model_patcher_backup_key_guard.py`, installed once from `__init__.py` via `install_model_patcher_backup_key_guard()` (idempotent via `_hswq_backup_key_guard_installed`):

- Wraps `ModelPatcherDynamic.restore_loaded_backups` (and `ModelPatcher.unpatch_model` when `unpatch_weights=True`).
- Before delegating to the original method, `_normalize_backup_keys(model, self.backup)` inspects only keys that contain `_orig_mod` and currently raise `AttributeError` under `comfy.utils.resolve_attr(model, key)`.
- For such a key, `._orig_mod.` is stripped (and trailing `._orig_mod` removed) to build a candidate path. The candidate is used **only if** `comfy.utils.resolve_attr(model, cand)` succeeds on the current model tree - i.e. it reaches the underlying submodule and parameter/buffer directly.
- If the candidate key is not already present in `self.backup`, the backup entry is moved from the stale key to the candidate key (`backup[cand] = backup.pop(key)`).
- When one or more keys are remapped, a single summary line is logged at INFO level:

```
[HSWQ BackupKeyGuard] normalized N stale _orig_mod backup keys before restore
```

### 1.3 Measured behavior and scope

- Observed in production logs on `main` (`[HSWQ BackupKeyGuard] normalized 264 stale _orig_mod backup keys before restore`) followed by a clean partial load and sampling run without unload exceptions.
- The patch does **not** touch `torch.compile` wrappers, LoRA patching, `self.backup` entry values (`weight` tensors or `inplace_update` flags), or the stock restoration loop itself - it only renames unresolvable dictionary keys to the equivalent attribute path that resolves to the same underlying tensor.

---

## 2. Nunchaku Z-Image CPU offload guard (`patches/zimage_nunchaku_offload_support.py`)

### 2.1 Why offloaded Nunchaku Z-Image layers fail without it

Nunchaku's ComfyUI integration (`ComfyUI-nunchaku`, module `models.zimage`) adapts Z-Image (Lumina 2 architecture) `JointAttention` and `FeedForward` into `ComfyNunchakuZImageAttention` and `ComfyNunchakuZImageFeedForward`, replacing their projections with `SVDQW4A4Linear` and attaching a dummy `comfy_cast_weights` attribute via `add_comfy_cast_weights_attr`. `q_norm` and `k_norm` (`comfy` RMSNorm layers with `comfy_cast_weights = True`) are reused directly.

ComfyUI's `ModelPatcher` treats any leaf module with `comfy_cast_weights` as offloadable: under low-VRAM partial loading it keeps those layers on CPU and sets `m.comfy_cast_weights = True`, and after loading offloaded modules it calls `pin_weight_to_device` on their direct parameters (`comfy/model_patcher.py` `load()`).

However, the Nunchaku forward path **never calls ComfyUI's weight-casting path**:

- `SVDQW4A4Linear.forward` calls `quantize(x)` and `forward_quant(...)`, which pass `self.qweight`, `self.wscales`, `self.smooth_factor`, `self.proj_down`, `self.proj_up` and friends **directly into Nunchaku's CUDA kernels**. It never calls `comfy.ops.cast_bias_weight`.
- `ComfyNunchakuZImageAttention.forward` calls `fused_qkv_norm_rotary(x, self.qkv, self.q_norm.weight, self.k_norm.weight, freqs_cis)` (`models/zimage.py`). `self.q_norm.weight` is passed **directly into `svdq_gemm_w4a4_cuda`** as `norm_q` / `norm_k` rather than going through `RMSNorm.forward` (which is where `comfy/ops.py` would otherwise run `cast_bias_weight`).

As a result, offloaded parameters remain on CPU at forward time and the CUDA kernels receive CPU pointers.

### 2.2 How the guard works

`install_zimage_svdq_cpu_offload_support()` (installed from `__init__.py`) installs two non-abortive mechanisms:

1. **`mm.load_models_gpu` wrapper**: runs `_scan_modules_once()` before delegating to the original `load_models_gpu`, then walks `diffusion_model` on the loaded `ModelPatcher` objects to wrap any matching classes, and runs `_scan_modules_once()` again. It is guarded by `_hswq_zimage_offload_load_hook` so repeated installation never stacks duplicate `load_models_gpu` wrappers.
2. **Module scan**: scans loaded `sys.modules` entries whose `__name__` ends with `models.zimage` (i.e. `ComfyUI-nunchaku`'s `models/zimage.py`) and wraps **only** the `ComfyNunchakuZImageAttention` and `ComfyNunchakuZImageFeedForward` classes.

For those two classes' `forward` (`_WRAP_VERSION = 3`):

1. Determine `target_dev` from the first tensor input argument (positional args first, then keyword args). If no tensor is found, delegate directly.
2. Collect `(owner, attr_name, obj, kind)` slots for all parameters and buffers under `self` (`named_parameters(recurse=True, remove_duplicate=False)` and `named_buffers(...)`, deduplicated by object identity).
3. Keep only entries whose `obj.device != target_dev`. If none differ, call the original `forward` directly with **zero changes** (full-load fast path).
4. Inside `try ... finally`:
   - Bind fresh objects for those slots only: `nn.Parameter(orig_obj.detach().to(device=target_dev), requires_grad=False)` stored into `owner._parameters[attr_name]` (or `orig_obj.to(device=target_dev)` into `owner._buffers[attr_name]`).
   - Run the original `forward`.
   - In `finally`, restore the slots in reverse order to **the exact `orig_obj` references kept alive in the local list**.

### 2.3 Why restoring the exact original objects matters (pin memory correctness)

ComfyUI's `pin_memory` / `unpin_memory` (`comfy/model_management.py`) records registrations in the `PINNED_MEMORY` dictionary keyed by `tensor.data_ptr()`:

- `pin_memory(weight)` registers the pointer and returns `True`, after which `ModelPatcher` adds the parameter's key name to `self.pinned`.
- At unload (`unpatch_model` -> `unpin_all_weights` -> `unpin_weight(key)`), `ModelPatcher` resolves the parameter's **current** tensor via `get_key_weight(self.model, key)` and passes it to `unpin_memory`. `unpin_memory` looks up `tensor.data_ptr()` in `PINNED_MEMORY` and emits `Tried to unpin tensor not pinned by ComfyUI` if the pointer is absent.

Because the v2/v3 guard never mutates `orig_obj.data` and puts back the **identical `Parameter` / `Tensor` object** after forward, the pinned host tensor is still the exact tensor bound on the module at unload time - its `data_ptr()` is unchanged and unpin succeeds cleanly.

`ModelPatcher`'s partial-load logic, `lowvram_model_memory`, CPU offload flags and `torch.compile` configuration are all left unchanged.

---

## 3. Follow-up fix: versioned re-application over stale wrappers (`f611513`)

### 3.1 Measured root cause of the `unpin` warnings

An earlier `forward_with_offload_guard` variant present in memory from a previous module load used a different mechanism:

- Before `orig_forward`: for each parameter/buffer on a different device, it saved `(t, t.device)` and assigned **`t.data = t.data.to(device=target_dev)`**.
- In `finally`: it iterated the saved list and assigned **`t.data = t.data.to(device=d)`** to move the data back to CPU.

Assigning `Parameter.data` to a newly allocated `.to(device=...)` tensor replaces the underlying storage rather than restoring the original tensor object. After every forward pass, `q_norm.weight` / `k_norm.weight` pointed at freshly allocated CPU memory instead of the CPU tensors ComfyUI had pinned at load time.

This was confirmed on production by tracing `pin_memory`, `unpin_memory`, `ModelPatcher.pin_weight_to_device` / `unpin_weight` and `Parameter.data` assignments through ComfyUI MCP runs:

- On repeated `NunchakuZImageDiTLoader` (`svdq-fp4_r128-z-image-turbo.safetensors`) runs followed by `clear_vram`, each run produced between **7 and 23** `Tried to unpin tensor not pinned by ComfyUI` warnings.
- Failed unpin records all had `cur_ptr != pin ptr` (for example `layers.26.attention.k_norm.weight` pinned at `4812452633856` vs unpin-time pointer `4812452609024`), with `is_pinned() == False` at unpin time, while all other unpinned keys matched their pinned pointers. Original pinned pointers remained registered in `PINNED_MEMORY`.
- A code reason prevented replacing the stale wrapper from disk: the previous `_wrap_forward` checked `getattr(cls, _CLASS_FLAG, False)` and returned early, so a wrapper installed at an earlier server start (which also held `_hswq_zimage_offload_guard` and `_hswq_original_forward`) was treated as already current.

### 3.2 The fix

- `_WRAP_VERSION = 3` is defined and stamped onto the wrapper as `_hswq_zimage_offload_wrap_version`.
- `_wrap_forward` returns early only when the class's current `forward` already has `_hswq_zimage_offload_wrap_version == 3`.
- Otherwise `_unwrap_original_forward` walks `_hswq_original_forward` links (with a `seen` identity set guard against cycles) back to the underlying non-guard `forward` and wraps that, replacing any older wrapper version cleanly.

Running `install_zimage_svdq_cpu_offload_support()` again on a process with an older wrapper therefore upgrades `forward` in place; running it twice does not double-wrap (measured `orig_is_not_guard: true` on `_hswq_original_forward` after two consecutive installations).

### 3.3 Verification on production ComfyUI via ComfyUI MCP

Measured on production ComfyUI **0.50.0**, PyTorch **2.16.0+cu135**, Python **3.14.11**, NVIDIA **RTX 5060 Ti** (16 GB), Z-Image model `svdq-fp4_r128-z-image-turbo.safetensors` through `NunchakuZImageDiTLoader`:

| Test | Condition | Unload method | Result |
| --- | --- | --- | --- |
| Baseline reproduction (before fix) | Old in-memory `.data`-swapping guard active | `clear_vram` (`unload_models=True`) / `DisTorchPurgeVRAMV2` | Repeated `Tried to unpin tensor not pinned by ComfyUI` warnings on every run (7 to 23 per run; root cause confirmed by trace above) |
| Guard applied, run 1 & 2 | Fixed guard (`finally` object restore) applied in-process | `clear_vram` after 5-step sampling + EasyCache | **0** warnings during run, **0** warnings after unload in both runs |
| Guard applied, full workflow | Full dual-model workflow: NVFP4 Z-Image + `HSWQTorchCompileModel` + CPU-offload ControlNet model patch + LoRAs, then nunchaku SVDQ Z-Image + EasyCache, VAE decode and Purge VRAM | Workflow end (`DisTorchPurgeVRAMV2` + `clear_vram`) | Completed `success`; **0** `Tried to unpin` warnings during workflow and after `clear_vram` |
| Clean server restart on updated files | Full ComfyUI server restart (`python_embeded`, new PID 54348) loading updated `patches/zimage_nunchaku_offload_support.py` from startup | Model-only run + `clear_vram`, then full dual-model workflow (`status_str: success`, `completed: true`) + `clear_vram` | **0** `Tried to unpin` warnings in the entire fresh `comfyui.log` |

---

## 4. Scope, limitations, and usage notes

1. **Scope separation**: both patches target specific symbols only.
   - `model_patcher_backup_key_guard.py` only rewrites unresolvable `self.backup` dictionary keys containing `_orig_mod`; it never modifies tensor values, `torch.compile` wrappers or global functions outside `ModelPatcher` restoration entry points.
   - `zimage_nunchaku_offload_support.py` only wraps `ComfyNunchakuZImageAttention` and `ComfyNunchakuZImageFeedForward` from a module whose name ends in `models.zimage` (and model submodules whose module name contains `zimage` in the `load_models_gpu` post-load walk). Other model families, CLIPs, VAEs and non-Nunchaku attention layers are untouched.
2. **CPU offload remains enabled** - the guard does not force `disable_dynamic=True`, does not change `lowvram_model_memory` and does not pin layers permanently on GPU. Under partial loading, layers that are still on CPU at forward time pay an H2D copy per forward call and a CPU copy back on exit (necessary because Nunchaku's kernels bypass `cast_bias_weight`). Per-step timing overhead of the guard itself was not benchmarked separately.
3. **Pinned memory accounting**: by restoring the original `Parameter` object, `data_ptr()` of pinned tensors is preserved. Buffers/parameters that were not pinned by ComfyUI are handled identically to stock.
4. **Shared parameters**: slot collection deduplicates by object identity (`id()`), so if two attribute names on the same block share one Parameter instance only the first slot path is temporarily bound; Nunchaku Z-Image's two target classes do not share `q_norm`/`k_norm`/linear parameters internally.
5. **`torch.compile` interaction**: the guard runs inside Python `forward` wrappers; compatibility with all `torch.compile` configurations for Nunchaku SVDQ Z-Image was not exhaustively benchmarked (`torch.compile` settings are not modified by this patch).
6. **Installation errors are visible, not hidden**: both installers are called from `__init__.py` inside `try ... except Exception` blocks that log the exception (`logger.exception`) and allow ComfyUI startup to continue rather than silently swallowing errors.

---

## Links

- Changelog (EN): [changelog.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/changelog.md) / 中文: [zhmd/CHANGELOG.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/CHANGELOG.md)
- 中文 Release Notes: [zhmd/v3.8.7.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.7.md)
