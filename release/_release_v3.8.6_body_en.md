<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.6.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

## Overview

**v3.8.6 is a single-theme maintenance release:**

1. **Legacy non-zip pickle upscale models load again.** Upscale checkpoints saved in the pre-PyTorch-1.6 legacy pickle format (`4x-UltraSharp.pth`, `4x_NMKD-Siax_200k.pth`, `4x_NMKD-Superscale-SP_178000_G.pth`, `8xNMKDSuperscale_150000G.pt`) had been loading fine for years and suddenly started failing in the stock `UpscaleModelLoader` with:

   ```
   _pickle.UnpicklingError: Cannot use ``weights_only=True`` with a checkpoint that is not in the zipfile format,
   such as one saved before PyTorch 1.6 or with ``_use_new_zipfile_serialization=False``.
   ```

   The cause is PyTorch 2.16's enforced `weights_only=True` default colliding with ComfyUI's `comfy.utils.load_torch_file`, which hard-codes `weights_only=True` for every non-safetensors file. The fix is a new `patches/upscale_pth_compat.py` - a **strictly scoped** compatibility shim that restores the previous behavior **only** for non-safetensors files under the `upscale_models` folders, leaves every other load path byte-for-byte untouched, and logs every retry it performs.

| Area | Summary of change | Main files |
| --- | --- | --- |
| **Fixed** | Legacy non-zip pickle upscale models load again: `comfy.utils.load_torch_file` is wrapped, but only non-safetensors files located under the `upscale_models` folders are affected; the original loader is always called first unchanged, and only a `weights_only` rejection is retried once via `torch.load(..., weights_only=False)` with the core loader's own `state_dict` unwrapping; every retry is logged | `patches/upscale_pth_compat.py` (new), `__init__.py` |
| **Docs** (release repo docs) | `changelog.md` and `zhmd/CHANGELOG.md` v3.8.6 entry added | `changelog.md`, `zhmd/CHANGELOG.md` |

---

## 1. Problem: PyTorch 2.16 weights_only enforcement rejected legacy non-zip pickle upscale checkpoints

### 1.1 Where the failure happened

The failing call chain, confirmed from the production error log, is stock ComfyUI code only:

1. `comfy_extras/nodes_upscale_model.py` line 39 (`UpscaleModelLoader.execute`): `sd = comfy.utils.load_torch_file(model_path, safe_load=True)`
2. `comfy/utils.py` (`load_torch_file`): for non-safetensors files it calls `torch.load(ckpt, map_location=device, weights_only=True, **torch_args)`
3. `torch/serialization.py` (`_legacy_load`): a non-zip pickle file handed to the `weights_only` unpickler raises `UnpicklingError` immediately

The runs that hit this failed in **0.03-0.05 s** - the file was opened, rejected by PyTorch, and the workflow aborted before anything else executed.

### 1.2 Why these files stopped loading (measured, not speculated)

- `load_torch_file` in ComfyUI **v0.48.0, v0.49.0, v0.50.0 and master carry identical code** (same `weights_only=True` for non-safetensors). The ComfyUI-side code did not change between the "worked yesterday" and "fails today" states.
- What changed is the runtime: **PyTorch `2.16.0+cu135`** was installed on 2026-12-26. In current PyTorch, `weights_only=True` is enforced and `_legacy_load` explicitly refuses non-zip checkpoints, so a checkpoint format that older torch silently accepted is now a hard error.
- The affected files on disk were checked byte-by-byte: the four failing models (`4x-UltraSharp.pth`, `4x_NMKD-Siax_200k.pth`, `4x_NMKD-Superscale-SP_178000_G.pth`, `8xNMKDSuperscale_150000G.pt`) all start with `80 02 8a 0a` - the legacy pre-1.6 pickle magic - and carry 2024 modification timestamps. A modern zip-format checkpoint such as `4x-ClearRealityV1.pth` starts with `PK\x03\x04` and was never affected.
- The third-party `impact-subpack` `torch.load` wrapper that is also active on this install does **not** cover this case: it retries with `weights_only=False` only when the error message contains `'getattr'` **and** the filename is in its model whitelist. The non-zip error message contains no `'getattr'`, and the whitelist file is empty, so it re-raises the `UnpicklingError` unchanged.
- The `HSWQ Ultimate SD Upscale` node itself does not load model files (it receives an `UPSCALE_MODEL` input), so the visible failure surfaces through the stock `UpscaleModelLoader` node that feeds it.

### 1.3 Why the fix belongs in the loader

ComfyUI core hard-codes `weights_only=True`, and no installed custom node wraps this specific rejection. Restoring the pre-2.16 behavior for these files is a compatibility fix that belongs to the extension, and it must be scoped so that **nothing except legacy `.pth` upscale files under `upscale_models` changes behavior**.

---

## 2. The fix: a strictly scoped load_torch_file compatibility shim

### 2.1 Design rules

`patches/upscale_pth_compat.py` (new file, 125 lines, installed once from `__init__.py`):

- **Strict scope.** The shim wraps `comfy.utils.load_torch_file`, but a load only enters the compat path when **all** of these hold:
  - the path is a non-safetensors file (`.safetensors` / `.sft` are always passed through untouched), and
  - the resolved real path is inside one of `folder_paths.get_folder_paths("upscale_models")`.
  Checkpoints, LoRAs, CLIPs, VAEs, embeddings, and every file under any other model folder never reach the compat logic - they take the original branch, which is a single passthrough call.
- **Original loader first, unchanged.** The wrapped function calls the original `load_torch_file` with exactly the arguments it received. Successful loads behave identically to stock (this is what zip-format `.pth` files do - they never hit the retry).
- **Retry only on a weights_only rejection.** When that exact call raises, the exception is checked against rejection markers (`weights_only=True`, `not in the zipfile format`, `WeightsUnpickler error`, `Unsupported global:`) on `UnpicklingError` / `RuntimeError` / `ValueError`. Any other exception is re-raised as-is - broken files, missing files, and unrelated errors keep failing exactly as before.
- **Core-equivalent retry.** The retry calls `torch.load(ckpt, weights_only=False, ...)` directly (with `map_location` when a device was requested), because `comfy.utils.load_torch_file` itself does not accept a `weights_only` parameter - it hard-codes the value. The returned state dict is then unwrapped exactly like the core loader: the `state_dict` key is unpacked, a single-key dict of dicts is unpacked, and `comfy.storage.annotate_state_dict` is applied.
- **Every retry is logged.** Both the rejection and the successful retry print `[HSWQ UpscaleCompat] ...` lines to the console log. Nothing is suppressed.
- **No double installation.** The installed function carries a version tag attribute, and `__init__.py` calls the installer once inside a try/except that reports failures loudly instead of hiding them.

### 2.2 A defect found and fixed during development (for transparency)

The first version of the shim retried by calling the original `load_torch_file` again with a forced `weights_only=False` keyword. Verification caught that this raises `TypeError: load_torch_file() got an unexpected keyword argument 'weights_only'` - the function signature has no such parameter (it hard-codes the value internally), so the second model in the test failed differently. The retry path was rewritten to call `torch.load` directly, and the full five-model test was re-run after a fresh server restart; all five models then passed.

---

## 3. Measured verification (production ComfyUI via ComfyUI MCP)

### 3.1 Environment

- Production ComfyUI `http://127.0.0.1:8188` (code synced to the live custom node, then restarted through ComfyUI-Manager `/api/manager/reboot` with queue 0/0 verified first)
- ComfyUI `0.50.0`, PyTorch `2.16.0+cu135`, Python `3.14.11`, NVIDIA GeForce RTX 5060 Ti 15.90 GB
- Test workflow submitted through the ComfyUI MCP (`UpscaleModelLoader` x5 -> `ImageUpscaleWithModel` x5 on a 64x64 input -> `SaveImage` x5), results read back from `/api/history` and every output image inspected visually

### 3.2 Results

| Model file | Format on disk | Load path taken | Output size | Result |
| --- | --- | --- | --- | --- |
| `4x-UltraSharp.pth` | legacy non-zip pickle (`80 02 8a 0a`) | weights_only rejection -> `UpscaleCompat` retry | 256x256 (4x of 64x64) | **success**, clean image |
| `4x_NMKD-Siax_200k.pth` | legacy non-zip pickle | weights_only rejection -> `UpscaleCompat` retry | 256x256 | **success**, clean image |
| `4x_NMKD-Superscale-SP_178000_G.pth` | legacy non-zip pickle | weights_only rejection -> `UpscaleCompat` retry | 256x256 | **success**, clean image |
| `8xNMKDSuperscale_150000G.pt` | legacy non-zip pickle | weights_only rejection -> `UpscaleCompat` retry | 512x512 (8x) | **success**, clean image |
| `4x-ClearRealityV1.pth` | zip format (`PK\x03\x04`) | stock path, **no retry** | 256x256 | **success**, clean image |

The log for each legacy model shows the full, unsuppressed sequence (excerpt, repeated for every file):

```
[Impact Pack/Subpack] UnpicklingError during safe load (not 'getattr' related): Cannot use ``weights_only=True`` ...
[HSWQ UpscaleCompat] 4x-UltraSharp.pth rejected weights_only=True (UnpicklingError); retrying torch.load weights_only=False
[HSWQ UpscaleCompat] 4x-UltraSharp.pth loaded via torch.load weights_only=False retry (legacy non-zip checkpoint)
```

The zip-format model produces no `UpscaleCompat` lines at all - proof that non-target files take the stock path unchanged.

### 3.3 Non-interference checks

- **Zip-format upscale checkpoints** load through the untouched stock path (see table above).
- **Every other load call** - checkpoints, LoRAs, CLIPs, VAEs, `.safetensors`, files outside `upscale_models` - never enters the compat branch: the wrapper's first statement is the scope check, and non-scope paths are a single passthrough call to the original function. No global `torch.load` or `_legacy_load` patching is involved at any point.
- The same production server then continued to serve generation workflows normally after the test (no behavioral change to any other family).

---

## 4. Scope, limitations, and usage notes

1. **Only files under the `upscale_models` folders are covered.** Legacy `.pth` files kept in other folders (for example duplicate ESRGAN folders outside ComfyUI's model directories) are not affected by this shim.
2. **The retry disables PyTorch's `weights_only` safety filter for those specific files.** `weights_only=True` exists to mitigate loading untrusted pickles. Keep trusted sources only in `upscale_models`, as before; the shim does not broaden which files can appear there, it only restores the load behavior those trusted files always had.
3. **Non-weights_only failures are not masked.** A corrupted or truncated `.pth` still raises its original exception; the shim only recognizes the four rejection markers listed above.
4. **The `HSWQ Ultimate SD Upscale` node itself is unchanged** - it consumes an `UPSCALE_MODEL` input and does not read model files itself.
5. **Installation is idempotent.** The installer tags the wrapped function, so re-importing the extension cannot stack a second wrapper layer.

---

## Links

- Changelog (EN): [changelog.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/changelog.md) / 中文: [zhmd/CHANGELOG.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/CHANGELOG.md)
- 中文 Release Notes: [zhmd/v3.8.6.md](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.6.md)
