"""Upscale model (.pth) loader compatibility for legacy non-zip checkpoints.

Core comfy.utils.load_torch_file always calls torch.load(..., weights_only=True)
for non-safetensors files. On PyTorch >= 2.6, legacy non-zip pickle checkpoints
(saved before PyTorch 1.6 serialization or with legacy save) fail with
UnpicklingError ("... weights_only=True ... not in the zipfile format ...").

Scope of this compat shim (strictly separated):
- Only applies to files located under folder_paths' "upscale_models" folders.
- Never touches .safetensors / .sft files, checkpoints, LoRAs, CLIPs or VAEs.
- Calls the original function with unchanged arguments first; only when that
  exact call raises a weights_only rejection error does it retry once with
  weights_only=False (logging the retry). Any other error is re-raised as-is.
"""

from __future__ import annotations

import logging
import os
import pickle

logger = logging.getLogger(__name__)

_TAG = "_hswq_upscale_pth_compat_ver"
_REJECTION_MARKERS = (
    "weights_only=True",
    "not in the zipfile format",
    "WeightsUnpickler error",
    "Unsupported global:",
)


def _is_upscale_model_path(ckpt) -> bool:
    if not isinstance(ckpt, (str, os.PathLike)):
        return False
    p = str(ckpt)
    if p.lower().endswith((".safetensors", ".sft")):
        return False
    try:
        import folder_paths
        get_dirs = getattr(folder_paths, "get_folder_paths", None)
        if not callable(get_dirs):
            return False
        dirs = get_dirs("upscale_models") or []
    except Exception:
        return False
    try:
        rp = os.path.realpath(p)
    except Exception:
        return False
    for d in dirs:
        try:
            rd = os.path.realpath(str(d))
        except Exception:
            continue
        if rp.startswith(rd + os.sep) or rp == rd:
            return True
    return False


def _is_weights_only_rejection(exc: Exception) -> bool:
    if not isinstance(exc, (pickle.UnpicklingError, RuntimeError, ValueError)):
        return False
    msg = str(exc)
    return any(marker in msg for marker in _REJECTION_MARKERS)


def install_upscale_pth_compat() -> bool:
    try:
        import comfy.utils as utils_mod
    except Exception as e:
        logger.warning("[HSWQ UpscaleCompat] comfy.utils import failed: %s", e)
        return False

    original = getattr(utils_mod, "load_torch_file", None)
    if original is None:
        return False
    if getattr(original, _TAG, 0) >= 1:
        return True

    def load_torch_file(ckpt, *args, **kwargs):
        if not _is_upscale_model_path(ckpt):
            return original(ckpt, *args, **kwargs)
        try:
            return original(ckpt, *args, **kwargs)
        except Exception as exc:
            if not _is_weights_only_rejection(exc):
                raise
            # comfy.utils.load_torch_file does not accept weights_only (it calls
            # torch.load(..., weights_only=True) internally); call torch.load directly.
            import torch

            device = kwargs.get("device") if "device" in kwargs else (args[1] if len(args) > 1 else None)
            torch_args = {}
            if device is not None:
                torch_args["map_location"] = device
            logger.info(
                "[HSWQ UpscaleCompat] %s rejected weights_only=True (%s); retrying torch.load weights_only=False",
                os.path.basename(str(ckpt)),
                type(exc).__name__,
            )
            print(
                f"[HSWQ UpscaleCompat] {os.path.basename(str(ckpt))} loaded via torch.load weights_only=False retry (legacy non-zip checkpoint)",
                flush=True,
            )
            sd = torch.load(ckpt, weights_only=False, **torch_args)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            elif isinstance(sd, dict) and len(sd) == 1:
                key = next(iter(sd))
                if isinstance(sd[key], dict):
                    sd = sd[key]
            try:
                import comfy.storage as _storage
                annotate = getattr(_storage, "annotate_state_dict", None)
                if callable(annotate):
                    annotate(sd, ckpt)
            except Exception:
                pass
            return sd

    load_torch_file._hswq_upscale_pth_compat_ver = 1  # type: ignore[attr-defined]
    load_torch_file._hswq_orig_load_torch_file = original  # type: ignore[attr-defined]
    utils_mod.load_torch_file = load_torch_file
    return True
