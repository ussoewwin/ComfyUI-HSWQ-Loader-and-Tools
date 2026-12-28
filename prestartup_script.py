"""Prestartup hooks (ControlNet INT8 retrofit, DiT quant lock, fast-disk).

Do NOT insert this package root onto ``sys.path``. That shadows ComfyUI's top-level
``nodes`` module and crashes startup with::

    AttributeError: module 'nodes' has no attribute 'init_extra_nodes'
"""
from __future__ import annotations

import builtins
import importlib
import os
import sys

# --- cp932 → UTF-8: apply before any file is read with the locale encoding ---
import importlib.util as _ilu
import os as _os

_utf8_patch_spec = _ilu.spec_from_file_location(
    "win_utf8_patch",
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "win_utf8_patch.py"),
)
_utf8_patch_mod = _ilu.module_from_spec(_utf8_patch_spec)
_utf8_patch_spec.loader.exec_module(_utf8_patch_mod)
del _ilu, _os, _utf8_patch_spec, _utf8_patch_mod

_ROOT = os.path.dirname(os.path.abspath(__file__))

_CTRL_PATCHED = False
_CTRL_PATCHING = False
_ORIG_IMPORT = builtins.__import__
_DIT_LOCK_PATCHED = False
_DIT_LOCK_PATCHING = False


def _patch_controlnet_int8() -> bool:
    """Retrofit: stock "Load ControlNet Model" node keeps INT8 weights in VRAM.

    ComfyUI builds the ControlNet from ``weight_dtype(sd)``; for an HSWQ INT8
    checkpoint that is ``torch.int8``, so ``operations.Linear(dtype=int8)``
    crashes and ``comfy_quant``/``weight_scale`` are ignored.

    We wrap ``comfy.controlnet.load_controlnet_state_dict`` and inject
    ``dtype=bf16 + MixedPrecisionOps(int8_tensorwise)`` when the checkpoint
    carries int8_tensorwise markers. Same native QuantizedTensor path as the
    dedicated HSWQ node; ``custom_operations`` already present is respected
    (no double injection).
    """
    global _CTRL_PATCHED, _CTRL_PATCHING
    if _CTRL_PATCHED or _CTRL_PATCHING:
        return _CTRL_PATCHED
    _CTRL_PATCHING = True
    try:
        import json
        import torch

        cn = sys.modules.get("comfy.controlnet")
        if cn is None:
            import comfy.controlnet as cn
        from comfy import ops
        from comfy.quant_ops import QUANT_ALGOS

        if not hasattr(cn, "load_controlnet_state_dict"):
            return False

        _orig = cn.load_controlnet_state_dict

        def _has_int8(sd) -> bool:
            for key in sd.keys():
                if not key.endswith(".comfy_quant"):
                    continue
                try:
                    conf = json.loads(sd[key].numpy().tobytes())
                except Exception:  # noqa: BLE001
                    continue
                if conf.get("format") == "int8_tensorwise":
                    return True
            return False

        def _load_controlnet_state_dict(state_dict, model=None, model_options={}):
            opts = dict(model_options)
            if _has_int8(state_dict) and "custom_operations" not in opts:
                opts["dtype"] = torch.bfloat16
                opts["custom_operations"] = ops.mixed_precision_ops(
                    {"int8_tensorwise": QUANT_ALGOS["int8_tensorwise"]},
                    torch.bfloat16,
                    full_precision_mm=False,
                    disabled=[],
                )
            return _orig(state_dict, model=model, model_options=opts)

        cn.load_controlnet_state_dict = _load_controlnet_state_dict
        _CTRL_PATCHED = True
        print(
            "[HSWQ INT8 CN] Retrofit armed: stock Load ControlNet node keeps INT8 "
            "weights in VRAM",
            flush=True,
        )
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[HSWQ INT8 CN] import deferred: {e}", flush=True)
        return False
    finally:
        _CTRL_PATCHING = False


def _patch_dit_quant_lock() -> None:
    """Install the DiT quantized-weight lock guard into comfy.ops at import time.

    Replaces the old comfy/ops.py core edit (lost on every ComfyUI update).
    Runs the moment comfy.ops finishes importing, before any model loader can
    touch the cast paths. Anchor-checked; aborts loudly without partial apply.
    """
    global _DIT_LOCK_PATCHED, _DIT_LOCK_PATCHING
    if _DIT_LOCK_PATCHED or _DIT_LOCK_PATCHING:
        return
    _DIT_LOCK_PATCHING = True
    try:
        import importlib.util as _ilu3
        import os as _os3

        path = _os3.path.join(_ROOT, "patches", "comfy_dit_quant_lock.py")
        spec = _ilu3.spec_from_file_location("_hswq_dit_quant_lock", path)
        mod = _ilu3.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if mod.apply_comfy_dit_quant_lock_patch():
            _DIT_LOCK_PATCHED = True
            print(
                "[HSWQ DiT-lock] prestartup: comfy.ops quantized-weight lock "
                "guard armed (no core edit needed)",
                flush=True,
            )
    except Exception as e:  # noqa: BLE001
        print(f"[HSWQ DiT-lock] comfy.ops import deferred: {e}", flush=True)
    finally:
        _DIT_LOCK_PATCHING = False


_FASTDISK_INSTALLED = False
_FASTDISK_INSTALLING = False


def _maybe_install_fastdisk() -> None:
    """Arm fast-disk support on the first comfy.memory_management import.

    Importing comfy here would pull torch during prestartup, and ComfyUI then logs
    "Torch already imported". comfy.memory_management is first imported by
    comfy.utils inside main.py, i.e. immediately after that check and long before
    init_devices, so the guard is still armed before aimdo initialises.
    """
    global _FASTDISK_INSTALLED, _FASTDISK_INSTALLING
    if _FASTDISK_INSTALLED or _FASTDISK_INSTALLING:
        return
    installer = globals().get("_install_fastdisk_support")
    if installer is None:
        return
    _FASTDISK_INSTALLING = True
    try:
        _FASTDISK_INSTALLED = bool(installer())
    except Exception as e:  # noqa: BLE001
        try:
            print(f"[HSWQ FastDisk] support install failed: {e}", flush=True)
        except Exception:
            pass
    finally:
        _FASTDISK_INSTALLING = False


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    mod = _ORIG_IMPORT(name, globals, locals, fromlist, level)
    if not _DIT_LOCK_PATCHED and not _DIT_LOCK_PATCHING and (
        str(name) == "comfy.ops"
        or (str(name) == "comfy" and any(str(x) == "ops" for x in (fromlist or ())))
    ):
        _patch_dit_quant_lock()
    if not _CTRL_PATCHED and not _CTRL_PATCHING and (
        str(name) == "comfy.controlnet"
        or (str(name) == "comfy" and any(str(x) == "controlnet" for x in (fromlist or ())))
    ):
        _patch_controlnet_int8()
    if not _FASTDISK_INSTALLED and not _FASTDISK_INSTALLING:
        _mem = sys.modules.get("comfy.memory_management")
        if _mem is not None and hasattr(_mem, "read_tensor_file_slice_into"):
            _maybe_install_fastdisk()
    return mod


builtins.__import__ = _import


# --- ComfyUI v0.38 fast-disk support -----------------------------------------
# Must run here (prestartup = before ComfyUI's init_devices and before any code
# touches CUDA) so the dedicated aimdo reader thread owns the native reader's
# CUDA binding. Installed last on purpose: it only wraps aimdo entry points.
def _install_fastdisk_support() -> bool:
    try:
        import importlib.util as _ilu2
        import os as _os2

        path = _os2.path.join(_ROOT, "patches", "comfy_aimdo_fastdisk_guard.py")
        spec = _ilu2.spec_from_file_location("_hswq_fastdisk_guard", path)
        mod = _ilu2.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return bool(mod.apply_comfy_aimdo_fastdisk_guard())
    except Exception as e:  # noqa: BLE001
        try:
            print(f"[HSWQ FastDisk] support install failed: {e}", flush=True)
        except Exception:
            pass
        return False


# Safety net: if comfy.ops somehow got imported before this hook could fire
# (e.g. another prestartup script), arm the DiT-lock guard now anyway.
if "comfy.ops" in sys.modules:
    _patch_dit_quant_lock()