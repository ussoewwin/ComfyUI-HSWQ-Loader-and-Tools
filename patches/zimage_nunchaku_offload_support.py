"""Make Nunchaku Z-Image layers safe under CPU offload (partial load) without disabling offload.

Why:
Under `ModelPatcher` partial loading (`lowvram` / CPU offload), layers such as
`q_norm`/`k_norm` (RMSNorm with `comfy_cast_weights = True`) and `SVDQW4A4Linear`
can remain on CPU. Nunchaku's attention forward calls `fused_qkv_norm_rotary`
which passes `qkv.qweight` and `q_norm.weight` directly to CUDA kernels without
going through ComfyUI's `comfy_cast_weights` transfer path.

What this repair does (CPU offload stays enabled):
- Wraps `forward` of only the plugin's `ComfyNunchakuZImageAttention` and
  `ComfyNunchakuZImageFeedForward` classes.
- When parameters/buffers are on a device other than the input's device (i.e.
  offloaded), it keeps the original Parameter/Tensor objects alive by reference
  and temporarily binds fresh copies on the input's device while running the
  original forward, then restores the exact original objects afterwards.
- Restoring the exact original objects preserves their `data_ptr()`, so tensors
  registered in ComfyUI's `PINNED_MEMORY` map remain registered at the same
  address and `unpin_memory` can unpin them cleanly (no unpin warning, no stale
  entries).
- If everything is already on the input's device (full load), no binding changes
  occur at all.
- `ModelPatcher` partial-load logic, `lowvram_model_memory`, CPU-offload settings,
  and `torch.compile` are left unchanged.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)

_TARGET_MODULE_SUFFIX = "models.zimage"
_TARGET_CLASS_NAMES = ("ComfyNunchakuZImageAttention", "ComfyNunchakuZImageFeedForward")
_CLASS_FLAG = "_hswq_zimage_offload_supported_cls"


def _resolve_owner(module, dotted_name: str):
    parts = dotted_name.split(".")
    owner = module
    for part in parts[:-1]:
        owner = getattr(owner, part)
    return owner, parts[-1]


def _collect_param_slots(module):
    seen = set()
    slots = []
    for name, p in module.named_parameters(recurse=True, remove_duplicate=False):
        if p is None:
            continue
        key = id(p)
        if key not in seen:
            seen.add(key)
            owner, attr_name = _resolve_owner(module, name)
            slots.append((owner, attr_name, p, "param"))
    for name, b in module.named_buffers(recurse=True, remove_duplicate=False):
        if b is None:
            continue
        key = id(b)
        if key not in seen:
            seen.add(key)
            owner, attr_name = _resolve_owner(module, name)
            slots.append((owner, attr_name, b, "buffer"))
    return slots


_WRAP_VERSION = 3


def _unwrap_original_forward(fn):
    seen = set()
    cur = fn
    while callable(cur) and id(cur) not in seen:
        seen.add(id(cur))
        nxt = getattr(cur, "_hswq_original_forward", None)
        if not callable(nxt):
            break
        cur = nxt
    return cur


def _wrap_forward(cls):
    if getattr(getattr(cls, "forward", None), "_hswq_zimage_offload_wrap_version", None) == _WRAP_VERSION:
        return
    orig_forward = _unwrap_original_forward(getattr(cls, "forward", None))

    def forward_with_offload_guard(self, *args, **kwargs):
        import torch
        import torch.nn as nn

        target_dev = None
        for a in args:
            if hasattr(a, "device") and hasattr(a, "dtype"):
                target_dev = a.device
                break
        if target_dev is None:
            for v in kwargs.values():
                if hasattr(v, "device") and hasattr(v, "dtype"):
                    target_dev = v.device
                    break
        if target_dev is None:
            return orig_forward(self, *args, **kwargs)

        to_swap = []
        for owner, attr_name, obj, kind in _collect_param_slots(self):
            if obj.device != target_dev:
                to_swap.append((owner, attr_name, obj, kind))
        if not to_swap:
            return orig_forward(self, *args, **kwargs)

        try:
            for owner, attr_name, orig_obj, kind in to_swap:
                if kind == "param":
                    new_obj = nn.Parameter(orig_obj.detach().to(device=target_dev), requires_grad=False)
                    owner._parameters[attr_name] = new_obj
                else:
                    owner._buffers[attr_name] = orig_obj.to(device=target_dev)
            return orig_forward(self, *args, **kwargs)
        finally:
            for owner, attr_name, orig_obj, kind in reversed(to_swap):
                if kind == "param":
                    owner._parameters[attr_name] = orig_obj
                else:
                    owner._buffers[attr_name] = orig_obj

    setattr(forward_with_offload_guard, "_hswq_zimage_offload_guard", True)
    setattr(forward_with_offload_guard, "_hswq_zimage_offload_wrap_version", _WRAP_VERSION)
    setattr(forward_with_offload_guard, "_hswq_original_forward", orig_forward)
    cls.forward = forward_with_offload_guard
    setattr(cls, _CLASS_FLAG, True)


def _patch_loaded_module(mod) -> bool:
    changed = False
    for name in _TARGET_CLASS_NAMES:
        cls = getattr(mod, name, None)
        if isinstance(cls, type):
            _wrap_forward(cls)
            changed = True
    return changed


def _scan_modules_once() -> bool:
    found = False
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        mname = getattr(mod, "__name__", "") or ""
        if not mname.endswith(_TARGET_MODULE_SUFFIX):
            continue
        if _patch_loaded_module(mod):
            found = True
    return found


def install_zimage_svdq_cpu_offload_support() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False

    try:
        import comfy.model_management as mm
    except ImportError:
        return False

    orig = getattr(mm, "load_models_gpu", None)
    if orig is None:
        return False
    if getattr(orig, "_hswq_zimage_offload_load_hook", False):
        _scan_modules_once()
        return True

    def load_models_gpu_with_guard(models, *args, **kwargs):
        _scan_modules_once()
        res = orig(models, *args, **kwargs)
        for m in models:
            inner = getattr(m, "model", None)
            dm = getattr(inner, "diffusion_model", None) if inner is not None else None
            if dm is not None:
                for sub in dm.modules():
                    cname = type(sub).__name__
                    if cname in _TARGET_CLASS_NAMES:
                        cmod = sys.modules.get(type(sub).__module__)
                        if cmod is not None and "zimage" in (getattr(cmod, "__name__", "") or ""):
                            _wrap_forward(type(sub))
        _scan_modules_once()
        return res

    setattr(load_models_gpu_with_guard, "_hswq_zimage_offload_load_hook", True)
    mm.load_models_gpu = load_models_gpu_with_guard
    _scan_modules_once()
    logger.info("[HSWQ NunchakuOffloadSupport] SVDQ Z-Image CPU-offload guard v2 installed (original Parameter objects restored)")
    return True
