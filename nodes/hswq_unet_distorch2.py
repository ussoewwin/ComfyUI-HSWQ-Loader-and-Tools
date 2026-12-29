"""HSWQ UNet Loader (DisTorch2).

Upstream DisTorch2 wrapper (same widgets/behaviour as ComfyUI-MultiGPU's
``UNETLoaderDisTorch2MultiGPU``) applied to the HSWQ UNet loader registered in
``NODE_CLASS_MAPPINGS``, plus two fixes on the load/placement path:

1. Placement: DisTorch assigns blocks inside the patched
   ``ModelPatcher.partially_load``. Under DynamicVRAM the loaded model would be a
   ``ModelPatcherDynamic``, whose own ``partially_load``/``load`` win, so that
   placement never runs. ``clone(disable_dynamic=True)`` (same inner model) puts
   the load back on the standard path where the placement runs.

2. Host pinning: on that path ComfyUI pins offloaded weights via
   ``comfy.model_management.pin_memory()`` -> ``cudaHostRegister``. ComfyUI's own
   guard (``tensor.is_pinned()``) cannot see registrations made outside the torch
   allocator (e.g. comfy-aimdo's host buffers), so the call returns
   ``cudaErrorHostMemoryAlreadyRegistered`` (712) for every such weight and
   ComfyUI logs ``Pin error.`` for each one. That is the already-pinned case its
   own comment describes; this patch handles the error code properly instead of
   spamming warnings. Genuine failures are still reported (with the real CUDA
   error string and the size), no message is hidden.
"""

import logging

import torch

from ..wrappers import override_class_with_distorch_safetensor_v2

logger = logging.getLogger("SDXL")

_CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED = 712
_installed = False
_reported = set()


def _real_error_string(rc):
    try:
        res = torch.cuda.cudart().cudaGetErrorString(rc)
        return res[1] if isinstance(res, tuple) else str(res)
    except Exception:
        return "rc=%s" % rc


def _install_pin_memory_fix():
    """Make pin_memory handle the 'already registered' case instead of warning per weight."""
    global _installed
    if _installed:
        return True
    try:
        import comfy.memory_management
        import comfy.model_management as mm

        original = mm.pin_memory

        def pin_memory_fixed(tensor):
            if mm.MAX_PINNED_MEMORY <= 0:
                return False
            if type(tensor).__name__ not in mm.PINNING_ALLOWED_TYPES:
                return False
            if not mm.is_device_cpu(tensor.device):
                return False
            if tensor.is_pinned():
                return False
            if not tensor.is_contiguous():
                return False
            size = tensor.nbytes
            comfy.memory_management.extra_ram_release(comfy.memory_management.RAM_CACHE_HEADROOM)
            mm.ensure_pin_registerable(size)
            ptr = tensor.data_ptr()
            if ptr == 0:
                return False
            rc = int(torch.cuda.cudart().cudaHostRegister(ptr, size, 1))
            if rc == 0:
                mm.PINNED_MEMORY[ptr] = size
                mm.TOTAL_PINNED_MEMORY += size
                return True
            if rc == _CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED:
                # Already host-registered by another subsystem (comfy-aimdo host buffers).
                # The memory is pinnable; do not track it (so it is never unregistered
                # here) and do not warn - ComfyUI's is_pinned() guard cannot see this.
                mm.discard_cuda_async_error()
                key = "already"
                if key not in _reported:
                    _reported.add(key)
                    logger.info(
                        "[HSWQ] host-pin: weights are already host-registered (cudaErrorHostMemoryAlreadyRegistered); "
                        "skipping re-registration (normal with comfy-aimdo host buffers)"
                    )
                return False
            mm.discard_cuda_async_error()
            key = _real_error_string(rc)
            if key not in _reported:
                _reported.add(key)
                logger.warning(
                    "[HSWQ] host-pin failed: %s (size=%d bytes, rc=%s) - pinning is optional, continuing",
                    key, size, rc,
                )
            return False

        pin_memory_fixed._hswq_orig = original
        mm.pin_memory = pin_memory_fixed
        _installed = True
        return True
    except Exception:
        logger.exception("[HSWQ] could not install the host-pin fix")
        return False


_install_pin_memory_fix()


def build_distorch2_unet_loader(base_cls):
    """Return the DisTorch2 override class for ``base_cls`` (the HSWQ UNet loader)."""
    wrapped = override_class_with_distorch_safetensor_v2(base_cls)

    class HSWQUNetLoaderDisTorch2(wrapped):
        """DisTorch2 wrapper; forces the placement-capable patcher for the load."""

        @classmethod
        def INPUT_TYPES(s):
            inputs = super().INPUT_TYPES()
            _req = inputs.setdefault("required", {})

            if "weight_dtype" in _req:
                _opts = _req["weight_dtype"][0]
                if isinstance(_opts, (list, tuple)):
                    _filtered = [x for x in _opts if not (isinstance(x, str) and x.startswith("fp8"))]
                    _req["weight_dtype"] = (_filtered,)

            _req["hswq_bake"] = (
                "BOOLEAN",
                {
                    "default": True,
                    "tooltip": (
                        "ON = HSWQ path (HSWQ LoRA bake + legacy patcher; required for "
                        "HSWQ-only formats such as Hybrid ConvRot NVFP4). OFF = stock "
                        "ComfyUI path under DynamicVRAM (faster; offloaded weights land "
                        "in shared VRAM)."
                    ),
                },
            )
            return inputs

        def override(self, *args, **kwargs):
            # Plain ConvRot INT8 packs (Krea2 / MOSS etc.) do not need hswq_bake:
            # stock LoRA runs on the stock DynamicVRAM loader path, and non-dynamic
            # ModelPatcher LoRA paths use different math in Comfy core. Keep them on
            # stock loader defaults. Non-plain hybrid formats keep legacy switches.
            is_plain_int8 = False
            try:
                import folder_paths
                from ..patches.comfy_quant_int8 import (
                    checkpoint_looks_like_comfy_quant_int8,
                    checkpoint_looks_like_comfy_quant_convrot,
                    checkpoint_needs_hswq_int8_conv2d,
                )
                wd = kwargs.get("weight_dtype", "default")
                unet_name = kwargs.get("unet_name", args[0] if args else None)
                if isinstance(unet_name, str) and wd in ("int8_tensorwise", "default"):
                    unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
                    if (
                        checkpoint_looks_like_comfy_quant_int8(unet_path)
                        and checkpoint_looks_like_comfy_quant_convrot(unet_path)
                        and not checkpoint_needs_hswq_int8_conv2d(unet_path)
                    ):
                        is_plain_int8 = True
            except Exception as e:
                logger.warning("[HSWQ DisTorch2] plain INT8 probe failed (%s); using legacy path", e)

            if is_plain_int8:
                # Plain INT8 packs run stock ops; load non-dynamic ONCE so DisTorch
                # partially_load placement (CPU offload) runs and keeps _distorch_v2_meta.
                kwargs.pop("hswq_bake", None)
                kwargs["disable_dynamic"] = True
                return super().override(*args, **kwargs)

            is_hswq_hybrid = False
            try:
                import importlib
                import folder_paths
                wd = kwargs.get("weight_dtype", "default")
                if wd in (
                    "Z Image ConvRot NVFP4",
                    "QwenImage ConvRot W4A8",
                    "Flux1 ConvRot W4A8",
                ):
                    is_hswq_hybrid = True
                elif wd == "default":
                    unet_name = kwargs.get("unet_name", args[0] if args else None)
                    if isinstance(unet_name, str):
                        unet_path = folder_paths.get_full_path_or_raise(
                            "diffusion_models", unet_name
                        )
                        from .zimage_convrot_nvfp4.nvfp4_conf import (
                            checkpoint_looks_like_comfy_quant_nvfp4,
                        )
                        qwen_conf = importlib.import_module(
                            ".qwen image convrot w4a8.qwen_w4a8_conf", __package__
                        )
                        if (
                            checkpoint_looks_like_comfy_quant_nvfp4(unet_path)
                            or qwen_conf.checkpoint_looks_like_comfy_quant_w4a8(unet_path)
                        ):
                            is_hswq_hybrid = True
            except Exception as e:
                logger.warning("[HSWQ DisTorch2] hybrid probe failed (%s); using legacy path", e)

            if is_hswq_hybrid:
                # Load once inside the family loader with its own load scope so
                # tags and _distorch_v2_meta survive (clone() rebuilds via
                # cached_patcher_init and loses both). hswq_bake OFF keeps
                # DynamicVRAM; ON loads non-dynamic so DisTorch placement runs.
                _hybrid_bake = bool(kwargs.pop("hswq_bake", True))
                kwargs["disable_dynamic"] = _hybrid_bake
                return super().override(*args, **kwargs)

            out = super().override(*args, **kwargs)
            try:
                # UI toggle: hswq_bake ON = HSWQ path -> legacy patcher (DisTorch
                # placement + HSWQ bake). OFF = stock path -> keep the model dynamic
                # so offloaded weights live in the HostBuffer (shared VRAM).
                _hswq_path = bool(kwargs.get("hswq_bake", True))
                if _hswq_path:
                    patcher = out[0]
                    if patcher is not None and getattr(patcher, "is_dynamic", None) and patcher.is_dynamic():
                        patcher = patcher.clone(disable_dynamic=True)
                        logger.info(
                            "[HSWQ DisTorch2] legacy ModelPatcher for this load: DisTorch block "
                            "placement / GPU-addressable offload is otherwise skipped by DynamicVRAM"
                        )
                        return (patcher,) + tuple(out[1:])
            except Exception:
                logger.exception("[HSWQ DisTorch2] legacy-patcher switch failed; keeping the dynamic patcher")
            return out

    return HSWQUNetLoaderDisTorch2
