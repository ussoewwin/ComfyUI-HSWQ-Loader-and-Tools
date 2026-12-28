"""Z Image ConvRot NVFP4 local load scope (no reliance on live global wraps).

While inside ``zi_nvfp4_local_load_scope(use_tc=...)``, ``comfy.ops`` and
``comfy.model_detection`` temporarily point to ZI-local functions whose base is
the unwrapped stock ``comfy.ops.mixed_precision_ops`` and stock
``comfy.ops._load_quantized_module``. Foreign wrappers (such as a previously
loaded Krea2 INT8 ``mixed_precision_ops`` wrapper stamping
``_hswq_nvfp4_full_forward`` on its own INT8 forward) therefore never enter ZI
NVFP4 Linear construction or weight loading.

On scope exit (including exceptions), every replaced global attribute is
restored to the exact object reference present on entry, so preceding or
subsequent family loaders are unaffected and no purge/peel pass is needed.
"""
from __future__ import annotations

import contextlib
import inspect
import logging

logger = logging.getLogger(__name__)

_PREV_ATTRS = (
    "_hswq_nvfp4_orig_mp",
    "_hswq_orig_mixed_precision_ops",
    "_hswq_w4a8_orig_mp",
    "_hswq_qwen_w4a8_orig_mp",
    "_hswq_nvfp4_orig_load",
    "__wrapped__",
)


def _resolve_unwrapped_stock(fn, target_name: str, target_module: str = "comfy.ops"):
    """Breadth-first walk through wrapper closures/attrs to reach stock fn."""
    if not callable(fn):
        raise RuntimeError(f"[HSWQ ZI local load] start callable is not callable: {fn!r}")
    queue = [fn]
    seen: set[int] = set()
    while queue and len(seen) < 512:
        cur = queue.pop(0)
        if cur is None or not callable(cur) or id(cur) in seen:
            continue
        seen.add(id(cur))
        if (
            getattr(cur, "__name__", None) == target_name
            and getattr(cur, "__module__", None) == target_module
        ):
            return cur
        for attr in _PREV_ATTRS:
            nxt = getattr(cur, attr, None)
            if inspect.isfunction(nxt) and id(nxt) not in seen:
                queue.append(nxt)
        closure = getattr(cur, "__closure__", None)
        freevars = getattr(getattr(cur, "__code__", None), "co_freevars", ())
        if closure:
            for _name, cell in zip(freevars, closure):
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                if inspect.isfunction(val) and id(val) not in seen:
                    queue.append(val)
    raise RuntimeError(
        f"[HSWQ ZI local load] could not resolve unwrapped stock comfy.ops.{target_name} "
        f"(visited {len(seen)} functions)"
    )


@contextlib.contextmanager
def zi_nvfp4_local_load_scope(use_tc: bool):
    """Context manager isolating ZI NVFP4 model construction from global wraps."""
    import torch

    import comfy.model_detection as model_detection
    import comfy.model_management as model_management
    import comfy.model_patcher as model_patcher
    import comfy.ops as ops
    from comfy.quant_ops import QuantizedTensor

    from ...patches.comfy_quant_int8 import (
        _normalize_comfy_quant_tensor,
        _patch_comfy_kitchen_rms_rope_fallback,
    )
    from .nvfp4_conf import (
        decode_comfy_quant_conf,
        fix_unet_config_packed_dims,
        is_nvfp4_conf,
        logical_linear_in_features,
    )
    from .nvfp4_load import load_nvfp4_linear_module, peek_nvfp4_conf
    from .nvfp4_comfy_parity import (
        _arm_convrot_after_stock_load,
        _arm_int8_protect_convrot_after_stock_load,
        _make_convrot_parity_forward,
        require_convrot_parity_forward,
    )
    from .zi_nvfp4_forward import (
        attach_nvfp4_linear_lora_bake,
        make_nvfp4_linear_forward,
    )

    target_names = [
        (ops, "mixed_precision_ops"),
        (ops, "_load_quantized_module"),
        (model_detection, "detect_unet_config"),
        (model_detection, "calculate_transformer_depth"),
        (model_detection, "model_config_from_unet"),
        (model_management, "load_models_gpu"),
    ]
    # Include model_patcher methods only when present so save/restore never fails.
    for _cls_name, _attr in (
        ("ModelPatcherDynamic", "load"),
        ("ModelPatcherDynamic", "partially_load"),
        ("ModelPatcher", "load"),
        ("ModelPatcher", "partially_load"),
        ("ModelPatcher", "patch_weight_to_device"),
        ("LowVramPatch", "__call__"),
    ):
        _cls = getattr(model_patcher, _cls_name, None)
        if _cls is not None and hasattr(_cls, _attr):
            target_names.append((_cls, _attr))
    saved = [(obj, name, getattr(obj, name)) for obj, name in target_names]

    try:
        # Arm only the Blackwell rms_rope safety fallback. Do NOT call
        # apply_comfy_quant_int8_patches() here: its global int8 GEMM fallback /
        # LowVram / Dynamic.load wrappers would leak outside this scope and alter
        # later CPU/INT8 text-encoder execution (1st vs 2nd+ run drift).
        _patch_comfy_kitchen_rms_rope_fallback()

        stock_mp = _resolve_unwrapped_stock(ops.mixed_precision_ops, "mixed_precision_ops")
        stock_load = _resolve_unwrapped_stock(
            ops._load_quantized_module, "_load_quantized_module"
        )
        stock_detect = _resolve_unwrapped_stock(
            model_detection.detect_unet_config,
            "detect_unet_config",
            target_module="comfy.model_detection",
        )
        stock_calc_depth = _resolve_unwrapped_stock(
            model_detection.calculate_transformer_depth,
            "calculate_transformer_depth",
            target_module="comfy.model_detection",
        )

        def local_detect_unet_config(state_dict, key_prefix, metadata=None):
            unet_config = stock_detect(state_dict, key_prefix, metadata=metadata)
            if unet_config is None:
                return None
            return fix_unet_config_packed_dims(unet_config, state_dict, key_prefix)

        def local_calculate_transformer_depth(prefix, state_dict_keys, state_dict):
            out = stock_calc_depth(prefix, state_dict_keys, state_dict)
            if out is None:
                return None
            depth, context_dim, use_linear, time_stack, time_stack_cross = out
            k = f"{prefix}1.transformer_blocks.0.attn2.to_k.weight"
            if k in state_dict:
                try:
                    context_dim = logical_linear_in_features(state_dict, k)
                except Exception as e:
                    logger.warning("[HSWQ NVFP4] local context_dim fix skipped: %s", e)
            return depth, context_dim, use_linear, time_stack, time_stack_cross

        def local_model_config_from_unet(
            state_dict, unet_key_prefix, use_base_if_no_match=False, metadata=None
        ):
            import comfy.supported_models_base
            import comfy.utils

            unet_config = local_detect_unet_config(
                state_dict, unet_key_prefix, metadata=metadata
            )
            if unet_config is None:
                return None
            model_config = comfy.model_detection.model_config_from_unet_config(
                unet_config, state_dict, unet_key_prefix
            )
            if model_config is None and use_base_if_no_match:
                model_config = comfy.supported_models_base.BASE(unet_config)

            quant_config = comfy.utils.detect_layer_quantization(
                state_dict, unet_key_prefix
            )
            if quant_config:
                if model_config is None:
                    logger.error(
                        "[HSWQ NVFP4] local model_config None with quant_config present: prefix=%r",
                        unet_key_prefix,
                    )
                    return None
                model_config.quant_config = quant_config
                logging.info("Detected mixed precision quantization")
            return model_config

        def local_mixed_precision_ops(
            quant_config={}, compute_dtype=torch.bfloat16, full_precision_mm=False, disabled=[]
        ):
            mp = stock_mp(
                quant_config=quant_config,
                compute_dtype=compute_dtype,
                full_precision_mm=full_precision_mm,
                disabled=disabled,
            )
            Lin = mp.Linear
            attach_nvfp4_linear_lora_bake(Lin)
            if use_tc:
                # mp.Linear is a fresh class per stock_mp() call; its forward is
                # stock MixedPrecisionOps.forward with no foreign wrapper inside.
                Lin.forward = make_nvfp4_linear_forward(Lin.forward)
            else:
                Lin.forward = _make_convrot_parity_forward(Lin.forward)
            return mp

        def local_load_quantized_module(
            module,
            super_load,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
            load_extra_params=False,
        ):
            key = f"{prefix}comfy_quant"
            if key in state_dict:
                normalized = _normalize_comfy_quant_tensor(state_dict[key])
                if normalized is not None:
                    state_dict[key] = normalized
            if use_tc:
                conf = peek_nvfp4_conf(state_dict, prefix)
                weight_key = f"{prefix}weight"
                w_tensor = state_dict.get(weight_key)
                has_nvfp4_scale = f"{prefix}weight_scale_2" in state_dict
                if is_nvfp4_conf(conf) and (
                    has_nvfp4_scale
                    or (w_tensor is not None and getattr(w_tensor, "dtype", None) == torch.uint8)
                ):
                    load_nvfp4_linear_module(
                        module,
                        super_load,
                        state_dict,
                        prefix,
                        local_metadata,
                        strict,
                        missing_keys,
                        unexpected_keys,
                        error_msgs,
                        load_extra_params=load_extra_params,
                    )
                    return
                stock_load(
                    module,
                    super_load,
                    state_dict,
                    prefix,
                    local_metadata,
                    strict,
                    missing_keys,
                    unexpected_keys,
                    error_msgs,
                    load_extra_params=load_extra_params,
                )
                return

            conf = decode_comfy_quant_conf(state_dict.get(key))
            stock_load(
                module,
                super_load,
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
                load_extra_params=load_extra_params,
            )
            if is_nvfp4_conf(conf):
                _arm_convrot_after_stock_load(module, conf)
            else:
                _arm_int8_protect_convrot_after_stock_load(module, conf)

        model_detection.detect_unet_config = local_detect_unet_config
        model_detection.calculate_transformer_depth = local_calculate_transformer_depth
        model_detection.model_config_from_unet = local_model_config_from_unet
        ops.mixed_precision_ops = local_mixed_precision_ops
        ops._load_quantized_module = local_load_quantized_module

        if not use_tc:
            require_convrot_parity_forward()

        yield
    finally:
        for obj, name, val in saved:
            setattr(obj, name, val)
