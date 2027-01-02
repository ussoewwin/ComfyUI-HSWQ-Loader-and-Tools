"""SDXL ConvRot INT8 4D Conv2d operations (SDXL-only, self-contained, zero global side effects).

This module builds a FRESH ops class object for a single SDXL load by calling
stock ``comfy.ops.mixed_precision_ops`` (unwrapped from HSWQ wrappers if present)
and replacing ONLY ``Conv2d`` on that returned class object. ``Linear`` is never
modified: stock ``MixedPrecisionOps.Linear`` handles the SDXL UNet Linear layers.

4D Conv2d ConvRot math (verified against source and pack header):
- Pack header: qdata is 4D ``[out, in, kH, kW]`` int8, ``weight_scale`` is
  ``[out, 1, 1, 1]`` float32, ``.comfy_quant`` has ``convrot: true`` and per-layer
  ``convrot_groupsize`` (256 or 64).
- Rotation basis: ``rotate_weight_conv2d`` (nodes/native_convert_int8.py L144-153)
  rotates along ``in_channels`` (permute ``(O, kH, kW, I)`` -> group-wise
  ``W_rot = W @ H^T``). comfy_kitchen's ConvRot dequant kernels are 2D-only and
  raise on 4D.

Storage / dequantization state discipline (compatible with ModelPatcherDynamic
VBAR staging and LoRA):
- Weight values live in a ``QuantizedTensor`` whose ``_layout_cls`` string is
  ``"SDXLConvRot4DInt8Layout"`` (a dedicated layout class registered under a new
  name; existing ``TensorWiseINT8Layout`` is never modified). ``params.convrot``
  stays True so ``__tensor_flatten__`` / pack state stay intact.
- ``SDXLConvRot4DInt8Layout.dequantize(qdata, params)`` computes ``q * scale`` and
  un-rotates along ``in_channels`` to the original basis. Thus ANY ``weight.dequantize()``
  call - including those inside stock ``CastBiasWeightContext`` before LoRA
  ``weight_function`` / ``LowVramPatch`` application, and external callers -
  receives original-basis FP weights and never invokes 2D ConvRot kernels on 4D.
- ``forward_comfy_cast_weights`` goes through stock ``CastBiasWeightContext`` so
  dynamic VRAM (VBAR ``m._v`` CPU-staged weights) is materialized on
  ``input.device`` before ``_conv_forward``, and LoRA ``weight_function`` is applied
  by ComfyUI on the dequantized original-basis weights.
- When ``set_weight`` stores a plain FP Parameter (non ``QuantizedTensor``), forward
  treats it as already original-basis FP and never un-rotates it again.

Separation guarantees:
- No writes to ``comfy.ops`` attributes, existing layout classes, or module-level
  counters/state of ``patches/comfy_quant_int8.py``.
- Only one new key is added to comfy_kitchen's ``LAYOUTS`` registry.
- Hadamard cache is private to this module.
"""

from __future__ import annotations

import math

import torch

import comfy.ops as _comfy_ops
from comfy.quant_ops import QuantizedTensor
from comfy_kitchen.tensor import register_layout_class
from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

_SDXL_4D_LAYOUT_NAME = "SDXLConvRot4DInt8Layout"

_HADAMARD_CACHE = {}


_PREV_ATTRS = (
    "_hswq_nvfp4_orig_mp",
    "_hswq_orig_mixed_precision_ops",
    "_hswq_w4a8_orig_mp",
    "_hswq_qwen_w4a8_orig_mp",
    "__wrapped__",
)


def _resolve_base_comfy_ops_callable(fn, target_name: str):
    """Resolve base comfy.ops function beneath later HSWQ family wrappers.

    Breadth-first walk over known unwrap attributes and closure freevars, so
    closure-only wrappers (e.g. zimage_fp8_torchcompile's mixed_precision_ops,
    which has no unwrap attribute) and multi-family chains are peeled instead
    of raising. Stops at the first comfy.ops-module function named ``target_name``
    (the module-level baseline, including prestartup DiT-lock functions compiled
    under comfy.ops globals).
    """
    import inspect

    queue = [fn]
    seen = set()
    while queue and len(seen) < 512:
        cur = queue.pop(0)
        if cur is None or not callable(cur) or id(cur) in seen:
            continue
        seen.add(id(cur))
        if (
            getattr(cur, "__name__", None) == target_name
            and getattr(cur, "__module__", None) == "comfy.ops"
        ):
            return cur
        for attr in _PREV_ATTRS:
            nxt = getattr(cur, attr, None)
            if inspect.isfunction(nxt) and id(nxt) not in seen:
                queue.append(nxt)
        closure = getattr(cur, "__closure__", None)
        freevars = getattr(getattr(cur, "__code__", None), "co_freevars", ()) or ()
        if closure:
            for _n, cell in zip(freevars, closure):
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                if inspect.isfunction(val) and id(val) not in seen:
                    queue.append(val)
    raise RuntimeError(
        f"SDXL ConvRot INT8: could not resolve base comfy.ops.{target_name} "
        f"(started from {getattr(fn, '__name__', repr(fn))})"
    )


def _stock_mixed_precision_ops():
    """Return base comfy.ops.mixed_precision_ops, peeling HSWQ family wrappers.

    Never builds SDXL ops on top of a later family wrapper; raises RuntimeError
    only if no base comfy.ops.mixed_precision_ops can be resolved.
    """
    return _resolve_base_comfy_ops_callable(_comfy_ops.mixed_precision_ops, "mixed_precision_ops")


def _stock_load_quantized_module():
    """Return base comfy.ops._load_quantized_module, peeling HSWQ family wrappers.

    Normal packs carry valid uint8 `.comfy_quant` JSON. Calling the base loader
    directly avoids family wrappers that rewrite params.convrot or attach custom
    module flags after loading.
    """
    return _resolve_base_comfy_ops_callable(_comfy_ops._load_quantized_module, "_load_quantized_module")


def _build_hadamard(size: int, device, dtype) -> torch.Tensor:
    """Normalized 4x4 block Hadamard (power-of-4 size), matching native_convert_int8.

    Symmetric orthogonal matrix: H^T = H and H @ H = I, so forward and inverse
    rotations use the same normalized matrix.
    """
    key = (int(size), str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"SDXL Conv2d Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [
            [1, 1, 1, -1],
            [1, 1, -1, 1],
            [1, -1, 1, 1],
            [-1, 1, 1, 1],
        ],
        dtype=torch.float32,
        device="cpu",
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    h = h / (size ** 0.5)
    h = h.to(device=device, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def _unrotate_conv2d_weight(weight_4d: torch.Tensor, group_size: int) -> torch.Tensor:
    """Inverse of rotate_weight_conv2d: un-rotate along in_channels ((O, I, kH, kW) input)."""
    out_c, in_c, k_h, k_w = weight_4d.shape
    gs = int(group_size)
    w_f32 = weight_4d.float()
    if gs <= 0:
        return w_f32
    if in_c % gs != 0:
        raise ValueError(f"SDXL Conv2d in_channels {in_c} not divisible by convrot_groupsize {gs}")
    h = _build_hadamard(gs, device=w_f32.device, dtype=torch.float32)
    perm = w_f32.permute(0, 2, 3, 1).contiguous()
    grouped = perm.view(-1, in_c // gs, gs)
    un = torch.matmul(grouped, h).reshape(out_c, k_h, k_w, in_c)
    return un.permute(0, 3, 1, 2).contiguous()


def _rotate_conv2d_weight(weight_4d: torch.Tensor, group_size: int) -> torch.Tensor:
    """Inverse of _unrotate_conv2d_weight (pack basis: W_rot = W @ H^T along in_channels).

    Matches nodes/native_convert_int8.py rotate_weight_conv2d (H^T on right) for 4D.
    """
    out_c, in_c, k_h, k_w = weight_4d.shape
    gs = int(group_size)
    w_f32 = weight_4d.float()
    if gs <= 0:
        return w_f32
    if in_c % gs != 0:
        raise ValueError(f"SDXL Conv2d in_channels {in_c} not divisible by convrot_groupsize {gs}")
    h_t = _build_hadamard(gs, device=w_f32.device, dtype=torch.float32).t().contiguous()
    perm = w_f32.permute(0, 2, 3, 1).contiguous().view(-1, in_c)
    grouped = perm.view(-1, in_c // gs, gs)
    rot = torch.matmul(grouped, h_t).reshape(out_c, k_h, k_w, in_c)
    return rot.permute(0, 3, 1, 2).contiguous()


class _SDXLConvRot4DInt8Layout(TensorWiseINT8Layout):
    """Dedicated layout class for SDXL 4D Conv2d ConvRot INT8 weights.

    Never touches TensorWiseINT8Layout. Only instances whose QuantizedTensor
    `_layout_cls` is `_SDXL_4D_LAYOUT_NAME` use this class.
    """

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params) -> torch.Tensor:
        scale = params.scale.to(device=qdata.device, dtype=torch.float32)
        w = qdata.to(dtype=torch.float32) * scale
        if getattr(params, "convrot", False):
            gs = int(getattr(params, "convrot_groupsize", 256) or 256)
            w = _unrotate_conv2d_weight(w, gs)
        return w.to(dtype=params.orig_dtype)

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict:
        params = qtensor._params
        convrot = bool(getattr(params, "convrot", False))
        return {
            "is_weight": True,
            "per_channel": True,
            "convrot": convrot,
            "convrot_groupsize": int(getattr(params, "convrot_groupsize", 256) or 256),
        }

    @classmethod
    def quantize(
        cls,
        tensor: torch.Tensor,
        scale=None,
        stochastic_rounding=None,
        inplace_ops: bool = False,
        is_weight: bool = True,
        per_channel: bool = True,
        convrot: bool = False,
        convrot_groupsize: int = 256,
        **kwargs,
    ):
        """4D requantization for VBAR LoRA cache write-back (post_cast).

        Input tensor is original-basis FP. Rotates to pack basis when convrot=True
        (using H^T, matching pack rotation) and quantizes per output channel with
        scale shape [O, 1, 1, 1] so `orig.copy_(y)` on a VBAR [O,1,1,1] scale buffer
        is shape-exact and later dequantize() un-rotates back to original basis.
        """
        orig_dtype = tensor.dtype
        orig_shape = tuple(tensor.shape)
        gs = int(convrot_groupsize) if convrot else 0
        src = _rotate_conv2d_weight(tensor, gs) if gs > 0 else tensor.float()
        src = src.float()
        out_c = src.shape[0]
        s = src.abs().amax(dim=(1, 2, 3), keepdim=True).div(127.0).clamp(min=1e-30).reshape(out_c, 1, 1, 1)
        qdata = torch.round(src / s).clamp(-127, 127).to(dtype=torch.int8).contiguous()
        params = cls.Params(
            scale=s,
            orig_dtype=orig_dtype,
            orig_shape=orig_shape,
            is_weight=True,
            convrot=bool(convrot),
            convrot_groupsize=int(convrot_groupsize or 256),
        )
        return qdata, params


register_layout_class(_SDXL_4D_LAYOUT_NAME, _SDXLConvRot4DInt8Layout)


def _quantized_conv2d_class(base_conv2d_cls, compute_dtype, disabled_formats):
    disabled = set(disabled_formats or ())
    factory_dtype = compute_dtype if compute_dtype is not None else torch.bfloat16

    class SDXLQuantizedConv2d(base_conv2d_cls):
        comfy_cast_weights = True
        _disabled_formats = disabled

        def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=True,
            padding_mode="zeros",
            device=None,
            dtype=None,
        ):
            super().__init__(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias,
                padding_mode=padding_mode,
                device=device,
                dtype=dtype,
            )
            ks = self.kernel_size if isinstance(self.kernel_size, tuple) else (self.kernel_size, self.kernel_size)
            self._orig_shape = (int(self.out_channels), int(self.in_channels // self.groups), int(ks[0]), int(ks[1]))
            self.factory_kwargs = {"device": device, "dtype": factory_dtype}
            self.tensor_class = None
            self._full_precision_mm = False
            self._full_precision_mm_config = False
            self.quant_format = None
            self.layout_type = None

        def reset_parameters(self):
            return None

        def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                                  strict, missing_keys, unexpected_keys, error_msgs):
            if f"{prefix}comfy_quant" in state_dict:
                _stock_load_quantized_module()(
                    self,
                    super()._load_from_state_dict,
                    state_dict,
                    prefix,
                    local_metadata,
                    strict,
                    missing_keys,
                    unexpected_keys,
                    error_msgs,
                    load_extra_params=False,
                )
                w = self.weight
                if isinstance(w, QuantizedTensor):
                    # Keep params (convrot=True, groupsize, orig_dtype, scale) intact and
                    # bind our dedicated 4D layout name so dequantize() un-rotates to
                    # original basis on GPU/CPU consistently.
                    self.weight = torch.nn.Parameter(
                        QuantizedTensor(w._qdata, _SDXL_4D_LAYOUT_NAME, w._params),
                        requires_grad=False,
                    )
                return
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )

        def _apply(self, fn, recurse=True):
            if isinstance(getattr(self, "weight", None), QuantizedTensor):
                from comfy.ops import _quantized_apply
                return _quantized_apply(self, fn, recurse)
            return super()._apply(fn, recurse)

        def convert_weight(self, weight, inplace=False, **kwargs):
            if isinstance(weight, QuantizedTensor):
                return weight.dequantize()
            return weight

        def set_weight(self, weight, inplace_update=False, seed=None, return_weight=False, **kwargs):
            # weight arrives in original basis (post convert_weight + LoRA).
            w_fp = weight.contiguous()
            self.weight = torch.nn.Parameter(w_fp, requires_grad=False)
            if return_weight:
                return self.weight
            return None

        def forward_comfy_cast_weights(self, input):
            from comfy.ops import CastBiasWeightContext

            # Stock CastBiasWeightContext materializes CPU-staged VBAR weights onto
            # input.device and applies weight_function (LoRA) after dequantization
            # via our layout's original-basis dequantize().
            with CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                if isinstance(weight, QuantizedTensor):
                    weight = weight.dequantize()
                if weight.dtype != input.dtype:
                    weight = weight.to(dtype=input.dtype)
                if not weight.is_contiguous():
                    weight = weight.contiguous()
                if bias is not None and bias.dtype != input.dtype:
                    bias = bias.to(dtype=input.dtype)
                return self._conv_forward(input, weight, bias)

        def forward(self, *args, **kwargs):
            from comfy.ops import run_every_op
            run_every_op()
            if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
                return self.forward_comfy_cast_weights(*args, **kwargs)
            return super().forward(*args, **kwargs)

    return SDXLQuantizedConv2d


def build_sdxl_unet_operations(compute_dtype, disabled_formats=None, load_device=None):
    """Return a fresh per-load ops class object based on stock mixed_precision_ops.

    Only ``Conv2d`` is replaced on the returned class object; ``Linear`` and all other
    classes remain the exact stock classes. Global ``comfy.ops`` is never modified.
    """
    stock_mp = _stock_mixed_precision_ops()
    if disabled_formats is None:
        if load_device is None:
            import comfy.model_management as _mm
            load_device = _mm.get_torch_device()
        disabled_formats = _comfy_ops.get_disabled_quant_formats(load_device)
    unet_ops = stock_mp(
        quant_config={"mixed_ops": True},
        compute_dtype=compute_dtype,
        full_precision_mm=False,
        disabled=list(disabled_formats) if not isinstance(disabled_formats, list) else disabled_formats,
    )
    unet_ops.Conv2d = _quantized_conv2d_class(unet_ops.Conv2d, compute_dtype, disabled_formats)
    return unet_ops


def build_sdxl_clip_operations(compute_dtype):
    """Build stock MixedPrecisionOps for the embedded CLIP directly from stock function.

    Matches S-1 (quant_config={"mixed_ops": True}, full_precision_mm=True) without
    calling the global comfy.ops.mixed_precision_ops attribute, which non-SDXL
    families may wrap globally.
    """
    stock_mp = _stock_mixed_precision_ops()
    return stock_mp(
        quant_config={"mixed_ops": True},
        compute_dtype=compute_dtype,
        full_precision_mm=True,
    )


__all__ = ["build_sdxl_unet_operations"]
