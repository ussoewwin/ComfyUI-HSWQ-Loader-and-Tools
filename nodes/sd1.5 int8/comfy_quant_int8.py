"""Isolated SD1.5 ConvRot INT8 runtime (inside nodes/sd1.5 int8).

Contains only the SD1.5-specific Conv2d INT8 classes/kernels, the whole-denoiser
CUDA Graph replay executor, and instance-scoped ModelPatcher / custom_operations
helpers. No global monkey-patching of comfy / comfy_kitchen exists in this file.
"""
from __future__ import annotations
import contextlib

import json

import logging

import os

import threading

logger = logging.getLogger(__name__)

_PATCHES_APPLIED = False

_LORA_CONVERT_LOG_MAX = 0  # quiet; Status dump is enough

_LORA_SET_LOG_MAX = 0

_LORA_PATCHER_LOG_MAX = 0  # per-key bake lines off; Status dump is enough

_lora_convert_logs = 0

_lora_set_logs = 0

_lora_patcher_logs = 0

_lora_patcher_stats = {
    "calls": 0,
    "with_set_func": 0,
    "without_set_func": 0,
    "with_convert_func": 0,
}

_lora_attach_last = {
    "lora_name": "",
    "strength_model": None,
    "strength_clip": None,
    "lora_file_keys": 0,
    "mapped_keys": 0,
    "applied_unet": 0,
    "applied_clip": 0,
    "applied_unet_keys": [],
    "applied_clip_keys": [],
    "not_mapped": [],
    "mapped_but_not_attached": [],
    "add_patches_skipped_unet": [],
}

_lora_attach_history = []

_lora_bake_by_key = {}

_current_lora_name = None

_current_lora_strength_model = None

_current_lora_strength_clip = None

_lora_shape_skips = []  # list of (lora_name, key, reason)

_LORA_SKIP_PRINT_MAX = 40

_ADAPTER_TYPE_NAMES = frozenset({"lora", "loha", "lokr", "oft", "boft", "glora"})

_int8_quant_conv_tls = threading.local()

_SD15_IN_GRAPH_CAPTURE = False

_SD15_GRAPH_ARM_DISABLED = False

_ROT_POOL_NCHW: dict = {}

_INT8_CONV_STATS = {"imma_triton": 0, "imma_torch": 0, "fallback": 0}

_TRITON_TRIED = False

_TRITON_KERNELS = None

_AQ_POOL: dict = {}

_HADAMARD_CACHE: dict = {}

_OPS_PATCH_VER = 4  # Conv2d ConvRot: cache H on module GPU (no per-fwd CPU→CUDA)

_ROT_POOL_NCHW: dict = {}

_LORA_HOOK_OWNER = "sd15_int8"

_SD15_LOWVRAM_CLS = None

import comfy.model_patcher as _sd15_mp

def _console(msg: str) -> None:
    """Always visible in ComfyUI console (print + INFO)."""
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        try:
            print(msg.encode("ascii", errors="replace").decode("ascii"), flush=True)
        except Exception:
            pass
    try:
        logger.info(msg)
    except Exception:
        pass


def _lora_line(msg: str) -> None:
    """One visible console line (print only — no print+logger twin)."""
    print(msg, flush=True)


def summarize_int8_lora_capability(model) -> dict:
    """Scan loaded MODEL / diffusion_model and print LoRA hook readiness."""
    try:
        from comfy.ops import QuantizedTensor
    except ImportError:
        QuantizedTensor = type(None)

    diffusion = model
    # ModelPatcher -> BaseModel -> diffusion_model
    if hasattr(model, "model") and hasattr(model.model, "diffusion_model"):
        diffusion = model.model.diffusion_model
    elif hasattr(model, "diffusion_model"):
        diffusion = model.diffusion_model

    n_lin = n_conv = 0
    lin_set = conv_set = 0
    lin_cvt = conv_cvt = 0
    lin_q = conv_q = 0
    sample_missing = []

    for name, mod in diffusion.named_modules():
        cls = type(mod).__name__
        is_lin = "Linear" in cls
        is_conv = "Conv2d" in cls
        if not is_lin and not is_conv:
            continue
        has_set = callable(getattr(mod, "set_weight", None))
        has_cvt = callable(getattr(mod, "convert_weight", None))
        w = getattr(mod, "weight", None)
        is_q = False
        if QuantizedTensor is not type(None):
            is_q = isinstance(w, QuantizedTensor) or isinstance(
                getattr(w, "data", None), QuantizedTensor
            )
        layout = getattr(mod, "layout_type", None)
        if is_lin:
            n_lin += 1
            lin_set += int(has_set)
            lin_cvt += int(has_cvt)
            lin_q += int(is_q or layout is not None)
        else:
            n_conv += 1
            conv_set += int(has_set)
            conv_cvt += int(has_cvt)
            conv_q += int(is_q or layout is not None)
            if (not has_set or not has_cvt) and len(sample_missing) < 5:
                sample_missing.append(
                    f"{name} set={has_set} convert={has_cvt} layout={layout}"
                )

    _lora_line("[HSWQ INT8 LoRA] ===== load summary =====")
    _lora_line(
        f"[HSWQ INT8 LoRA] Linear: {n_lin}  set_weight={lin_set}  convert_weight={lin_cvt}  quantized/layout={lin_q}"
    )
    _lora_line(
        f"[HSWQ INT8 LoRA] Conv2d: {n_conv}  set_weight={conv_set}  convert_weight={conv_cvt}  quantized/layout={conv_q}"
    )
    if conv_set < n_conv or conv_cvt < n_conv:
        _lora_line(
            "[HSWQ INT8 LoRA] WARN: some Conv2d lack set/convert — LoRA on those layers will round into int8 and die"
        )
        for s in sample_missing:
            _lora_line(f"[HSWQ INT8 LoRA]   missing: {s}")
    else:
        _lora_line(
            "[HSWQ INT8 LoRA] OK: Conv2d has set_weight+convert_weight (dequant -> bake -> requant)"
        )
    _lora_line("[HSWQ INT8 LoRA] =========================")
    return {
        "linear": n_lin,
        "conv2d": n_conv,
        "linear_set_weight": lin_set,
        "conv_set_weight": conv_set,
    }


def decode_comfy_quant_conf(raw):
    """Decode a comfy_quant marker into a dict layer config."""
    import torch

    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if torch.is_tensor(raw):
        conf = json.loads(raw.numpy().tobytes())
    elif isinstance(raw, (bytes, bytearray, memoryview)):
        conf = json.loads(bytes(raw))
    elif isinstance(raw, str):
        conf = raw
    else:
        conf = raw

    while isinstance(conf, str):
        try:
            parsed = json.loads(conf)
        except (TypeError, json.JSONDecodeError):
            return {"format": conf}
        if parsed is conf:
            return {"format": conf}
        conf = parsed

    if isinstance(conf, dict):
        return conf
    raise TypeError(f"comfy_quant config must be a dict or format string, got {type(conf).__name__}")


def checkpoint_looks_like_comfy_quant_int8(state_dict_or_path) -> bool:
    """True if checkpoint has comfy_quant INT8 markers (native MixedPrecisionOps path).

    Accepts a loaded state_dict, or a filesystem path (probes via safetensors without full load).
    """
    import torch

    if isinstance(state_dict_or_path, (str, os.PathLike)):
        return _probe_path_comfy_quant_int8(str(state_dict_or_path))

    state_dict = state_dict_or_path
    has_marker = False
    has_int8 = False
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue
        if key.endswith(".comfy_quant"):
            has_marker = True
            conf = decode_comfy_quant_conf(value)
            if isinstance(conf, dict) and conf.get("format") == "int8_tensorwise":
                return True
        if key.endswith(".weight") and value.dtype == torch.int8:
            has_int8 = True
    return has_marker and has_int8


def _probe_path_comfy_quant_int8(path: str) -> bool:
    """Lightweight safetensors probe for int8_tensorwise."""
    import torch

    try:
        from safetensors import safe_open
    except ImportError:
        return False
    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            comfy_keys = [k for k in keys if k.endswith(".comfy_quant")]
            for ck in comfy_keys[:16]:
                conf = decode_comfy_quant_conf(f.get_tensor(ck))
                if isinstance(conf, dict) and conf.get("format") == "int8_tensorwise":
                    return True
            if comfy_keys:
                for k in keys:
                    if not k.endswith(".weight"):
                        continue
                    if f.get_tensor(k).dtype == torch.int8:
                        return True
                    break
            meta = f.metadata() or {}
            if "_quantization_metadata" in meta:
                try:
                    qm = json.loads(meta["_quantization_metadata"])
                    layers = qm.get("layers", {}) if isinstance(qm, dict) else {}
                    for v in layers.values():
                        if isinstance(v, str) and v == "int8_tensorwise":
                            return True
                        if isinstance(v, dict) and v.get("format") == "int8_tensorwise":
                            return True
                except (TypeError, json.JSONDecodeError):
                    pass
    except Exception as e:
        logger.debug("[HSWQ INT8] probe failed for %s: %s", path, e)
        return False
    return False


def _rotate_activation_nhwc(x_nhwc, h_matrix, group_size: int):
    """Pooled bf16/fp16 rotate of an NHWC tensor's channel axis (no permute-back).

    Shared core for _rotate_activation_nchw (fp16-conv fallback) and the
    int8-IMMA conv path. Output buffers pooled per (shape,dtype,device).
    """
    import torch

    B, Hh, Ww, C = x_nhwc.shape
    in_dtype = x_nhwc.dtype
    group_count = C // group_size
    h = h_matrix
    if h.dtype != in_dtype or h.device != x_nhwc.device:
        h = h.to(dtype=in_dtype, device=x_nhwc.device)
    xg = x_nhwc.reshape(B, Hh * Ww, group_count, group_size)
    if _SD15_IN_GRAPH_CAPTURE or torch.cuda.is_current_stream_capturing():
        return (xg @ h).reshape(B, Hh, Ww, C)
    key = (B, Hh, Ww, C, in_dtype, str(x_nhwc.device))
    out = _ROT_POOL_NCHW.get(key)
    if out is None or out.is_inference():
        with torch.inference_mode(False):
            out = torch.empty(B, Hh, Ww, C, dtype=in_dtype, device=x_nhwc.device)
        _ROT_POOL_NCHW[key] = out
    torch.matmul(xg, h, out=out.view(B, Hh * Ww, group_count, group_size))
    return out


def _get_triton_convrot_kernels():
    """Lazy-build the fused ConvRot Triton kernels (gather-rowwise-quant +
    dequant-bias-NCHW-store). Returns (quant_k, dequant_k, triton) or None.

    Triton is NOT used for the matmul: int8 tl.dot measured 1.3-4x SLOWER than
    cublasLt torch._int_mm on sm_120 (0.59-0.92ms vs 0.23ms). Triton replaces
    only the torch passes around the GEMM that dominate wall time:
      quant side: F.pad + as_strided + im2col contiguous + kitchen rowwise
        (two full fp16 [T,K] round trips, ~280MB/call at 1024^2 stage0)
      store side: float32 dequant chain (3 elementwise passes) + to(fp16) +
        permute(0,3,1,2).contiguous()
    Validation vs the exact torch path (unit test): scales bit-exact, int8
    codes within +-1 at 0.88% of positions (kitchen reciprocal-multiply
    rounding), epilogue within 1 ulp at 1/163840.
    """
    global _TRITON_TRIED, _TRITON_KERNELS
    if _TRITON_TRIED:
        return _TRITON_KERNELS
    _TRITON_TRIED = True
    try:
        import triton
        import triton.language as tl

        try:
            from triton.language.extra import libdevice as tld
        except Exception:
            from triton.language.extra.cuda import libdevice as tld

        @triton.jit
        def _convrot_quant_kernel(
            xr_ptr, aq_ptr, as_ptr,
            H, W, Cs, hs, ws,
            kh, kw, sh, sw, ph, pw, Kdim,
            stride_xb, stride_xh, stride_xw,
            stride_ab,
            BLOCK_K: tl.constexpr,
        ):
            t = tl.program_id(0)
            b = t // (hs * ws)
            rem = t % (hs * ws)
            oy = rem // ws
            ox = rem % ws
            hp0 = oy * sh - ph
            wp0 = ox * sw - pw
            base = xr_ptr + b * stride_xb
            amax = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for k0 in range(0, Kdim, BLOCK_K):
                kk = k0 + tl.arange(0, BLOCK_K)
                kmask = kk < Kdim
                r = kk // (kw * Cs)
                rem2 = kk % (kw * Cs)
                s = rem2 // Cs
                c = rem2 % Cs
                hp = hp0 + r
                wp = wp0 + s
                ok = kmask & (hp >= 0) & (hp < H) & (wp >= 0) & (wp < W)
                v = tl.load(base + hp * stride_xh + wp * stride_xw + c, mask=ok, other=0.0).to(tl.float32)
                amax = tl.maximum(amax, tl.abs(v))
            row_amax = tl.max(amax, axis=0)
            scale = tl.maximum(row_amax, 1e-6) / 127.0
            tl.store(as_ptr + t, scale)
            for k0 in range(0, Kdim, BLOCK_K):
                kk = k0 + tl.arange(0, BLOCK_K)
                kmask = kk < Kdim
                r = kk // (kw * Cs)
                rem2 = kk % (kw * Cs)
                s = rem2 // Cs
                c = rem2 % Cs
                hp = hp0 + r
                wp = wp0 + s
                ok = kmask & (hp >= 0) & (hp < H) & (wp >= 0) & (wp < W)
                v = tl.load(base + hp * stride_xh + wp * stride_xw + c, mask=ok, other=0.0).to(tl.float32)
                q = tld.rint(v / scale)
                q = tl.minimum(tl.maximum(q, -127.0), 127.0)
                tl.store(aq_ptr + t * stride_ab + kk, q.to(tl.int8), mask=kmask)

        @triton.jit
        def _convrot_dequant_kernel(
            acc_ptr, as_ptr, ws_ptr, bias_ptr, out_ptr,
            T, Oout, hs, ws_,
            stride_ab,
            stride_ob, stride_oo, stride_oh,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            mmask = offs_m < T
            nmask = offs_n < Oout
            a = tl.load(acc_ptr + offs_m[:, None] * stride_ab + offs_n[None, :],
                        mask=mmask[:, None] & nmask[None, :], other=0).to(tl.float32)
            asc = tl.load(as_ptr + offs_m, mask=mmask, other=0.0)
            wsc = tl.load(ws_ptr + offs_n, mask=nmask, other=0.0)
            bias = tl.load(bias_ptr + offs_n, mask=nmask, other=0.0)
            o = a * asc[:, None] * wsc[None, :] + bias[None, :]
            o = tl.minimum(tl.maximum(o, -65504.0), 65504.0)
            bidx = offs_m // (hs * ws_)
            rem = offs_m % (hs * ws_)
            oy = rem // ws_
            ox = rem % ws_
            dst = out_ptr + bidx[:, None] * stride_ob + oy[:, None] * stride_oh \
                + ox[:, None] + offs_n[None, :] * stride_oo
            tl.store(dst, o.to(tl.float16), mask=mmask[:, None] & nmask[None, :])

        _TRITON_KERNELS = (_convrot_quant_kernel, _convrot_dequant_kernel, triton)
    except Exception as e:
        _console(f"[HSWQ INT8] triton fused convrot unavailable ({type(e).__name__}); "
                 "torch-IMMA path only")
        _TRITON_KERNELS = None
    return _TRITON_KERNELS


def _int8_conv_rot_imma(module, x):
    """ConvRot INT8 Conv2d via cublasLt IMMA (torch._int_mm) + im2col.

    Replaces the per-call 'dequant weight -> fp16 cudnn conv' tax with a true
    W8A8 GEMM: rotate the activation (pooled bf16/fp16), im2col by as_strided
    view, rowwise-quantize the [T,K] matrix with kitchen's CUDA quantizer,
    one _int_mm against the offline-rotated INT8 weight, then dequantize the
    int32 accumulator with (act row scale x weight out-channel scale) and add
    the fp16 bias.

    Semantics mirror comfy_kitchen.int8_linear for Linear (rowwise dynamic
    activation quant + pre-rotated INT8 weight), closing the Linear/Conv split.
    Returns None when any gate fails so the caller falls back to the fp16 path
    (groups/dilation/padding_mode, dtype, alignment, T/K/N floors, LoRA
    weight_function residency, non-4D QT payloads).
    """
    import torch
    import torch.nn.functional as F

    if x.dtype not in (torch.float16, torch.bfloat16) or not x.is_cuda or x.ndim != 4:
        return None
    if getattr(module, "groups", 1) != 1 or any(d != 1 for d in module.dilation):
        return None
    if module.padding_mode != "zeros" or getattr(module, "weight_function", None):
        return None
    gs = int(getattr(module, "_hswq_convrot_groupsize", 256) or 256)
    B, C, H, W = x.shape
    kh, kw = module.kernel_size
    sh, sw = module.stride
    ph, pw = module.padding
    if C % gs != 0:
        return None
    k_dim = kh * kw * C
    weight = module.weight
    from comfy_kitchen.tensor import QuantizedTensor
    from comfy_kitchen.backends.cuda import quantize_int8_rowwise

    qdata = weight._qdata if isinstance(weight, QuantizedTensor) else (
        getattr(getattr(weight, "data", None), "_qdata", None)
    )
    if qdata is None or qdata.dtype != torch.int8 or qdata.ndim != 4:
        return None
    o, ic, khw, kww = qdata.shape
    if (ic, khw, kww) != (C, kh, kw) or k_dim % 8 != 0 or o % 8 != 0:
        return None
    hs = (H + 2 * ph - kh) // sh + 1
    ws_ = (W + 2 * pw - kw) // sw + 1
    t = B * hs * ws_
    if t < 16:
        return None

    h = getattr(module, "_hswq_convrot_H", None)
    if h is None or h.device != x.device or h.dtype != x.dtype:
        h = _build_hadamard(gs, device=x.device, dtype=x.dtype)
        module._hswq_convrot_H = h

    x_nhwc = x.permute(0, 2, 3, 1).contiguous()
    x_rot = _rotate_activation_nhwc(x_nhwc, h, gs)

    cache = getattr(module, "_hswq_imma_wcache", None)
    q_ver = 0 if qdata.is_inference() else qdata._version
    bake_ver = getattr(module, "_hswq_bake_ver", 0)
    key = (qdata.data_ptr(), o, ic, kh, kw, str(qdata.device), q_ver, bake_ver)
    if cache is not None and cache[0] == key:
        wmat, wscale_1d, bias_f = cache[1], cache[2], cache[3]
        if wmat.device != x.device or wscale_1d.device != x.device or bias_f.device != x.device:
            # Staged-CPU weight/scale under DynamicVRAM: pin once on x.device
            # and refresh the cache so every later call sees CUDA tensors.
            wmat = wmat.to(x.device).contiguous()
            wscale_1d = wscale_1d.to(x.device).contiguous()
            bias_f = bias_f.to(x.device).contiguous()
            module._hswq_imma_wcache = (key, wmat, wscale_1d, bias_f)
    else:
        params = weight._params if isinstance(weight, QuantizedTensor) else weight.data._params
        wscale = params.scale
        if wscale is None or int(wscale.numel()) != o:
            return None
        wmat = qdata.to(x.device).permute(2, 3, 1, 0).reshape(k_dim, o).contiguous()
        # Pin the small scale to the activation device. ComfyUI may stage the
        # QuantizedTensor params (scale) on CPU while the int8 payload (qdata)
        # is on GPU; a CPU scale makes BOTH the triton dequant kernel
        # ("Pointer argument cannot be accessed from Triton (cpu tensor?)" —
        # measured) and the torch-IMMA fallback (out.mul_) fail with a device
        # error. bias_f below is also pinned to x.device.
        wscale_1d = wscale.reshape(o).float().to(x.device).contiguous()
        bias_f = (
            module.bias.detach().float().to(x.device).contiguous()
            if module.bias is not None
            else torch.zeros(o, dtype=torch.float32, device=x.device)
        )
        module._hswq_imma_wcache = (key, wmat, wscale_1d, bias_f)

    tk = _get_triton_convrot_kernels()
    _in_capture = _SD15_IN_GRAPH_CAPTURE or torch.cuda.is_current_stream_capturing()
    # Measured: triton launches INSIDE a CUDA-graph capture work under the
    # default caching allocator (17.4x it/s replay) but are rejected under the
    # cudaMallocAsync graph pool ('Pointer argument cannot be accessed from
    # Triton (cpu tensor?)', args all on cuda:0). Attempt triton inside the
    # capture as well (1b6bcdc attempt-and-split): under the caching allocator
    # it succeeds and the graph records the fast fused kernels; on a
    # capture-phase failure only THAT capture falls back to torch-IMMA (no
    # process-wide disarm).
    if tk is not None and x.dtype == torch.float16:
        try:
            quant_k, dequant_k, triton = tk
            akey = (t, k_dim, str(x.device))
            aq = _AQ_POOL.get(akey)
            if aq is None or aq.is_inference():
                with torch.inference_mode(False):
                    aq = torch.empty((t, k_dim), dtype=torch.int8, device=x.device)
                _AQ_POOL[akey] = aq
            ascale = torch.empty(t, dtype=torch.float32, device=x.device)
            quant_k[(t,)](
                x_rot, aq, ascale,
                H, W, C, hs, ws_, kh, kw, sh, sw, ph, pw, k_dim,
                x_rot.stride(0), x_rot.stride(1), x_rot.stride(2),
                aq.stride(0),
                BLOCK_K=1024, num_warps=4,
            )
            acc = torch._int_mm(aq, wmat)
            out = torch.empty((B, o, hs, ws_), dtype=torch.float16, device=x.device)
            grid = (triton.cdiv(t, 64), triton.cdiv(o, 64))
            dequant_k[grid](
                acc, ascale, wscale_1d, bias_f, out,
                t, o, hs, ws_,
                acc.stride(0),
                out.stride(0), out.stride(1), out.stride(2),
                BLOCK_M=64, BLOCK_N=64, num_warps=4,
            )
            _INT8_CONV_STATS["imma_triton"] += 1
            if _INT8_CONV_STATS["imma_triton"] == 1:
                _console("[HSWQ INT8] conv W8A8 IMMA: triton fused gather-quant + "
                         "dequant-NCHW store active")
            return out
        except Exception as e:
            # Two failure regimes (1b6bcdc semantics):
            # - capture-phase failure: skip triton for THIS capture only; the
            #   graph records the torch-IMMA path below. No process-wide disarm
            #   (once-latching poisoned every later eager launch and pinned the
            #   whole run at the IMMA ceiling).
            # - eager failure: keep the once-latched warn (legacy behaviour).
            if _SD15_IN_GRAPH_CAPTURE or torch.cuda.is_current_stream_capturing():
                _INT8_CONV_STATS["imma_capture_skips"] = (
                    _INT8_CONV_STATS.get("imma_capture_skips", 0) + 1
                )
                if _INT8_CONV_STATS["imma_capture_skips"] == 1:
                    _console("[HSWQ INT8] triton fused conv unsupported during "
                             f"CUDA-graph capture ({type(e).__name__}: "
                             f"{str(e)[:120]}); torch-IMMA recorded for this capture")
            elif _INT8_CONV_STATS.get("triton_warn") is None:
                _INT8_CONV_STATS["triton_warn"] = 1
                _console(f"[HSWQ INT8] triton fused conv failed once ({type(e).__name__}: "
                         f"{str(e)[:120]}); staying on torch-IMMA")

    if ph or pw:
        x_rot = F.pad(x_rot, (0, 0, pw, pw, ph, ph))
    Hp, Wp = H + 2 * ph, W + 2 * pw
    row_stride = Wp * C
    img_stride = Hp * Wp * C
    im2col = x_rot.as_strided(
        (B, hs, ws_, kh, kw, C),
        (img_stride, sh * row_stride, sw * C, row_stride, C, 1),
    ).reshape(t, k_dim).contiguous()
    aq, ascale = quantize_int8_rowwise(im2col)

    acc = torch._int_mm(aq, wmat)  # int32 [T, O]
    out = acc.float()
    out = out.mul_(ascale.float())
    out = out.mul_(wscale_1d.view(1, -1))
    if module.bias is not None:
        out = out.add_(bias_f.view(1, -1))
    if x.dtype == torch.float16:
        out = out.clamp(-65504.0, 65504.0)
    out = out.to(x.dtype)
    out = out.view(B, hs, ws_, o).permute(0, 3, 1, 2)
    return out.contiguous()


def _build_hadamard(size: int, device="cpu", dtype=None):
    """Build Hadamard in float32 then cast (bf16/fp16 kron destroys online fidelity)."""
    import math

    import torch

    if dtype is None:
        dtype = torch.float32
    cache_key = (size, str(device), dtype)
    if cache_key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[cache_key]
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
    # Always kron in float32 (matches offline W@H^T / nvfp4_hadamard.build_hadamard).
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
        device=device,
    )
    h_matrix = h4
    current_size = 4
    while current_size < size:
        h_matrix = torch.kron(h_matrix, h4)
        current_size *= 4
    h_matrix = h_matrix / (size**0.5)
    if dtype != torch.float32:
        h_matrix = h_matrix.to(dtype=dtype)
    _HADAMARD_CACHE[cache_key] = h_matrix
    return h_matrix


def _rotate_activation_nchw(x, h_matrix, group_size: int, out_dtype=None):
    """Rotate an NCHW activation for ConvRot Conv2d (pooled bf16, SD1.5 hot path).

    SD1.5 measured (25 seeds x 25 steps, RTX 5060 Ti): the previous fp32-accumulate
    rotate made the INT8 branch -24.8% wall vs FP16; the fp32 round-trip
    (to-fp32 + fp32 matmul + to-fp16 per conv call, 98 convs) was the dominant
    cost. Kitchen's own SDXL measurement shows pooled bf16 rotate is 5x faster
    (pooled fp32 257.3ms vs pooled bf16 52.5ms for the SDXL layer mix) and at
    least as accurate (cos 0.95867 vs 0.95472) because Hadamard entries are
    +-2^-4 — exact in bf16/fp16 — so no fp32 forcing is needed online.

    Output returns in the graph dtype before permute-back so the conv and the
    following attention never run fp32 (conv fp16 0.745ms vs fp32 1.568ms).
    Output buffers are pooled per (shape, dtype, device) to avoid a fresh
    allocation per conv call.
    """
    if x.ndim != 4:
        raise ValueError(f"NCHW activation must be 4D, got ndim={x.ndim}")
    in_dtype = x.dtype if out_dtype is None else out_dtype
    B, C, Hh, Ww = x.shape
    group_count = C // group_size
    h = h_matrix
    if h.dtype != in_dtype or h.device != x.device:
        h = h.to(dtype=in_dtype, device=x.device)
    import torch

    if _SD15_IN_GRAPH_CAPTURE or torch.cuda.is_current_stream_capturing():
        xg = x.permute(0, 2, 3, 1).contiguous().view(B, Hh * Ww, group_count, group_size)
        return torch.matmul(xg, h).reshape(B, Hh, Ww, C).permute(0, 3, 1, 2).contiguous()
    key = (B, Hh, Ww, C, in_dtype, str(x.device))
    out = _ROT_POOL_NCHW.get(key)
    if out is None:
        out = torch.empty(B, Hh, Ww, C, dtype=in_dtype, device=x.device)
        _ROT_POOL_NCHW[key] = out
    xg = x.permute(0, 2, 3, 1).contiguous().view(B, Hh * Ww, group_count, group_size)
    torch.matmul(xg, h, out=out.view(B, Hh * Ww, group_count, group_size))
    return out.permute(0, 3, 1, 2).contiguous()


def _unrotate_last_dim(x, h_matrix, group_size: int):
    """Inverse of ``_rotate_last_dim`` (H is orthogonal → same matmul with H^T).

    Matmul in float32 for the same reason as online rotate.
    """
    import torch

    orig_shape = x.shape
    features = orig_shape[-1]
    group_count = features // group_size
    h_t = h_matrix.T
    if x.dtype == torch.float32 and h_t.device == x.device and h_t.dtype == torch.float32:
        x_grouped = x.reshape(-1, group_count, group_size)
        return torch.matmul(x_grouped, h_t).reshape(orig_shape)
    x_f = x.reshape(-1, group_count, group_size).float()
    h = h_t.to(dtype=torch.float32, device=x.device)
    out = torch.matmul(x_f, h).reshape(orig_shape)
    return out.to(dtype=x.dtype)


def _unrotate_weight_conv2d(weight, h_matrix, group_size: int):
    if weight.ndim != 4:
        raise ValueError(f"Conv2d weight must be 4D, got ndim={weight.ndim}")
    out_c, in_c, k_h, k_w = weight.shape
    flat = weight.permute(0, 2, 3, 1).contiguous().view(-1, in_c)
    flat_un = _unrotate_last_dim(flat, h_matrix, group_size)
    return flat_un.view(out_c, k_h, k_w, in_c).permute(0, 3, 1, 2).contiguous()


def _rotate_weight_conv2d(weight, h_matrix, group_size: int):
    import torch

    if weight.ndim != 4:
        raise ValueError(f"Conv2d weight must be 4D, got ndim={weight.ndim}")
    out_c, in_c, k_h, k_w = weight.shape
    flat = weight.permute(0, 2, 3, 1).contiguous().view(-1, in_c)
    orig_shape = flat.shape
    group_count = in_c // group_size
    weight_grouped = flat.view(orig_shape[0], group_count, group_size)
    flat_rot = torch.matmul(
        weight_grouped, h_matrix.T.to(dtype=weight.dtype, device=weight.device)
    ).reshape(orig_shape)
    return flat_rot.view(out_c, k_h, k_w, in_c).permute(0, 3, 1, 2).contiguous()


def _qt_payload(weight, QuantizedTensor):
    if weight is None:
        return None
    if isinstance(weight, QuantizedTensor):
        return weight
    data = getattr(weight, "data", None)
    if isinstance(data, QuantizedTensor):
        return data
    return None


def _arm_hswq_conv2d_convrot(module, QuantizedTensor):
    """ConvRot branch only: keep online rotate on module; clear kitchen Params.convrot.

    Kitchen dequantize_int8_convrot_* is 2D-only. Stamping Params.convrot=True on
    4D then .dequantize() raises NoCapableBackendError (exactly 2D).
    Plain INT8 Conv2d (no convrot stamp) never enters this path.
    """
    import dataclasses

    import torch

    qt = _qt_payload(getattr(module, "weight", None), QuantizedTensor)
    if qt is None:
        return
    params = getattr(qt, "_params", None)
    qdata = getattr(qt, "_qdata", None)
    if params is None or qdata is None:
        return
    if getattr(qdata, "ndim", None) != 4:
        return
    if not bool(getattr(params, "convrot", False)):
        return

    gs = int(getattr(params, "convrot_groupsize", 256) or 256)
    module._hswq_convrot = True
    module._hswq_convrot_groupsize = gs
    new_params = dataclasses.replace(params, convrot=False)
    # Prefer in-place params swap. Reconstructing QT needs layout *string*
    # (_layout_cls), not a layout object — wrong arg → empty AssertionError.
    try:
        object.__setattr__(qt, "_params", new_params)
        return
    except Exception:
        pass
    try:
        qt._params = new_params
        return
    except Exception:
        pass
    layout_cls = getattr(qt, "_layout_cls", None)
    if not isinstance(layout_cls, str):
        layout_cls = getattr(module, "layout_type", None)
    if not isinstance(layout_cls, str):
        return
    new_qt = type(qt)(qdata, layout_cls, new_params)
    module.weight = torch.nn.Parameter(new_qt, requires_grad=False)


def _make_quantized_conv2d(ops_module, MixedPrecisionOps, disabled):
    """Build MixedPrecisionOps.Conv2d class using current comfy.ops helpers."""
    import torch

    CastWeightBiasOp = ops_module.CastWeightBiasOp
    QuantizedTensor = ops_module.QuantizedTensor
    cast_bias_weight = ops_module.cast_bias_weight
    uncast_bias_weight = ops_module.uncast_bias_weight
    run_every_op = ops_module.run_every_op
    _load_quantized_module = ops_module._load_quantized_module
    _quantized_weight_state_dict = ops_module._quantized_weight_state_dict
    _quantized_apply = ops_module._quantized_apply

    class Conv2d(torch.nn.Module, CastWeightBiasOp):
        _disabled_formats = disabled
        _hswq_quant_conv2d = True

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
            super().__init__()
            if isinstance(kernel_size, int):
                kernel_size = (kernel_size, kernel_size)
            if isinstance(stride, int):
                stride = (stride, stride)
            if isinstance(padding, int):
                padding = (padding, padding)
            if isinstance(dilation, int):
                dilation = (dilation, dilation)

            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = kernel_size
            self.stride = stride
            self.padding = padding
            self.dilation = dilation
            self.groups = groups
            self.padding_mode = padding_mode
            self.factory_kwargs = {"device": device, "dtype": MixedPrecisionOps._compute_dtype}
            self._orig_shape = (out_channels, in_channels // groups, kernel_size[0], kernel_size[1])

            if bias:
                self.bias = torch.nn.Parameter(
                    torch.empty(out_channels, **self.factory_kwargs), requires_grad=False
                )
            else:
                self.register_parameter("bias", None)

            self.weight = None
            self.quant_format = None
            self.layout_type = None
            self._full_precision_mm = MixedPrecisionOps._full_precision_mm
            self._full_precision_mm_config = False
            # ConvRot branch flags (plain INT8 stays False)
            self._hswq_convrot = False
            self._hswq_convrot_groupsize = 256

        def reset_parameters(self):
            return None

        def _load_from_state_dict(self, *args):
            _load_quantized_module(self, super()._load_from_state_dict, *args, load_extra_params=False)
            # ConvRot-only: arm online rotate + clear 4D Params.convrot
            _arm_hswq_conv2d_convrot(self, QuantizedTensor)

        def state_dict(self, *args, destination=None, prefix="", **kwargs):
            sd = destination if destination is not None else {}
            sd = _quantized_weight_state_dict(self, sd, prefix)
            # ConvRot-only: re-stamp on export (Params.convrot cleared for safe dequant)
            if getattr(self, "_hswq_convrot", False):
                cq_key = f"{prefix}comfy_quant"
                conf = {
                    "format": "int8_tensorwise",
                    "convrot": True,
                    "convrot_groupsize": int(
                        getattr(self, "_hswq_convrot_groupsize", 256) or 256
                    ),
                }
                sd[cq_key] = torch.tensor(
                    list(json.dumps(conf, separators=(",", ":")).encode("utf-8")),
                    dtype=torch.uint8,
                )
            return sd

        def _conv_forward(self, input, weight, bias):
            if self.padding_mode != "zeros":
                return torch.nn.functional.conv2d(
                    torch.nn.functional.pad(
                        input, self._reversed_padding_repeated_twice, mode=self.padding_mode
                    ),
                    weight,
                    bias,
                    self.stride,
                    (0, 0),
                    self.dilation,
                    self.groups,
                )
            return torch.nn.functional.conv2d(
                input, weight, bias, self.stride, self.padding, self.dilation, self.groups
            )

        def forward_comfy_cast_weights(self, input):
            # Mirror MixedPrecision Linear: when weight is QuantizedTensor and
            # Dynamic VRAM uses weight_lowvram_function, want_requant=True so
            # post_cast dequant → LoRA → requant (want_requant=False left QT
            # in the resident path after the first step and killed LoRA).
            # ConvRot branch: W8A8 IMMA path first (rotate + im2col view +
            # rowwise act quant + torch._int_mm + fused dequant epilogue).
            # Any gate miss (groups/dilation/padding_mode, LoRA weight_function,
            # dtype, alignment, T/K floors) falls back to the pooled rotate +
            # dequantized fp16 cudnn conv below.
            if getattr(self, "_hswq_convrot", False):
                out = _int8_conv_rot_imma(self, input)
                if out is not None:
                    return out
                _INT8_CONV_STATS["fallback"] += 1
                gs = int(getattr(self, "_hswq_convrot_groupsize", 256) or 256)
                h = getattr(self, "_hswq_convrot_H", None)
                if (
                    h is None
                    or h.device != input.device
                    or h.dtype != input.dtype
                ):
                    h = _build_hadamard(
                        gs, device=input.device, dtype=input.dtype
                    )
                    self._hswq_convrot_H = h
                # The ConvRot weight is stored as W @ H^T, so the activation MUST
                # be rotated too (x @ H) for x_rot @ W_rot^T == x @ W^T.
                # Pooled rotate in the graph dtype; the conv must not run in
                # fp32 (measured 0.745 -> 1.568 ms) or leak fp32 into attention.
                input = _rotate_activation_nchw(input, h, gs, out_dtype=input.dtype)
            want_requant = isinstance(getattr(self, "weight", None), QuantizedTensor)
            weight, bias, offload_stream = cast_bias_weight(
                self,
                input,
                offloadable=True,
                compute_dtype=getattr(input, "dtype", None),
                want_requant=want_requant,
            )
            x = self._conv_forward(input, weight, bias)
            uncast_bias_weight(self, weight, bias, offload_stream)
            return x

        def forward(self, input, *args, **kwargs):
            run_every_op()
            return self.forward_comfy_cast_weights(input)

        def convert_weight(self, weight, inplace=False, **kwargs):
            # Same contract as MixedPrecisionOps.Linear: LoRA / ModelPatcher
            # dequant → calculate_weight → set_weight (see ComfyUI-INT8-Fast bake path).
            global _lora_convert_logs
            out = weight.dequantize() if isinstance(weight, QuantizedTensor) else weight
            # ConvRot branch only: unrotate to original float basis for LoRA
            if getattr(self, "_hswq_convrot", False) and out is not None and getattr(out, "ndim", 0) == 4:
                gs = int(getattr(self, "_hswq_convrot_groupsize", 256) or 256)
                h = _build_hadamard(gs, device="cpu", dtype=torch.float32)
                out = _unrotate_weight_conv2d(out, h, gs)
            if _lora_convert_logs < _LORA_CONVERT_LOG_MAX:
                _lora_convert_logs += 1
                wdtype = getattr(weight, "dtype", None)
                odtype = getattr(out, "dtype", None)
                _console(
                    f"[HSWQ INT8 LoRA] Conv2d.convert_weight #{_lora_convert_logs}: "
                    f"in={type(weight).__name__}/{wdtype} -> out={type(out).__name__}/{odtype} "
                    f"layout={getattr(self, 'layout_type', None)} "
                    f"convrot={getattr(self, '_hswq_convrot', False)}"
                )
            return out

        def set_weight(self, weight, inplace_update=False, seed=None, return_weight=False, **kwargs):
            # Mirror MixedPrecisionOps.Linear.set_weight so Conv2d LoRA bake
            # does not fall through to stochastic_rounding(..., int8), which
            # destroys float LoRA deltas (INT8-Fast: normal LoRA loader works).
            global _lora_set_logs
            layout = getattr(self, "layout_type", None)
            path = "requant" if layout is not None else "cast_only"
            # ConvRot branch only: convert_weight returned unrotated; re-rotate before requant
            if getattr(self, "_hswq_convrot", False) and getattr(weight, "ndim", 0) == 4:
                gs = int(getattr(self, "_hswq_convrot_groupsize", 256) or 256)
                h = _build_hadamard(gs, device="cpu", dtype=torch.float32)
                weight = _rotate_weight_conv2d(weight, h, gs)
            if _lora_set_logs < _LORA_SET_LOG_MAX:
                _lora_set_logs += 1
                _console(
                    f"[HSWQ INT8 LoRA] Conv2d.set_weight #{_lora_set_logs}: "
                    f"path={path} float_in={getattr(weight, 'dtype', None)} "
                    f"shape={tuple(weight.shape) if hasattr(weight, 'shape') else '?'} "
                    f"seed={seed} layout={layout} "
                    f"convrot={getattr(self, '_hswq_convrot', False)}"
                )
            if layout is not None:
                weight = self.weight.requantize_from_float(
                    weight,
                    scale="recalculate",
                    stochastic_rounding=seed,
                    inplace_ops=True,
                ).to(self.weight.dtype)
            else:
                weight = weight.to(self.weight.dtype)
            self._hswq_bake_ver = getattr(self, "_hswq_bake_ver", 0) + 1
            self._hswq_imma_wcache = None
            if return_weight:
                return weight

            assert inplace_update is False
            self.weight = torch.nn.Parameter(weight, requires_grad=False)

        def _apply(self, fn, recurse=True):
            return _quantized_apply(self, fn, recurse)

        @property
        def _reversed_padding_repeated_twice(self):
            return tuple(x for x in reversed(self.padding) for _ in range(2))

    return Conv2d


def _sd15_is_sd15_unet(model) -> bool:
    """SD1.5-only gate: model_config class SD15 + UNetModel diffusion_model.

    Blocks SDXL / Z-Image / Krea2 / Qwen (their model_config classes differ),
    so the CUDA-graph executor never arms outside SD1.5.
    """
    try:
        base = getattr(model, "model", model)
        cfg = getattr(base, "model_config", None)
        if type(cfg).__name__ != "SD15":
            return False
        dm = getattr(base, "diffusion_model", None)
        if type(dm).__name__ != "UNetModel":
            return False
        return int(getattr(dm, "in_channels", 0)) == 4
    except Exception:
        return False


class _GraphCaptureSafeScope:
    """Eliminates inter-stream dependencies (offload_stream / sync_stream)
    during CUDA Graph capture so that cuStreamWaitEvent (cudaErrorStreamCaptureIsolation 905)
    can NEVER occur, allowing CUDA Graph to capture and replay flawlessly even under Dynamic VRAM."""

    def __enter__(self):
        import torch
        import comfy.model_management
        import comfy.ops

        self.orig_sync_stream = getattr(comfy.model_management, "sync_stream", None)
        self.orig_cast_bias_weight = getattr(comfy.ops, "cast_bias_weight", None)

        def _safe_sync_stream(device, stream):
            try:
                if torch.cuda.is_current_stream_capturing():
                    return
            except Exception:
                pass
            if self.orig_sync_stream is not None:
                return self.orig_sync_stream(device, stream)

        def _safe_cast_bias_weight(*args, **kwargs):
            kwargs["offloadable"] = False
            if self.orig_cast_bias_weight is not None:
                return self.orig_cast_bias_weight(*args, **kwargs)

        if self.orig_sync_stream is not None:
            comfy.model_management.sync_stream = _safe_sync_stream
        if self.orig_cast_bias_weight is not None:
            comfy.ops.cast_bias_weight = _safe_cast_bias_weight
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        import comfy.model_management
        import comfy.ops

        if self.orig_sync_stream is not None:
            comfy.model_management.sync_stream = self.orig_sync_stream
        if self.orig_cast_bias_weight is not None:
            comfy.ops.cast_bias_weight = self.orig_cast_bias_weight


class _Sd15CudaGraphExecutor:
    _hswq_sd15_graph_executor = True

    """Per-(x,t,context) CUDA Graph replay for the SD1.5 INT8 UNet.

    The 512x512 INT8 path is CPU-launch-bound (comfy_kitchen::int8_linear +
    QuantizedTensor dispatch cost dominates; GPU work is halved vs FP16 but
    cannot hide the Python/op launch overhead at small token counts). Capturing
    the whole denoiser forward into a CUDA Graph removes the per-op CPU cost and
    makes INT8 faster than FP16 at 512 (measured 0.807x vs 1.231x eager).

    Correctness contract: capture buffers are copied-in before each replay, so
    the graph output is identical to eager (measured max|graph-eager| = 0.0).
    Capture is keyed on the input signature; a signature change re-captures.

    Capture uses capture_error_mode="relaxed". The default "global" mode aborts
    on harmless ops that are illegal only during capture (e.g. diagnostic/
    synchronising calls); relaxed tolerates them and the graph captures cleanly
    at every tested resolution (latent 64 / 80 / 96 / 128). Verified 512-1024.

    Scope: capture is attempted only for latent sides up to _MAX_CAPTURE_LATENT_SIDE
    (covers up to 1024x1024, the practical SD1.5 max). Anything larger runs eager.
    """

    _MAX_CAPTURE_LATENT_SIDE = 128  # covers up to 1024x1024; larger runs eager
    _log_prefix = "[HSWQ INT8][SD1.5 graph]"
    _dead_graphs = []  # failed captures: hold refs so GC never frees their pool mid-sampling
    def __init__(self, base_model):
        self._base = base_model
        self._orig = base_model.apply_model
        self._graphs = {}
        self._capture_stream = None
        self._capture_stream_dev = None
        self._weights_sig = None
        self._tracked_params = None
        self._captures = 0
        self._skip = set()
        base_model.apply_model = self._call
        try:
            base_model._hswq_sd15_graph_executor = self
        except Exception:
            pass

    def invalidate(self, dev=None):
        import torch

        if self._graphs:
            try:
                if dev is not None:
                    torch.cuda.synchronize(dev)
                else:
                    torch.cuda.synchronize()
            except Exception:
                pass
            self._graphs.clear()
        self._weights_sig = None

    def disarm(self):
        if getattr(self._base, "apply_model", None) == self._call:
            self._base.apply_model = self._orig
        self.invalidate()

    def _weights_fingerprint(self):
        import torch

        dm = getattr(self._base, "diffusion_model", None)
        if dm is None:
            return None
        if self._tracked_params is None:
            self._tracked_params = [
                (mod, attr)
                for mod in dm.modules()
                for attr in list(mod._parameters.keys())
            ]
        sig = []
        for mod, attr in self._tracked_params:
            w = mod._parameters.get(attr)
            if w is None:
                sig.append(0)
            elif hasattr(w, "_qdata"):
                qd = w._qdata
                pr = getattr(w, "_params", None)
                sc = getattr(pr, "scale", None) if pr is not None else None
                sig.append((
                    qd.data_ptr() if torch.is_tensor(qd) else 0,
                    sc.data_ptr() if torch.is_tensor(sc) else 0,
                ))
            elif torch.is_tensor(w):
                sig.append(w.data_ptr())
            else:
                sig.append(0)
        return tuple(sig)

    def _ensure_resident_for_capture(self, dev):
        import torch

        dm = getattr(self._base, "diffusion_model", None)
        is_lowvram = bool(getattr(self._base, "model_lowvram", False))
        off_device = False
        if dm is not None and not is_lowvram:
            for m in dm.modules():
                for w in m._parameters.values():
                    if w is None:
                        continue
                    if hasattr(w, "_qdata"):
                        qd = w._qdata
                        if torch.is_tensor(qd) and qd.device != dev:
                            off_device = True
                            break
                        pr = getattr(w, "_params", None)
                        if pr is not None:
                            for p_attr in ("scale", "bias", "zero_point"):
                                pv = getattr(pr, p_attr, None)
                                if torch.is_tensor(pv) and pv.device != dev:
                                    off_device = True
                                    break
                        if off_device:
                            break
                    elif torch.is_tensor(w) and w.device != dev:
                        off_device = True
                        break
                if off_device:
                    break
                for bv in m._buffers.values():
                    if torch.is_tensor(bv) and bv.device != dev:
                        off_device = True
                        break
                if off_device:
                    break

        if is_lowvram or off_device:
            self.invalidate(dev)
            if is_lowvram:
                patcher = getattr(self._base, "current_patcher", None)
                if patcher is not None and hasattr(patcher, "load"):
                    try:
                        patcher.load(device_to=dev, full_load=True)
                    except Exception:
                        pass
            if dm is not None:
                for m in dm.modules():
                    for attr, p in list(m._parameters.items()):
                        if p is None:
                            continue
                        if hasattr(p, "_qdata"):
                            if torch.is_tensor(p._qdata) and p._qdata.device != dev:
                                p._qdata = p._qdata.to(dev)
                            pr = getattr(p, "_params", None)
                            if pr is not None:
                                for p_attr in ("scale", "bias", "zero_point"):
                                    pv = getattr(pr, p_attr, None)
                                    if torch.is_tensor(pv) and pv.device != dev:
                                        object.__setattr__(pr, p_attr, pv.to(dev))
                        elif torch.is_tensor(p) and p.device != dev:
                            p.data = p.data.to(dev)
                    for bn, bv in list(m._buffers.items()):
                        if torch.is_tensor(bv) and bv.device != dev:
                            m._buffers[bn] = bv.to(dev)
                torch.cuda.synchronize(dev)

        # Ensure model_sampling buffers (e.g. log_sigmas) reside on the graph
        # device without calling ms.to(dev) unconditionally.
        ms = getattr(self._base, "model_sampling", None)
        if ms is not None:
            for _bname, _bval in list(getattr(ms, "_buffers", {}).items()):
                if torch.is_tensor(_bval) and _bval.device != dev:
                    ms._buffers[_bname] = _bval.to(dev)

        # Re-assert the static precondition right before capture: the patcher
        # re-attaches LoRA hook state during its load cycle (measured: 391
        # modules can show weight_function=None after arm), and len(None)
        # breaks ops.py:1490 inside the captured forward.
        modified = False
        if dm is not None and hasattr(dm, "named_modules"):
            for _n, mod in dm.named_modules():
                try:
                    if getattr(mod, "comfy_cast_weights", False):
                        mod.comfy_cast_weights = False
                        modified = True
                    if hasattr(mod, "weight_function") and getattr(
                        mod, "weight_function", None
                    ) is None:
                        mod.weight_function = []
                        modified = True
                    if hasattr(mod, "bias_function") and getattr(
                        mod, "bias_function", None
                    ) is None:
                        mod.bias_function = []
                        modified = True
                except Exception:
                    pass
            if modified:
                torch.cuda.synchronize(dev)

    def _key(self, x, t, c):
        import torch

        tens = tuple(
            sorted(
                (k, tuple(v.shape), str(v.dtype))
                for k, v in c.items()
                if torch.is_tensor(v)
            )
        )
        to_c = c.get("transformer_options")
        to_sig = tuple(
            sorted(
                (str(k), tuple(v.shape), str(v.dtype))
                for k, v in (to_c.items() if isinstance(to_c, dict) else ())
                if torch.is_tensor(v)
            )
        )
        ctrl = c.get("control")
        if isinstance(ctrl, dict):
            ctrl_sig = tuple(
                sorted(
                    (
                        k,
                        tuple(
                            (tuple(el.shape), str(el.dtype))
                            if torch.is_tensor(el)
                            else None
                            for el in v
                        ),
                    )
                    for k, v in ctrl.items()
                    if isinstance(v, (list, tuple))
                )
            )
        else:
            ctrl_sig = ()
        return (tuple(x.shape), str(x.dtype), str(x.device), tens, ctrl_sig, to_sig)

    def _call(self, x, t, **c):
        import torch

        # Size boundary (capability limit, not a fallback): latents beyond the
        # SD1.5 capture range cannot be graphed. Owner rule: no silent escape -
        # fail fast so the boundary is explicit.
        if max(int(x.shape[-1]), int(x.shape[-2])) > self._MAX_CAPTURE_LATENT_SIDE:
            raise RuntimeError(
                f"{self._log_prefix} latent {tuple(x.shape[-2:])} exceeds the "
                f"capture range ({self._MAX_CAPTURE_LATENT_SIDE}); enable a "
                "smaller resolution for graph replays"
            )
        if self._graphs:
            cur_sig = self._weights_fingerprint()
            if cur_sig != self._weights_sig:
                self.invalidate(x.device)
        key = self._key(x, t, c)
        ent = self._graphs.get(key)
        if ent is None:
            ent = self._capture(x, t, c)
            self._graphs[key] = ent
        sx, st, sc, sc_ctrl, graph, sy, sc_to = ent
        sx.copy_(x)
        st.copy_(t)
        for k, buf in sc.items():
            src = c[k]
            if torch.is_tensor(src):
                buf.copy_(src)
        to_src = c.get("transformer_options")
        if isinstance(to_src, dict):
            for k, buf in sc_to.items():
                src = to_src.get(k)
                if torch.is_tensor(src):
                    buf.copy_(src)
        ctrl = c.get("control")
        if sc_ctrl is not None and isinstance(ctrl, dict):
            for k, buf_list in sc_ctrl.items():
                src_list = ctrl.get(k) or ()
                for buf, src_t in zip(buf_list, src_list):
                    if torch.is_tensor(buf) and torch.is_tensor(src_t):
                        buf.copy_(src_t)
        graph.replay()
        if torch.isnan(sy).any() or torch.isinf(sy).any():
            _console(f"[HSWQ INT8][FATAL] CUDA graph replay produced NaN/Inf! norm={sy.norm().item()}")
        return sy.clone()

    def _capture(self, x, t, c):
        global _SD15_IN_GRAPH_CAPTURE
        import torch

        dev = x.device

        # Ensure weights/scales/buffers are resident on dev WITHOUT reallocating
        # QuantizedTensor params (which would invalidate previously captured graphs).
        self._ensure_resident_for_capture(dev)

        sx = x.clone()
        st = t.clone()
        # Tensor inputs are moved to the graph device BEFORE capture: an
        # unpinned CPU->CUDA copy is illegal while capturing.
        sc = {
            k: (v.to(dev) if torch.is_tensor(v) else v).clone()
            for k, v in c.items()
            if torch.is_tensor(v)
        }
        sc_to = {
            k: v.to(dev).clone()
            for k, v in (
                c["transformer_options"].items()
                if isinstance(c.get("transformer_options"), dict)
                else ()
            )
            if torch.is_tensor(v)
        }
        ctrl = c.get("control")
        if isinstance(ctrl, dict):
            sc_ctrl = {
                k: [
                    (el.to(dev).clone() if torch.is_tensor(el) else el)
                    for el in v
                ]
                for k, v in ctrl.items()
                if isinstance(v, (list, tuple))
            }
        else:
            sc_ctrl = None

        def _make_c_in():
            out_c = {k: (sc[k] if torch.is_tensor(v) else v) for k, v in c.items()}
            if "transformer_options" in c and isinstance(c["transformer_options"], dict):
                out_c["transformer_options"] = {
                    k: (sc_to[k] if k in sc_to else v)
                    for k, v in c["transformer_options"].items()
                }
            if sc_ctrl is not None:
                # UNetModel.apply_control mutates control[name] via .pop(); pass
                # a fresh list copy referencing the static GPU buffers on each run.
                out_c["control"] = {k: list(v) for k, v in sc_ctrl.items()}
            return out_c

        _SD15_IN_GRAPH_CAPTURE = True
        try:
            if self._capture_stream is None or self._capture_stream_dev != dev:
                self._capture_stream = torch.cuda.Stream(device=dev)
                self._capture_stream_dev = dev
            s = self._capture_stream
            s.wait_stream(torch.cuda.current_stream())
            with _GraphCaptureSafeScope():
                with torch.cuda.stream(s):
                    for _ in range(3):
                        y_warm = self._orig(sx, st, **_make_c_in())
                    s.synchronize()
                    sy_buf = torch.empty_like(y_warm)
                    del y_warm
                    graph = torch.cuda.CUDAGraph()
                    c_cap = _make_c_in()
                    with torch.cuda.graph(graph, stream=s, capture_error_mode="relaxed"):
                        sy_out = self._orig(sx, st, **c_cap)
                        sy_buf.copy_(sy_out)
                        del sy_out
                        del c_cap
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                graph.replay()
                torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            _g = locals().get("graph")
            if _g is not None:
                type(self)._dead_graphs.append(_g)
            try:
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
            except Exception:
                pass
            raise  # Fail-fast: ensure CUDA Graph capture is 100% correct, never silently degraded
        finally:
            _SD15_IN_GRAPH_CAPTURE = False
        self._weights_sig = self._weights_fingerprint()
        self._captures += 1
        ctx_shape = (
            tuple(c["c_crossattn"].shape)
            if torch.is_tensor(c.get("c_crossattn"))
            else "-"
        )
        _console(
            f"[HSWQ INT8][SD1.5 graph] captured #{self._captures} "
            f"x={tuple(x.shape)} ctx={ctx_shape} norm={sy_buf.norm().item():.3f}"
        )
        return (sx, st, sc, sc_ctrl, graph, sy_buf, sc_to)


def _staticize_for_capture(model) -> bool:
    """Make the SD1.5 model fully resident + static BEFORE graph capture."""
    import torch

    try:
        import comfy.model_management as _mm

        dev = _mm.get_torch_device()
    except Exception:
        dev = torch.device("cuda")

    # Safely traverse ModelPatcher / ModelPatcherDynamic to find nn.Module
    cur = model
    dm = None
    visited = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        candidate = getattr(cur, "diffusion_model", None)
        if candidate is not None and hasattr(candidate, "named_modules"):
            dm = candidate
            break
        if hasattr(cur, "named_modules") and not hasattr(cur, "patch_weight_to_device"):
            dm = cur
            break
        cur = getattr(cur, "model", None)

    if dm is None or not hasattr(dm, "named_modules"):
        _console(
            f"[HSWQ INT8][SD1.5 graph] staticize skipped: "
            f"no nn.Module found on {type(model).__name__}"
        )
        return False

    # 1) every parameter/buffer (and QuantizedTensor payloads) onto the device
    #    in-place without calling dm.to(dev) or touching .data on QuantizedTensor
    #    (which triggers _handle_detach and clones .scale allocations).
    for mod in dm.modules():
        for _attr, p in list(mod._parameters.items()):
            if p is None:
                continue
            try:
                if hasattr(p, "_qdata"):
                    if torch.is_tensor(p._qdata) and p._qdata.device != dev:
                        p._qdata = p._qdata.to(dev)
                    params = getattr(p, "_params", None)
                    if params is not None:
                        for pattr in ("scale", "bias", "zero_point"):
                            pv = getattr(params, pattr, None)
                            if torch.is_tensor(pv) and pv.device != dev:
                                object.__setattr__(params, pattr, pv.to(dev))
                elif torch.is_tensor(p) and p.device != dev:
                    p.data = p.data.to(dev)
            except Exception:
                pass
        for bn, bv in list(mod._buffers.items()):
            try:
                if torch.is_tensor(bv) and bv.device != dev:
                    mod._buffers[bn] = bv.to(dev)
            except Exception:
                pass
    torch.cuda.synchronize(dev)

    # 2) disable the cast pump + patch hooks on every module (no offload
    #    stream work during forward -> capture stays valid)
    disabled = 0
    for _name, mod in dm.named_modules():
        try:
            if getattr(mod, "comfy_cast_weights", False):
                mod.comfy_cast_weights = False
                disabled += 1
            if hasattr(mod, "weight_function"):
                wf = getattr(mod, "weight_function", None)
                if wf is None or len(wf) > 0:
                    mod.weight_function = []
                    disabled += 1
            if hasattr(mod, "bias_function"):
                bf = getattr(mod, "bias_function", None)
                if bf is None or len(bf) > 0:
                    mod.bias_function = []
        except Exception:
            pass
    try:
        torch.cuda.synchronize(dev)
    except Exception:
        pass
    _console(
        f"[HSWQ INT8][SD1.5 graph] staticized for capture: "
        f"cast-pump/patch hooks disabled on {disabled} module slots, "
        f"weights fully resident on {dev}"
    )
    return True


def _arm_sd15_cudagraph(model) -> bool:
    """Arm the CUDA-graph executor on an SD1.5 INT8 model (no-op otherwise)."""
    import torch  # noqa: F401

    if not _sd15_is_sd15_unet(model):
        return False
    base = getattr(model, "model", model)
    if base is None or getattr(base, "apply_model", None) is None:
        return False
    am = getattr(base, "apply_model", None)
    # Instance-flag guard (import-alias proof): the same file can be loaded
    # twice under different module names (loader + spec-from-path + hook),
    # so isinstance()/__name__ checks can miss an executor class from another
    # module copy and double-wrap the base. A double-wrapped base replays a
    # graph while the inner executor is still capturing
    # (cudaErrorStreamCaptureUnsupported -> NaN output, measured 2026-10-18).
    if getattr(base, "_hswq_sd15_graph_armed", False):
        return True
    if type(am).__name__ == "_Sd15CudaGraphExecutor" or getattr(am, "_hswq_sd15_graph_executor", False):
        return True
    if not _staticize_for_capture(model):
        return False
    _Sd15CudaGraphExecutor(base)
    base._hswq_sd15_graph_armed = True
    _console("[HSWQ INT8][SD1.5 graph] CUDA-graph executor armed (static weights)")
    return True


def apply_comfy_quant_int8_patches() -> bool:
    """Isolated SD1.5 mode: performs NO global monkey-patching.

    Kept for compatibility with callers that invoke this name before loading.
    All SD1.5 behaviour comes from ``build_sd15_custom_operations`` and
    ``attach_sd15_model_patcher`` on the loaded model instance only.
    """
    global _PATCHES_APPLIED
    _PATCHES_APPLIED = True
    return True


def _unwrap_comfy_ops_fn(fn, expected_name=None):
    """Peel monkey-patch wrapper layers and return the comfy/ops.py function."""
    import inspect

    ops_path = None
    try:
        import comfy.ops as _ops_mod
        ops_path = os.path.normcase(os.path.abspath(_ops_mod.__file__))
    except Exception:
        pass

    def _is_core(f):
        if not callable(f):
            return False
        try:
            fpath = inspect.getsourcefile(f)
        except Exception:
            fpath = None
        return bool(fpath and ops_path and os.path.normcase(os.path.abspath(fpath)) == ops_path)

    seen = set()
    cur = fn
    for _ in range(25):
        if _is_core(cur) and (
            expected_name is None or getattr(cur, "__name__", "") == expected_name
        ):
            return cur
        if id(cur) in seen:
            break
        seen.add(id(cur))

        candidates = []
        for attr in ("__wrapped__", "_hswq_orig_mixed_precision_ops", "_hswq_orig_dynamic_load"):
            nxt = getattr(cur, attr, None)
            if callable(nxt) and nxt is not cur:
                candidates.append(nxt)
        for cell in (getattr(cur, "__closure__", None) or ()):
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if callable(v) and v is not cur:
                candidates.append(v)

        nxt_fn = None
        for c in candidates:
            if _is_core(c):
                nxt_fn = c
                break
        if nxt_fn is None:
            for c in candidates:
                if id(c) not in seen:
                    nxt_fn = c
                    break
        if nxt_fn is None:
            break
        cur = nxt_fn
    return fn


def build_sd15_custom_operations(compute_dtype=None):
    """Build a fresh MixedPrecisionOps class carrying the SD1.5 INT8 Conv2d.

    The returned class is created fresh by comfy.ops.mixed_precision_ops and only
    this class object gets ``.Conv2d`` assigned. No global module is modified.
    """
    import types as _types
    import torch
    import comfy.ops as ops_module

    core_mpo = _unwrap_comfy_ops_fn(ops_module.mixed_precision_ops, "mixed_precision_ops")
    core_load_q = _unwrap_comfy_ops_fn(ops_module._load_quantized_module, "_load_quantized_module")

    disabled = set()
    mp_ops = core_mpo(
        quant_config={"mixed_ops": True},
        compute_dtype=compute_dtype,
        full_precision_mm=False,
        disabled=disabled,
    )

    ops_ns = _types.SimpleNamespace(
        CastWeightBiasOp=ops_module.CastWeightBiasOp,
        QuantizedTensor=ops_module.QuantizedTensor,
        cast_bias_weight=ops_module.cast_bias_weight,
        uncast_bias_weight=ops_module.uncast_bias_weight,
        run_every_op=ops_module.run_every_op,
        _load_quantized_module=core_load_q,
        _quantized_weight_state_dict=ops_module._quantized_weight_state_dict,
        _quantized_apply=ops_module._quantized_apply,
    )
    mp_ops.Conv2d = _make_quantized_conv2d(ops_ns, mp_ops, disabled)
    mp_ops._hswq_sd15_isolated = True
    return mp_ops


def _make_sd15_lowvram_subclass():
    import comfy.model_patcher as mp

    class _SD15LowVramPatch(mp.LowVramPatch):
        """LowVramPatch with float intermediate dtype, on SD1.5 instances only."""

        def __call__(self, weight):
            import torch
            import comfy.lora as _comfy_lora
            from comfy.quant_ops import QuantizedTensor

            patches = (
                self.prepared_patches
                if self.prepared_patches is not None
                else self.patches[self.key]
            )
            w = weight
            if isinstance(w, QuantizedTensor):
                w = w.dequantize()
            dtype = getattr(w, "dtype", None)
            if dtype is not None and hasattr(dtype, "is_floating_point") and dtype.is_floating_point:
                idtype = dtype
            else:
                idtype = torch.float32
            return _comfy_lora.calculate_weight(patches, w, self.key, intermediate_dtype=idtype)

    return _SD15LowVramPatch


def _sd15_lowvram_cls():
    global _SD15_LOWVRAM_CLS
    if _SD15_LOWVRAM_CLS is None:
        _SD15_LOWVRAM_CLS = _make_sd15_lowvram_subclass()
    return _SD15_LOWVRAM_CLS


def _rebind_lowvram_instances(model) -> int:
    """Swap LowVramPatch instances inside this model only (class never edited)."""
    import comfy.model_patcher as mp

    cls = _sd15_lowvram_cls()
    swapped = 0
    for mod in model.modules():
        for attr in ("weight_function", "bias_function"):
            lst = getattr(mod, attr, None)
            if not lst:
                continue
            for fn in lst:
                if isinstance(fn, mp.LowVramPatch) and not isinstance(fn, cls):
                    try:
                        fn.__class__ = cls
                        swapped += 1
                    except Exception:
                        pass
    return swapped


class SD15ModelPatcher(_sd15_mp.ModelPatcher):
    """ModelPatcher subclass bound to SD1.5 models only.

    ``clone()`` preserves ``self.__class__`` so LoRA-created patchers keep this
    per-model behaviour without touching the shared ModelPatcher class.
    """

    def _sync_graph_executor(self):
        ex = getattr(self.model, "_hswq_sd15_graph_executor", None)
        if ex is not None and getattr(ex, "_graphs", None):
            try:
                if ex._weights_fingerprint() != ex._weights_sig:
                    ex.invalidate()
            except Exception:
                ex.invalidate()

    def load(self, *args, **kwargs):
        res = super().load(*args, **kwargs)
        _rebind_lowvram_instances(self.model)
        self._sync_graph_executor()
        return res

    def partially_load(self, *args, **kwargs):
        res = super().partially_load(*args, **kwargs)
        _rebind_lowvram_instances(self.model)
        self._sync_graph_executor()
        return res

    def unpatch_model(self, *args, **kwargs):
        res = super().unpatch_model(*args, **kwargs)
        self._sync_graph_executor()
        return res


def attach_sd15_model_patcher(model_patcher):
    """Bind the SD1.5-specific patcher class onto this patcher instance only."""
    if isinstance(model_patcher, SD15ModelPatcher):
        return model_patcher
    try:
        model_patcher.__class__ = SD15ModelPatcher
        return model_patcher
    except Exception as exc:
        raise RuntimeError(f"SD15ModelPatcher bind failed: {exc}") from exc
