# -*- coding: utf-8 -*-
"""SDXL-only CLIP ConvRot INT8 pure helpers (zero global side effects).

**Scope: SDXL ConvRot INT8 only (nodes/sdxl_convrot_int8/).**

Pure helpers used by the SDXL ConvRot INT8 checkpoint loader branch:
- `remap_sdxl_clipg_companion_keys(sd)` renames CLIP-G `.comfy_quant` /
  `.weight_scale` keys (and only those keys) in the passed `sd` dict to the same
  HuggingFace-style module names that `SDXL.process_clip_state_dict` gives the
  `.weight` keys.
- `complete_clip_text_projection(clip)` fills a missing
  `clip_l.transformer.text_projection.weight` parameter on the passed `clip`
  instance with zeros of the matching shape/dtype (the parameter ComfyUI's
  `SDXL.process_clip_state_dict_for_saving` drops from saved checkpoints).

Separation guarantees:
* no global monkey-patching (no wrapper on `comfy.sd.load_state_dict_guess_config`),
* no import-time side effects, no shared module-global state writes,
* loaded by path by the SDXL-guarded branch only (not registered in `sys.modules`).
"""
from __future__ import annotations

import json
import logging
import re

import torch

logger = logging.getLogger(__name__)


def _remap_sdxl_clip_layer(key: str):
    """Map a pack CLIP layer key to its internal SDXL CLIP module name (pure)."""
    if key.startswith("conditioner.embedders.0.transformer."):
        return "clip_l." + key[len("conditioner.embedders.0."):]
    if key.startswith("conditioner.embedders.1.model."):
        rest = key[len("conditioner.embedders.1.model."):]
        return _clip_g_internal_name(rest)
    return None


def _clip_g_internal_name(rest: str):
    """Translate a CLIP-G (OpenAI CLIP) key tail to its internal HF-style name (pure)."""
    whole = {
        "positional_embedding": "transformer.text_model.embeddings.position_embedding.weight",
        "token_embedding.weight": "transformer.text_model.embeddings.token_embedding.weight",
        "ln_final.weight": "transformer.text_model.final_layer_norm.weight",
        "ln_final.bias": "transformer.text_model.final_layer_norm.bias",
        "text_projection": "transformer.text_projection.weight",
    }
    if rest in whole:
        return "clip_g." + whole[rest]

    m = re.match(
        r"transformer\.resblocks\.(\d+)\.(ln_1|ln_2|mlp\.c_fc|mlp\.c_proj|attn\.out_proj)$",
        rest,
    )
    if m:
        idx, sub = m.group(1), m.group(2)
        sub_map = {
            "ln_1": "layer_norm1",
            "ln_2": "layer_norm2",
            "mlp.c_fc": "mlp.fc1",
            "mlp.c_proj": "mlp.fc2",
            "attn.out_proj": "self_attn.out_proj",
        }
        return f"clip_g.transformer.text_model.encoder.layers.{idx}.{sub_map[sub]}"

    return None


def _decode_comfy_quant_conf(raw):
    """Decode a `.comfy_quant` uint8 tensor into a conf dict (pure, None if unusable)."""
    try:
        if hasattr(raw, "numpy"):
            return json.loads(raw.numpy().tobytes())
        if isinstance(raw, (bytes, bytearray)):
            return json.loads(bytes(raw))
        if isinstance(raw, str):
            return json.loads(raw)
    except Exception:
        return None
    return None


def _collect_sdxl_clip_layers(state_dict, metadata):
    """Collect {internal_clip_layer: conf} from `.comfy_quant` tensors (pure)."""
    layers = {}
    for k in list(state_dict.keys()):
        if not (k.startswith("conditioner.embedders.") and k.endswith(".comfy_quant")):
            continue
        base = k[: -len(".comfy_quant")]
        conf = _decode_comfy_quant_conf(state_dict[k])
        if conf is None:
            continue
        internal = _remap_sdxl_clip_layer(base)
        if internal is not None:
            layers[internal] = conf
    if not layers and isinstance(metadata, dict) and "_quantization_metadata" in metadata:
        try:
            qm = json.loads(metadata["_quantization_metadata"])
            for k, v in qm.get("layers", {}).items():
                internal = _remap_sdxl_clip_layer(k)
                if internal is not None:
                    layers[internal] = v
        except (TypeError, json.JSONDecodeError):
            pass
    return layers


def remap_sdxl_clipg_companion_keys(sd) -> int:
    """Rename CLIP-G `.comfy_quant` / `.weight_scale` keys in `sd` (in place, pure dict rename).

    Maps OpenAI-style keys (`conditioner.embedders.1.model.transformer.resblocks...`)
    to the HuggingFace layout produced by `transformers_convert` for `.weight`
    keys (`transformer.text_model.encoder.layers...`), and `token_embedding` to
    `transformer.text_model.embeddings.token_embedding`.

    Call AFTER `convert_old_quants` (if run) and BEFORE `process_clip_state_dict`
    (inside `load_state_dict_guess_config`). Returns number of keys moved.
    """
    prefix = "conditioner.embedders.1.model."
    moved = 0
    for k in list(sd.keys()):
        if not k.startswith(prefix):
            continue
        if not (k.endswith(".comfy_quant") or k.endswith(".weight_scale")):
            continue
        tail = k[len(prefix):]
        suffix = ".comfy_quant" if tail.endswith(".comfy_quant") else ".weight_scale"
        base = tail[: -len(suffix)]

        m = re.match(
            r"transformer\.resblocks\.(\d+)\.(ln_1|ln_2|mlp\.c_fc|mlp\.c_proj|attn\.out_proj)$",
            base,
        )
        if m:
            idx, sub = m.group(1), m.group(2)
            sub_map = {
                "ln_1": "layer_norm1",
                "ln_2": "layer_norm2",
                "mlp.c_fc": "mlp.fc1",
                "mlp.c_proj": "mlp.fc2",
                "attn.out_proj": "self_attn.out_proj",
            }
            new_base = f"transformer.text_model.encoder.layers.{idx}.{sub_map[sub]}"
        elif base == "token_embedding":
            new_base = "transformer.text_model.embeddings.token_embedding"
        else:
            continue
        dst = prefix + new_base + suffix
        if dst != k:
            sd[dst] = sd.pop(k)
            moved += 1
    return moved


def complete_clip_text_projection(clip) -> bool:
    """Ensure `clip_l.transformer.text_projection.weight` exists on `clip` (in-place).

    Modifies ONLY the passed `clip` instance. Returns True if it filled a missing
    weight, False if the parameter already existed. Raises on an invalid `clip`
    object rather than silently skipping a missing parameter.
    """
    if clip is None:
        raise ValueError("complete_clip_text_projection: clip is None")
    csm = getattr(clip, "cond_stage_model", None)
    inner = getattr(csm, "clip_l", None)
    tr = getattr(inner, "transformer", None) if inner is not None else None
    if tr is None:
        raise RuntimeError("complete_clip_text_projection: clip_l.transformer not found")
    tp = getattr(tr, "text_projection", None)
    if tp is None:
        raise RuntimeError("complete_clip_text_projection: clip_l text_projection module not found")
    if getattr(tp, "weight", None) is not None:
        return False
    hidden = 768
    dtype = torch.float16
    try:
        emb = tr.text_model.embeddings.token_embedding.weight
        hidden = int(emb.shape[1])
        dtype = emb.dtype
    except Exception:
        pass
    tp.weight = torch.nn.Parameter(
        torch.zeros((hidden, hidden), dtype=dtype, device=tp.factory_kwargs.get("device") if hasattr(tp, "factory_kwargs") and isinstance(tp.factory_kwargs, dict) else None),
        requires_grad=False,
    )
    logger.info(
        "[HSWQ INT8][SDXL CLIP] completed clip_l.transformer.text_projection.weight (%dx%d, dtype=%s)",
        hidden, hidden, dtype,
    )
    return True
