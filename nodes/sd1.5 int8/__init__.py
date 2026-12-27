"""HSWQ SD1.5 ConvRot INT8 production loader (fully isolated inside nodes/sd1.5 int8).

Separation contract:
- Performs NO global monkey-patching of any module (comfy.ops / comfy.sd /
  comfy.lora / comfy.utils / comfy.model_patcher / comfy_kitchen / folder_paths).
- Does NOT call comfy.sd.load_checkpoint_guess_config or load_state_dict_guess_config
  (both can be wrapped by other packs' hooks); instead reads the checkpoint with
  comfy's stock load_torch_file function and builds the model and CLIP directly
  via model_config, passing an SD1.5-only ``custom_operations`` class.
- SD1.5 Conv2d INT8 comes from an SD1.5-only MixedPrecisionOps class instance; the
  global comfy.ops.mixed_precision_ops is never touched.
- LoRA float-intermediate handling on partial loads is applied per-instance on
  this model's own LowVramPatch instances (SD15ModelPatcher), never by mutating
  the shared LowVramPatch class.
- The whole-denoiser CUDA Graph executor is armed on this model instance only.

Interface mirrors the existing HSWQ Checkpoint Loader contract:
``(ckpt_name, weight_dtype, device) -> (MODEL, CLIP)``.
"""

from __future__ import annotations

import inspect
import os
import sys


def _load_int8_patch_module():
    """Spec-from-path bootstrap of the vendored SD1.5 runtime module."""
    import importlib.util

    folder = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(folder, "comfy_quant_int8.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"INT8 patch module not found: {path}")
    mod_name = "hswq_sd15_int8_comfy_quant_int8"
    mod = sys.modules.get(mod_name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module spec for {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return mod


def _unwrap_module_fn(fn, module_file, expected_name):
    """Return the function defined in ``module_file`` without mutating globals."""
    target_file = os.path.normcase(os.path.abspath(module_file))

    def _matches(f):
        if not callable(f):
            return False
        try:
            p = inspect.getsourcefile(f)
        except Exception:
            p = None
        return bool(
            p
            and os.path.normcase(os.path.abspath(p)) == target_file
            and getattr(f, "__name__", "") == expected_name
        )

    seen = set()
    cur = fn
    for _ in range(25):
        if _matches(cur):
            return cur
        if id(cur) in seen:
            break
        seen.add(id(cur))
        candidates = []
        for attr in ("__wrapped__", "_hswq_orig"):
            v = getattr(cur, attr, None)
            if callable(v):
                candidates.append(v)
        for cell in (getattr(cur, "__closure__", None) or ()):
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if callable(v):
                candidates.append(v)
        nxt = None
        for c in candidates:
            if _matches(c):
                nxt = c
                break
        if nxt is None:
            for c in candidates:
                if id(c) not in seen:
                    nxt = c
                    break
        if nxt is None:
            break
        cur = nxt
    return fn


def _build_model_and_clip(path, use_int8, cq_module, embedding_directory):
    """Build (ModelPatcher, CLIP) directly via comfy.model_detection and model_config.

    Never calls comfy.sd.load_checkpoint_guess_config or load_state_dict_guess_config,
    so wrapper hooks on those functions cannot inject global INT8 patches.
    """
    import comfy.utils as utils
    import comfy.sd as comfy_sd
    import comfy.model_detection as model_detection
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.storage as storage

    orig_load_torch_file = _unwrap_module_fn(utils.load_torch_file, utils.__file__, "load_torch_file")
    loaded = orig_load_torch_file(path, return_metadata=True)
    if isinstance(loaded, tuple):
        sd, metadata = loaded
    else:
        sd, metadata = loaded, None
    try:
        import comfy.checkpoint_convert as ckpt_convert
        convert_checkpoint = _unwrap_module_fn(ckpt_convert.convert_checkpoint, ckpt_convert.__file__, "convert_checkpoint")
        sd = convert_checkpoint(sd)
    except Exception:
        pass

    diffusion_model_prefix = model_detection.unet_prefix_from_state_dict(sd)
    parameters = utils.calculate_parameters(sd, diffusion_model_prefix)
    weight_dtype = utils.weight_dtype(sd, diffusion_model_prefix)
    load_device = mm.get_torch_device()

    use_custom_ops = bool(use_int8)
    if not use_custom_ops:
        convert_old_quants = _unwrap_module_fn(utils.convert_old_quants, utils.__file__, "convert_old_quants")
        sd, metadata = convert_old_quants(sd, diffusion_model_prefix, metadata=metadata)

    model_config = model_detection.model_config_from_unet(sd, diffusion_model_prefix, metadata=metadata)
    if model_config is None:
        raise RuntimeError(f"SD1.5 isolated loader: unsupported model config in {path}")

    unet_weight_dtype = list(model_config.supported_inference_dtypes)
    if model_config.quant_config is not None:
        weight_dtype = None

    unet_dtype = mm.unet_dtype(model_params=parameters, supported_dtypes=unet_weight_dtype, weight_dtype=weight_dtype)
    if model_config.quant_config is not None:
        manual_cast_dtype = mm.unet_manual_cast(None, load_device, model_config.supported_inference_dtypes)
    else:
        manual_cast_dtype = mm.unet_manual_cast(unet_dtype, load_device, model_config.supported_inference_dtypes)
    model_config.set_inference_dtype(unet_dtype, manual_cast_dtype, device=load_device)

    if use_custom_ops:
        sd15_ops = cq_module.build_sd15_custom_operations(compute_dtype=unet_dtype)
        model_config.custom_operations = sd15_ops

    inital_load_device = mm.unet_inital_load_device(parameters, unet_dtype)
    model = model_config.get_model(sd, diffusion_model_prefix, device=inital_load_device)
    model_patcher = mp.ModelPatcher(
        model,
        load_device=load_device,
        offload_device=mm.unet_offload_device(),
        fast_disk=storage.state_dict_fast_disk(sd),
    )
    model.load_model_weights(sd, diffusion_model_prefix, assign=model_patcher.is_dynamic())
    del model

    clip = None
    clip_target = model_config.clip_target(state_dict=sd)
    if clip_target is not None:
        clip_sd = model_config.process_clip_state_dict(sd)
        if len(clip_sd) > 0:
            tokenizer_data = {**clip_sd, **{k: v for k, v in (metadata or {}).items() if k.endswith("_tokenizer_json")}}
            clip = comfy_sd.CLIP(
                clip_target,
                embedding_directory=embedding_directory,
                tokenizer_data=tokenizer_data,
                parameters=utils.calculate_parameters(clip_sd),
                state_dict=clip_sd,
                model_options={},
                disable_dynamic=False,
            )
    return model_patcher, clip


def load_checkpoint_sd15_hswq_weight_dtype(ckpt_path, device=None):
    """Load an SD1.5 checkpoint with isolated per-model runtime."""
    import folder_paths
    import comfy.model_management as mm

    _cq_int8 = _load_int8_patch_module()

    if not os.path.isabs(str(ckpt_path)) and not os.path.exists(str(ckpt_path)):
        try:
            path = folder_paths.get_full_path_or_raise("checkpoints", str(ckpt_path))
        except Exception:
            path = os.path.abspath(str(ckpt_path))
    else:
        path = os.path.abspath(str(ckpt_path))

    use_int8 = _cq_int8.checkpoint_looks_like_comfy_quant_int8(path)
    print(f"  [SD1.5 INT8] isolated direct-build load: {use_int8}", flush=True)
    if use_int8:
        embedding_directory = folder_paths.get_folder_paths("embeddings")
        model, clip = _build_model_and_clip(path, True, _cq_int8, embedding_directory)
        model = _cq_int8.attach_sd15_model_patcher(model)
        _cq_int8._arm_sd15_cudagraph(model)
        try:
            _cq_int8.summarize_int8_lora_capability(model)
        except Exception:
            pass
        return (model, clip)

    model, clip = _build_model_and_clip(path, False, _cq_int8, folder_paths.get_folder_paths("embeddings"))
    return (model, clip)
