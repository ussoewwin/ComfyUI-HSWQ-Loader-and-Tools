"""
HSWQ Torch Compile — torch.compile wrapper for HSWQ diffusion models.

Why this exists (vs KJ TorchCompileModelAdvanced alone):
- HSWQ NVFP4 / INT8 ConvRot parity runs MixedPrecision + online Hadamard rotate.
  Under inductor nested tracing, ``forward_comfy_cast_weights`` can see weights
  that already have symbolic sizes and raise
  ``Expect size to be a plain tuple of ints but got torch.Size([s81, s16])``.
  Parity forward is already marked ``torch.compiler.disable`` in
  ``nodes/zimage_nvfp4/nvfp4_comfy_parity.py``; this node keeps compile defaults
  that match that path (inductor + max-autotune-no-cudagraphs).
- ``backend=cudagraphs`` with USDU / multi-tile shapes hits
  ``cudaMallocAsync`` / ``checkPoolLiveAllocations`` pool errors. Defaults
  forbid that combination.
- ComfyUI's ``nodes.py`` inserts ``comfy/`` first on ``sys.path``, so an inductor
  compile worker started from this process resolves ``import utils`` to
  ``comfy/utils.py`` and crashes::

      ModuleNotFoundError: No module named 'utils.install_util'

  This node hands the workers a ``TORCH_CUSTOM_PYTHONPATH`` without ``comfy/``,
  which makes ``utils`` resolve to ComfyUI's ``utils`` package again.
- ``comfy_kitchen.int8_linear`` and ``comfy.ops.linear_input_act`` are marked
  opaque to dynamo so fused ConvRot + activation kernels run eagerly without
  FakeTensor ``__dlpack__`` errors or inductor divergence.
- ComfyUI's aimdo allocation graph (``args.disable_comfy_compiler``) is kept off
  while the compiled model call runs, preventing native aborts when inductor
  allocates during the first compiled block.

Uses ComfyUI core ``comfy_api.torch_helpers.set_torch_compile_wrapper`` —
no KJNodes dependency.
"""
from __future__ import annotations

import logging
import os
import sys

import torch

logger = logging.getLogger(__name__)
# Match usdu_bundle/usdu_patch.py: Comfy console often misses bare module loggers.
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
logger.propagate = False

_INDUCTOR_COMFY_HARDENED = False
_INT8_OPAQUE_PATCHED = False
_LINEAR_INPUT_ACT_OPAQUE_PATCHED = False
_MALLOC_GRAPH_OFF_KEY = "hswq.torch_compile.malloc_graph_off"
_CAST_EAGER_SCOPE_KEY = "hswq.torch_compile.cast_eager_scope"
_DISABLED_FN_CACHE: dict = {}

# Weight-loading / prefetch helpers that perform Python-side state updates and
# buffer-view writes. They run eagerly (untraced by dynamo, same arithmetic and
# effects) ONLY inside this model's compiled call scope and are restored to the
# exact entry objects afterwards.
_CAST_EAGER_SCOPE_TARGETS = (
    ("comfy.ops", "cast_modules_with_vbar"),
    ("comfy.ops", "resolve_cast_module_with_vbar"),
    ("comfy.model_management", "cast_to_gathered"),
    ("comfy.memory_management", "read_tensor_file_slice_into"),
    ("comfy.model_prefetch", "make_prefetch_queue"),
    ("comfy.model_prefetch", "prefetch_queue_pop"),
    ("comfy.model_prefetch", "malloc_graph_begin"),
    ("comfy.model_prefetch", "malloc_graph_end"),
)


def _disabled_callable(fn):
    wrapped = _DISABLED_FN_CACHE.get(id(fn))
    if wrapped is None or getattr(wrapped, "__wrapped__", None) is not fn:
        wrapped = torch._dynamo.disable(fn)
        _DISABLED_FN_CACHE[id(fn)] = wrapped
    return wrapped


def _apply_cast_eager_scope_wrapper(m) -> None:
    """Run weight-cast / prefetch helpers eagerly during this model's call only."""
    import importlib
    from comfy.patcher_extension import WrappersMP

    resolved = []
    for mod_name, attr_name in _CAST_EAGER_SCOPE_TARGETS:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        fn = getattr(mod, attr_name, None)
        if callable(fn):
            resolved.append((mod, attr_name, _disabled_callable(fn)))

    def _hswq_cast_eager_scope_wrapper(executor, *args, **kwargs):
        saved = []
        try:
            for mod, attr_name, wrapped in resolved:
                saved.append((mod, attr_name, getattr(mod, attr_name)))
                setattr(mod, attr_name, wrapped)
            return executor(*args, **kwargs)
        finally:
            for mod, attr_name, orig in reversed(saved):
                setattr(mod, attr_name, orig)

    m.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, _CAST_EAGER_SCOPE_KEY)
    m.add_wrapper_with_key(WrappersMP.APPLY_MODEL, _CAST_EAGER_SCOPE_KEY, _hswq_cast_eager_scope_wrapper)


def _is_moss_image_model(diffusion_model) -> bool:
    """True only for ComfyUI's MOSS-Image DiT instance with a callable _forward."""
    if diffusion_model is None or not callable(getattr(diffusion_model, "_forward", None)):
        return False
    try:
        from comfy.ldm.moss_image.model import MOSSImage
    except Exception:
        return False
    return isinstance(diffusion_model, MOSSImage)


def _apply_moss_whole_model_compile(m, diffusion_model, compile_kwargs) -> None:
    """MOSS-Image whole_model: compile MOSSImage._forward only (wrappers stay eager).

    MOSSImage.forward runs the DIFFUSION_MODEL wrapper chain (e.g. EasyCache, whose
    is_past_end_timestep calls Tensor.item()). Compiling only the bound _forward on
    this model's instance keeps wrapper logic eager and avoids wrapper Graph breaks.
    """
    from comfy.patcher_extension import WrappersMP
    from comfy_api.torch_helpers import torch_compile as _tc

    m.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, _tc.COMPILE_KEY)
    compiled_forward = torch.compile(diffusion_model._forward, **compile_kwargs)

    def _hswq_moss_inner_compile_wrapper(executor, *args, **kwargs):
        had_instance_attr = "_forward" in diffusion_model.__dict__
        original = diffusion_model.__dict__.get("_forward")
        diffusion_model._forward = compiled_forward
        try:
            return executor(*args, **kwargs)
        finally:
            if had_instance_attr:
                diffusion_model._forward = original
            else:
                diffusion_model.__dict__.pop("_forward", None)

    m.add_wrapper_with_key(
        WrappersMP.APPLY_MODEL, _tc.COMPILE_KEY, _hswq_moss_inner_compile_wrapper
    )
    m.model_options[_tc.TORCH_COMPILE_KWARGS] = {
        "backend": compile_kwargs.get("backend"),
        "options": None,
        "mode": compile_kwargs.get("mode"),
        "fullgraph": compile_kwargs.get("fullgraph"),
        "dynamic": compile_kwargs.get("dynamic"),
    }


def _configure_inductor_for_comfy() -> None:
    """Give inductor's compile workers a ``sys.path`` where ComfyUI's ``utils`` is a package."""
    global _INDUCTOR_COMFY_HARDENED
    if _INDUCTOR_COMFY_HARDENED:
        return
    _INDUCTOR_COMFY_HARDENED = True

    try:
        import comfy as _comfy_pkg

        pkg_file = getattr(_comfy_pkg, "__file__", None)
        if pkg_file:
            comfy_dir = os.path.dirname(os.path.abspath(pkg_file))
        else:
            paths = list(getattr(_comfy_pkg, "__path__", ()) or ())
            if not paths:
                raise RuntimeError("comfy has neither __file__ nor __path__")
            comfy_dir = os.path.abspath(paths[0])
        comfy_root = os.path.dirname(comfy_dir)
    except Exception as exc:
        logger.warning(
            "[HSWQ TorchCompile] could not locate the ComfyUI root for compile workers: %s",
            exc,
        )
        return

    kept = [p for p in sys.path if os.path.abspath(p or os.curdir) != comfy_dir]
    if comfy_root not in kept:
        kept.insert(0, comfy_root)
    os.environ["TORCH_CUSTOM_PYTHONPATH"] = os.pathsep.join(kept)
    logger.info(
        "[HSWQ TorchCompile] compile workers resolve 'utils' from %s "
        "(ComfyUI/comfy removed from their path; inductor settings untouched)",
        comfy_root,
    )


def _patch_int8_linear_for_compile() -> bool:
    """Make ``comfy_kitchen.int8_linear`` opaque to dynamo."""
    global _INT8_OPAQUE_PATCHED
    if _INT8_OPAQUE_PATCHED:
        return True

    try:
        import comfy_kitchen as _ck
    except Exception as exc:
        logger.warning("[HSWQ TorchCompile] comfy_kitchen unavailable: %s", exc)
        return False

    stock = getattr(_ck, "int8_linear", None)
    if stock is None:
        return False
    if getattr(stock, "_hswq_opaque_int8_linear", False):
        _INT8_OPAQUE_PATCHED = True
        return True

    opaque = torch._dynamo.disable(stock)
    opaque._hswq_opaque_int8_linear = True  # type: ignore[attr-defined]
    opaque._hswq_stock_int8_linear = stock  # type: ignore[attr-defined]
    _ck.int8_linear = opaque
    _INT8_OPAQUE_PATCHED = True
    logger.info(
        "[HSWQ TorchCompile] comfy_kitchen.int8_linear is opaque to dynamo "
        "(its __dlpack__ hand-off to the nanobind kernel cannot be traced)"
    )
    return True


def _patch_linear_input_act_for_compile() -> bool:
    """Make ``comfy.ops.linear_input_act`` opaque to dynamo.

    MOSS-Image calls ``comfy.ops.linear_input_act(self.proj["ffn_down"], y, "situ")``
    in every ``Block.forward``. When dynamo traces into ``linear_input_act`` before
    reaching ``comfy_kitchen.int8_linear``, compiled output diverges from eager
    (measured ``rel_l2=1.368`` vs ``0.0`` when opaque).
    """
    global _LINEAR_INPUT_ACT_OPAQUE_PATCHED
    if _LINEAR_INPUT_ACT_OPAQUE_PATCHED:
        return True

    try:
        import comfy.ops as _ops
    except Exception as exc:
        logger.warning("[HSWQ TorchCompile] comfy.ops unavailable: %s", exc)
        return False

    stock = getattr(_ops, "linear_input_act", None)
    if stock is None:
        return False
    if getattr(stock, "_hswq_opaque_linear_input_act", False):
        _LINEAR_INPUT_ACT_OPAQUE_PATCHED = True
        return True

    opaque = torch._dynamo.disable(stock)
    opaque._hswq_opaque_linear_input_act = True  # type: ignore[attr-defined]
    opaque._hswq_stock_linear_input_act = stock  # type: ignore[attr-defined]
    _ops.linear_input_act = opaque
    _LINEAR_INPUT_ACT_OPAQUE_PATCHED = True
    logger.info(
        "[HSWQ TorchCompile] comfy.ops.linear_input_act is opaque to dynamo "
        "(preserves fused ConvRot + input_act accuracy)"
    )
    return True


# Layer container names used by Z-Image / Lumina2 / Flux-family / Wan, etc.
_LAYER_ATTR_NAMES = (
    "layers",
    "double_blocks",
    "single_blocks",
    "transformer_blocks",
    "blocks",
    "visual_transformer_blocks",
    "text_transformer_blocks",
    "patch_blocks",
    "pixel_blocks",
)


def _collect_block_keys(diffusion_model) -> list[str]:
    keys: list[str] = []
    for layer_name in _LAYER_ATTR_NAMES:
        blocks = getattr(diffusion_model, layer_name, None)
        if blocks is None:
            continue
        try:
            n = len(blocks)
        except TypeError:
            continue
        for i in range(n):
            keys.append(f"diffusion_model.{layer_name}.{i}")
    return keys


def _apply_malloc_graph_off_wrapper(m) -> None:
    """Keep the aimdo allocation graph off while compiled code runs."""
    from comfy.cli_args import args as _comfy_args
    from comfy.patcher_extension import WrappersMP

    def _hswq_malloc_graph_off_wrapper(executor, *args, **kwargs):
        previous = getattr(_comfy_args, "disable_comfy_compiler", False)
        _comfy_args.disable_comfy_compiler = True
        try:
            return executor(*args, **kwargs)
        finally:
            _comfy_args.disable_comfy_compiler = previous

    m.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, _MALLOC_GRAPH_OFF_KEY)
    m.add_wrapper_with_key(
        WrappersMP.APPLY_MODEL, _MALLOC_GRAPH_OFF_KEY, _hswq_malloc_graph_off_wrapper
    )


def _build_compile_kwargs(backend: str, mode: str, fullgraph: bool, dynamic):
    """torch.compile forbids mode and options together; mode wins when set."""
    kw = {"backend": backend, "fullgraph": fullgraph, "dynamic": dynamic}
    if mode and mode != "default":
        kw["mode"] = mode
    return kw


class HSWQTorchCompileModel:
    """HSWQ-dedicated torch.compile for Z-Image / SDXL HSWQ + USDU."""

    TITLE = "HSWQ Torch Compile"
    CATEGORY = "HSWQ/torchcompile"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    DESCRIPTION = (
        "torch.compile for HSWQ models. Defaults: inductor + "
        "max-autotune-no-cudagraphs (safe with USDU / Distorch). "
        "Avoid cudagraphs with multi-tile USDU."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "backend": (
                    ["inductor", "cudagraphs"],
                    {
                        "default": "inductor",
                        "tooltip": "Use inductor with USDU. cudagraphs often fails on multi-tile / cudaMallocAsync pools.",
                    },
                ),
                "fullgraph": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Full graph mode. Keep False for HSWQ ConvRot / Distorch paths.",
                    },
                ),
                "mode": (
                    [
                        "default",
                        "max-autotune",
                        "max-autotune-no-cudagraphs",
                        "reduce-overhead",
                    ],
                    {
                        "default": "max-autotune-no-cudagraphs",
                        "tooltip": "HSWQ default avoids CUDA graphs (USDU / dynamic shapes).",
                    },
                ),
                "dynamic": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Dynamic shape tracing. Prefer off unless tile shapes vary every step.",
                    },
                ),
                "dynamo_cache_size_limit": (
                    "INT",
                    {
                        "default": 64,
                        "min": 0,
                        "max": 1024,
                        "step": 1,
                        "tooltip": "torch._dynamo.config.cache_size_limit",
                    },
                ),
                "force_parameter_static_shapes": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "torch._dynamo.config.force_parameter_static_shapes — helps avoid symbolic weight Size errors.",
                    },
                ),
                "patch_distorch_weight_cast": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Kept for saved workflows. comfy.ops / comfy_aimdo module globals are left as ComfyUI ships them, so this switch changes nothing.",
                    },
                ),
                "debug_compile_keys": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Log compile keys"},
                ),
                "compile_scope": (
                    ["per_block", "whole_model"],
                    {
                        "default": "per_block",
                        "tooltip": "Which modules torch.compile is applied to. per_block compiles every transformer block separately; whole_model compiles the diffusion model as one graph. Both run torch.compile.",
                    },
                ),
            },
            "optional": {
                "disable_dynamic_vram": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Clone model with disable_dynamic=True when ComfyUI supports it.",
                    },
                ),
            },
        }

    def patch(
        self,
        model,
        backend,
        fullgraph,
        mode,
        dynamic,
        dynamo_cache_size_limit,
        force_parameter_static_shapes,
        patch_distorch_weight_cast,
        debug_compile_keys,
        compile_scope="per_block",
        disable_dynamic_vram=False,
        **_kwargs,
    ):
        from comfy_api.torch_helpers import set_torch_compile_wrapper

        _configure_inductor_for_comfy()

        if backend == "cudagraphs":
            logger.warning(
                "[HSWQ TorchCompile] backend=cudagraphs with USDU / multi-tile "
                "often hits cudaMallocAsync pool errors. Prefer inductor."
            )
        if backend == "cudagraphs" and mode == "max-autotune-no-cudagraphs":
            logger.warning(
                "[HSWQ TorchCompile] backend=cudagraphs ignores "
                "max-autotune-no-cudagraphs; CUDA graphs still apply."
            )

        if disable_dynamic_vram:
            try:
                m = model.clone(disable_dynamic=True)
            except TypeError:
                logger.warning(
                    "[HSWQ TorchCompile] This ComfyUI build cannot disable "
                    "dynamic VRAM via clone(disable_dynamic=True)."
                )
                m = model.clone()
        else:
            m = model.clone()

        diffusion_model = m.get_model_object("diffusion_model")
        torch._dynamo.config.cache_size_limit = dynamo_cache_size_limit
        if hasattr(torch._dynamo.config, "force_parameter_static_shapes"):
            torch._dynamo.config.force_parameter_static_shapes = force_parameter_static_shapes

        _patch_int8_linear_for_compile()
        _patch_linear_input_act_for_compile()

        if compile_scope == "whole_model":
            compile_key_list = ["diffusion_model"]
        else:
            compile_key_list = _collect_block_keys(diffusion_model)
        if not compile_key_list:
            logger.warning(
                "[HSWQ TorchCompile] No known transformer blocks found; "
                "compiling entire diffusion_model"
            )
            compile_key_list = ["diffusion_model"]
        if debug_compile_keys:
            logger.info("[HSWQ TorchCompile] compile keys (%d):", len(compile_key_list))
            for key in compile_key_list:
                logger.info(" - %s", key)

        compile_kwargs = _build_compile_kwargs(backend, mode, fullgraph, bool(dynamic))
        try:
            if compile_scope == "whole_model" and _is_moss_image_model(diffusion_model):
                _apply_moss_whole_model_compile(m, diffusion_model, compile_kwargs)
            else:
                set_torch_compile_wrapper(model=m, keys=compile_key_list, **compile_kwargs)
        except Exception as e:
            raise RuntimeError("HSWQ TorchCompile failed") from e

        _apply_cast_eager_scope_wrapper(m)
        _apply_malloc_graph_off_wrapper(m)
        logger.info(
            "[HSWQ TorchCompile] applied keys=%d backend=%s mode=%s fullgraph=%s dynamic=%s",
            len(compile_key_list),
            backend,
            mode,
            fullgraph,
            bool(dynamic),
        )
        return (m,)


NODE_CLASS_MAPPINGS = {
    "HSWQTorchCompileModel": HSWQTorchCompileModel,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HSWQTorchCompileModel": "HSWQ Torch Compile",
}
