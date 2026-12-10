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
- Distorch dynamic VRAM weight cast must graph-break (same idea as KJ aimdo
  patch) or USDU recompiles explode.
- On Windows, other nodes (e.g. SeedVR2) may raise ``compile_threads`` and set
  ``worker_start_method=spawn``. Spawn children re-import ``main.py`` with the
  parent ``sys.path`` where ``nodes.py`` already inserted ``comfy/`` first.
  That shadows ComfyUI's ``utils`` package with ``comfy/utils.py`` and crashes::

      ModuleNotFoundError: No module named 'utils.install_util'

  This node forces serial inductor compile (``compile_threads=1``) so that
  ProcessPool spawn is not used for HSWQ compile.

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

_DISTORCH_COMPILE_PATCHED = False
_INDUCTOR_COMFY_HARDENED = False


def _configure_inductor_for_comfy() -> None:
    """Give inductor's compile workers a ``sys.path`` where ComfyUI's ``utils`` is a package.

    ComfyUI's ``nodes.py`` inserts ``ComfyUI/comfy`` at the front of ``sys.path``
    (L2365), so ``import utils`` binds ``ComfyUI/comfy/utils.py`` — a module, not a
    package — and ``utils.install_util`` fails with ``No module named
    'utils.install_util'; 'utils' is not a package``. Measured with that path order.

    torch builds the worker's ``PYTHONPATH`` from the parent process, and
    ``python_subprocess_env()`` prefers ``TORCH_CUSTOM_PYTHONPATH`` over its own
    construction when that variable is set. So this node sets
    ``TORCH_CUSTOM_PYTHONPATH`` to the parent's ``sys.path`` with ``ComfyUI/comfy``
    removed, which leaves the ComfyUI root ahead of everything else for the worker.
    Measured result: the worker resolves ``utils`` to ``ComfyUI/utils/__init__.py``,
    ``utils.install_util`` imports, and ``comfy.utils`` still resolves to
    ``ComfyUI/comfy/utils.py``. The parent process keeps its own ``sys.path`` untouched.

    Nothing else is changed. Thread count, worker start method, GEMM pipeline
    autotuning, subproc autotuning and the compile / autotune pools of other nodes are
    all left exactly as torch and ComfyUI provide them.
    """
    global _INDUCTOR_COMFY_HARDENED
    if _INDUCTOR_COMFY_HARDENED:
        return
    _INDUCTOR_COMFY_HARDENED = True

    try:
        import comfy as _comfy_pkg

        # ``comfy`` can resolve as a namespace package (__file__ is None), so take the
        # directory from __path__ and fall back to __file__.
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


def _patch_distorch_ops_for_compile() -> None:
    """No-op: this node does not rewrite ComfyUI module globals.

    It used to replace ``comfy.ops.cast_bias_weight`` / ``uncast_bias_weight`` /
    ``cast_modules_with_vbar`` / ``resolve_cast_module_with_vbar`` and
    ``comfy_aimdo.torch.get_tensor_from_raw_ptr`` with ``torch._dynamo.disable``
    wrappers. Those names sit on the load path shared by every model family, so the
    replacement changed behaviour for models that never enabled this node. Nothing of
    that kind is applied here; torch.compile itself is unchanged.
    """
    global _DISTORCH_COMPILE_PATCHED
    if _DISTORCH_COMPILE_PATCHED:
        return
    _DISTORCH_COMPILE_PATCHED = True
    logger.info(
        "[HSWQ TorchCompile] comfy.ops / comfy_aimdo module globals left untouched"
    )


_MOSS_FORWARD_PROTECTED = False


def _is_moss_image_model(diffusion_model) -> bool:
    """True only for ComfyUI's MOSS-Image DiT, compared against its own class."""
    if diffusion_model is None:
        return False
    try:
        from comfy.ldm.moss_image.model import MOSSImage
    except Exception:
        return False
    if isinstance(diffusion_model, MOSSImage):
        return True
    # A wrapper may hold the DiT as the class object itself.
    return diffusion_model is MOSSImage


def _protect_moss_malloc_graph(diffusion_model) -> bool:
    """MOSS only: unwind aimdo's malloc graph when its forward raises.

    ``comfy/ldm/moss_image/model.py`` opens the allocation graph with
    ``malloc_graph_begin()`` and closes it with ``malloc_graph_end()`` on the normal
    path. When anything inside the block loop raises, the close never runs, so the
    Python side keeps a scope the C++ side has already dropped. The next
    ``malloc_graph.iterate()`` then calls ``malloc_graph_pop`` on an empty stack,
    ``comfy_aimdo`` returns 0 and raises ``RuntimeError: aimdo memory compile error``
    — measured: a completed run keeps push/pop balanced (43/43), a run that leaves the
    loop early keeps a stale ``['block']`` scope.

    Other families open the graph through ``malloc_graph_scope()``, which already runs
    ``cleanup_malloc_graph()`` on the exception path, so this wrapper is installed for
    the MOSS-Image DiT and for nothing else.
    """
    global _MOSS_FORWARD_PROTECTED
    if not _is_moss_image_model(diffusion_model):
        return False
    cls = type(diffusion_model)
    orig_forward = cls.forward
    if getattr(orig_forward, "_hswq_moss_malloc_guard", False):
        _MOSS_FORWARD_PROTECTED = True
        return True

    def moss_guarded_forward(self, *args, **kwargs):
        try:
            return orig_forward(self, *args, **kwargs)
        except BaseException:
            try:
                import comfy.model_prefetch as _mp

                _mp.cleanup_malloc_graph()
            except Exception:
                logger.warning(
                    "[HSWQ TorchCompile] MOSS malloc_graph cleanup after a failed "
                    "forward did not complete", exc_info=True
                )
            raise

    moss_guarded_forward._hswq_moss_malloc_guard = True  # type: ignore[attr-defined]
    cls.forward = moss_guarded_forward
    _MOSS_FORWARD_PROTECTED = True
    logger.info(
        "[HSWQ TorchCompile] MOSS-Image: aimdo malloc graph unwound on a failed forward"
    )
    return True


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
                        "tooltip": "Mark comfy.ops cast_bias_weight etc. as eager (Distorch / dynamic VRAM).",
                    },
                ),
                "debug_compile_keys": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Log compile keys"},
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
        disable_dynamic_vram=False,
        **_kwargs,
    ):
        from comfy_api.torch_helpers import set_torch_compile_wrapper

        # Before first inductor compile: kill spawn ProcessPool (utils shadow).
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

        if patch_distorch_weight_cast:
            _patch_distorch_ops_for_compile()
        _protect_moss_malloc_graph(diffusion_model)

        # Always compile per transformer block (former toggle default ON).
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
            set_torch_compile_wrapper(model=m, keys=compile_key_list, **compile_kwargs)
        except Exception as e:
            raise RuntimeError("HSWQ TorchCompile failed") from e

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
